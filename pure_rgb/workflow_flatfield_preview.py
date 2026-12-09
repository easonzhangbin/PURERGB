"""Real-time proxy preview while dragging flat-field strength sliders.

Multiplies the run's verified linear capture proxy by the exact ratio between
the candidate flat-field gain and the run's baked flat-field gain, then renders
a fast display frame on a single background thread without mutating the saved
recipe or re-decoding the full RAW source until the user clicks Apply.
"""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import time
from weakref import proxy as weak_proxy

import numpy as np
from PyQt6.QtCore import QThreadPool

from .diagnostics import event, span
from .flatfield import apply_border_base_flatten, apply_strength_curve, read_gain
from .preview_ui import Work


def _sample_gain_onto_window(gain, target_hw, *, orientation=1, normalized_roi=(0.0, 0.0, 1.0, 1.0)):
    """Sample a small sensor-layout gain onto a target (H, W) window in float32."""
    from negpy.kernel.image.logic import apply_exif_orientation

    oriented = np.ascontiguousarray(
        apply_exif_orientation(np.asarray(gain, dtype=np.float32), int(orientation or 1)),
        dtype=np.float32,
    )
    gh, gw, _ = oriented.shape
    height, width = int(target_hw[0]), int(target_hw[1])
    x0, y0, x1, y1 = normalized_roi
    xs = np.clip((x0 + (np.arange(width, dtype=np.float64) + 0.5) / width * (x1 - x0)) * gw - 0.5, 0.0, gw - 1.0)
    ys = np.clip((y0 + (np.arange(height, dtype=np.float64) + 0.5) / height * (y1 - y0)) * gh - 0.5, 0.0, gh - 1.0)
    ix = np.floor(xs).astype(np.intp)
    jx = np.minimum(ix + 1, gw - 1)
    wx = (xs - ix).astype(np.float32)[None, :, None]
    iy = np.floor(ys).astype(np.intp)
    jy = np.minimum(iy + 1, gh - 1)
    wy = (ys - iy).astype(np.float32)[:, None, None]
    top = oriented[iy[:, None], ix[None, :]] * (1.0 - wx) + oriented[iy[:, None], jx[None, :]] * wx
    bottom = oriented[jy[:, None], ix[None, :]] * (1.0 - wx) + oriented[jy[:, None], jx[None, :]] * wx
    return np.ascontiguousarray(top * (1.0 - wy) + bottom * wy, dtype=np.float32)


def _manifest_gain_geometry(manifest):
    """Extract EXIF orientation and normalized cropped window from a run manifest."""
    receipt = manifest.get("raw_import_receipt") or {}
    geometry = receipt.get("effective_geometry") or {}
    orientation = int(geometry.get("orientation") or 1)
    plan = geometry.get("effective_plan") or {}
    sensor_shape = plan.get("source_shape")
    roi = geometry.get("full_visible_oriented_roi_xyxy")
    if sensor_shape and roi and len(sensor_shape) >= 2 and len(roi) == 4:
        full_h, full_w = (
            (int(sensor_shape[1]), int(sensor_shape[0]))
            if orientation >= 5
            else (int(sensor_shape[0]), int(sensor_shape[1]))
        )
        if full_w > 0 and full_h > 0:
            x0, y0, x1, y1 = roi
            return orientation, (x0 / full_w, y0 / full_h, x1 / full_w, y1 / full_h)
    return orientation, (0.0, 0.0, 1.0, 1.0)


def _sensor_crop_gain(gain, mapping):
    """Apply explicit sensor-crop mapping on the small gain map when needed."""
    if not mapping:
        return gain
    region = mapping.get("reference_roi_normalized_xyxy")
    if not region or list(region) == [0.0, 0.0, 1.0, 1.0]:
        return gain
    return _sample_gain_onto_window(gain, gain.shape[:2], orientation=1, normalized_roi=tuple(region))


def _load_hd_linear_pixels(manifest, max_edge=1600):
    """Memory-map a stride-downsampled (~1600px) linear frame from decoded_cache.

    Reads only ~1/9 to ~1/49 of a 24MP–96MP cached .npy via mmap_mode='r',
    giving a razor-sharp screen-resolution linear image in ~35ms–550ms and <20MB RAM.
    """
    from . import decoded_cache
    from .native import triplet_decode_config

    recipe = manifest.get("recipe") or {}
    raw = recipe.get("raw") or []
    if len(raw) != 3 or not manifest.get("inputs"):
        return None
    directory = decoded_cache._directory()
    if directory is None or not directory.is_dir():
        return None
    candidates = []
    try:
        candidates.append(triplet_decode_config(*raw[1:]).to_dict())
    except Exception:
        pass
    manifest_cfg = manifest.get("native_reference_config") or manifest.get("native_config")
    if isinstance(manifest_cfg, dict):
        candidates.append(manifest_cfg)
    if not candidates:
        return None
    try:
        shape = decoded_cache.source_anchor(manifest)["flatfield_reference_shape"] if recipe.get("flatfield") else None
    except Exception:
        shape = None
    data_path = None
    for cfg in candidates:
        try:
            key = decoded_cache.cache_key(manifest, recipe, cfg, shape)
        except Exception:
            continue
        if not key:
            continue
        candidate_path, _ = decoded_cache._entry_paths(directory, key)
        if candidate_path.is_file() and not candidate_path.is_symlink():
            data_path = candidate_path
            break
    if data_path is None:
        return None
    try:
        mm = np.load(data_path, mmap_mode="r")
        if mm.ndim != 3 or mm.shape[2] != 3 or mm.dtype != np.float32:
            return None
        step = max(1, max(mm.shape[:2]) // max_edge)
        return np.ascontiguousarray(mm[::step, ::step], dtype=np.float32)
    except Exception:
        return None


def render_flatfield_proxy_pixels(
    owner,
    capture,
    recipe,
    *,
    mode="native",
    target_path=None,
    target_strength=1.0,
    target_color_strength=None,
    target_edge_boost=0.0,
    target_edge_h=0.0,
    target_edge_v=0.0,
    target_border_flatten=0.0,
    baked_gain_cache=None,
    raw_gain_cache=None,
    pixels_override=None,
):
    """Render RGB16 positive preview pixels for candidate flat-field parameters.

    Reuses the run's verified linear capture proxy and divides out any baked
    flat-field gain before multiplying by the candidate gain.
    """
    from negpy.domain.interfaces import PipelineContext
    from negpy.domain.models import WorkspaceConfig
    from negpy.kernel.system.config import render_scale_factor
    from negpy.services.rendering.engine import DarkroomEngine
    from negpy.services.rendering.image_processor import ImageProcessor

    from .density_preview_v44 import pristine_source_config
    from .measurement_method import original_config
    from .native import native_export_settings
    from .native_headroom import (
        metered_headroom,
        native_headroom_active,
        native_headroom_engine,
        native_tonal_evs,
    )
    from .native_original_preview import _encode_sample
    from .output_orientation import orient_codes
    from .professional_controls import native_config, native_print_ev
    from .workspace import output_rectangle

    manifest = owner.manifest
    orientation, norm_roi = _manifest_gain_geometry(manifest)
    proxy_pixels = capture.pixels if pixels_override is None else pixels_override
    proxy_hw = proxy_pixels.shape[:2]

    def load_cached_gain(path):
        resolved = str(Path(path).resolve())
        stat = Path(resolved).stat()
        key = (resolved, stat.st_mtime_ns, stat.st_size)
        if raw_gain_cache is not None and key in raw_gain_cache:
            return raw_gain_cache[key]
        gain, _ = read_gain(resolved)
        if raw_gain_cache is not None:
            if len(raw_gain_cache) >= 8:
                raw_gain_cache.pop(next(iter(raw_gain_cache)))
            raw_gain_cache[key] = gain
        return gain

    # Build/cache the un-flatfielded linear proxy for this manifest once.
    manifest_recipe = manifest.get("recipe") or {}
    calibration_doc = manifest.get("calibration") or {}
    baked_path = calibration_doc.get("gain_path") or manifest_recipe.get("flatfield")
    baked_s = float(manifest_recipe.get("flatfield_strength", 1.0)) if manifest_recipe.get("flatfield") else 1.0
    baked_c = manifest_recipe.get("flatfield_color_strength") if manifest_recipe.get("flatfield") else None
    baked_e = float(manifest_recipe.get("flatfield_edge_boost", 0.0)) if manifest_recipe.get("flatfield") else 0.0
    baked_eh = float(manifest_recipe.get("flatfield_edge_h", 0.0)) if manifest_recipe.get("flatfield") else 0.0
    baked_ev = float(manifest_recipe.get("flatfield_edge_v", 0.0)) if manifest_recipe.get("flatfield") else 0.0
    baked_mapping = calibration_doc.get("sensor_mapping")
    baked_key = (capture.digest, proxy_hw, baked_path, baked_s, baked_c, baked_e, baked_eh, baked_ev, orientation, norm_roi)
    if baked_gain_cache is not None and baked_gain_cache.get("key") == baked_key:
        unflat = baked_gain_cache["unflat"]
    else:
        if baked_path and Path(baked_path).is_file():
            raw_baked = _sensor_crop_gain(load_cached_gain(baked_path), baked_mapping)
            eff_baked, _, _ = apply_strength_curve(
                raw_baked,
                baked_s,
                color_strength=baked_c,
                edge_boost=baked_e,
                edge_h=baked_eh,
                edge_v=baked_ev,
            )
            baked_map = _sample_gain_onto_window(
                eff_baked, proxy_hw, orientation=orientation, normalized_roi=norm_roi
            )
            unflat = np.ascontiguousarray(proxy_pixels / baked_map, dtype=np.float32)
        else:
            unflat = np.ascontiguousarray(proxy_pixels, dtype=np.float32)
        if baked_gain_cache is not None:
            baked_gain_cache["key"] = baked_key
            baked_gain_cache["unflat"] = unflat

    if target_path and Path(target_path).is_file():
        raw_target = load_cached_gain(target_path)
        if baked_path and Path(target_path).resolve() == Path(baked_path).resolve():
            raw_target = _sensor_crop_gain(raw_target, baked_mapping)
        eff_target, _, _ = apply_strength_curve(
            raw_target,
            target_strength,
            color_strength=target_color_strength,
            edge_boost=target_edge_boost,
            edge_h=target_edge_h,
            edge_v=target_edge_v,
        )
        target_map = _sample_gain_onto_window(
            eff_target, proxy_hw, orientation=orientation, normalized_roi=norm_roi
        )
        adjusted = np.ascontiguousarray(unflat * target_map, dtype=np.float32)
        if float(target_border_flatten or 0.0) > 0.0:
            adjusted = apply_border_base_flatten(adjusted, float(target_border_flatten))
    else:
        adjusted = unflat

    height, width = manifest["source_shape"][:2]
    proxy_h, proxy_w = proxy_hw
    raw_roi = recipe.get("roi") or manifest.get("density_window") or [0, 0, width, height]
    rectangle = output_rectangle(recipe, raw_roi, manifest["source_shape"])

    def mapped(box):
        return [
            round(value * p / f)
            for value, p, f in zip(box, (proxy_w, proxy_h) * 2, (width, height) * 2, strict=True)
        ]

    roi = mapped(raw_roi)
    x0, y0, x1, y1 = mapped(rectangle)
    if min(roi[2] - roi[0], roi[3] - roi[1]) < 8 or min(x1 - x0, y1 - y0) < 1:
        return None

    doc = manifest.get("native_reference_config") or manifest["native_config"]
    base = pristine_source_config(WorkspaceConfig.from_flat_dict(deepcopy(doc)))
    controls = (recipe.get("native_controls") if mode == "native" else None) or {"version": 1, "values": {}}
    config = native_config(
        replace(base, exposure=replace(base.exposure, paper_profile=recipe["paper"])),
        controls,
    )
    film = recipe.get("native_film") if mode == "native" else None
    if film and film.get("strength", 0) != 0:
        from .film_profiles import film_config

        config = film_config(config, film)
    export = native_export_settings(config)
    proxy_config = original_config(replace(config, export=export), roi, adjusted.shape)
    if capture.encoder is None:
        capture.encoder = ImageProcessor(use_gpu=False)
    processor = capture.encoder
    cam_xyz, camera_wb = capture.camera
    context = PipelineContext(
        original_size=adjusted.shape[:2],
        scale_factor=render_scale_factor(adjusted.shape),
        process_mode=config.process.process_mode,
        wants_uv_grid=False,
        cache_stages=False,
        cam_xyz=cam_xyz,
        camera_wb=camera_wb,
    )
    headroom = mode == "native" and native_headroom_active(recipe)
    area, headroom_strength = metered_headroom(recipe) if headroom else (None, None)
    print_ev = native_print_ev(recipe) if mode == "native" else 0.0
    tonal_evs = native_tonal_evs(recipe) if mode == "native" else None
    with span("flatfield_live_proxy_render", source_shape=list(adjusted.shape)):
        if headroom_strength is not None or print_ev or tonal_evs:
            with native_headroom_engine(
                processor,
                strength=headroom_strength or 0.0,
                print_ev=print_ev,
                area=area,
                proxy_shape=adjusted.shape,
                tonal_evs=tonal_evs,
            ) as engine:
                image = engine.process(adjusted, proxy_config, capture.digest, context)
        else:
            image = DarkroomEngine().process(adjusted, proxy_config, capture.digest, context)
    pixels, icc = _encode_sample(processor, image[y0:y1, x0:x1], export, export.export_color_space)
    if mode == "cool-shared-rgb" and recipe.get("nikon_research_controls"):
        from .workflow_render import _nikon_research_export

        step = max(1, (max(height, width) + max(proxy_h, proxy_w) - 1) // max(proxy_h, proxy_w))
        pixels, icc, _ = _nikon_research_export(
            processor,
            config,
            owner.records,
            pixels,
            icc,
            recipe["nikon_research_controls"],
            geometry=dict(full_source_shape=list(manifest["source_shape"]), view_roi=rectangle, sample_step=step),
            screen_preview=True,
        )
    pixels = orient_codes(pixels, recipe.get("output_orientation"))
    finish_mode = mode if mode in ("native", "cool-shared-rgb", "flex-endpoint") else "native"
    current = owner._finish(pixels, recipe, finish_mode, fit=True)
    return np.ascontiguousarray(current, dtype=np.uint16), icc


class FlatfieldLivePreview:
    """Coalesced single-thread real-time flat-field proxy preview on the canvas."""

    def __init__(self, window):
        self.window = window
        self.pool = QThreadPool(window)
        self.pool.setMaxThreadCount(1)
        self.generation = 0
        self.active = False
        self.pending = None
        self._owner_key = None
        self._owner = None
        self._capture = None
        self._baked_cache = {}
        self._hd_baked_cache = {}
        self._hd_pixels_key = None
        self._hd_pixels = None
        self._raw_gain_cache = {}
        self._warmed_manifests = set()
        self._hd_warmed_manifests = set()
        self._presented_label = None

    def is_displaying(self):
        canvas = getattr(self.window, "canvas", None)
        return bool(
            self._presented_label
            and canvas is not None
            and canvas.interactive_image is not None
            and canvas.interactive_mode_text == self._presented_label
        )

    def cancel(self):
        self.generation += 1
        self.pending = None
        self._presented_label = None

    def close(self):
        self.cancel()
        self.pool.clear()
        self.pool.waitForDone()
        if self._owner is not None:
            self._owner.close()
        self._owner = self._capture = self._owner_key = None
        self._baked_cache.clear()
        self._hd_baked_cache.clear()
        self._hd_pixels_key = None
        self._hd_pixels = None
        self._raw_gain_cache.clear()

    def schedule(
        self,
        photo,
        recipe,
        *,
        target_path,
        strength,
        color_strength,
        edge_boost=0.0,
        edge_h=0.0,
        edge_v=0.0,
        border_flatten=0.0,
        high_res=False,
    ):
        w = self.window
        if (
            getattr(w, "closing", False)
            or not photo
            or not photo.get("initial_job")
            or getattr(w, "display_target", None) is None
            or not hasattr(w, "canvas")
        ):
            return False
        if photo.get("source_mode") == "bw" or photo.get("base", {}).get("raw_import") == "standard-cfa-dng-v1":
            return False
        job_record = w.project.source_job(photo)
        if not job_record:
            job_record = w.project.saved_job(photo)
        if not job_record and photo.get("initial_job"):
            try:
                candidate = w.project.workspace.job(photo["initial_job"])
                if candidate.get("state") == "complete":
                    job_record = candidate
            except StopIteration:
                job_record = None
        if not job_record:
            return False
        manifest_path = w.project.workspace.root / "runs" / job_record["id"] / "manifest.json"
        if not manifest_path.is_file():
            return False
        if hasattr(w, "last_activity"):
            w.last_activity = time.monotonic()
        job = {
            "photo_id": photo["id"],
            "engine": photo.get("engine", "native"),
            "manifest_path": str(manifest_path),
            "recipe": deepcopy(recipe),
            "target_path": target_path,
            "strength": float(strength),
            "color_strength": float(color_strength),
            "edge_boost": float(edge_boost),
            "edge_h": float(edge_h),
            "edge_v": float(edge_v),
            "border_flatten": float(border_flatten),
            "high_res": bool(high_res),
            "target": w.display_target,
            "proof": w.proof_space,
            "revision": w.display_revision,
        }
        self.generation += 1
        job["generation"] = self.generation
        if self.active:
            self.pending = job
        else:
            self._start(job)
        return True

    def _resolve_owner(self, manifest_path):
        from .density_preview_v44 import DensityPreviewCache
        from .draft_preview import DraftPreview
        from .native import sha256
        from .native_capture_proxy import read_capture_proxy

        path = Path(manifest_path)
        digest = sha256(path)
        key = (str(path.resolve()), digest)
        if self._owner_key == key and self._owner is not None and self._capture is not None:
            return self._owner, self._capture
        manifest = json.loads(path.read_text())
        attested = None
        fb = getattr(self.window, "capture_feedback", None)
        if fb is not None and fb.key is not None and fb.key[:2] == key:
            attested = fb.key[2]
        if attested is None and not manifest.get("native_capture_proxy_sha256"):
            proxy_file = path.parent / "linear-capture-preview-v1.bin"
            if proxy_file.is_file() and not proxy_file.is_symlink():
                attested = sha256(proxy_file)
        capture = read_capture_proxy(path.parent, manifest, attested_digest=attested)
        if capture is None:
            return None, None
        if self._owner is not None:
            self._owner.close()
        owner = DraftPreview(path, digest, path.parent)
        cache = owner.density_preview = DensityPreviewCache(owner)
        cache.owner = weak_proxy(owner)
        cache.cold_capture = capture
        self._owner_key = key
        self._owner = owner
        self._capture = capture
        self._baked_cache.clear()
        self._hd_baked_cache.clear()
        self._hd_pixels_key = None
        self._hd_pixels = None
        return owner, capture

    def _start(self, job):
        w = self.window
        self.active = True
        generation = job["generation"]
        from .workflow_ui_model import RESULT_MODES

        def render():
            if generation != self.generation:
                return None
            owner, capture = self._resolve_owner(job["manifest_path"])
            if owner is None or capture is None:
                return "missing_capture"
            if generation != self.generation:
                return None
            mode = RESULT_MODES.get(job["engine"], "native")
            pixels_override = None
            baked_cache = self._baked_cache
            used_hd = False
            if job.get("high_res"):
                hd_key = self._owner_key
                if self._hd_pixels_key != hd_key:
                    self._hd_pixels = _load_hd_linear_pixels(owner.manifest, max_edge=1600)
                    self._hd_pixels_key = hd_key
                if self._hd_pixels is not None:
                    pixels_override = self._hd_pixels
                    baked_cache = self._hd_baked_cache
                    used_hd = True
            result = render_flatfield_proxy_pixels(
                owner,
                capture,
                job["recipe"],
                mode=mode,
                target_path=job["target_path"],
                target_strength=job["strength"],
                target_color_strength=job["color_strength"],
                target_edge_boost=job.get("edge_boost", 0.0),
                target_edge_h=job.get("edge_h", 0.0),
                target_edge_v=job.get("edge_v", 0.0),
                target_border_flatten=job.get("border_flatten", 0.0),
                baked_gain_cache=baked_cache,
                raw_gain_cache=self._raw_gain_cache,
                pixels_override=pixels_override,
            )
            if result is None or generation != self.generation:
                return None
            pixels, icc = result
            from .workflow_display_cache import _interactive_converted_image

            image = _interactive_converted_image(pixels, icc, job["target"], job["proof"], 1)
            return image, used_hd

        def finish(_, payload):
            self.active = False
            if getattr(w, "closing", False):
                return
            pending, self.pending = self.pending, None
            current = w.current_photo()
            used_hd = False
            if payload == "missing_capture":
                image = "missing_capture"
            elif isinstance(payload, tuple) and len(payload) == 2:
                image, used_hd = payload
            else:
                image = payload
            if image == "missing_capture":
                # Trigger one main-thread background warm so older projects
                # without linear-capture-preview-v1.bin build the proxy sidecar.
                manifest_key = job["manifest_path"]
                if (
                    manifest_key not in self._warmed_manifests
                    and hasattr(w, "live")
                    and current is not None
                    and current["id"] == job["photo_id"]
                    and not job["recipe"].get("source_mode")
                ):
                    self._warmed_manifests.add(manifest_key)
                    try:
                        from .native import sha256

                        w.live.warm_source(
                            dict(
                                token=w.token,
                                mode="native",
                                controls={},
                                manifest=manifest_key,
                                manifest_sha256=sha256(Path(manifest_key)),
                                draft_recipe=w.project.recipe(),
                            )
                        )
                    except Exception:
                        pass
            elif (
                image is not None
                and not image.isNull()
                and generation == self.generation
                and job["revision"] == w.display_revision
                and current is not None
                and current["id"] == job["photo_id"]
            ):
                prefix = "平场高清预览" if used_hd else "平场快速预览"
                if job["target_path"] is None:
                    label = f"{prefix}（已移除平场）"
                else:
                    parts = [f"亮度 {job['strength']:.0%}"]
                    if job["color_strength"] != job["strength"]:
                        parts.append(f"色彩 {job['color_strength']:.0%}")
                    if job.get("edge_h", 0.0) > 0.0:
                        parts.append(f"左右 {job['edge_h']:.0%}")
                    if job.get("edge_v", 0.0) > 0.0:
                        parts.append(f"上下 {job['edge_v']:.0%}")
                    if job.get("border_flatten", 0.0) > 0.0:
                        parts.append(f"片基拉平 {job['border_flatten']:.0%}")
                    label = f"{prefix} · " + " / ".join(parts)
                self._presented_label = label
                if getattr(w.canvas, "photo_lens", None) and w.canvas.photo_lens.active:
                    loupe_btn = getattr(w, "loupe_button", None)
                    if loupe_btn is not None and loupe_btn.isChecked():
                        loupe_btn.setChecked(False)
                w.canvas.set_interactive_image(image, label, keep_view=True)
                # Also refresh the right-sidebar thumbnail immediately from the fast proxy image.
                photo_list = getattr(w, "photo_list", None)
                if photo_list is not None:
                    from PyQt6.QtCore import Qt
                    from PyQt6.QtGui import QIcon, QPixmap

                    for row in range(photo_list.count()):
                        item = photo_list.item(row)
                        if item is not None and item.data(Qt.ItemDataRole.UserRole) == job["photo_id"]:
                            thumb = image.scaled(
                                96, 96,
                                Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation,
                            )
                            item.setIcon(QIcon(QPixmap.fromImage(thumb)))
                            break
                if hasattr(w, "last_activity"):
                    w.last_activity = time.monotonic()
                live = getattr(w, "live", None)
                timer = getattr(w, "preview_timer", None)
                updating = bool(
                    (live is not None and (live.active or live.pending))
                    or (timer is not None and timer.isActive())
                    or getattr(w, "base_display_pending", None) is not None
                )
                if not updating and hasattr(w, "show_preview_notice"):
                    w.show_preview_notice(None)
                if hasattr(w, "image_presented"):
                    w.image_presented.emit()
                # If HD settle was requested but decoded_cache missed (e.g. evicted),
                # warm decoded_cache once on the background pool and auto-upgrade.
                manifest_key = job["manifest_path"]
                if (
                    job.get("high_res")
                    and not used_hd
                    and manifest_key not in self._hd_warmed_manifests
                    and hasattr(w, "idle_pool")
                    and hasattr(w, "prewarm_gate")
                    and not job["recipe"].get("source_mode")
                ):
                    self._hd_warmed_manifests.add(manifest_key)
                    self._warm_hd_cache_and_upgrade(job, generation)
            if pending is not None and not getattr(w, "closing", False):
                self._start(pending)

        def failed(_, message):
            event("flatfield_live_preview_skipped", reason=str(message))
            finish(0, None)

        work = Work(generation, render)
        work.signals.done.connect(finish)
        work.signals.failed.connect(failed)
        self.pool.start(work, 1)

    def _warm_hd_cache_and_upgrade(self, job, generation):
        w = self.window
        manifest_path = Path(job["manifest_path"])

        def cancelled():
            return getattr(w, "closing", False) or generation != self.generation

        def run_prewarm():
            from .decode_prewarm import prewarm

            prewarm(
                manifest_path,
                cancelled,
                start_guard=lambda: w.prewarm_gate.enter(cancelled),
                end_guard=w.prewarm_gate.leave,
            )
            return True

        def warmed(_, _ok):
            if (
                getattr(w, "closing", False)
                or generation != self.generation
                or job["revision"] != w.display_revision
            ):
                return
            current = w.current_photo()
            if current is None or current["id"] != job["photo_id"]:
                return
            self._hd_pixels_key = None
            retry_job = {**job, "generation": self.generation}
            if self.active:
                self.pending = retry_job
            else:
                self._start(retry_job)

        work = Work(generation, run_prewarm)
        work.signals.done.connect(warmed)
        work.signals.failed.connect(lambda *_: None)
        w.idle_pool.start(work)
