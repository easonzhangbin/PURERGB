"""Small, worker-local display grids for a return to a recently viewed negative."""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np

from .diagnostics import event
from .output_orientation_cache import cache_budget_bytes


@dataclass(frozen=True)
class FitBase:
    key: tuple
    grid: np.ndarray
    metrics: dict
    roi: object
    config: object
    camera: tuple

    def subsample(self, phase, step):
        # The caller matched the original Fit phase and chose an integer
        # multiple of its stride. Account for rotation and reflected axes.
        rect, stride = self.key[-2:]
        if stride == step:
            return self
        x, y = ((phase[i] - rect[i]) // stride for i in (0, 1))
        factor = step // stride
        grid = np.ascontiguousarray(self.grid[y::factor, x::factor])
        grid.setflags(write=False)
        return replace(self, key=(*self.key[:2], tuple(phase), step), grid=grid)


class NativeScreenHistory:
    """Keep only displayed grids, never an SDK session, RAW view or repair plan."""

    def __init__(self):
        self.budget = min(48 * 1024**2, cache_budget_bytes() // 8)
        self.bases = OrderedDict()
        self.pending_base = None
        self.frames = OrderedDict()
        self.inputs = OrderedDict()
        self.pending = None

    def clear(self):
        self.bases.clear()
        self.pending_base = None
        self.frames.clear()
        self.inputs.clear()
        self.pending = None

    def remember_inputs(self, owner):
        # DraftPreview still compares device, inode, size, mtime and ctime
        # before and after reuse, and re-hashes changes and reconnects.
        if self.budget:
            for key, value in getattr(owner, "authenticated_inputs", {}).items():
                self.inputs[key] = value
                self.inputs.move_to_end(key)
            while len(self.inputs) > 40:
                self.inputs.popitem(last=False)

    def key(self, owner, request):
        from negpy.features.exposure.models import TARGETS_REVISION

        from .density_preview_v44 import _key

        if (not self.budget or request.get("defer_reference") is not True
                or request["mode"] != "native" or owner.offline_raw_paths
                or any(request.get(k) for k in (
                    "interactive_edge", "crop_locator", "review_zonal_highlights", "viewport_proxy",
                    "full_resolution", "engine_proxy"))
                or any(request["draft_recipe"].get(k) for k in (
                    "lens_profile", "native_spatial_controls", "highlight_controls", "source_mode"))
                or request["draft_recipe"].get("measurement_method") == "smart_zonal"):
            return None
        # This is always the unretouched colour grid. The worker validates
        # and applies the current repair plan after rendering, even on a hit.
        # Include new rendering options by default.
        options = {k: v for k, v in request.items()
                   if k not in ("token", "directory", "detail_id", "manifest", "preview_transport", "repair_plan")}
        # Scheduling and receipt transport cannot change the rendered grid.
        # Non-tone release requests may still take a different saved-anchor route.
        options.pop("metering_transport", None)
        if request.get("tone_edit"):
            options.pop("release_priority", None)
        return _key([str(owner.path), owner.manifest_identity, owner.digest, owner.identities, TARGETS_REVISION, options])

    def base_key(self, owner, request):
        # Only remove controls evaluated after normalization. Preserve unknown
        # settings. The SDK must also match its own base hash before replay.
        from .native_headroom import HEADROOM_CONTROL, HEADROOM_STRENGTH

        recipe = dict(request["draft_recipe"])
        for k in ("paper", "exposure_ev", "common_positive_controls", "output_controls", "post_controls"):
            recipe.pop(k, None)
        controls = recipe.get("native_controls") or {"version": 1, "values": {}}
        # Spatial prints require the source. Cast removal can change the
        # SDK's normalization key, so do not skip their idle preheat.
        upstream = {HEADROOM_CONTROL, HEADROOM_STRENGTH, "exposure.contrast_mask_strength",
                    "exposure.diffusion", "exposure.cast_removal_strength"}
        values = {k: v for k, v in controls["values"].items() if not k.startswith("exposure.") or k in upstream}
        recipe["native_controls"] = dict(controls, values=values)
        # Desktop repeats the editable recipe fields in controls. Native
        # renders from draft_recipe. Phase and stride are verified separately.
        options = dict(request, draft_recipe=recipe, controls={})
        for name in ("fit_edge", "interactive_edge", "engine_proxy", "capture_sha256", "defer_repair"):
            options.pop(name, None)
        if not options.get("full_resolution"):
            options.pop("full_resolution", None)
        return self.key(owner, options)

    def stage_base(self, key, cache, sample_key):
        # remember_original_base already detached this read-only grid from
        # the RAW. Never retain the processor or views of its working buffers.
        grid, metrics, roi = cache.original_base_samples[sample_key]
        if (grid.nbytes > self.budget or grid.flags.writeable or grid.dtype != np.float32
                or any(isinstance(v, np.ndarray) and v.nbytes > 32768 for v in metrics.values())):
            return
        camera = cache.session.processor._cam_xyz_by_path.get(cache.owner.records[0]["path"], (None, None))
        self.pending_base = key, FitBase(sample_key, grid, metrics, roi, cache.pristine_config, deepcopy(camera))

    def restore(self, key, owner, request):
        if key not in self.frames:
            return None
        owner._validate(request)
        if owner.offline_raw_paths:
            raise ValueError("读取预览缓存时 RAW 已离线，请重新预览")
        pixels, icc, quality, native_print, metering = self.frames[key]
        self.frames.move_to_end(key)
        owner.preview_quality = deepcopy(quality)
        owner.native_print = deepcopy(native_print)
        owner.metering_receipt = deepcopy(metering)
        owner.reference_deferred = True
        owner.reference_label = ""
        event("native_preview_grid_restored", sample_step=owner.sample_step, detail=bool(owner.viewport_result))
        return pixels, pixels, icc

    def stage(self, key, owner, pixels, icc):
        if (key is not None and owner.reference_deferred and pixels.nbytes <= self.budget
                and pixels.dtype == np.uint16 and not (owner.preview_quality or {}).get("interactive_frame")):
            self.pending = key, pixels, icc, owner.preview_quality, owner.native_print, owner.metering_receipt

    def finish(self, delivered):
        base, self.pending_base = self.pending_base, None
        pending, self.pending = self.pending, None
        if not delivered or pending is None:
            return
        if base is not None:
            base_key, entry = base
            self.bases[base_key] = entry
            self.bases.move_to_end(base_key)
            while len(self.bases) > 2 or sum(b.grid.nbytes for b in self.bases.values()) > self.budget:
                self.bases.popitem(last=False)
        key, pixels, *metadata = pending
        if key in self.frames:
            self.frames.move_to_end(key)
            return
        # Detach a potentially strided tile from its full-size backing store.
        try:
            frozen = np.frombuffer(pixels.tobytes(), dtype=np.uint16).reshape(pixels.shape)
            self.frames[key] = frozen, *deepcopy(metadata)
        except MemoryError:
            self.clear()
            return
        while len(self.frames) > 8 or sum(row[0].nbytes for row in self.frames.values()) > self.budget:
            self.frames.popitem(last=False)
