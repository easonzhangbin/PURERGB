"""Keep verified working-RGB fit frames across photo changes and app restarts."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import shutil
import stat
import tempfile

from . import VENDOR_ROOT
from .preview_fit_transport import FIT_TRANSPORT, fit_record_matches_size
from .release import APP_VERSION


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=1)
def _renderer_identity():
    # A development tree and a rebuilt package can share a displayed version.
    from .engines import COOL_SHA, FLEX_SHA
    from .native import NEGPY_SHA

    from importlib.util import find_spec

    package = Path(__file__).resolve().parent
    files = [*sorted(package.glob("*.py")), *sorted(package.glob("*.cjs")), *package.glob("build-info.json")]
    extension = find_spec("negpy_core.negpy_core")
    if extension is not None and extension.origin and Path(extension.origin).is_file():
        files.append(Path(extension.origin))
    roots = [VENDOR_ROOT / "negpy" / name for name in ("negpy", "crosstalk", "icc")]
    for root in roots:
        files.extend(sorted(path for path in root.rglob("*") if path.suffix in {".py", ".toml", ".icc"}))
    return _digest([APP_VERSION, NEGPY_SHA, COOL_SHA, FLEX_SHA,
                    [(str(path), _identity(path)) for path in files]])


def _listed_paths(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from _listed_paths(child)
    elif isinstance(value, list):
        for child in value:
            yield from _listed_paths(child)
    elif isinstance(value, str) and value.startswith("/"):
        yield value


def offline_capture_binding(manifest):
    """Cheap identity of the exact decode the worker must authenticate before saving a fit."""
    from . import decoded_cache
    from .native import triplet_decode_config
    from .raw_import import is_standard_import

    try:
        directory = decoded_cache._directory()
        recipe = manifest["recipe"]
        if (not decoded_cache._enabled() or directory is None or manifest.get("state") != "complete"
                or manifest.get("raw_hashes_unchanged") is not True or not is_standard_import(recipe["raw_import"])):
            return None
        inputs = manifest["inputs"]
        if [r["role"] for r in inputs] != list("RGB") or [r["path"] for r in inputs] != recipe["raw"]:
            return None
        receipt = manifest["raw_import_receipt"]
        config = triplet_decode_config(*recipe["raw"][1:])
        shape = decoded_cache.source_anchor(manifest)["flatfield_reference_shape"] if recipe.get("flatfield") else None
        key = decoded_cache.cache_key(manifest, recipe, config.to_dict(), shape)
        if not key:
            return None
        stamps = []
        for path in decoded_cache._entry_paths(directory, key):
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                return None
            stamps.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        return _digest([key, receipt["source_pixels_sha256"], receipt["geometry_token"], stamps])
    except (OSError, KeyError, ValueError, TypeError):
        return None


def fit_key(manifest, context, repair, edge, *, review=False):
    """Identify the chosen engine's tested dependencies at request or restore time."""
    from .output_orientation_cache import _color_recipe
    from .workflow_ui_model import RESULT_MODES

    context.pop("fit_offline_binding", None)
    try:
        data = Path(manifest).read_bytes()
        doc = json.loads(data)
        calibration = doc.get("calibration") or {}
        recipe = context["recipe"]
        if _digest(recipe) != context["recipe_sha256"]:
            return None
        mode = RESULT_MODES[context["engine"]]
        active = _color_recipe(recipe, mode)
        if "output_orientation" in recipe:
            active["output_orientation"] = recipe["output_orientation"]
        if mode != "native":
            # Alternate engines can use the shared Native density support and
            # upstream process.* measurement settings, while pure Native print
            # or Lab edits must not invalidate cached Nikon/Flex fit frames.
            if "native_spatial_controls" in recipe:
                active["native_spatial_controls"] = recipe["native_spatial_controls"]
            native_controls = recipe.get("native_controls")
            if isinstance(native_controls, dict):
                values = native_controls.get("values")
                if isinstance(values, dict):
                    process_values = {
                        k: v for k, v in values.items() if isinstance(k, str) and k.startswith("process.")
                    }
                    if process_values:
                        active["native_controls"] = {
                            "version": native_controls.get("version", 1),
                            "values": process_values,
                        }
        # Nikon CMS may consume the neutral Native TIFF. Flex selects its ICC
        # from Native, then Flex, then the first saved TIFF, in that order.
        records = doc["results"]
        selected = records.get(mode, {})
        reference = records.get("native", {})
        if mode == "flex-endpoint" and not reference:
            reference = selected or next(iter(records.values()), {})
        inputs = set(_listed_paths(doc["inputs"]))
        # The matrix is frozen; its origin TOML and unrelated profiles are not
        # file dependencies. Keep all potential reference TIFFs of this engine.
        dependencies = [selected.get("path"), reference.get("path"),
                        {k: v for k, v in active.items() if k not in ("raw", "native_film")},
                        repair, calibration.get("path"), calibration.get("gain_path")]
        source = [(name, _identity(Path(name))) for name in sorted(set(_listed_paths(dependencies)))]
        offline = False
        for name in sorted(inputs):
            try:
                identity = _identity(Path(name))
            except FileNotFoundError:
                offline = True
                identity = None
            source.append((name, identity))
        capture = None
        if offline:
            capture = offline_capture_binding(doc)
            if capture is None:
                return None
            context["fit_offline_binding"] = capture
        backend = None
        if repair and repair.get("backend"):
            from .repair_bridge import DEFAULT_BACKEND
            from .repair_replay import _backend_files

            backend = _backend_files(DEFAULT_BACKEND)
        nikon = None
        if mode == "cool-shared-rgb" and active.get("nikon_research_controls"):
            from .nikon_research_workflow import checked_nikon_resources

            nikon = checked_nikon_resources()["binding_sha256"]
        return _digest([3, nikon, backend, hashlib.sha256(data).hexdigest(),
                        context["photo"], mode, active, context.get("repair_plan_sha256"),
                        source, capture, edge, review])
    except (OSError, KeyError, ValueError, TypeError):
        return None


class RetainedFitStore:
    """Small disk LRU. Each atomic directory holds RGB16 including its source ICC."""

    def __init__(self, root, max_bytes=256 * 1024**2, max_entries=48):
        self.root = Path(root)
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        # The project lock is taken before constructing this store. A leftover
        # incomplete directory came from an interrupted previous session.
        for partial in self.root.glob(".writing-*"):
            shutil.rmtree(partial, ignore_errors=True)

    @staticmethod
    def variant(key, tone_edit):
        grid = "tone" if tone_edit else "normal"
        return _digest([key, grid]) if key else None

    def latest(self, key, *, review=False, require_review_evidence=False):
        candidates = []
        for tone in ((False,) if review else (False, True)):
            variant = self.variant(key, tone)
            if variant:
                try:
                    stamp = (self.root / variant / "frame.json").stat().st_mtime_ns
                    candidates.append((stamp, variant))
                except OSError:
                    pass
        for _, variant in sorted(candidates, reverse=True):
            frame = self.load(variant)
            if frame and (not require_review_evidence or frame["context"].get("review_zonal_highlights")):
                return frame
        return None

    def save(self, key, lease, metering=None):
        if not key:
            return
        current, reference, context = lease.current, lease.reference, lease.context
        quality = context.get("preview_quality") or {}
        predicted = context.get("fit_offline_binding")
        if (bool(quality.get("offline_raw")) != bool(predicted)
                or quality.get("offline_fit_binding") != predicted):
            # A live worker may still hold the previously verified pixels after
            # the backing file changes. Never archive them under the new stamp.
            return
        if (context.get("engine") == "native" and (context.get("recipe") or {}).get("measurement_method")
                in ("zonal", "smart_zonal") and metering is None):
            return
        if (any(record.get("transport") != FIT_TRANSPORT or record.get("detail") for record in (current, reference))
                or not context.get("output_size") or quality.get("interactive_frame")
                or quality.get("viewport_proxy") or quality.get("orientation_proxy") or quality.get("crop_proxy")):
            return
        self.root.mkdir(parents=True, exist_ok=True)
        destination = self.root / key
        if (destination / "frame.json").is_file() and self.load(key) is not None:
            # A regular fit and a tone-refined fit can have different sample
            # grids. Record which verified variant was actually shown last.
            os.utime(destination / "frame.json")
            return
        partial = Path(tempfile.mkdtemp(prefix=".writing-", dir=self.root))
        try:
            same = current["sha256"] == reference["sha256"]
            records = []
            for index, record in enumerate((current, reference)):
                name = "current.rgb16" if index == 0 or same else "reference.rgb16"
                if index == 0 or not same:
                    self._link_or_copy(Path(record["path"]), partial / name)
                records.append({**record, "path": name})
            metadata = {field: context[field] for field in (
                "output_size", "preview_quality", "tone_edit", "reference_label", "reference_deferred", "native_print", "review_zonal_highlights",
            ) if field in context}
            # A full Native anchor with the regular 1400-edge sample grid and
            # the source-derived matte already satisfies a measurement review.
            # Proxy grids and older polygon-only diagnostics still need a worker.
            recipe = context.get("recipe") or {}
            if (context.get("engine") == "native" and not quality
                    and recipe.get("measurement_method") in ("zonal", "smart_zonal")
                    and lease.sample_step == (max(context["output_size"]) + 1399) // 1400
                    and isinstance(metering, dict) and metering.get("zones")
                    and isinstance(metering.get("report"), dict)):
                from .metered_highlight_policy import highlight_evidence_fields

                size = [(side + lease.sample_step - 1) // lease.sample_step for side in context["output_size"]]
                if highlight_evidence_fields(metering) and fit_record_matches_size(current, *size):
                    metadata["review_zonal_highlights"] = True
            sidecar = None
            if metering is not None:
                data = json.dumps(metering, allow_nan=False, separators=(",", ":")).encode()
                if len(data) > 128 * 1024**2:
                    return
                (partial / "metering.json").write_bytes(data)
                sidecar = hashlib.sha256(data).hexdigest()
            body = dict(key=key, metering=sidecar, renderer=_renderer_identity(), records=records, context=metadata, step=lease.sample_step)
            (partial / "frame.json").write_text(json.dumps(dict(frame=body, sha256=_digest(body))))
            try:
                partial.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
            self._trim()
        finally:
            shutil.rmtree(partial, ignore_errors=True)

    @staticmethod
    def _link_or_copy(source, target):
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)

    def _trim(self):
        entries = sorted((p for p in self.root.iterdir() if len(p.name) == 64 and p.is_dir()),
                         key=lambda p: p.stat().st_mtime_ns, reverse=True)
        kept, total = 0, 0
        for entry in entries:
            size = sum(path.stat().st_size for path in entry.iterdir())
            if kept >= self.max_entries or total + size > self.max_bytes:
                shutil.rmtree(entry, ignore_errors=True)
            else:
                kept += 1
                total += size

    def load(self, key):
        if not key:
            return None
        directory = self.root / key
        try:
            envelope = json.loads((directory / "frame.json").read_bytes())
            frame = envelope["frame"]
            if frame["key"] != key or _digest(frame) != envelope["sha256"] or frame["renderer"] != _renderer_identity():
                raise ValueError("缓存清单校验失败")
            if type(frame["step"]) is not int or frame["step"] < 1 or len(frame["records"]) != 2:
                raise ValueError("缓存采样参数无效")
            for record in frame["records"]:
                if record["path"] not in {"current.rgb16", "reference.rgb16"} or record["transport"] != FIT_TRANSPORT:
                    raise ValueError("缓存图像记录无效")
                path = directory / record["path"]
                if path.is_symlink() or not path.is_file():
                    raise ValueError("缓存图像已移除")
                record["path"] = str(path)
            os.utime(directory)
            return frame
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError):
            self.discard(key)
            return None

    def metering(self, key, expected):
        with (self.root / key / "metering.json").open("rb") as stream:
            data = stream.read(128 * 1024**2 + 1)
        if len(data) > 128 * 1024**2 or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("缓存分区测量回执校验失败")
        return json.loads(data)

    def discard(self, key):
        if key:
            shutil.rmtree(self.root / key, ignore_errors=True)
