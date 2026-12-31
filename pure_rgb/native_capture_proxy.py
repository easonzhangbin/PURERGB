"""A small, linear RGB capture retained beside the completed run for first edits."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .diagnostics import event
from .workspace import source_recipe_identity

_EDGE = 704
_NAME = "linear-capture-preview-v1.bin"
_MAX_BYTES = _EDGE * _EDGE * 12 + 16384


@dataclass
class CaptureProxy:
    pixels: np.ndarray
    camera: tuple
    digest: str
    encoder: object = None
    base_key: object = None
    base: object = None


def _binding(manifest):
    # The import receipt authenticates the actual merged, flat-fielded linear pixels.
    receipt = manifest.get("raw_import_receipt") or {}
    digest = receipt.get("source_pixels_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or manifest.get("source_shape") is None:
        return None
    return [1, digest, manifest["source_shape"], source_recipe_identity(manifest["recipe"]),
            manifest["inputs"], (manifest.get("calibration") or {}).get("sha256")]


def _shape(shape):
    step = (max(shape[:2]) + _EDGE - 1) // _EDGE
    return tuple((n + step - 1) // step for n in shape[:2]) + (3,)


def read_capture_proxy(directory, manifest, *, attested_digest=None):
    try:
        path = directory / _NAME
        expected = manifest.get("native_capture_proxy_sha256") or attested_digest
        if not expected or path.is_symlink():
            return None
        binding = _binding(manifest)
        if binding is None:
            return None
        with path.open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
        if len(data) > _MAX_BYTES:
            return None
        if sha256(data).hexdigest() != expected:
            return None
        # Older runs can populate the same optional cache after their first exact render.
        checksum, header, buffer = data.split(b"\n", 2)
        document = json.loads(header)
        if (document["binding"] != binding or sha256(header + b"\n" + buffer).hexdigest().encode() != checksum):
            return None
        pixels = np.frombuffer(buffer, dtype="<f4").reshape(_shape(binding[2]))
        camera = document["camera"]
        if not isinstance(camera, list) or len(camera) != 2 or not np.isfinite(pixels).all():
            return None
        return CaptureProxy(pixels, tuple(camera), binding[1])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, MemoryError):
        return None


def write_capture_proxy(directory, manifest, source, processor):
    import negpy_core

    temporary = None
    try:
        binding = _binding(manifest)
        if (binding is None or list(source.shape) != binding[2]
                or max(source.shape[:2]) <= _EDGE or source.dtype != np.float32):
            return None
        camera = processor._cam_xyz_by_path.get(manifest["inputs"][0]["path"], (None, None))
        camera = [None if value is None else np.asarray(value).tolist() for value in camera]
        header = json.dumps(dict(binding=binding, camera=camera), sort_keys=True,
                            allow_nan=False, separators=(",", ":")).encode()
        if len(header) > 16000:
            return None
        h, w, _ = _shape(source.shape)
        pixels = negpy_core.resize_area(source, (w, h))
        payload = header + b"\n" + pixels.astype("<f4", copy=False).tobytes()
        data = sha256(payload).hexdigest().encode() + b"\n" + payload
        digest = sha256(data).hexdigest()
        path = directory / _NAME
        if path.is_file() and not path.is_symlink() and path.stat().st_size == len(data):
            with path.open("rb") as existing:
                if sha256(existing.read(len(data) + 1)).hexdigest() == digest:
                    return digest
        with NamedTemporaryFile(dir=directory, prefix=".capture-proxy-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.replace(directory / _NAME)
        return digest
    except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError, RuntimeError, OverflowError, MemoryError) as exc:
        event("native_capture_proxy_skipped", reason=type(exc).__name__)
        return None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _receipt_path(owner):
    from . import decoded_cache

    directory = decoded_cache._directory()
    if (directory is None or not decoded_cache._enabled() or not decoded_cache._budget_bytes()
            or not getattr(owner, "digest", None) or getattr(owner, "offline_raw_paths", ())):
        return None
    # Separate from the imported run. Never trust a digest supplied alongside
    # an unsigned proxy, and never mutate the saved render manifest.
    key = sha256(json.dumps([str(owner.path), owner.digest], ensure_ascii=True).encode()).hexdigest()
    return directory / f"capture-{key}.sha256"


def known_capture_digest(owner):
    try:
        path = _receipt_path(owner)
        if path is not None and not path.is_symlink() and path.is_file():
            with path.open("rb") as stream:
                value = stream.read(65)
            if len(value) == 64 and all(c in b"0123456789abcdef" for c in value):
                return value.decode("ascii")
    except (OSError, ValueError):
        pass
    return None


def upgrade_capture(owner, source, processor):
    """Persist only the digest produced by a full, verified source render."""
    previous = known_capture_digest(owner)
    if previous and read_capture_proxy(owner.path.parent, owner.manifest, attested_digest=previous):
        return previous
    digest = write_capture_proxy(owner.path.parent, owner.manifest, source, processor)
    if not digest:
        return None
    temporary = None
    try:
        path = _receipt_path(owner)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, prefix=".decoded-cache-tmp-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(digest.encode("ascii"))
            temporary.replace(path)
    except OSError as exc:
        event("native_capture_receipt_skipped", reason=type(exc).__name__)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return digest


def capture_binding_for_display(owner):
    # Transport-only and in-memory sessions need no persistent capture sidecar.
    manifest = getattr(owner, "manifest", None)
    path = getattr(owner, "path", None)
    if not manifest or not isinstance(path, Path):
        return None
    digest = manifest.get("native_capture_proxy_sha256") or getattr(getattr(owner, "density_preview", None),
                                                                   "capture_digest", None)
    if not digest:
        digest = known_capture_digest(owner)
    inputs = getattr(owner, "authenticated_inputs", None)
    if not digest or not getattr(owner, "digest", None) or inputs is None:
        return None
    try:
        if not (path.parent / _NAME).is_file():
            return None
    except OSError:
        return None
    return dict(manifest=str(path), digest=owner.digest, capture_sha256=digest, inputs=[
        [source, checksum, list(identity)] for (source, checksum), identity in inputs.items()
    ])
