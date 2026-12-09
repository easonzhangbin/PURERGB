"""Read-only UI adapter for the verified original rgb2 range study."""

from dataclasses import dataclass
import ctypes
import errno
import hashlib
import json
from math import prod
import os
from pathlib import Path
import sys
import uuid

import numpy as np

from . import WORKSPACE_ROOT as ROOT
from .study import read_rgb

MODES = {
    "native": "negpy · 原生",
    "cool-shared-rgb": "Nikon CMS · 演算",
    "flex-endpoint": "FlexColor · 演算",
}
PROBES = {
    "baseline": "基准效果",
    "highlight-only": "高光侧范围实验",
    "shadow-only": "阴影侧范围实验",
    "both": "两侧范围实验",
}
DEFAULT_STUDY = ROOT / "outputs/primary-range-3f8584ef4c8c"


@dataclass(frozen=True)
class Sample:
    id: str
    directory: Path
    inputs: tuple
    roi: tuple
    results: dict

    def record(self, mode, probe):
        if mode not in MODES or probe not in PROBES:
            raise ValueError("Unknown mode or range probe")
        return self.results[f"{probe}__{mode}"]


def load_samples(study=DEFAULT_STUDY):
    index = json.loads((Path(study) / "index.json").read_text())
    if index["state"] != "complete":
        raise ValueError("样片批次未完成，不能载入预览")
    samples = []
    for case in index["cases"]:
        if case["state"] != "complete":
            raise ValueError("样片尚未完成")
        directory = Path(case["directory"])
        m = json.loads((directory / "manifest.json").read_text())
        if m["state"] != "complete":
            raise ValueError("样片清单未完成")
        for mode in MODES:
            for probe in PROBES:
                if f"{probe}__{mode}" not in m["results"]:
                    raise ValueError("样片缺少模式或范围结果")
        samples.append(
            Sample(
                case["id"], directory, tuple(m["inputs"]), tuple(m["roi"]), m["results"]
            )
        )
    if not samples:
        raise ValueError("没有可用样片")
    return samples


def verified_pixels(record):
    from .diagnostics import span

    path = Path(record["path"])
    with span("verify_tiff_sha256"):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["sha256"]:
        raise ValueError("样片 TIFF 已变化，哈希核验失败")
    return _checked_pixels(path)


def _stream_display_samples(path, step, *, include_scopes=False, scope_orientation=None):
    """Stream RGB16 strips to extract strided display pixels and optional exact scope samples.

    Avoids allocating a full-resolution 575 MiB RGB16 array in the UI process
    when only a strided Fit grid (plus bounded scope samples) is required.
    Returns ``None`` if the TIFF layout is not a standard contiguous or
    deflate-strip RGB16 image.
    """
    import math
    import tifffile

    file_size = path.stat().st_size
    with tifffile.TiffFile(path) as tif:
        contiguous = contiguous_rgb_layout(tif, file_size)
        compressed = None if contiguous is not None else deflate_rgb_strips(tif, file_size)
        if contiguous is None and compressed is None:
            return None
        if contiguous is not None:
            shape, icc, data_offset, dtype = contiguous
        else:
            shape, icc, strip_iter = compressed
        height, width, channels = shape
        if not icc:
            raise ValueError("样片缺少 ICC")
        out_h = (height + step - 1) // step
        out_w = (width + step - 1) // step
        grid = np.empty((out_h, out_w, channels), dtype=np.uint16)

        scope_rows = scope_cols = scope_buf = None
        scope_step = None
        if include_scopes:
            if scope_orientation:
                scope_step = max(1, math.ceil(math.sqrt(height * width / 1_048_576)))
                scope_rows = np.arange(0, height, scope_step, dtype=np.int64)
                scope_cols = np.arange(0, width, scope_step, dtype=np.int64)
            else:
                from .workflow_scopes import scope_sample_indices

                scope_rows, scope_cols = scope_sample_indices(shape)
            scope_buf = np.empty((len(scope_rows), len(scope_cols), channels), dtype=np.uint16)

        if contiguous is not None:
            row_bytes = width * channels * 2
            needed = set(range(0, height, step))
            scope_map = {}
            if scope_rows is not None:
                for dst_idx, src_row in enumerate(scope_rows.tolist()):
                    scope_map.setdefault(src_row, []).append(dst_idx)
                    needed.add(src_row)
            with path.open("rb") as stream:
                for src_row in sorted(needed):
                    stream.seek(data_offset + src_row * row_bytes)
                    raw = stream.read(row_bytes)
                    if len(raw) != row_bytes:
                        raise ValueError("RGB16 TIFF 的像素区不完整")
                    row_arr = np.frombuffer(raw, dtype=dtype).reshape(width, channels)
                    if row_arr.dtype != np.uint16:
                        row_arr = row_arr.astype(np.uint16)
                    if src_row % step == 0:
                        grid[src_row // step] = row_arr[::step]
                    if scope_buf is not None and src_row in scope_map:
                        sampled_row = row_arr[::scope_step] if scope_step is not None else row_arr[scope_cols]
                        for dst_idx in scope_map[src_row]:
                            scope_buf[dst_idx] = sampled_row
        else:
            row_cursor = 0
            scope_pos = 0
            scope_len = len(scope_rows) if scope_rows is not None else 0
            for strip in strip_iter:
                strip_h = strip.shape[0]
                strip_end = row_cursor + strip_h
                first_mod = (-row_cursor) % step
                if first_mod < strip_h:
                    dst_start = (row_cursor + first_mod) // step
                    sampled_grid = strip[first_mod::step, ::step]
                    grid[dst_start : dst_start + sampled_grid.shape[0]] = sampled_grid
                if scope_buf is not None:
                    while scope_pos < scope_len and scope_rows[scope_pos] < strip_end:
                        local_y = int(scope_rows[scope_pos]) - row_cursor
                        if scope_step is not None:
                            scope_buf[scope_pos] = strip[local_y, ::scope_step]
                        else:
                            scope_buf[scope_pos] = strip[local_y, scope_cols]
                        scope_pos += 1
                row_cursor = strip_end

    scopes = None
    if include_scopes and scope_buf is not None:
        from .workflow_scopes import compute_scopes, compute_scopes_from_sampled

        if scope_orientation:
            from .output_orientation import orient_codes

            scopes = compute_scopes(orient_codes(scope_buf, scope_orientation))
        else:
            scopes = compute_scopes_from_sampled(scope_buf, shape, scope_cols)
    return grid, icc, scopes


def verified_display_samples(record, step=1, *, include_scopes=False, scope_orientation=None):
    """Verify SHA-256 and decode strided display pixels (and optional scopes) with bounded RAM."""
    from .diagnostics import span

    path = Path(record["path"])
    with span("verify_tiff_sha256"):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["sha256"]:
        raise ValueError("样片 TIFF 已变化，哈希核验失败")
    if step > 1:
        with span("verify_tiff_decode"):
            streamed = _stream_display_samples(
                path, step, include_scopes=include_scopes, scope_orientation=scope_orientation
            )
        if streamed is not None:
            return streamed
    pixels, icc = _checked_pixels(path)
    scopes = None
    if include_scopes:
        from .workflow_display_cache import _scope_data

        scopes = _scope_data(pixels, scope_orientation)
    grid = pixels if step <= 1 else pixels[::step, ::step]
    return grid, icc, scopes


def _checked_pixels(path):
    from .diagnostics import span

    with span("verify_tiff_decode"):
        pixels, icc = read_rgb(path)
    if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("样片必须是带 ICC 的 RGB16 TIFF")
    if not icc:
        raise ValueError("样片缺少 ICC")
    return pixels, icc


def _rgb_page(tif):
    if len(tif.series) != 1 or len(tif.pages) != 1:
        return None
    series = tif.series[0]
    page = tif.pages[0]
    shape = series.shape
    tag = page.tags.get(34675)
    if (series.axes != "YXS" or shape != page.shape or len(shape) != 3
            or min(shape) <= 0 or shape[2] != 3 or series.dtype != np.dtype(np.uint16)
            or tag is None or not tag.value or page.planarconfig != 1 or page.photometric != 2):
        return None
    return series, page, bytes(tag.value)


def contiguous_rgb_layout(tif, file_size):
    """Describe an uncompressed RGB16 TIFF that can be consumed by rows."""
    rgb = _rgb_page(tif)
    if rgb is None:
        return None
    series, page, icc = rgb
    if not page.is_final:
        return None
    offset = series.dataoffset
    pixel_bytes = prod(series.shape) * 2
    if (offset is None or offset <= 0 or offset + pixel_bytes > file_size
            or sum(page.databytecounts) != pixel_bytes):
        return None
    return series.shape, icc, offset, np.dtype(tif.byteorder + "u2")


def deflate_rgb_strips(tif, file_size):
    """Decode each strip of an ordinary compressed RGB16 TIFF in order."""
    rgb = _rgb_page(tif)
    if rgb is None:
        return None
    series, page, icc = rgb
    height, width, channels = series.shape
    rows_per_strip = page.rowsperstrip
    if page.compression not in (8, 32946) or page.is_tiled or not rows_per_strip:
        return None
    strip_bytes = min(rows_per_strip, height) * width * channels * 2
    if strip_bytes > 16 * 1024**2:
        return None
    strip_count = (height + rows_per_strip - 1) // rows_per_strip
    if (len(page.dataoffsets) != strip_count or len(page.databytecounts) != strip_count
            or any(not 0 < start < start + size <= file_size
                   for start, size in zip(page.dataoffsets, page.databytecounts))):
        return None

    # Give decoders larger batches without queuing more than 64 MiB of decoded
    # pixels at once. Tifffile can include one extra strip beyond buffersize.
    decoded_strips = (64 * 1024**2) // strip_bytes
    buffersize = min(8 * 1024**2, (decoded_strips - 1) * min(page.databytecounts))

    def strips():
        row = 0
        for pixels, position, _ in page.segments(maxworkers=min(4, page.maxworkers), buffersize=buffersize):
            rows = min(rows_per_strip, height - row)
            if (rows <= 0 or position != (0, 0, row, 0, 0) or pixels is None
                    or pixels.shape != (1, rows, width, channels) or pixels.dtype != np.uint16):
                raise ValueError("RGB16 TIFF 的压缩像素区不完整")
            yield pixels[0]
            row += rows
        if row != height:
            raise ValueError("RGB16 TIFF 的压缩像素区不完整")

    return series.shape, icc, strips()


def validate_rgb_file(path, file_size):
    """Check an RGB16 TIFF, using bounded memory for standard strip layouts."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        if contiguous_rgb_layout(tif, file_size) is not None:
            return
        compressed = deflate_rgb_strips(tif, file_size)
        if compressed is not None:
            for _ in compressed[2]:
                pass
            return
    _checked_pixels(path)


def _publish_exclusive(temporary, destination):
    """Atomically publish a complete same-directory file without replacement.

    Apple xnu bsd/sys/stdio.h defines RENAME_EXCL=0x00000004; its rename(2)
    contract returns EEXIST for an existing target and ENOTSUP when the volume
    cannot honor this flag. Do not fall back to an overwriting rename.
    Other platforms use atomic hard-link creation, or explicitly fail if the
    filesystem cannot provide that no-replace primitive.
    """
    if sys.platform == "darwin":
        library = ctypes.CDLL(None, use_errno=True)
        try:
            rename = library.renamex_np
        except AttributeError as error:
            raise OSError(
                errno.ENOTSUP,
                "Atomic exclusive rename is unavailable",
                str(destination),
            ) from error
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(os.fsencode(temporary), os.fsencode(destination), 0x00000004):
            code = ctypes.get_errno() or errno.EIO
            raise OSError(code, os.strerror(code), str(destination))
    else:
        os.link(temporary, destination)


def copy_verified_tiff(record, destination):
    """Verify, sync and atomically publish bytes; never expose a partial TIFF.

    A hard process kill may leave this call's hidden .part file, never a
    partially written final filename. No rendering or color conversion occurs.
    """
    source, destination = Path(record["path"]), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(destination))
    temporary = destination.with_name(f".pure-rgb-export-{uuid.uuid4().hex}.part")
    digest = hashlib.sha256()
    created = False
    try:
        with source.open("rb") as src, temporary.open("xb") as dst:
            created = True
            while chunk := src.read(1024 * 1024):
                digest.update(chunk)
                dst.write(chunk)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError("样片 TIFF 哈希核验失败或导出期间源文件发生变化")
            dst.flush()
            os.fsync(dst.fileno())
        # Validate the copied bytes before making the final filename visible.
        # Hashing while copying avoids a separate full pass over the source.
        validate_rgb_file(temporary, temporary.stat().st_size)
        _publish_exclusive(temporary, destination)
    finally:
        if created:
            temporary.unlink(missing_ok=True)
    return str(destination)
