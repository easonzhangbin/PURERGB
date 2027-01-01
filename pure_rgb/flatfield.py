"""Single linear RAW → native sensor-layout gain, shared by import/render/preview."""

from dataclasses import replace
from copy import deepcopy
from functools import cache, lru_cache
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from .native import sha256

RAW_EXTENSIONS = (
    ".rw2",
    ".dng",
    ".nef",
    ".nrw",
    ".arw",
    ".cr2",
    ".cr3",
    ".crw",
    ".raf",
    ".orf",
    ".pef",
    ".srw",
    ".raw",
    ".rwl",
    ".3fr",
    ".iiq",
    ".x3f",
)
FILE_FILTER = (
    "平场 RAW 或增益配置 ("
    + " ".join(f"*{s} *{s.upper()}" for s in RAW_EXTENSIONS)
    + " *.npz *.NPZ);;增益 NPZ (*.npz *.NPZ)"
)
MONO_FILE_FILTER = "单色平场 DNG 或增益 NPZ (*.dng *.DNG *.npz *.NPZ)"
FLATFIELD_STRENGTH_MIN = 0.0
FLATFIELD_STRENGTH_MAX = 4.0
FLATFIELD_EDGE_BOOST_MIN = 0.0
FLATFIELD_EDGE_BOOST_MAX = 3.0
FLATFIELD_BORDER_FLATTEN_MIN = 0.0
FLATFIELD_BORDER_FLATTEN_MAX = 1.0
_UNEVEN_WARN_THRESHOLD = 0.12
_UNEVEN_REJECT_THRESHOLD = 0.25
_render_gain_files = {}
_render_gain_lock = Lock()


def validate_flatfield_strength(value, name="平场强度"):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not FLATFIELD_STRENGTH_MIN <= value <= FLATFIELD_STRENGTH_MAX
    ):
        raise ValueError(f"{name}需为 0..4 的数")
    return float(value)


def validate_flatfield_edge_boost(value, name="平场边缘补强"):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not FLATFIELD_EDGE_BOOST_MIN <= value <= FLATFIELD_EDGE_BOOST_MAX
    ):
        raise ValueError(f"{name}需为 0..3 的数")
    return float(value)


def validate_flatfield_border_flatten(value, name="片基残差拉平"):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not FLATFIELD_BORDER_FLATTEN_MIN <= value <= FLATFIELD_BORDER_FLATTEN_MAX
    ):
        raise ValueError(f"{name}需为 0..1 的数")
    return float(value)


def apply_strength_curve(
    gain,
    strength,
    *,
    color_strength=None,
    edge_boost=0.0,
    edge_h=0.0,
    edge_v=0.0,
):
    """Apply luminance, color-shading, and directional outer-edge boost curves.

    0..100% linearly blends from identity (1.0) to NegPy's gain; 100..400%
    scales exposure correction in stops via power(gain, strength) in float64.
    When color_strength differs from strength (or any edge boost > 0), gain is
    factored into geometric luminance gain (g_R * g_G * g_B)**(1/3) and
    unit-determinant chromaticity ratio gain / luma, allowing independent
    horizontal (left/right) and vertical (top/bottom) outer film-base border
    compensation without disturbing center exposure or amplifying color shifts.
    """
    luma_s = validate_flatfield_strength(strength, "平场强度")
    chroma_s = (
        luma_s if color_strength is None
        else validate_flatfield_strength(color_strength, "平场色彩强度")
    )
    edge_b = validate_flatfield_edge_boost(edge_boost, "平场边缘补强")
    edge_x = validate_flatfield_edge_boost(edge_h, "平场左右补强")
    edge_y = validate_flatfield_edge_boost(edge_v, "平场上下补强")
    has_edge = edge_b > 0.0 or edge_x > 0.0 or edge_y > 0.0
    if luma_s == 1.0 and chroma_s == 1.0 and not has_edge:
        return gain, "linear-blend", 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        if chroma_s == luma_s and not has_edge:
            if luma_s < 1.0:
                effective = 1.0 + luma_s * (gain - 1.0)
                curve = "linear-blend"
            else:
                effective = np.power(np.asarray(gain, dtype=np.float64), luma_s).astype(np.float32)
                curve = "exposure-stops-v1"
        else:
            g64 = np.asarray(gain, dtype=np.float64)
            luma = np.cbrt(g64[..., 0] * g64[..., 1] * g64[..., 2])[..., None]
            chroma = g64 / luma
            luma_eff = (
                1.0 + luma_s * (luma - 1.0) if luma_s < 1.0 else np.power(luma, luma_s)
            )
            if has_edge:
                h, w = g64.shape[:2]
                yy = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
                xx = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
                weight = np.zeros((h, w), dtype=np.float64)
                if edge_b > 0.0:
                    r_norm = np.sqrt((xx * xx + yy * yy) * 0.5)
                    weight += edge_b * (np.clip((r_norm - 0.28) / 0.72, 0.0, 1.0) ** 2.0)
                if edge_x > 0.0:
                    wx = np.clip((np.abs(xx) - 0.30) / 0.70, 0.0, 1.0) ** 2.2
                    weight += edge_x * wx
                if edge_y > 0.0:
                    wy = np.clip((np.abs(yy) - 0.30) / 0.70, 0.0, 1.0) ** 2.2
                    weight += edge_y * wy
                weight = weight[..., None]
                luma_eff = (
                    luma_eff
                    * np.power(np.maximum(luma, 1.0), weight)
                    * np.exp(0.32 * weight)
                )
            chroma_eff = (
                1.0 + chroma_s * (chroma - 1.0) if chroma_s < 1.0 else np.power(chroma, chroma_s)
            )
            effective = (luma_eff * chroma_eff).astype(np.float32)
            curve = "edge-boost-v1" if has_edge else "split-luma-chroma-v1"
    if not np.isfinite(effective).all() or np.any(effective <= 0):
        raise ValueError("此参考在指定强度下无法生成有限的正增益")
    return effective, curve, chroma_s


def _fit_border_base_grid(linear_rgb, strength=1.0):
    """Fit a compact (gh, gw, 3) float32 gain grid from 4-side film-base strips.

    Scans inward past opaque film-holder masks on all four sides (left, right,
    top, bottom) so left/right film-base strips receive equal statistical weight
    to top/bottom sprocket strips, cleanly correcting asymmetric tilt and
    independent horizontal/vertical border falloff.
    """
    strength = validate_flatfield_border_flatten(strength, "片基残差拉平")
    if strength <= 0.0:
        return None
    img = np.asarray(linear_rgb, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3 or min(img.shape[:2]) < 32:
        return None
    h, w = img.shape[:2]
    stride = max(1, max(h, w) // 256)
    small = np.maximum(img[::stride, ::stride], 1e-6)
    sh, sw = small.shape[:2]
    if sh < 28 or sw < 32:
        return None

    small_luma = np.cbrt(small[..., 0] * small[..., 1] * small[..., 2])
    p90 = float(np.percentile(small_luma, 90))
    if not math.isfinite(p90) or p90 <= 1e-5:
        return None
    holder_thresh = 0.14 * p90

    # Sample balanced strips along all 4 sides, stepping inward past any opaque
    # holder border (up to 20% of width/height) to hit the actual film-base edge.
    pts_x, pts_y, pts_rgb, pts_side = [], [], [], []
    max_x_scan = max(2, int(sw * 0.20))
    max_y_scan = max(2, int(sh * 0.20))
    strip_w = max(2, int(sw * 0.035))
    strip_h = max(2, int(sh * 0.04))

    # Top & bottom strips (16 horizontal bands each).
    xs = np.linspace(0, sw, 17, dtype=int)
    for ix in range(16):
        x0, x1 = xs[ix], xs[ix + 1]
        if x1 <= x0:
            continue
        cx = (x0 + x1) / (2.0 * sw) * 2.0 - 1.0
        # Top: scan downward from y=0.
        col_top = small_luma[:max_y_scan, x0:x1].mean(axis=1)
        valid_top = np.flatnonzero(col_top >= holder_thresh)
        if valid_top.size:
            y0 = int(valid_top[0])
            y1 = min(sh, y0 + strip_h)
            tile = small[y0:y1, x0:x1]
            if tile.size:
                pts_x.append(cx)
                pts_y.append((y0 + y1) / (2.0 * sh) * 2.0 - 1.0)
                pts_rgb.append(np.quantile(tile.reshape(-1, 3), 0.75, axis=0))
                pts_side.append(0)
        # Bottom: scan upward from y=sh-1.
        col_bot = small_luma[sh - max_y_scan:sh, x0:x1].mean(axis=1)
        valid_bot = np.flatnonzero(col_bot >= holder_thresh)
        if valid_bot.size:
            y1 = sh - max_y_scan + int(valid_bot[-1]) + 1
            y0 = max(0, y1 - strip_h)
            tile = small[y0:y1, x0:x1]
            if tile.size:
                pts_x.append(cx)
                pts_y.append((y0 + y1) / (2.0 * sh) * 2.0 - 1.0)
                pts_rgb.append(np.quantile(tile.reshape(-1, 3), 0.75, axis=0))
                pts_side.append(1)

    # Left & right strips (14 vertical bands each).
    ys = np.linspace(0, sh, 15, dtype=int)
    for iy in range(14):
        y0, y1 = ys[iy], ys[iy + 1]
        if y1 <= y0:
            continue
        cy = (y0 + y1) / (2.0 * sh) * 2.0 - 1.0
        # Left: scan rightward from x=0 past any opaque holder mask.
        row_left = small_luma[y0:y1, :max_x_scan].mean(axis=0)
        valid_left = np.flatnonzero(row_left >= holder_thresh)
        if valid_left.size:
            x0 = int(valid_left[0])
            x1 = min(sw, x0 + strip_w)
            tile = small[y0:y1, x0:x1]
            if tile.size:
                pts_x.append((x0 + x1) / (2.0 * sw) * 2.0 - 1.0)
                pts_y.append(cy)
                pts_rgb.append(np.quantile(tile.reshape(-1, 3), 0.75, axis=0))
                pts_side.append(2)
        # Right: scan leftward from x=sw-1 past any opaque holder mask.
        row_right = small_luma[y0:y1, sw - max_x_scan:sw].mean(axis=0)
        valid_right = np.flatnonzero(row_right >= holder_thresh)
        if valid_right.size:
            x1 = sw - max_x_scan + int(valid_right[-1]) + 1
            x0 = max(0, x1 - strip_w)
            tile = small[y0:y1, x0:x1]
            if tile.size:
                pts_x.append((x0 + x1) / (2.0 * sw) * 2.0 - 1.0)
                pts_y.append(cy)
                pts_rgb.append(np.quantile(tile.reshape(-1, 3), 0.75, axis=0))
                pts_side.append(3)

    if len(pts_rgb) < 8:
        return None

    px = np.asarray(pts_x, dtype=np.float64)
    py = np.asarray(pts_y, dtype=np.float64)
    sides = np.asarray(pts_side, dtype=np.int32)
    rgb = np.maximum(np.asarray(pts_rgb, dtype=np.float64), 1e-6)
    luma = np.cbrt(rgb[:, 0] * rgb[:, 1] * rgb[:, 2])
    base_luma = float(np.percentile(luma, 75))
    log_rb = np.log(rgb[:, 0] / rgb[:, 2])
    bright_mask = (luma >= 0.50 * base_luma) & (luma <= 1.45 * base_luma)
    if int(np.count_nonzero(bright_mask)) < 6:
        bright_mask = np.ones_like(luma, dtype=bool)
    base_rb = float(np.median(log_rb[bright_mask]))

    # Keep only genuine unexposed film-base strips (exclude dark exposed image & neutral white holes).
    valid = (
        (luma >= 0.30 * base_luma)
        & (luma <= 1.40 * base_luma)
        & (np.abs(log_rb - base_rb) <= 0.45)
    )
    if int(np.count_nonzero(valid)) < 8:
        return None

    vx, vy, vsides = px[valid], py[valid], sides[valid]
    log_rgb = np.log(rgb[valid])
    # Equalize total weight across the 4 sides so left/right borders aren't drowned out by top/bottom.
    side_weight = np.ones_like(vx)
    for s in range(4):
        cnt = int(np.count_nonzero(vsides == s))
        if cnt > 0:
            side_weight[vsides == s] = 1.0 / cnt

    # Regularized 2D quadratic basis [1, x, y, x^2, x*y, y^2] via 3-step Huber IRLS.
    design = np.column_stack([np.ones_like(vx), vx, vy, vx * vx, vx * vy, vy * vy])
    ridge = np.diag([0.0, 1.5e-3, 1.5e-3, 8e-3, 1e-2, 8e-3])
    coeffs = np.zeros((3, 6), dtype=np.float64)
    for ch in range(3):
        z = log_rgb[:, ch]
        weights = side_weight.copy()
        c = np.zeros(6, dtype=np.float64)
        for _ in range(3):
            wd = design * weights[:, None]
            lhs = wd.T @ design + ridge
            rhs = wd.T @ z
            try:
                c = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                return None
            resid = np.abs(z - design @ c)
            scale = max(float(np.median(resid)) * 1.4826, 0.025)
            huber = np.where(resid <= 1.5 * scale, 1.0, (1.5 * scale) / np.maximum(resid, 1e-6))
            weights = side_weight * huber
        coeffs[ch] = c

    gh, gw = min(h, 96), min(w, 128)
    gy = np.linspace(-1.0, 1.0, gh, dtype=np.float64)[:, None]
    gx = np.linspace(-1.0, 1.0, gw, dtype=np.float64)[None, :]
    gx2, gy2, gxy = gx * gx, gy * gy, gx * gy

    delta_grid = np.empty((gh, gw, 3), dtype=np.float64)
    for ch in range(3):
        c = coeffs[ch]
        delta_grid[..., ch] = -(c[1] * gx + c[2] * gy + c[3] * gx2 + c[4] * gxy + c[5] * gy2)

    delta_luma = delta_grid.mean(axis=2, keepdims=True)
    delta_chroma = delta_grid - delta_luma
    delta_grid = np.clip(delta_luma + 0.70 * delta_chroma, -0.15, 0.95) * strength
    return np.exp(delta_grid).astype(np.float32)


def compute_border_base_gain(linear_rgb, strength=1.0):
    """Return full-resolution (H, W, 3) float32 gain map for border film-base flattening."""
    gain_grid = _fit_border_base_grid(linear_rgb, strength=strength)
    if gain_grid is None:
        return None
    h, w = linear_rgb.shape[:2]
    gh, gw = gain_grid.shape[:2]
    if gh == h and gw == w:
        return gain_grid
    yi = np.linspace(0.0, gh - 1.0, h, dtype=np.float32)
    xi = np.linspace(0.0, gw - 1.0, w, dtype=np.float32)
    y0 = np.floor(yi).astype(np.int32)
    y1 = np.minimum(y0 + 1, gh - 1)
    wy = (yi - y0)[:, None, None]
    x0 = np.floor(xi).astype(np.int32)
    x1 = np.minimum(x0 + 1, gw - 1)
    wx = (xi - x0)[None, :, None]
    vert = gain_grid[y0] * (1.0 - wy) + gain_grid[y1] * wy
    return np.ascontiguousarray(vert[:, x0] * (1.0 - wx) + vert[:, x1] * wx, dtype=np.float32)


def apply_border_base_flatten(linear_rgb, strength=1.0):
    """Apply smooth 4-side film-base residual flattening in low-RAM horizontal strips."""
    gain_grid = _fit_border_base_grid(linear_rgb, strength=strength)
    if gain_grid is None:
        return linear_rgb
    src = np.asarray(linear_rgb, dtype=np.float32)
    h, w = src.shape[:2]
    gh, gw = gain_grid.shape[:2]
    if gh == h and gw == w:
        return np.ascontiguousarray(src * gain_grid, dtype=np.float32)
    out = np.empty_like(src, dtype=np.float32)
    yi = np.linspace(0.0, gh - 1.0, h, dtype=np.float32)
    xi = np.linspace(0.0, gw - 1.0, w, dtype=np.float32)
    y0 = np.floor(yi).astype(np.int32)
    y1 = np.minimum(y0 + 1, gh - 1)
    wy = (yi - y0)[:, None, None]
    x0 = np.floor(xi).astype(np.int32)
    x1 = np.minimum(x0 + 1, gw - 1)
    wx = (xi - x0)[None, :, None]
    # Rows in a given grid cell share the same two horizontal gain rows.
    # Broadcast those rows instead of gathering full-width copies per pixel.
    # Preserve the original float64 weights and interpolation order exactly.
    horiz = np.ascontiguousarray(gain_grid[:, x0] * (1.0 - wx) + gain_grid[:, x1] * wx)
    cuts = np.r_[0, np.flatnonzero(np.diff(y0)) + 1, h]

    def render_rows(start, stop):
        upper, lower = horiz[y0[start]], horiz[y1[start]]
        for row in range(start, stop, 8):
            block = slice(row, min(row + 8, stop))
            gain = upper * (1.0 - wy[block]) + lower * wy[block]
            np.multiply(src[block], gain, out=out[block])

    workers = 1
    if h * w >= 4_000_000:
        from .raw_import import _raw_decode_workers

        workers = _raw_decode_workers(src.shape)
    if workers == 1:
        for start, stop in zip(cuts, cuts[1:]):
            render_rows(start, stop)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(render_rows, cuts, cuts[1:]))
    return out


@cache
def _render_gain_directory():
    return TemporaryDirectory(prefix="pure-rgb-render-gain-")


def _load_render_gain(profile_id):
    from negpy.features.flatfield.logic import GainEntry
    from negpy.services.assets.flatfield import FlatFieldProfiles

    record = _render_gain_files.get(profile_id)
    if record is None:
        return FlatFieldProfiles.load_gain(profile_id)
    path, token = record
    return GainEntry(np.load(path, allow_pickle=False), token)


def use_render_gain_provider():
    from negpy.features.flatfield.logic import set_gain_provider

    set_gain_provider(_load_render_gain)


def _register_render_gain(gain):
    from negpy.features.flatfield.logic import gain_token

    gain = np.ascontiguousarray(gain, dtype=np.float32)
    token = gain_token(gain)
    shape = "x".join(map(str, gain.shape))
    identifier = f"pure-rgb-{shape}-{token}"
    # A worker can retain several configured sources. Keep the gain files
    # for that process without inserting preview or export profiles in NegPy.
    with _render_gain_lock:
        if identifier not in _render_gain_files:
            path = Path(_render_gain_directory().name) / f"{identifier}.npy"
            np.save(path, gain, allow_pickle=False)
            _render_gain_files[identifier] = path, token
    return identifier


def calibration_source(path, raw_import):
    from .raw_import import STANDARD_MONO_IMPORT, file_identity

    source = {"path": str(path), "file_identity": file_identity(path)}
    if raw_import == STANDARD_MONO_IMPORT and path.suffix.lower() != ".npz":
        if path.suffix.lower() != ".dng":
            raise ValueError("单色 RGB 需要单色平场 DNG 或增益 NPZ。")
        source["mono"] = True
    return source


def capture_info(path):
    # Keep only EXIF and sensor dimensions. Mapping and calibration validation
    # still run for each reference, even when the RAW itself has not changed.
    from .raw_import import file_identity

    path = str(path)
    identity = file_identity(path)
    result = _cached_capture_info(path, identity)
    if file_identity(path) != identity:
        raise ValueError("读取平场相机信息时 RAW 已变化")
    return deepcopy(result)


@lru_cache(maxsize=48)
def _cached_capture_info(path, identity):
    return _read_capture_info(path)


def _read_capture_info(path):
    from negpy.infrastructure.loaders.helpers import read_exif_from_file
    import rawpy

    exif = read_exif_from_file(str(path)) or {}

    def text(value):
        return (
            value.decode(errors="replace").strip("\x00 ")
            if isinstance(value, bytes)
            else str(value or "").strip()
        )

    def ratio(value):
        try:
            return (
                float(value[0] / value[1])
                if isinstance(value, (tuple, list))
                else float(value)
            )
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    dng = Path(path).suffix.lower() == ".dng"
    # A header suffices for DNG geometry. Only the reference needs unpacking.
    with (rawpy.RawPy() if dng else rawpy.imread(str(path))) as raw:
        if dng:
            raw.open_file(str(path))
        mono = dng and raw.num_colors == 1
        sizes = raw.sizes
        shape = [int(sizes.height), int(sizes.width), 3]
        geometry = {
            "raw_shape": [int(sizes.raw_height), int(sizes.raw_width)],
            "visible_origin_raw": [int(sizes.left_margin), int(sizes.top_margin)],
        }
    make = text(exif.get("0th", {}).get(271))
    model = text(exif.get("0th", {}).get(272))
    if mono:
        # Some industrial DNG writers store camera tags only in the thumbnail IFD.
        from tifffile import TiffFile

        with TiffFile(path) as tif:
            tags = tif.pages[0].tags
            if 50706 not in tags:
                raise ValueError("单色平场需要有效的 DNG 版本信息。")
            make = make or text(tags.valueof(271))
            model = model or text(tags.valueof(272))
    return {
        "sensor_shape": shape,
        "raw_geometry": geometry,
        **({"monochrome_dng": True} if mono else {}),
        "make": make,
        "model": model,
        "aperture": ratio(exif.get("Exif", {}).get(33437)),
        "focal_length": ratio(exif.get("Exif", {}).get(37386)),
        "focal_length_35mm": ratio(exif.get("Exif", {}).get(41989)),
        "digital_zoom": ratio(exif.get("Exif", {}).get(41988)),
    }


def _sensor_shape(capture):
    value = capture.get("sensor_shape")
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(type(v) is not int or v < 1 for v in value) or value[2] != 3):
        raise ValueError("平场传感器画幅信息无效")
    return tuple(value)


def _visible_sensor_rectangle(capture):
    """A LibRaw visible rectangle in its *declared* RAW pixel canvas.

    Those coordinates may only be compared when both RAW canvases match. A
    smaller RAW canvas is not evidence that an APS-C frame covers a full sensor.
    """
    geometry = capture.get("raw_geometry")
    if geometry is None:
        return None
    if not isinstance(geometry, dict):
        raise ValueError("平场 RAW 画布元数据无效")
    raw_shape = geometry.get("raw_shape")
    origin = geometry.get("visible_origin_raw")
    if (not isinstance(raw_shape, (tuple, list)) or len(raw_shape) != 2
            or not isinstance(origin, (tuple, list)) or len(origin) != 2
            or any(type(v) is not int or v < 1 for v in raw_shape)
            or any(type(v) is not int or v < 0 for v in origin)):
        raise ValueError("平场 RAW 画布元数据不完整")
    height, width, _ = _sensor_shape(capture)
    left, top = origin
    if left + width > raw_shape[1] or top + height > raw_shape[0]:
        raise ValueError("平场传感器可见区域超出 RAW 画布")
    return tuple(raw_shape), (left, top, left + width, top + height)


def _crop_hint(capture):
    # EXIF's equivalent focal length is rounded; it can disprove equal coverage
    # but cannot establish a precise crop origin. Never infer a centered crop
    # from this ratio or from a smaller image alone.
    focal, equivalent = capture.get("focal_length"), capture.get("focal_length_35mm")
    values = []
    for value in (focal, equivalent):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            break
        values.append(value)
    factor = values[1] / values[0] if len(values) == 2 else None
    zoom = capture.get("digital_zoom")
    zoom = (max(1., float(zoom)) if isinstance(zoom, (int, float))
            and not isinstance(zoom, bool) and math.isfinite(zoom) and zoom >= 0 else None)
    return factor, zoom


def sensor_mapping(reference, target):
    """Bind a gain to target sensor coordinates without guessing crop positions.

    Same-field resolutions use normalized full-frame coordinates. Explicit
    LibRaw rectangles in an identical RAW canvas also support off-center crops.
    Aspect changes and conflicting EXIF crop hints require explicit geometry.
    """
    source_shape, target_shape = _sensor_shape(reference), _sensor_shape(target)
    source_geometry = _visible_sensor_rectangle(reference)
    target_geometry = _visible_sensor_rectangle(target)
    full = [0., 0., 1., 1.]
    region, method = full, "same-sensor-geometry"
    if source_geometry and target_geometry and source_geometry[0] == target_geometry[0]:
        sx0, sy0, sx1, sy1 = source_geometry[1]
        tx0, ty0, tx1, ty1 = target_geometry[1]
        if not sx0 <= tx0 < tx1 <= sx1 or not sy0 <= ty0 < ty1 <= sy1:
            raise ValueError("平场参考未覆盖照片的完整传感器区域，不能外推平场")
        region = [(tx0 - sx0) / (sx1 - sx0), (ty0 - sy0) / (sy1 - sy0),
                  (tx1 - sx0) / (sx1 - sx0), (ty1 - sy0) / (sy1 - sy0)]
        if region != full:
            method = "explicit-raw-canvas-crop"
    elif source_shape != target_shape:
        for a, b in zip(_crop_hint(reference), _crop_hint(target)):
            if ((a is not None and b is not None and abs(a / b - 1.) > .05)
                    or (a is None and b is not None and b > 1.1)
                    or (b is None and a is not None and a > 1.1)):
                raise ValueError("平场传感器画幅的 EXIF 裁切模式不同，缺少准确区域坐标，不能直接拉伸")
        source_aspect = source_shape[1] / source_shape[0]
        target_aspect = target_shape[1] / target_shape[0]
        # Permit decoder-border rounding (a few pixels), not a different aspect
        # crop. EXIF orientation is applied later and must not swap this canvas.
        if abs(target_aspect / source_aspect - 1.) > .005:
            raise ValueError("平场传感器画幅比例不同且缺少准确裁切坐标，不能直接拉伸")
        method = "normalized-full-sensor-resize"
    return {
        "version": 1,
        "method": method,
        "reference_sensor_shape": list(source_shape),
        "target_sensor_shape": list(target_shape),
        "reference_roi_normalized_xyxy": region,
    }


def compatibility(provenance, targets):
    reference = provenance.get("capture", {}) if provenance else {}
    targets = list(dict.fromkeys(targets))
    warnings = []
    if not reference:
        return {
            "checked": False,
            "warnings": ["旧增益配置没有相机/画幅信息，需自行核对拍摄条件。"],
        }
    mappings = []
    for path in targets:
        target = capture_info(path)
        def identifier(value):
            return " ".join(str(value or "").strip("\x00 ").casefold().split())

        camera_verified = all(identifier(capture.get(field))
                              for capture in (reference, target) for field in ("make", "model"))
        for field in ("make", "model"):
            if (
                identifier(reference.get(field))
                and identifier(target.get(field))
                and identifier(reference[field]) != identifier(target[field])
            ):
                raise ValueError("平场 RAW 与照片的相机型号不一致")
        mapping = sensor_mapping(reference, target)
        if mapping["reference_sensor_shape"] != mapping["target_sensor_shape"] and not camera_verified:
            raise ValueError("跨分辨率平场需确认相同相机型号；当前相机或传感器画幅元数据不完整")
        mappings.append({"path": str(path), **mapping, "camera_verified": camera_verified})
        for field, title in (("aperture", "光圈"), ("focal_length", "焦距")):
            a, b = reference.get(field), target.get(field)
            if a is not None and b is not None and abs(a - b) > 0.01:
                warning = f"{title}不同：平场 {a:g}，照片 {b:g}；适合对照，不能视为完全匹配的校正。"
                if warning not in warnings:
                    warnings.append(warning)
    return {"checked": bool(targets), "warnings": warnings, "sensor_mappings": mappings}


def gain_from_linear(reference):
    from negpy.features.flatfield.logic import (
        compute_gain,
        check_reference,
        check_copy,
        evenness,
    )

    reference = np.asarray(reference, dtype=np.float32)
    if (
        reference.ndim != 3
        or reference.shape[2] != 3
        or not np.isfinite(reference).all()
        or min(reference.shape[:2]) < 16
        or np.any(reference < 0)
    ):
        raise ValueError("需要有效的三通道线性平场图像")
    levels = np.quantile(reference[::8, ::8], 0.5, axis=(0, 1))
    if levels.min() < 0.005 or levels.min() / max(float(levels.max()), 1e-6) < 0.03:
        raise ValueError(
            "平场过暗或某通道信号不足；单张参考请使用均匀白光，不要只用一色照明"
        )
    gain = compute_gain(reference)
    check = check_reference(reference, gain)
    if check.clipped:
        raise ValueError("平场参考存在过曝通道，请降低曝光重新拍摄")
    if check.spread > _UNEVEN_REJECT_THRESHOLD or check.color > _UNEVEN_REJECT_THRESHOLD:
        raise ValueError("参考校正后仍明显不均匀，请检查是否含底片、遮挡或明显纹理")
    warnings = []
    if check.spread > _UNEVEN_WARN_THRESHOLD or check.color > _UNEVEN_WARN_THRESHOLD:
        warnings.append(
            f"平场参考边缘衰减或色偏较大（校正残差 亮度 {check.spread:.0%} / 色彩 {check.color:.0%}）；"
            "已放行导入，建议结合亮度/色彩强度滑块微调。"
        )
    return (
        gain,
        check_copy(reference),
        {
            "before": evenness(reference)._asdict(),
            "after": check._asdict(),
            "channel_medians": levels.tolist(),
            "gain_range": [float(gain.min()), float(gain.max())],
            **({"warnings": warnings} if warnings else {}),
        },
    )


def read_gain(path):
    with np.load(path, allow_pickle=False) as profile:
        gain = np.asarray(profile["gain"], dtype=np.float32)
        if (
            str(profile.get("layout", "")) != "sensor"
            or gain.ndim != 3
            or gain.shape[2] != 3
            or not gain.size
            or not np.isfinite(gain).all()
            or np.any(gain <= 0)
        ):
            raise ValueError("需要有效的 sensor 布局三通道平场增益 NPZ")
        provenance = (
            json.loads(str(profile["pure_rgb_provenance"]))
            if "pure_rgb_provenance" in profile
            else None
        )
    return gain, provenance


def _mono_reference(path, capture):
    """Share one linear, unoriented sensor response across the three exposures."""
    import rawpy
    from .raw_mono_import import inspect_mono_header, normalized_mono_plane

    header = inspect_mono_header(path)
    plan = header["plan"]
    height, width, _ = capture["sensor_shape"]
    if plan.visible_roi != (0, 0, width, height):
        raise ValueError("单色 DNG 平场需使用完整的可见传感器画幅。")
    with rawpy.imread(str(path)) as raw:
        if raw.num_colors != 1:
            raise ValueError("单色平场需要单通道 DNG。")
        plane, evidence = normalized_mono_plane(raw, plan)
    capture["monochrome_sensor"] = evidence
    return np.broadcast_to(plane[..., None], (height, width, 3)), header["orientation"]


def prepare_calibration(calibration, directory, targets=()):
    from .raw_import import file_identity

    path = Path(calibration["path"]).resolve(strict=True)
    identity = file_identity(path)
    selected_identity = calibration.get("file_identity")
    expected_sha = calibration.get("sha256")
    if selected_identity is None and not expected_sha:
        raise ValueError("平场缺少选定源文件的身份")
    if selected_identity is not None and tuple(selected_identity) != identity:
        raise ValueError("平场源文件自选择/入队后发生变化")
    source_digest = sha256(path)
    if (expected_sha is not None and source_digest != expected_sha) or file_identity(path) != identity:
        raise ValueError("平场源文件自选择/入队后发生变化")
    directory = Path(directory)
    gain_identity = identity
    compatibility_report = None
    if path.suffix.lower() == ".npz":
        gain_path, digest = path, source_digest
    elif path.suffix.lower() in RAW_EXTENSIONS:
        if calibration.get("gain_path"):
            gain_path, digest = (
                Path(calibration["gain_path"]),
                calibration["gain_sha256"],
            )
            gain_identity = file_identity(gain_path)
            if sha256(gain_path) != digest:
                raise ValueError("已冻结的平场增益文件发生变化")
        else:
            capture = capture_info(path)
            mono = capture.get("monochrome_dng", False)
            if calibration.get("mono") and not mono:
                raise ValueError("单色 RGB 平场需要单通道 DNG 或增益 NPZ，不能使用拜耳 RAW。")
            if mono:
                linear, orientation = _mono_reference(path, capture)
            else:
                from negpy.features.process.models import DemosaicMode
                from negpy.services.rendering.image_processor import ImageProcessor

                pixels, metadata = ImageProcessor(use_gpu=False)._decode_sensor_rgb(
                    str(path), True, wb_override=[1, 1, 1, 1], highlight_mode=0,
                    demosaic=DemosaicMode.AHD,
                )
                if pixels.dtype != np.uint16:
                    raise ValueError("RAW 平场解码未返回原生线性 RGB16")
                linear = pixels.astype(np.float32) / 65535
                orientation = int(metadata.get("orientation", 1))
                capture["sensor_shape"] = list(pixels.shape)
            gain, reference, quality = gain_from_linear(linear)
            provenance = {
                "version": 1,
                "algorithm": "NegPy-0.72-compute_gain-sensor-v1",
                "source": {"path": str(path), "sha256": source_digest},
                "capture": capture,
                "orientation": orientation,
                "quality": quality,
                "decode": ("Single sensor plane; black/white normalized; shared RGB gain; user_flip=0" if mono else
                           "Full sensor RGB; linear gamma=1; neutral WB; fixed white level; user_flip=0; highlight reconstruction=0"),
                "scope": "Single broadband reference; existing post-triplet-merge gain path, not per-LED calibration",
            }
            compatibility_report = compatibility(provenance, targets)
            if quality.get("warnings"):
                existing = list(compatibility_report.get("warnings", ()))
                for warning in quality["warnings"]:
                    if warning not in existing:
                        existing.append(warning)
                compatibility_report = {**compatibility_report, "warnings": existing}
            if file_identity(path) != identity:
                raise ValueError("平场 RAW 解码期间发生变化")
            directory.mkdir(parents=True, exist_ok=True)
            gain_path = directory / "flatfield-gain.npz"
            with gain_path.open("xb") as stream:
                np.savez_compressed(
                    stream,
                    gain=gain,
                    layout="sensor",
                    reference=reference.astype(np.float16),
                    pure_rgb_provenance=json.dumps(
                        provenance, ensure_ascii=False, allow_nan=False
                    ),
                )
            gain_identity = file_identity(gain_path)
            digest = sha256(gain_path)
    else:
        raise ValueError("请选择单张相机 RAW 或平场增益 NPZ")
    gain, provenance = read_gain(gain_path)
    if file_identity(gain_path) != gain_identity or file_identity(path) != identity:
        raise ValueError("平场 RAW 或增益文件在处理期间发生变化")
    result = {
        "path": str(path),
        "sha256": source_digest,
        "gain_path": str(gain_path),
        "gain_sha256": digest,
        "kind": "single-raw-flatfield" if provenance else "existing-native-gain",
        "provenance": provenance,
        "compatibility": compatibility_report if compatibility_report is not None else compatibility(provenance, targets),
    }
    return gain, result


def attach_calibration(
    config,
    calibration,
    directory,
    targets=(),
    strength=1.0,
    *,
    color_strength=None,
    edge_boost=0.0,
    edge_h=0.0,
    edge_v=0.0,
):
    from negpy.features.flatfield.logic import flatfield_token

    strength = validate_flatfield_strength(strength, "平场强度")
    if color_strength is not None:
        color_strength = validate_flatfield_strength(color_strength, "平场色彩强度")
    edge_boost = validate_flatfield_edge_boost(edge_boost, "平场边缘补强")
    edge_h = validate_flatfield_edge_boost(edge_h, "平场左右补强")
    edge_v = validate_flatfield_edge_boost(edge_v, "平场上下补强")
    gain, report = prepare_calibration(calibration, directory, targets)
    gain, strength_curve, effective_color = apply_strength_curve(
        gain,
        strength,
        color_strength=color_strength,
        edge_boost=edge_boost,
        edge_h=edge_h,
        edge_v=edge_v,
    )
    mappings = report.get("compatibility", {}).get("sensor_mappings", [])
    if mappings:
        from .raw_flatfield import map_gain_to_sensor

        mapping = {k: v for k, v in mappings[0].items() if k not in ("path", "camera_verified")}
        if any({k: v for k, v in item.items() if k not in ("path", "camera_verified")} != mapping
               for item in mappings[1:]):
            raise ValueError("同一 RGB 组的传感器区域不同，无法共用平场")
        gain = map_gain_to_sensor(gain, mapping)
        original = report.get("provenance")
        if original and (mapping["reference_sensor_shape"] != mapping["target_sensor_shape"]
                         or mapping["reference_roi_normalized_xyxy"] != [0., 0., 1., 1.]):
            applied = deepcopy(original)
            applied["capture"]["sensor_shape"] = mapping["target_sensor_shape"]
            # The original frozen reference remains authoritative. This copy
            # binds the in-process gain to its target for existing render/cache
            # consumers; it must not masquerade as the original capture geometry.
            applied["capture"].pop("raw_geometry", None)
            applied["application_mapping"] = mapping
            report = {**report, "reference_provenance": original, "provenance": applied}
        report = {**report, "sensor_mapping": mapping}
    report = {
        **report,
        "strength": float(strength),
        "color_strength": float(effective_color),
        **({"edge_boost": float(edge_boost)} if edge_boost > 0.0 else {}),
        **({"edge_h": float(edge_h)} if edge_h > 0.0 else {}),
        **({"edge_v": float(edge_v)} if edge_v > 0.0 else {}),
        "strength_curve": strength_curve,
    }
    identifier = _register_render_gain(gain)
    use_render_gain_provider()
    config = replace(
        config, flatfield=replace(config.flatfield, apply=True, profile_id=identifier)
    )
    token = flatfield_token(config.flatfield)
    if not token:
        raise ValueError("平场增益未能进入原生解码器")
    return config, {**report, "applied_token": token}
