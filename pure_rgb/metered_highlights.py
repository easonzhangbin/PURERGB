"""Source-coordinate selection for local negative-density highlight rendering."""

from functools import lru_cache
import base64
import binascii
import hashlib
import json
import math
import zlib

import cv2
import numpy as np

from .metering_masks import MAX_SHAPES, _geometry, _raster, _shape

MATTE_GRID_EDGE = 384


def encode_matte(weights, roi, step):
    """Store bounded samples at source-cell centres without expanding the RAW raster."""
    if weights.dtype != np.uint8:
        raise ValueError("高光权重需要 8 位采样")
    x, y, right, bottom = roi
    expected = ((bottom-y+step-1)//step, (right-x+step-1)//step)
    if weights.shape != expected or max(weights.shape) > MATTE_GRID_EDGE:
        raise ValueError("高光权重与测量采样网格不匹配")
    data = base64.b64encode(zlib.compress(weights.tobytes(), level=3)).decode("ascii")
    return dict(roi=list(roi), step=step, data=data)


@lru_cache(maxsize=4)
def _decode_matte(data, height, width):
    count = height * width
    if (not isinstance(data, str) or len(data) > 4 * ((count + count // 1000 + 32) // 3 + 1)):
        raise ValueError("高光权重数据长度无效")
    try:
        raw = base64.b64decode(data, validate=True)
        inflater = zlib.decompressobj()
        decoded = inflater.decompress(raw, count + 1)
        if len(decoded) != count or not inflater.eof or inflater.unused_data:
            raise ValueError("高光权重数据不完整")
    except (binascii.Error, zlib.error, UnicodeError) as error:
        raise ValueError("高光权重数据无效") from error
    return np.frombuffer(decoded, dtype=np.uint8).reshape(height, width)


def _matte_grid(matte, source_shape):
    if not isinstance(matte, dict) or set(matte) != {"roi", "step", "data"}:
        raise ValueError("缺少高光权重数据")
    _, (x, y, right, bottom) = _geometry(source_shape, matte["roi"])
    step = matte["step"]
    if type(step) is not int or not 1 <= step <= max(right-x, bottom-y):
        raise ValueError("高光采样步长无效")
    height = (bottom-y+step-1)//step
    width = (right-x+step-1)//step
    if max(height, width) > MATTE_GRID_EDGE or not isinstance(matte["data"], str):
        raise ValueError("高光权重网格无效")
    return _decode_matte(matte["data"], height, width)


def metering_binding(recipe):
    # Only inputs to the negative and its density analysis bind the spatial evidence.
    from .workspace import source_recipe_identity

    source = source_recipe_identity(recipe)
    source.update({k: recipe.get(k) for k in ("native_film", "measurement_method", "density", "roi")})
    space = recipe.get("smart_metering") or recipe.get("native_spatial_controls") or recipe.get("density_metering") or {}
    source["meter"] = space.get("metering")
    source["automatic"] = space.get("automatic_avoidance")
    values = (recipe.get("native_controls") or {}).get("values", {})
    source["process"] = {k: v for k, v in values.items() if k.startswith("process.")}
    return hashlib.sha256(json.dumps(source, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checked_area(area):
    if not isinstance(area, dict):
        raise ValueError("分区高光作用区记录不完整")
    version = area.get("version")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("分区高光作用区版本无效")
    required = {"version", "source_shape", "binding", "include"}
    if version == 2:
        required.add("matte")
    if set(area) - {"base_strength", "resume_manual"} != required:
        raise ValueError("分区高光作用区记录不完整")
    if type(area.get("resume_manual", False)) is not bool:
        raise ValueError("恢复手动高光参考必须是布尔值")
    base = area.get("base_strength", 0.)
    if type(base) not in (float, int) or not 0 <= base <= 1:
        raise ValueError("全图高光保留强度应在 0% 到 100% 范围内")
    shape = area["source_shape"]
    if (not isinstance(shape, (list, tuple))
            or len(shape) != 3 or shape[2] != 3 or not isinstance(area["binding"], str)
            or len(area["binding"]) != 64 or any(c not in "0123456789abcdef" for c in area["binding"])):
        raise ValueError("分区高光作用区的来源或版本无效")
    _geometry(shape, (0, 0, shape[1], shape[0]))
    shapes = area["include"]
    if version == 2:
        _matte_grid(area["matte"], shape)
    if not isinstance(shapes, list) or not (int(version == 1) <= len(shapes) <= MAX_SHAPES):
        raise ValueError("缺少可套用的分区高光轮廓")
    return {**area, "source_shape": list(shape), "include": [_shape(s, shape) for s in shapes]}


def from_evidence(recipe, source_shape, receipt):
    space = recipe.get("smart_metering") or recipe.get("native_spatial_controls") or {}
    if (receipt.get("roi") != recipe.get("roi") or receipt.get("metering") != space.get("metering")
            or receipt.get("automatic") != space.get("automatic_avoidance")):
        raise ValueError("请刷新当前测量后再套用高光")
    evidence = receipt.get("highlight_evidence") or {}
    if evidence.get("version") != 1 or not evidence.get("regions"):
        raise ValueError("当前测量没有可套用的高光区域")
    if "matte" not in evidence:
        raise ValueError("请刷新当前测量以生成连续高光权重")
    return checked_area(dict(version=2, source_shape=source_shape, binding=metering_binding(recipe),
                             matte=evidence["matte"], include=[region["shape"] for region in evidence["regions"]]))


def upgraded_area(area, evidence):
    """Rebuild a Build 79 selection from fresh, source-bound density evidence."""
    if not area or area.get("version") != 1:
        return area
    if not evidence or "matte" not in evidence:
        raise ValueError("请刷新测量以恢复旧版高光找回范围")
    return checked_area({**area, "version": 2, "matte": evidence["matte"],
                         "include": [r["shape"] for r in evidence["regions"]]})


def _extent(shape):
    if shape["type"] == "polygon":
        x, y = zip(*shape["points"])
        return (math.floor(min(x)), math.floor(min(y)), math.ceil(max(x)), math.ceil(max(y)))
    x, y, r, b = shape["bounds"]
    return math.floor(x), math.floor(y), math.ceil(r), math.ceil(b)


@lru_cache(maxsize=1)
def _coverage(encoded):
    """Cache coverage at original pixel centres; feather inward across the union."""
    area = json.loads(encoded)
    height, width, _ = area["source_shape"]
    shapes = area["include"]
    boxes = [_extent(s) for s in shapes]
    x, y = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if x >= right or y >= bottom or x < 0 or y < 0 or right > width or bottom > height:
        raise ValueError("高光轮廓超出原始画幅")
    weights = np.zeros((bottom-y, right-x), dtype=np.uint8)
    for s, (a, b, c, d) in zip(shapes, boxes):
        weights[b-y:d-y, a-x:c-x] |= _raster(s, (a, b, c, d))
    # Tile the distance transform with a halo, so a large scan needs only one byte
    # per pixel plus a bounded working strip. The exterior and holes stay exactly zero.
    feather = min(12., max(1., min(height, width) * .002))
    halo = math.ceil(feather) + 1
    strip = max(32, 1_048_576 // (right-x))
    previous = weights[:0]
    for top in range(0, len(weights), strip):
        end = min(len(weights), top + strip)
        chunk = np.vstack((previous, weights[top:min(len(weights), end+halo)]))
        previous_len = len(previous)
        previous = chunk[max(0, previous_len+end-top-halo):previous_len+end-top].copy()
        padded = np.pad(chunk, 1)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        t = np.minimum(distance[1+previous_len:1+previous_len+end-top, 1:-1] / feather, 1.)
        weights[top:end] = np.rint(255 * t*t*(3-2*t)).astype(np.uint8)
    weights.setflags(write=False)
    return x, y, weights


def _sample_axis(pixels, start, stop, step):
    edges = np.arange(start, stop, step)
    centres = (edges + np.minimum(edges+step, stop)) * .5
    # Include both end cells even when the final measuring cell is shorter.
    phase = np.interp(pixels + .5, centres, np.arange(len(centres))).astype(np.float32)
    low = phase.astype(np.intp)
    return low, np.minimum(low+1, len(centres)-1), phase - low.astype(np.float32)


def _sample_matte(matte, shape, xs, ys):
    grid = _matte_grid(matte, shape)
    left, top, right, bottom = matte["roi"]
    x0, x1 = xs.searchsorted([left, right])
    y0, y1 = ys.searchsorted([top, bottom])
    result = np.zeros((len(ys), len(xs)), dtype=np.uint8)
    if x0 == x1 or y0 == y1:
        return result
    a, b, fx = _sample_axis(xs[x0:x1], left, right, matte["step"])
    c, d, fy = _sample_axis(ys[y0:y1], top, bottom, matte["step"])
    first, last = c[0], d[-1]+1
    tile = grid[first:last].astype(np.float32)
    across = np.ascontiguousarray(tile[:, a] + fx * (tile[:, b] - tile[:, a]))
    rows = max(1, 524288 // (x1-x0))
    for start in range(0, y1-y0, rows):
        end = min(start+rows, y1-y0)
        low = across[c[start:end] - first]
        high = across[d[start:end] - first]
        values = low + fy[start:end, None] * (high-low)
        result[y0+start:y0+end, x0:x1] = np.rint(values).astype(np.uint8)
    return result


def scope_weights(area, source_shape, rectangle=None, step=1, proxy_shape=None):
    """Read the source weights on the pixel centres of the requested render grid."""
    if not area:
        return None
    if list(source_shape[:2]) != area["source_shape"][:2]:
        raise ValueError("识别高光的原片尺寸已改变，请重新测量")
    height, width = source_shape[:2]
    x, y, right, bottom = rectangle or (0, 0, width, height)
    if proxy_shape is None:
        xs, ys = np.arange(x, right, step), np.arange(y, bottom, step)
    else:
        ph, pw = proxy_shape[:2]
        xs = ((np.arange(pw) + .5) * width / pw).astype(int)
        ys = ((np.arange(ph) + .5) * height / ph).astype(int)
    if area.get("version") == 2:
        return _sample_matte(area["matte"], source_shape, xs, ys)
    geometry = {"source_shape": area["source_shape"], "include": area["include"]}
    left, top, weights = _coverage(json.dumps(geometry, sort_keys=True))
    a, b = np.searchsorted(xs, [left, left+weights.shape[1]])
    c, d = np.searchsorted(ys, [top, top+weights.shape[0]])
    if len(xs) == weights.shape[1] and len(ys) == weights.shape[0] and proxy_shape is None and step == 1 and (x, y) == (left, top):
        return weights
    mask = np.zeros((len(ys), len(xs)), dtype=np.uint8)
    if b > a and d > c:
        if proxy_shape is None:
            start_y, start_x = ys[c] - top, xs[a] - left
            mask[c:d, a:b] = weights[start_y:ys[d-1]-top+1:step, start_x:xs[b-1]-left+1:step]
        else:
            mask[c:d, a:b] = weights[np.ix_(ys[c:d]-top, xs[a:b]-left)]
    return mask
