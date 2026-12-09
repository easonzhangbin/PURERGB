"""NegPy density endpoints on a user-confirmed measurement selection.

Whole fine-grid cells retain NegPy's block median. At a mask edge the retained
source pixels vote individually. Integer area weights preserve the relative
influence of those two populations without materializing a sensor-sized grid
of repeated medians. Only the distributional endpoint solver packs triplets.
"""

import math

import numpy as np

from negpy.domain.types import LUMA_B, LUMA_G, LUMA_R
from negpy.features.exposure import normalization as norm
from negpy.features.exposure.models import EXPOSURE_CONSTANTS
from negpy.features.process.models import ProcessMode, per_channel_point_offsets

from .bw_metering import checked_bw_metering
from .density_matrix import DensityWindow
from .engines import Analysis
from .film_density_domain_v45 import film_domain_for
from .film_profiles import film_signature
from .immutable_source_v44 import certificate_for
from .measurement_method import original_config, original_window
from .metering_masks import build_metering_mask
from .metering_regions import _rectangle
from .picture import validate_metering_roi


def _selection(shape, roi, document):
    if document is None:
        return None
    if not any(document[key] for key in ("include", "exclude", "excluded_rois")):
        return None
    x0, y0, x1, y1 = roi
    has_shapes = bool(document["include"] or document["exclude"])
    if has_shapes:
        support = build_metering_mask(
            shape, roi, include=document["include"], exclude=document["exclude"]
        ).mask.copy()
    else:
        support = np.ones((y1 - y0, x1 - x0), dtype=np.bool_)
    padding = document["padding"]
    clipped_any = False
    for box in document["excluded_rois"]:
        left, top, right, bottom = _rectangle(box, shape, "排除区域")
        left, top = max(x0, left - padding), max(y0, top - padding)
        right, bottom = min(x1, right + padding), min(y1, bottom + padding)
        if left < right and top < bottom:
            support[top - y0 : bottom - y0, left - x0 : right - x0] = False
            clipped_any = True
    if not has_shapes:
        return support if clipped_any else None
    return None if support.all() else support


def _area_quantiles(values, weights, q):
    """Linear order statistics of np.repeat(values, weights), without expanding."""
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order], dtype=np.int64)
    ranks = (cumulative[-1] - 1) * np.asarray(q, dtype=np.float64)
    low = np.floor(ranks).astype(np.int64)
    high = np.minimum(low + 1, cumulative[-1] - 1)
    a = values[order[np.searchsorted(cumulative, low, side="right")]]
    b = values[order[np.searchsorted(cumulative, high, side="right")]]
    t = ranks - low
    return np.where(t >= 0.5, b - (b - a) * (1 - t), a + (b - a) * t)


def _shared_dense_color(samples, weights, cell_area, floors, ceils, base, clip):
    """Area-weighted equivalent of the two-pass NegPy dense-end neutral gate.

    The upstream minimum is measured in grid cells. At a mask boundary only
    the retained fraction of a cell counts toward that minimum.
    """
    c = EXPOSURE_CONSTANTS
    eps = 1e-6
    span = ceils - floors
    span = np.where(abs(span) < eps, np.where(span >= 0, eps, -eps), span)
    luma = sum(
        w * (samples[:, i].astype(np.float64) - floors[i]) / span[i]
        for i, w in enumerate((LUMA_R, LUMA_G, LUMA_B))
    )
    width = c["color_bounds_band_width"]
    cut = max(0.00001, min(50.0 - width, clip))
    lower, upper = _area_quantiles(luma, weights, np.array([cut, cut + width]) / 100.0)
    band = (luma >= lower) & (luma <= upper)
    area = weights[band]
    minimum = c["neutral_axis_min_pixels"] * cell_area
    if area.sum() < minimum:
        return None
    offsets = samples[band].astype(np.float64) - base
    gamma = floors - base
    for stage, cap in enumerate(
        (c["neutral_axis_first_pass_cap"], c["neutral_axis_chroma_cap"])
    ):
        r, g, b = (offsets / np.where(abs(gamma) < eps, eps, gamma)).T
        chroma = np.sqrt(((r - g) ** 2 + (g - b) ** 2 + (r - b) ** 2) / 3.0)
        cut = _area_quantiles(chroma, area, c["neutral_axis_chroma_quantile"])
        chosen = chroma <= cut
        used = area[chosen]
        if used.sum() < minimum or _area_quantiles(chroma[chosen], used, 0.5) > cap:
            return None
        gamma = np.array(
            [_area_quantiles(channel[chosen], used, 0.5) for channel in offsets.T]
        )
        if stage == 0 and np.any(abs(gamma) < eps):
            return None
    return base + gamma


def _weighted_bounds(samples, weights, cell_area, process):
    """Pinned NegPy luma/color pass with area-weighted order statistics."""
    p = process.luma_range_clip
    color = process.color_range_clip
    base = EXPOSURE_CONSTANTS["base_luma_clip"]
    luma_clip = base if p < 0 else float(np.clip(p + base, 0.00001, 50.0))
    color_clip = 0.0 if color < 0 else float(np.clip(color, 0.00001, 50.0))
    q = np.array([luma_clip, 100 - luma_clip, color_clip, 100 - color_clip]) / 100.0
    lf, lc, cf, cc = np.array([_area_quantiles(v, weights, q) for v in samples.T]).T
    lf += min(p, 0.0)
    lc -= min(p, 0.0)
    cf += min(color, 0.0)
    cc -= min(color, 0.0)
    selected = (
        _shared_dense_color(samples, weights, cell_area, lf, lc, cc, color)
        if color >= 0
        else None
    )
    if selected is not None:
        cf = selected
    # Same span-ratio and common placement as analyze_log_exposure_bounds_from_log.
    spans = cf - cc
    total = sum(spans)
    if np.all(spans * total > 0):
        shift = (sum(cc) - 3 * sorted(cc)[1]) / total
        floors = cf + (sum(lf - cf) / total + shift) * spans
        ceils = cc + (sum(lc - cc) / total + shift) * spans
    else:
        floors = np.mean(lf) + (cf - np.median(cf))
        ceils = np.mean(lc) + (cc - np.median(cc))
    return norm.LogNegativeBounds(tuple(floors), tuple(ceils)), selected is not None


def _masked_window(source, config, roi, support, min_fraction):
    x0, y0, x1, y1 = roi
    image = source[y0:y1, x0:x1]
    height, width = support.shape
    block = math.ceil(max(height, width) / EXPOSURE_CONSTANTS["analysis_grid"])
    if min(width, height) < block:
        block = 1
    rows, cols = height // block, width // block
    h, w = rows * block, cols * block
    area = block**2
    cells = support[:h, :w].reshape(rows, block, cols, block)
    counts = cells.sum(axis=3, dtype=np.uint16).sum(axis=1, dtype=np.uint32)
    full = counts == area
    mixed = (counts > 0) & ~full
    mixed_count = int(mixed.sum())
    edge_count = int(counts[mixed].sum())
    selected = int(full.sum()) * area + edge_count
    fraction = selected / (height * width)
    if (
        fraction < min_fraction
        or selected < EXPOSURE_CONSTANTS["neutral_axis_min_pixels"] * area
    ):
        raise ValueError("智能分区保留的有效采样不足，请扩大测量范围或缩小排除区。")
    certificate = certificate_for(source)
    # A raw NaN outside the mask may be present in a discarded block. It must
    # neither vote nor cause this measurement to fail. Certified sources are
    # already verified finite across every pixel.
    if certificate is None:
        for start in range(0, h, 256):
            stop = min(start + 256, h)
            if (
                (~np.isfinite(image[start:stop, :w]).all(axis=2)) & support[start:stop, :w]
            ).any():
                raise ValueError("智能分区保留的采样含无效数值，请核对来源或排除区。")
    grid = (
        certificate.prefilter_grid(roi)
        if certificate is not None
        else norm.prefilter_log_grid(image)
    )
    complete = grid[full]
    process = original_config(config, roi, source.shape).process
    unmix = norm.effective_crosstalk_matrix(process, process.process_mode)
    if edge_count:
        # Extract boundary pixels only from mixed cells without materializing a
        # full-resolution boolean mask or scanning discarded interior blocks.
        edge_parts = [
            image[mr * block : (mr + 1) * block, mc * block : (mc + 1) * block][cells[mr, :, mc, :]]
            for mr, mc in np.argwhere(mixed)
        ]
        edge_raw = np.concatenate(edge_parts, axis=0)
        edge = norm.to_log_density(edge_raw.reshape(-1, 1, 3))
        samples = np.concatenate((complete, edge[:, 0, :]))
        samples = norm.unmix_log_image(samples[:, None, :], unmix)[:, 0, :]
        weights = np.ones(len(samples), dtype=np.int64)
        weights[: len(complete)] = area
        base, neutral = _weighted_bounds(samples, weights, area, process)
    else:
        # Endpoint Rust operators consume unordered triplets. Width one
        # prevents another spatial reduction of the prefiltered grid.
        packet = norm.unmix_log_image(complete.reshape(-1, 1, 3), unmix)
        base = norm.analyze_log_exposure_bounds_from_log(
            packet, None, 0.0, process.luma_range_clip, process.color_range_clip
        )
        neutral = None
    final, _ = norm.resolve_bounds_detailed(process, lambda: base)
    wp, bp = per_channel_point_offsets(process)
    dense = tuple(float(v) + float(t) for v, t in zip(final.floors, wp))
    thin = tuple(float(v) + float(t) for v, t in zip(final.ceils, bp))
    if any(
        not math.isfinite(c) or not math.isfinite(f) or c - f <= 1e-6
        for f, c in zip(dense, thin)
    ):
        raise ValueError("智能分区保留的信号缺少可用密度跨度，请重新选择测量范围。")
    metadata = dict(
        base_log_dense=list(map(float, base.floors)),
        base_log_thin=list(map(float, base.ceils)),
        selected_pixels=selected,
        retained_fraction=fraction,
        mixed_cell_count=mixed_count,
        edge_pixels=edge_count,
        cell_side=block,
        sdk_tail_pixels=height * width - h * w,
        neutral_reference_used=neutral,
        luma_range_clip=process.luma_range_clip,
        color_range_clip=process.color_range_clip,
    )
    # Compare the same ROI and controls. Point offsets cancel in the difference.
    # Optional diagnostics also tolerate nonfinite samples inside an excluded defect.
    if np.isfinite(grid).all():

        def full_base():
            return norm.analyze_log_exposure_bounds_from_log(
                norm.unmix_log_image(grid, unmix),
                None,
                0.0,
                process.luma_range_clip,
                process.color_range_clip,
            )

        baseline, _ = norm.resolve_bounds_detailed(process, full_base)
        delta = np.asarray([baseline.floors, baseline.ceils]) - np.asarray(
            [final.floors, final.ceils]
        )
        if np.isfinite(delta).all():
            metadata["endpoint_impact"] = dict(
                units="optical-density",
                dense_delta=delta[0].tolist(),
                thin_delta=delta[1].tolist(),
            )
    if process.crosstalk_strength:
        metadata["negative_unmix"] = film_signature(process)
    analysis = Analysis(
        tuple(10.0 ** np.array(dense)), tuple(10.0 ** np.array(thin)), tuple(roi), None
    )
    return DensityWindow("smart-masked-native-v1", analysis, dense, thin, metadata)


def smart_pixel_support(shape, roi, metering=None):
    """ROI-local boolean selection at original pixel centres; None means the entire rectangle."""
    validate_metering_roi(roi, shape)
    document = checked_bw_metering(metering)
    return _selection(shape, tuple(map(int, roi)), document)


def smart_density_window(source, config, roi, metering=None):
    """Measure a linear merged source using confirmed shapes in source coordinates.

    The inner versioned metering document uses the same geometry as the existing
    workflow. Its zone/leaf counts only configure the legacy zonal method.
    """
    if (
        not isinstance(source, np.ndarray)
        or source.ndim != 3
        or source.shape[2] != 3
        or source.dtype != np.float32
    ):
        raise ValueError("智能分区需要原始线性 float32 RGB 合成图。")
    if film_domain_for(source) is not None:
        raise ValueError(
            "智能分区需要线性合成图和对应胶片矩阵，请勿重复使用已转为密度域的来源。"
        )
    validate_metering_roi(roi, source.shape)
    roi = tuple(map(int, roi))
    document = checked_bw_metering(metering)
    support = _selection(source.shape, roi, document)
    if support is None:
        return original_window(source, config, roi)
    if config.process.process_mode != ProcessMode.C41 or config.process.positive_source:
        raise ValueError(
            "智能分区的排除区域目前支持彩色负片，请使用对应的原生测量方式。"
        )
    return _masked_window(source, config, roi, support, document["min_area_fraction"])
