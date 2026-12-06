"""Map the dense end of a negative to source-coordinate highlight suggestions."""

import math

import cv2
import numpy as np

from .metering_masks import MAX_SHAPES, build_metering_mask
from .metered_highlights import MATTE_GRID_EDGE, encode_matte


def _strips(mask):
    """Partition a binary grid into non-overlapping row runs with shared edges.

    Extending a run on the next row creates an orthogonal polygon. At a fork
    or a hole, unmatched runs start independent strips. Their union reproduces
    the mask exactly, without bridging the gap or needing subtractive shapes.
    """
    strips = []
    previous = []
    for y, row in enumerate(mask):
        transitions = np.flatnonzero(np.diff(row, prepend=False, append=False))
        current = []
        old = 0
        for left, right in transitions.reshape(-1, 2).tolist():
            while old < len(previous) and previous[old][1] <= left:
                old += 1
            if old < len(previous) and previous[old][0] < right:
                strip = previous[old][2]
                old += 1
            else:
                strip = []
                strips.append(strip)
            strip.append((y, left, right))
            current.append((left, right, strip))
        previous = current
    return strips


def _outline(strip, xs, ys):
    start = strip[0][0]
    end = strip[-1][0] + 1
    left_edges, right_edges = [], []
    old_left = old_right = None
    for row, left, right in strip:
        if left != old_left:
            if old_left is not None:
                left_edges.append([xs[old_left], ys[row]])
            left_edges.append([xs[left], ys[row]])
        if right != old_right:
            if old_right is not None:
                right_edges.append([xs[old_right], ys[row]])
            right_edges.append([xs[right], ys[row]])
        old_left, old_right = left, right
    left_edges.append([xs[old_left], ys[end]])
    right_edges.append([xs[old_right], ys[end]])
    bounds = [
        min(p[0] for p in left_edges),
        ys[start],
        max(p[0] for p in right_edges),
        ys[end],
    ]
    if len(left_edges) == len(right_edges) == 2:
        return bounds, dict(type="rectangle", bounds=bounds)
    return bounds, dict(type="polygon", points=left_edges + right_edges[::-1])


def _sample_scores(source, xs, ys, dense, thin, matrix, domain, native_log):
    """Compare two or more channels at the same source point, in the endpoint domain."""
    from negpy.features.exposure.normalization import to_log_density, unmix_log_image

    if matrix is not None:
        matrix = np.asarray(matrix, dtype=np.float32)
    offsets = (
        ((0.5, 0.5),)
        if max(np.diff(xs).max(), np.diff(ys).max()) == 1
        else ((0.25, 0.25), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.75, 0.75))
    )
    votes = []
    for fx, fy in offsets:
        x = xs[:-1] + (np.diff(xs) * fx).astype(int)
        y = ys[:-1] + (np.diff(ys) * fy).astype(int)
        samples = source[y[:, None], x]
        valid = np.isfinite(samples).all(axis=2)
        if domain is not None:
            valid &= (domain.original[y[:, None], x] > 1e-6).all(axis=2)
            logs = samples
        else:
            valid &= (samples > 1e-6).all(axis=2)
            logs = (
                to_log_density(samples)
                if native_log
                else np.log10(np.maximum(samples, 1e-6))
            )
            logs = unmix_log_image(logs, matrix)
        # 0 is the thin endpoint, 1 the dense endpoint. A single outlying
        # channel cannot produce a highlight vote.
        position = (thin - logs) / (thin - dense)
        score = np.partition(position, 1, axis=2)[..., 1]
        votes.append(np.where(valid, score, -np.inf))
    return np.median(np.stack(votes), axis=0)


def _smoothstep(unit):
    unit = np.clip(unit, 0, 1)
    return unit * unit * (3 - 2 * unit)


def _recovery_weights(scores, valid, selected, roi, source_shape):
    """Use the measured density transition, including every confirmed component.

    Polygon strips are display annotations. Their omissions, shared borders
    and per-cell right angles must never be printed onto film texture.
    """
    if not selected.any():
        return np.zeros(selected.shape, np.uint8)
    # Start below the 0.80 annotation threshold, so crossing it cannot
    # introduce a step into a slowly changing exposure.
    signal = np.where(valid, scores, 0).astype(np.float32)
    weight = _smoothstep((signal - .70) / .24)
    _, labels = cv2.connectedComponents((valid & (weight > 0)).astype(np.uint8), connectivity=8)
    confirmed = np.zeros(labels.max()+1, bool)
    confirmed[labels[selected]] = True
    confirmed[0] = False
    weight *= confirmed[labels]
    weight = cv2.GaussianBlur(weight, (0, 0), 1.15, borderType=cv2.BORDER_REPLICATE)

    # Fade inside the measurement boundary and exclusions. A one-cell
    # interior guard ensures interpolation cannot leak across a rejected cell.
    padded = np.pad(valid.astype(np.uint8), 1, mode="edge")
    x0, y0, x1, y1 = roi
    if x0 > 0:
        padded[:, 0] = 0
    if y0 > 0:
        padded[0] = 0
    if x1 < source_shape[1]:
        padded[:, -1] = 0
    if y1 < source_shape[0]:
        padded[-1] = 0
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    feather = max(2., min(weight.shape) * .075)
    support = _smoothstep((distance - 1.5) / feather)
    return np.rint(255 * weight * support).astype(np.uint8)


def highlight_evidence(
    source,
    roi,
    log_dense,
    log_thin,
    *,
    support=None,
    rejected=(),
    matrix=None,
    native_log=False,
):
    """Bounded review map. Counts describe probe cells, not clipped output pixels.

    Only whole cells inside measured support can become an effect shape.
    Spatial voting, an optical-density window and multi-channel agreement keep
    isolated noise and single-channel excursions out of the proposed regions.
    """
    from .film_density_domain_v45 import film_domain_for

    x0, y0, x1, y1 = roi
    side = max(1, math.ceil(max(y1 - y0, x1 - x0) / MATTE_GRID_EDGE))
    xs = np.append(np.arange(x0, x1, side), x1)
    ys = np.append(np.arange(y0, y1, side), y1)
    scores = _sample_scores(
        source,
        xs,
        ys,
        np.asarray(log_dense),
        np.asarray(log_thin),
        matrix,
        film_domain_for(source),
        native_log,
    )
    valid = np.isfinite(scores)
    if support is not None:
        # Conservative minimum over each cell also preserves one-pixel holes.
        valid &= np.logical_and.reduceat(
            np.logical_and.reduceat(support, xs[:-1] - x0, axis=1), ys[:-1] - y0, axis=0
        )
    for left, top, right, bottom in rejected:
        i, j = xs.searchsorted([left, right], side="left")
        k, m = ys.searchsorted([top, bottom], side="left")
        if i > 0 and (i == len(xs) or xs[i] != left):
            i -= 1
        if k > 0 and (k == len(ys) or ys[k] != top):
            k -= 1
        valid[k:m, i:j] = False
    # A relative photographic threshold, not an output clipping criterion.
    candidate = valid & (scores >= 0.80)
    neighbours = cv2.boxFilter(
        candidate.astype(np.uint8),
        -1,
        (3, 3),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    connected = (candidate & (neighbours >= 3)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(connected, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 4
    keep[0] = False
    selected = keep[labels]
    outside = selected & (scores > 1.0)
    strips = sorted(
        _strips(selected), key=lambda strip: -sum(b - a for _, a, b in strip)
    )
    regions = []
    xs, ys = xs.tolist(), ys.tolist()
    for strip in strips[:MAX_SHAPES]:
        bounds, shape = _outline(strip, xs, ys)
        regions.append(
            dict(
                source_xyxy=bounds,
                shape=shape,
                sample_count=sum(b - a for _, a, b in strip),
                outside_dense_count=sum(
                    int(outside[y, a:b].sum()) for y, a, b in strip
                ),
            )
        )
    return dict(
        version=1,
        roi=list(roi),
        sample_step=side,
        dense_start=0.80,
        sample_count=int(valid.sum()),
        highlight_count=int(selected.sum()),
        outside_dense_count=int(outside.sum()),
        outlined_count=sum(r["sample_count"] for r in regions),
        mapped_count=int(selected.sum()),
        matte=encode_matte(_recovery_weights(scores, valid, selected, roi, source.shape), roi, side),
        regions=regions,
    )


def legacy_highlight_evidence(source, window, *, matrix=None):
    """Use the original meter's retained leaves, vector support and actual bounds."""
    zonal = window["metadata"]["zonal_metering"]
    roi = zonal["requested_roi"]
    support = None
    selection = zonal.get("selection_mask")
    if selection:
        spec = selection["spec"]
        if spec["include"] or spec["exclude"]:
            support = build_metering_mask(
                source.shape, roi, include=spec["include"], exclude=spec["exclude"]
            ).mask
    rejected = [
        leaf["source_xyxy"]
        for leaf in zonal["leaf_records"]
        if leaf["excluded_intersection"]
    ]
    return highlight_evidence(
        source,
        roi,
        window["log_dense"],
        window["log_thin"],
        support=support,
        rejected=rejected,
        matrix=matrix,
    )


def smart_highlight_evidence(source, roi, window, support, config):
    from negpy.features.exposure.models import EXPOSURE_CONSTANTS
    from negpy.features.exposure.normalization import effective_crosstalk_matrix

    x0, y0, x1, y1 = roi
    width, height = x1 - x0, y1 - y0
    side = math.ceil(max(width, height) / EXPOSURE_CONSTANTS["analysis_grid"])
    if min(width, height) < side:
        side = 1
    rejected = []
    if width % side:
        rejected.append((x1 - width % side, y0, x1, y1))
    if height % side:
        rejected.append((x0, y1 - height % side, x1, y1))
    matrix = (
        effective_crosstalk_matrix(config.process, config.process.process_mode)
        if config is not None
        else None
    )
    return highlight_evidence(
        source,
        roi,
        window["log_dense"],
        window["log_thin"],
        support=support,
        rejected=rejected,
        matrix=matrix,
        native_log=True,
    )
