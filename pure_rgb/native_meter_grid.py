"""Match masks and source coordinates to the pinned NegPy block medians."""

import math
import numpy as np

from negpy.features.exposure.models import EXPOSURE_CONSTANTS
from negpy.features.exposure.normalization import _trim_symmetric


def analysis_axes(height, width):
    requested = math.ceil(max(height, width) / EXPOSURE_CONSTANTS["analysis_grid"])
    block = requested if min(height, width) >= requested else 1
    # An odd remainder can remove a centre line, so a rectangle alone is insufficient.
    ys = _trim_symmetric(np.arange(height), block, 0)
    xs = _trim_symmetric(np.arange(width), block, 0)
    return requested, block, ys, xs


def mask_cells(support, block):
    cropped = _trim_symmetric(_trim_symmetric(support, block, 0), block, 1)
    height, width = cropped.shape
    return cropped.reshape(height // block, block, width // block, block)


def clip_fractions(image, valid, block, ys, xs):
    """Count retained pixels in short strips, including cells split across a centre line."""
    counts = np.zeros(3, dtype=np.int64)
    group = max(1, 256 // block)
    for first in range(0, len(valid), group):
        rows = ys[first * block:(first + group) * block]
        selected = valid[first:first + group].repeat(block, axis=0).repeat(block, axis=1)
        pixels = image[np.ix_(rows, xs)]
        for channel in range(3):
            clipped = pixels[..., channel] >= EXPOSURE_CONSTANTS["scan_clip_level"]
            counts[channel] += np.count_nonzero(clipped & selected)
    return counts / (np.count_nonzero(valid) * block * block)
