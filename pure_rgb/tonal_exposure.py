"""Scene-independent, hue-preserving tonal exposure for the SDR working positive."""

from functools import lru_cache

import numpy as np

from .positive_float import LUMA
from .tone_study import GAMMA


# Transitions in stops of linear working luminance. Middle gray (0.18) sits
# between the two transitions. The same curve applies to every camera and crop.
_SHADOW_TRANSITION = np.log2([0.035, 0.135])
_HIGHLIGHT_TRANSITION = np.log2([0.235, 0.58])
_TABLE_SIZE = 8192
_BLOCK_PIXELS = 262144


def _smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


@lru_cache(maxsize=16)
def _gain_curve(shadow_ev, midtone_ev, highlight_ev):
    """Integrate a smooth change in log2(Y); positive steps preserve tone order."""
    y = np.arange(1, _TABLE_SIZE + 1, dtype=np.float64) / _TABLE_SIZE
    x = np.log2(y)
    # A single large weighted EV step could reverse a ramp when adjoining
    # controls point in opposite directions. Each short step is monotone, even
    # at ±2 EV. The midpoint evaluation also reduces integration error.
    def velocity(stops):
        mids = _smoothstep(stops, *_SHADOW_TRANSITION)
        highs = _smoothstep(stops, *_HIGHLIGHT_TRANSITION)
        ev = shadow_ev + (midtone_ev - shadow_ev) * mids + (highlight_ev - midtone_ev) * highs
        # Leave room for increasing luminance in the SDR positive. Negative EV
        # can lower paper white; black remains black for either direction.
        shoulder = _smoothstep(stops, -1.0, 0.0)
        return ev - np.maximum(ev, 0) * shoulder

    steps = 16
    for _ in range(steps):
        midpoint = x + velocity(x) / (2 * steps)
        x += velocity(midpoint) / steps
    gains = np.empty(_TABLE_SIZE + 2)
    gains[0] = np.exp2(shadow_ev)
    gains[1:-1] = np.exp2(x) / y
    gains[-1] = gains[-2]
    return gains


@lru_cache(maxsize=1)
def _decode_table():
    return (np.arange(65536, dtype=np.float64) / 65535) ** GAMMA


def _pixel_gain(linear, curve):
    y = np.einsum("...c,c->...", linear, LUMA)
    coord = np.clip(y, 0, 1) * _TABLE_SIZE
    index = coord.astype(np.intp)
    gain = curve[index] + (coord - index) * (curve[index + 1] - curve[index])
    # A positive exposure can take a saturated colour out of gamut before
    # luminance reaches white. Ease the common RGB gain into its available
    # headroom only above 75% usage. No channel is clipped independently.
    peak = np.maximum(np.maximum(linear[..., 0], linear[..., 1]), linear[..., 2])
    headroom = 1 - peak
    excess = (gain - 1) * peak - .75 * headroom
    limit = (gain > 1) & (excess > 0)
    if np.any(limit):
        p = peak[limit]
        remaining = .25 * headroom[limit]
        extra = excess[limit]
        gain[limit] = 1 + (.75 * headroom[limit] + remaining * extra / (remaining + extra)) / p
    return gain


def _apply_gain_curve(image, curve, *, encoded):
    source = np.asarray(image)
    if source.ndim != 3 or source.shape[-1] != 3:
        raise ValueError("Expected an H × W × 3 working RGB image")
    if encoded and source.dtype != np.uint16:
        raise ValueError("Expected Adobe RGB16 working codes")
    if not encoded and not np.issubdtype(source.dtype, np.floating):
        raise ValueError("Expected a floating-point linear working image")
    if curve is None:
        return source
    out = np.empty_like(source, order="C")
    rows = max(1, _BLOCK_PIXELS // max(1, source.shape[1]))
    for first in range(0, source.shape[0], rows):
        band = slice(first, first + rows)
        values = source[band]
        if encoded:
            linear = _decode_table()[values]
        else:
            linear = values
            if not np.isfinite(linear).all() or np.any(linear < 0) or np.any(linear > 1):
                raise ValueError("Expected finite SDR linear working RGB in [0, 1]")
        gain = _pixel_gain(linear, curve)
        if encoded:
            # A pure power TRC lets us scale the original codes and round once.
            out[band] = np.rint(values * np.power(gain, 1 / GAMMA)[..., None])
        else:
            out[band] = linear * gain[..., None]
    return out


def _apply(image, settings, *, encoded):
    evs = tuple(float(ev) for ev in settings)
    if not all(-2 <= ev <= 2 for ev in evs):
        raise ValueError("Tonal exposures must be finite and within ±2 EV")
    curve = _gain_curve(*evs) if any(evs) else None
    return _apply_gain_curve(image, curve, encoded=encoded)


def apply_tonal_exposure(working_linear_rgb, shadow_ev=0., midtone_ev=0., highlight_ev=0.):
    """Adjust a bounded linear positive in the pinned working primaries."""
    return _apply(working_linear_rgb, (shadow_ev, midtone_ev, highlight_ev), encoded=False)


def apply_tonal_exposure_codes(adobe_rgb16, shadow_ev=0., midtone_ev=0., highlight_ev=0.):
    """Apply the same curve to Adobe RGB (1998), encoded with its 563/256 TRC."""
    return _apply(adobe_rgb16, (shadow_ev, midtone_ev, highlight_ev), encoded=True)
