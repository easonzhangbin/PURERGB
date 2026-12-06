"""Finish working RGB16 with luminance-only curves before the output transform."""

import json
from copy import deepcopy
from functools import lru_cache

import numpy as np

SCHEMA = "pure-rgb-common-positive-controls"
VERSION = 1
CURVE_POLICY = "positive-working-luminance-shoulder-v2"
MAX_BYTES = 4096
TONAL_EV_KEYS = ("shadow_ev", "midtone_ev", "highlight_ev")


def checked_common_positive_controls(document):
    if document is None:
        return None
    if not isinstance(document, dict):
        raise ValueError("跨引擎公共正光参数必须为对象")
    if document.get("version") != VERSION:
        raise ValueError("跨引擎公共正光参数版本不支持")
    raw = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(raw.encode()) > MAX_BYTES:
        raise ValueError("跨引擎公共正光参数超出大小限制")
    result = deepcopy(document)
    enabled = bool(result.get("enabled", True))
    if not enabled:
        return None
    for key in ("highlight", "shadow", "tone"):
        value = result.get(key, 0.0)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{key} 必须为数值")
        result[key] = float(value)
    if not (0.0 <= result["highlight"] <= 100.0):
        raise ValueError("highlight 必须在 0..100")
    if not (0.0 <= result["shadow"] <= 100.0):
        raise ValueError("shadow 必须在 0..100")
    if not (-100.0 <= result["tone"] <= 100.0):
        raise ValueError("tone 必须在 -100..100")
    for key in TONAL_EV_KEYS:
        value = result.get(key, 0.0)
        if type(value) not in (int, float) or not -2.0 <= value <= 2.0:
            raise ValueError(f"{key} 必须在 -2 到 +2 EV 范围内")
        if value:
            result[key] = float(value)
        else:
            # Preserve the canonical representation of saved pre-EV recipes.
            result.pop(key, None)
    return result


def uses_positive_curve(recipe):
    controls = recipe.get("common_positive_controls") or {}
    return controls.get("enabled", True) and any(controls.get(k) for k in ("highlight", "shadow", "tone"))


def saved_positive_curve_current(manifest, mode):
    record = (manifest.get("results") or {}).get(mode) or {}
    return not uses_positive_curve(manifest.get("recipe") or {}) or record.get("positive_curve_policy") == CURVE_POLICY


@lru_cache(maxsize=16)
def _positive_gain_curve(highlight, shadow, tone):
    """Preserve the shadow/tone neutral response and bend only the upper half of linear Y."""
    from .tonal_exposure import _TABLE_SIZE
    from .tone_study import GAMMA

    y = np.arange(_TABLE_SIZE + 1, dtype=np.float64) / _TABLE_SIZE
    x = y ** (1 / GAMMA)
    s = shadow / 100.
    t = tone / 100.
    shadow_curve = 1 - (1 - x) ** (1 + 1.5 * s)
    tone_curve = x + .15 * t * np.sin(np.pi * x)
    shaped = ((1 - .5 * s) * tone_curve + .5 * s * shadow_curve) ** GAMMA
    if highlight:
        above = np.maximum(shaped - .5, 0)
        # Unit slope at the knee and strictly increasing up to paper white.
        shaped -= above * (2 * highlight / 100 * above) / (1 + 2 * highlight / 100 * above)
    gain = np.empty(len(y) + 1)
    gain[1:-1] = shaped[1:] / y[1:]
    gain[0] = ((1 - .5 * s) * (1 + .15 * t * np.pi) + .5 * s * (1 + 1.5 * s)) ** GAMMA
    gain[-1] = gain[-2]
    return gain


def apply_common_positive(px, controls):
    """Finish a working RGB16 print before its display or export ICC transform."""
    if not controls:
        return px
    if any(controls.get(key, 0.0) for key in TONAL_EV_KEYS):
        from .tonal_exposure import apply_tonal_exposure_codes

        px = apply_tonal_exposure_codes(px, **{key: controls.get(key, 0.0) for key in TONAL_EV_KEYS})
    settings = tuple(controls.get(key, 0.) for key in ("highlight", "shadow", "tone"))
    if any(settings):
        from .tonal_exposure import _apply_gain_curve

        return _apply_gain_curve(px, _positive_gain_curve(*settings), encoded=True)
    return px


def finishing_positive_controls(recipe, mode):
    """Return the positive-stage edits, leaving upstream Native EVs at the paper stage."""
    document = checked_common_positive_controls(recipe.get("common_positive_controls"))
    if mode == "native" and document and any(document.get(k) for k in TONAL_EV_KEYS):
        from .native_headroom import native_tonal_evs

        if native_tonal_evs(recipe) is not None:
            for key in TONAL_EV_KEYS:
                document.pop(key, None)
    return document
