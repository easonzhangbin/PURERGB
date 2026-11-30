"""Check signed negative density, print exposure and color through the Native RGB16 writer."""

from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import os

import numpy as np


STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
STRIPS = ("neutral", "green", "magenta", "warm mix", "cool mix")


def _wedge():
    # The measured interval is 0.4–2.0 D. Denser input still carries texture.
    density = np.linspace(0.25, 3.75, 225, dtype=np.float32)
    offsets = np.array([
        (0, 0, 0), (-0.12, 0.20, -0.04), (0.12, -0.20, 0.04),
        (0.17, 0.09, -0.18), (-0.12, 0.035, 0.22),
    ], dtype=np.float32)
    transmission = 10 ** -(density[None, :, None] + offsets[:, None, :])
    return density, transmission


def _check_paper(processor, paper, density, source):
    from negpy.features.lab.models import LabConfig
    from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
    from .cli import inspect_tiff
    from .native import native_export_settings
    from .native_headroom import native_headroom_engine
    from .tone_study import ICC_SHA256

    base = DEFAULT_WORKSPACE_CONFIG
    config = replace(
        base,
        process=replace(base.process, linear_raw=True, local_floors=(-2.0,) * 3, local_ceils=(-0.4,) * 3),
        exposure=replace(base.exposure, paper_profile=paper, auto_exposure=False, auto_normalize_contrast=False,
                         density=0.85, grade=125.0, cast_removal_strength=0.0),
        # Isolate print color from local denoising and sharpening.
        lab=LabConfig(sharpen=0, chroma_denoise=0, skin_protection=0),
        export=native_export_settings(base),
    )

    def render(strength=None, ev=0):
        adapter = (nullcontext() if strength is None else
                   native_headroom_engine(processor, strength=strength, print_ev=ev))
        with adapter:
            buffer, _ = processor.run_pipeline(
                source, config, "native-print-wedge", render_size_ref=source.shape[1],
                prefer_gpu=False, cache_stages=False, wants_uv_grid=False, skip_flatfield=True,
            )
            payload, status = processor.encode_export(buffer, config.export, WORKING_COLOR_SPACE)
        if payload is None:
            raise ValueError(f"{paper}: RGB16 encode failed: {status}")
        codes, profile = inspect_tiff(payload)
        profile_hash = hashlib.sha256(profile).hexdigest()
        if codes.shape != source.shape or profile_hash != ICC_SHA256:
            raise ValueError(f"{paper}: unexpected print dimensions {codes.shape} or profile {profile_hash}")
        return codes

    stock = render()
    green, magenta = stock[1:3, np.argmin(np.abs(density - 1.65))]
    if green[1] <= max(green[0], green[2]) or magenta[1] >= min(magenta[0], magenta[2]):
        raise ValueError(f"{paper}: missing green/magenta controls in stock print {green}, {magenta}")
    rows = []
    full_strength = []
    for ev in (0.0, -0.5):
        prints = {s: render(s, ev) for s in STRENGTHS}
        if ev == 0 and not np.array_equal(prints[0], stock):
            raise ValueError(f"{paper}: {np.count_nonzero(prints[0] != stock)} zero-strength RGB16 codes differ from NegPy")
        measurements, middle, span = _check_sweep(paper, ev, density, stock, prints)
        rows.extend(measurements)
        full_strength.append((middle, span))

    # Besides its improvement on EV alone, stacking must also improve on recovery alone.
    (plain_middle, plain_span), (darker_middle, darker_span) = full_strength
    if not ((darker_middle < plain_middle) & (darker_span > plain_span)).all():
        raise ValueError(f"{paper}: stacked -0.5 EV median change {darker_middle - plain_middle}, "
                         f"shoulder span change {darker_span - plain_span}")
    return rows


def _check_sweep(paper, ev, density, stock, prints):
    from .positive_float import LUMA
    from .tone_study import GAMMA

    stock_linear = (stock.astype(np.float64) / 65535) ** GAMMA
    shoulder = (density >= 2.5) & (density <= 3.0)
    dense = (density >= 3.0) & (density <= 3.5)
    baseline = prints[0]
    baseline_y = ((baseline.astype(np.float64) / 65535) ** GAMMA) @ LUMA
    midtones = (baseline_y > 0.12) & (baseline_y < 0.25)
    if not midtones.any(axis=1).all():
        raise ValueError(f"{paper}, {ev} EV: missing midtones, counts {midtones.sum(axis=1)}")

    previous_middle = np.median(baseline_y[:, shoulder], axis=1)
    previous_span = np.ptp(baseline_y[:, shoulder], axis=1)
    rows = []
    for strength, codes in prints.items():
        label = f"{paper}, {ev:+.1f} EV, {strength:.0%}"
        linear = (codes.astype(np.float64) / 65535) ** GAMMA
        y = linear @ LUMA
        # Near black, one RGB16 code can disproportionately change a channel ratio.
        color_sample = (stock.min(axis=-1) > 4096) & (codes.min(axis=-1) > 4096)
        if not color_sample.any(axis=1).all():
            raise ValueError(f"{label}: comparable color samples per strip {color_sample.sum(axis=1)}")
        actual, reference = linear[color_sample], stock_linear[color_sample]
        error = float(np.max(np.abs(actual / actual.sum(axis=1, keepdims=True)
                                    - reference / reference.sum(axis=1, keepdims=True))))
        if not np.isfinite(error) or error > 2e-4:
            raise ValueError(f"{label}: maximum linear RGB-ratio change {error:.6g} exceeds 0.0002")

        middle = np.median(y[:, shoulder], axis=1)
        span = np.ptp(y[:, shoulder], axis=1)
        if strength and not ((middle < previous_middle) & (span > previous_span)).all():
            raise ValueError(f"{label}: expected lower shoulder and more separation per strip; "
                             f"median change {middle - previous_middle}, span change {span - previous_span}")
        if not np.array_equal(codes[midtones], baseline[midtones]):
            changed = np.count_nonzero(codes[midtones] != baseline[midtones])
            raise ValueError(f"{label}: {changed} changed midtone codes")
        previous_middle, previous_span = middle, span

        resolved = [len(np.unique(strip, axis=0)) for strip in codes[:, dense]]
        if strength == 1:
            steps = int(dense.sum())
            minimum_step = np.min(np.diff(y[:, dense], axis=1), axis=1)
            for i, name in enumerate(STRIPS):
                stock_levels = len(np.unique(baseline[i, dense], axis=0))
                # Stocks resolve different numbers of steps on their own. Keep those,
                # and separate at least half the ones that merged on this stock.
                required = stock_levels + (steps - stock_levels) / 2
                if resolved[i] < required or minimum_step[i] < -1 / 65535:
                    raise ValueError(f"{label}: {name} dense wedge {stock_levels} -> {resolved[i]} of {steps} "
                                     f"levels, minimum luminance step {minimum_step[i]:.6g}")
        rows.append(dict(ev=ev, strength=strength, max_rgb_ratio_change=error,
                         dense_levels=resolved, minimum_shoulder_span=float(span.min())))
    return rows, previous_middle, previous_span


def run_check():
    """Return measured output for each stock, or raise on the first print regression."""
    from negpy.services.rendering.image_processor import ImageProcessor

    density, source = _wedge()
    processor = ImageProcessor(use_gpu=False)
    try:
        return {"strips": list(STRIPS), "density_steps": len(density),
                "papers": {paper: _check_paper(processor, paper, density, source)
                           for paper in ("neutral", "kodak_2383", "kodak_2393")}}
    finally:
        processor.cleanup()
        processor.destroy_all()


if __name__ == "__main__":
    # The standalone release probe has no user library or paper overrides.
    os.environ["NEGPY_USER_DIR"] = os.devnull
    print(json.dumps(run_check(), allow_nan=False))
