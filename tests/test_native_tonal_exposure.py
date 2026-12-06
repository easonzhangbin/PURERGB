"""A Native tonal edit must retain signed densities that printed at the same RGB16 code."""

from contextlib import nullcontext
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

import pure_rgb  # Configure the pinned NegPy import path.
from negpy.features.lab.models import LabConfig
from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.services.rendering.image_processor import ImageProcessor

from pure_rgb.cli import inspect_tiff
from pure_rgb.native import native_export_settings
from pure_rgb.native_headroom import native_headroom_engine, native_tonal_evs
from pure_rgb.native_headroom_check import _wedge
from pure_rgb.positive_float import LUMA
from pure_rgb.tone_study import GAMMA
from pure_rgb.tonal_exposure import apply_tonal_exposure_codes


@pytest.fixture(scope="module")
def render():
    processor = ImageProcessor(use_gpu=False)
    _, source = _wedge()
    base = DEFAULT_WORKSPACE_CONFIG
    config = replace(
        base,
        process=replace(base.process, linear_raw=True, local_floors=(-2.,) * 3, local_ceils=(-.4,) * 3),
        exposure=replace(base.exposure, auto_exposure=False, auto_normalize_contrast=False,
                         density=.85, grade=125., cast_removal_strength=0.),
        lab=LabConfig(sharpen=0, chroma_denoise=0, skin_protection=0),
        export=native_export_settings(base),
    )

    def run(paper, evs=None, strength=0., print_ev=0.):
        adjusted = replace(config, exposure=replace(config.exposure, paper_profile=paper))
        adapter = (nullcontext() if evs is None else
                   native_headroom_engine(processor, strength=strength, tonal_evs=evs, print_ev=print_ev))
        with adapter as engine:
            frame, _ = processor.run_pipeline(
                source, adjusted, "tonal-source-wedge", render_size_ref=source.shape[1],
                prefer_gpu=False, cache_stages=False, wants_uv_grid=False, skip_flatfield=True,
            )
            payload, _ = processor.encode_export(frame, config.export, WORKING_COLOR_SPACE)
            if evs and any(evs):
                assert engine.receipt["tonal_exposure"]["ev"] == list(evs)
        return inspect_tiff(payload)[0]

    try:
        yield run
    finally:
        processor.cleanup()
        processor.destroy_all()


@pytest.mark.parametrize("paper", ["neutral", "kodak_2383", "kodak_2393"])
def test_highlight_ev_splits_equal_white_pairs_in_the_native_paper_output(render, paper):
    stock = render(paper)
    np.testing.assert_array_equal(stock, render(paper, (0, 0, 0)))
    recovered = render(paper, (0, 0, -.5))
    stock_linear = (stock / 65535) ** GAMMA
    original_y = stock_linear @ LUMA
    pairs = np.all(stock[0, 1:] == stock[0, :-1], axis=-1) & (original_y[0, :-1] > .85)
    assert pairs.sum() >= 30
    post = apply_tonal_exposure_codes(stock, highlight_ev=-.5)
    np.testing.assert_array_equal(post[0, 1:][pairs], post[0, :-1][pairs])
    linear = (recovered / 65535) ** GAMMA
    y = linear @ LUMA
    assert np.count_nonzero(np.diff(y[0])[pairs] > 1e-8) >= 20
    assert np.all(np.diff(y[0]) >= -1e-6)
    midgrey = (original_y[0] > .14) & (original_y[0] < .20)
    assert np.any(midgrey)
    np.testing.assert_array_equal(recovered[0, midgrey], stock[0, midgrey])
    # Every measurable baseline colour retains its RGB ratio through TIFF encoding.
    good = (stock.min(axis=-1) > 4096) & (recovered.min(axis=-1) > 4096)
    before, after = stock_linear[good], linear[good]
    np.testing.assert_allclose(before / before.sum(axis=-1, keepdims=True),
                               after / after.sum(axis=-1, keepdims=True), rtol=0, atol=2e-4)


@pytest.mark.parametrize("evs", product([-2., 0., 2.], repeat=3))
def test_opposing_tonal_adjustments_do_not_reverse_the_neutral_wedge(render, evs):
    codes = render("neutral", evs)
    y = ((codes[0] / 65535) ** GAMMA) @ LUMA
    assert np.all(np.diff(y) >= -1/65535)


def test_source_tonal_ev_stacks_with_headroom_and_print_ev(render):
    plain = render("neutral", (0, 0, 0), strength=.5, print_ev=-.25)
    shifted = render("neutral", (0, 0, -.5), strength=.5, print_ev=-.25)
    assert shifted[0, -32:-12].mean() < plain[0, -32:-12].mean()


def test_only_current_calibration_can_reuse_a_saved_tonal_print():
    from pure_rgb.native_headroom import native_tonal_receipt, saved_tonal_exposure_current

    manifest = {"recipe": {"measurement_method": "negpy", "common_positive_controls": {"shadow_ev": .5}}}
    assert not saved_tonal_exposure_current(manifest)
    receipt = native_tonal_receipt((.5, 0., 0.))
    manifest["results"] = {"native": {"native_tonal_exposure": receipt}}
    assert saved_tonal_exposure_current(manifest)
    for version in (1, 2):
        receipt["policy"] = f"native-signed-negative-tonal-ev-v{version}"
        assert not saved_tonal_exposure_current(manifest)
    assert saved_tonal_exposure_current({"recipe": {"measurement_method": "negpy"}})


def test_recipe_routes_source_edits_or_preserves_a_single_post_paper_fallback():
    edit = dict(version=1, enabled=True, shadow_ev=.4, highlight_ev=-.5)
    recipe = dict(measurement_method="negpy", common_positive_controls=edit)
    for method in ("negpy", "smart_zonal", "zonal"):
        assert native_tonal_evs({**recipe, "measurement_method": method}) == (.4, 0., -.5)
    for unsupported in (dict(source_mode="bw-single-v1"), dict(highlight_controls=dict(enabled=True)),
                        dict(native_spatial_controls={"local_masks": [{}]}),
                        dict(native_controls={"values": {"exposure.diffusion": .2}}),
                        dict(common_positive_controls={"enabled": False, "highlight_ev": -.5})):
        assert native_tonal_evs({**recipe, **unsupported}) is None


@pytest.mark.parametrize("paper", ["neutral", "kodak_2383", "kodak_2393"])
def test_a_half_stop_on_the_paper_toe_keeps_a_half_stop_output_response(render, paper):
    stock = render(paper)
    result = render(paper, (.5, 0, 0))
    before = ((stock / 65535) ** GAMMA) @ LUMA
    after = ((result / 65535) ** GAMMA) @ LUMA
    # The dark 1–2% part of the neutral wedge lies inside the shadow core.
    dark = (before[0] > .01) & (before[0] < .02)
    assert dark.sum() >= 2
    measured = np.log2(after[0, dark] / before[0, dark])
    assert .39 < np.median(measured) <= .505
    # A coloured toe may be steeper than the neutral calibration but must
    # never amplify +0.5 EV into the 1–2 EV jump found in the real RAW sweep.
    valid = before > .001
    assert np.log2(after[valid] / before[valid]).max() < .502


@pytest.mark.parametrize("paper", ["neutral", "kodak_2383", "kodak_2393"])
@pytest.mark.parametrize("high_ev", [-2., -.5, .75])
def test_midtone_reference_includes_other_edits_and_actual_print_exposure(render, paper, high_ev):
    baseline = render(paper, (-.5, .35, 0), print_ev=.9)
    edited = render(paper, (-.5, .35, high_ev), print_ev=.9)
    before = (baseline / 65535) ** GAMMA
    after = (edited / 65535) ** GAMMA
    y = before @ LUMA
    out = after @ LUMA
    # Sample every coloured row as well as the neutral wedge. Exclude the
    # few code values at the boundary where TIFF rounding could switch bands.
    protected = (y < .49 * y[0].max())
    assert protected.sum() > 100
    np.testing.assert_array_equal(edited[protected], baseline[protected])
    assert np.all(np.diff(out[0]) >= -1 / 65535)
    bright = y > .85 * y[0].max()
    drift = out[bright] - y[bright]
    if high_ev < 0:
        assert drift.min() < -.005
        assert drift.max() <= 1 / 65535
    else:
        assert drift.max() > .001
        assert drift.min() >= -1 / 65535
    defined = (baseline.min(axis=-1) > 4096) & (edited.min(axis=-1) > 4096)
    a, b = before[defined], after[defined]
    np.testing.assert_allclose(a / a.sum(axis=-1, keepdims=True), b / b.sum(axis=-1, keepdims=True), atol=2e-4)


def test_local_and_global_shoulders_share_the_same_protected_middle_and_endpoints():
    from negpy.domain.interfaces import PipelineContext
    from negpy.features.exposure.normalization import LogNegativeBounds
    from pure_rgb.native_headroom import NativeHeadroom

    signed = np.linspace(1.1, -.7, 1024, dtype=np.float32)
    inputs = np.broadcast_to(signed[None, :, None], (3, 1024, 3)).copy()
    ctx = PipelineContext(original_size=inputs.shape[:2], scale_factor=1,
                          metrics={"final_bounds": LogNegativeBounds((-2.5,) * 3, (-.4,) * 3)})

    def paper(pixels, _context):
        gray = np.minimum(np.exp(-5 * pixels[..., 0]), 1)
        return gray[..., None] * np.array((.9, 1, .95), np.float32)

    original = paper(inputs, ctx)
    full = NativeHeadroom().render(inputs, ctx, paper)
    matte = np.broadcast_to(np.array([0, 128, 255], np.uint8)[:, None], inputs.shape[:2])
    both = NativeHeadroom(.8, base_strength=.25).render(inputs, ctx, paper, matte)
    strength = .25 + (.75 * .8) * matte.astype(np.float32) / 255
    np.testing.assert_allclose(both, original + (full-original) * strength[..., None], atol=2e-7, rtol=0)
    y = original @ LUMA
    protected = y <= .5 * y.max()
    np.testing.assert_array_equal(both[protected], original[protected])
    assert np.all(np.diff((both @ LUMA)[0]) >= -1e-7)
    plateau = y[0] == y.max()
    assert np.ptp((both @ LUMA)[-1, plateau]) > .01


def test_only_affected_native_prints_require_current_shoulder_policy():
    from pure_rgb.native_headroom import HEADROOM_STRENGTH, NATIVE_HEADROOM_POLICY, saved_native_headroom_current

    original = dict(measurement_method="negpy")
    assert saved_native_headroom_current({"recipe": original})
    def manifest(strength, result):
        recipe = {**original, "native_controls": {"values": {HEADROOM_STRENGTH: strength}}}
        return {"recipe": recipe, "results": {"native": result}}
    assert saved_native_headroom_current(manifest(0., {}))
    assert not saved_native_headroom_current(manifest(.8, {}))
    assert not saved_native_headroom_current(manifest(.8, {"native_headroom_processing": {"policy": "native-negative-density-luminance-v1"}}))
    assert saved_native_headroom_current(manifest(.8, {"native_headroom_policy": NATIVE_HEADROOM_POLICY}))
    assert saved_native_headroom_current(manifest(.8, {"native_headroom_processing": {"policy": NATIVE_HEADROOM_POLICY}}))


def test_tonal_curve_cache_tracks_paper_response_and_reuses_drag_reference():
    from pure_rgb.native_headroom import NativeHeadroom, _tonal_density_offsets

    levels = np.linspace(-2., 2., 4097, dtype=np.float32)
    linear = np.linspace(.01, 1., levels.size, dtype=np.float32)
    ranges = np.ones(3, dtype=np.float32)

    def curves(paper, high_ev):
        renderer = NativeHeadroom(tonal_evs=(.35, .1, high_ev))
        renderer.receipt = {}
        renderer._calibrate_tones(levels, paper, ranges)
        return renderer.base_tonal_offsets, renderer.tonal_curve[1]

    baseline, high = curves(linear, -.5)
    hits = _tonal_density_offsets.cache_info().hits
    same_baseline, new_high = curves(linear.copy(), -.75)
    assert _tonal_density_offsets.cache_info().hits > hits
    np.testing.assert_array_equal(same_baseline, baseline)
    assert np.any(high != new_high)
    # Same size, endpoints and controls, with a different paper slope.
    new_base, changed = curves(linear ** 2, -.5)
    assert np.any(new_base != baseline)
    assert np.any(changed != high)
    _tonal_density_offsets.cache_clear()
    cold_base, cold = curves(linear ** 2, -.5)
    np.testing.assert_array_equal(new_base, cold_base)
    np.testing.assert_array_equal(changed, cold)
