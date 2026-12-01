"""Masked density measurement preserves the Native shoulder across display and export."""

import numpy as np
import pytest

from pure_rgb import native_lab_scheduling, workflow_render
from pure_rgb.draft_preview import DraftPreview
from pure_rgb.film_profiles import generic_film
from pure_rgb.native import sha256
from pure_rgb.native_headroom import HEADROOM_CONTROL, HEADROOM_STRENGTH
from pure_rgb.output_orientation import change_orientation
from pure_rgb.preview_data import verified_pixels
from pure_rgb.professional_controls import PRINT_EXPOSURE_EV
from pure_rgb.workspace import checked_recipe
from pure_rgb.workflow_ui_model import metering_document

pytest_plugins = ("headroom_preview_fixtures",)


def test_masked_headroom_preview_matches_cropped_oriented_tiff(
    generated_triplet, tmp_path, monkeypatch
):
    base, inputs = generated_triplet
    edits = {
        "exposure.grade": 85.0,
        "exposure.density": 0.40,
        "process.white_point_offset": 0.045,
    }
    draft = change_orientation(
        {
            **base,
            "roi": [187, 22, 670, 74],
            "crop": True,
            "output_roi": [114, 16, 920, 85],
        },
        "right",
    )
    draft.update(
        measurement_method="smart_zonal",
        smart_metering=dict(
            version=1, metering=metering_document(excluded_rois=[[240, 25, 318, 51]])
        ),
    )
    draft["native_film"] = {**generic_film(), "strength": 0.26}
    ordinary = checked_recipe(
        {**draft, "native_controls": {"version": 1, "values": edits}}
    )
    legacy_headroom = checked_recipe(
        {
            **draft,
            "native_controls": {
                "version": 1,
                "values": {**edits, HEADROOM_CONTROL: True},
            },
            "highlight_controls": {
                "version": 1,
                "reference_roi": [250, 23, 550, 69],
                "controls": {"strength": 1.0},
                "reference_density_offset": 0.45,
            },
        }
    )

    def with_strength(strength, ev=0.0):
        values = {**edits, HEADROOM_STRENGTH: strength}
        if ev:
            values[PRINT_EXPOSURE_EV] = ev
        return checked_recipe(
            {**legacy_headroom, "native_controls": {"version": 1, "values": values}}
        )

    def render(recipe, name):
        result = workflow_render.render(
            {
                "recipe": recipe,
                "inputs": inputs,
                "only_mode": "native",
                "directory": str(tmp_path / name),
            }
        )
        ev = recipe["native_controls"]["values"].get(PRINT_EXPOSURE_EV)
        if ev is not None:
            assert result["native_print_exposure_processing"] == {
                "policy": "native-print-luminance-v1",
                "ev": ev,
            }
        return verified_pixels(result["results"]["native"])

    no_shoulder, native_icc = render(ordinary, "saved")
    oracle, oracle_icc = render(legacy_headroom, "headroom")
    partial = with_strength(0.45)
    zero = with_strength(0.0)
    restored = with_strength(1.0)
    darker = with_strength(1.0, -0.5)
    partial_pixels, partial_icc = render(partial, "headroom-partial")
    zero_pixels, zero_icc = render(zero, "headroom-zero")
    restored_pixels, restored_icc = render(restored, "headroom-restored")
    darker_pixels, darker_icc = render(darker, "headroom-darker")
    assert oracle.dtype == np.uint16
    assert (
        native_icc
        == oracle_icc
        == partial_icc
        == zero_icc
        == restored_icc
        == darker_icc
    )
    assert np.any(partial_pixels != no_shoulder)
    assert np.any(partial_pixels != oracle)
    np.testing.assert_array_equal(zero_pixels, no_shoulder)
    np.testing.assert_array_equal(restored_pixels, oracle)
    assert np.median(darker_pixels) < np.median(oracle)
    path = tmp_path / "saved/manifest.json"
    viewport = dict(
        x=2,
        y=17,
        width=62,
        height=760,
        output_size=list(oracle.shape[1::-1]),
        sample_step=3,
    )
    expected = oracle[17:777:3, 2:64:3]

    monkeypatch.setattr(native_lab_scheduling, "_MIN_SOURCE_PIXELS", 1)
    monkeypatch.setattr(native_lab_scheduling, "_TILE_PIXELS", 30_000)
    spans = []
    original_span = native_lab_scheduling.span

    def record_span(name, **fields):
        spans.append((name, fields))
        return original_span(name, **fields)

    monkeypatch.setattr(native_lab_scheduling, "span", record_span)
    monkeypatch.setattr(
        workflow_render, "render", lambda *a, **kw: pytest.fail("Full TIFF fallback")
    )
    preview = DraftPreview(path, sha256(path), tmp_path / "live")
    try:
        for index in range(2):
            pixels, _, icc = preview.render(
                dict(
                    mode="native",
                    controls={},
                    draft_recipe=legacy_headroom,
                    viewport=viewport,
                )
            )
            receipt = preview.density_preview.last_receipt
            assert icc == oracle_icc
            np.testing.assert_array_equal(pixels, expected)
            assert receipt["measurement_cache_hit"] is bool(index)
            assert (
                receipt["native_headroom"]["luminance_source"]
                == "signed, calibrated density before the NegPy paper curve"
            )
            assert (
                receipt["native_headroom"]["output_domain"]
                == "working-linear SDR before Lab, OETF and integer quantization"
            )
            assert "highlight_reference_roi" not in preview.metering_receipt
        assert [name for name, _ in spans] == ["native_preview_fused_rgb_tiles"]
        assert spans[0][1]["bands"] > 1
        for recipe, full_pixels in (
            (partial, partial_pixels),
            (zero, zero_pixels),
            (darker, darker_pixels),
            (restored, oracle),
        ):
            pixels, _, icc = preview.render(
                dict(
                    mode="native",
                    controls={},
                    draft_recipe=recipe,
                    viewport=viewport,
                )
            )
            receipt = preview.density_preview.last_receipt
            ev = recipe["native_controls"]["values"].get(PRINT_EXPOSURE_EV)
            expected_print = (
                {"policy": "native-print-luminance-v1", "ev": ev} if ev else None
            )
            assert receipt.get("native_print_exposure") == expected_print
            assert icc == oracle_icc
            np.testing.assert_array_equal(pixels, full_pixels[17:777:3, 2:64:3])
            assert (
                receipt["measurement_cache_hit"] and receipt["measurement_calls"] == 1
            )
            assert receipt["source_prepare_calls"] == 1
            assert "highlight_reference_roi" not in preview.metering_receipt
    finally:
        preview.close()
