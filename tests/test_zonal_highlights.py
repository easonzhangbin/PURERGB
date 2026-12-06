import json

import numpy as np
import pytest

from pure_rgb.metering_masks import build_metering_mask
from pure_rgb.zonal_highlights import highlight_evidence, legacy_highlight_evidence


def test_highlight_contours_follow_neutral_folds_and_holes():
    # Negative transmission: the sunny folds have low transmission in all three channels.
    image = np.full((120, 180, 3), 0.45, np.float32)
    image[33:49, 31:146] = 0.075
    image[48:90, 71:93] = 0.12
    image[75:80, 45:80] = 0.08
    image[57:79, 125:145, 0] = 0.001  # single-channel color
    image[15, 80] = 0.001  # isolated noise
    image[18:23, 97:105] = 0  # below the RAW floor
    image[26:31, 36:49] = 1  # transparent hole
    roi = [25, 11, 167, 110]
    support = np.ones((99, 142), bool)
    support[38 - 11 : 43 - 11, 60 - 25 : 74 - 25] = False
    result = highlight_evidence(
        image, roi, [-1] * 3, [0] * 3, support=support, rejected=[[100, 38, 110, 42]]
    )
    selection = build_metering_mask(
        image.shape, roi, include=[r["shape"] for r in result["regions"]]
    )
    mask = selection.mask
    assert result["highlight_count"] == result["mapped_count"] == mask.sum()
    assert (
        result["outside_dense_count"] == (mask & (image[11:110, 25:167, 1] < 0.1)).sum()
    )
    assert mask[35 - 11, 32 - 25] and mask[66 - 11, 82 - 25]
    assert not mask[39 - 11, 62 - 25] and not mask[40 - 11, 105 - 25]
    assert not mask[20 - 11, 102 - 25] and not mask[15 - 11, 80 - 25]
    assert not mask[59 - 11, 129 - 25] and not mask[28 - 11, 38 - 25]
    assert not (mask & ~support).any()


def test_coarse_highlight_shapes_respect_a_one_pixel_exclusion():
    source = np.full((768, 1152, 3), 0.4, np.float32)
    source[201:447, 201:750] = 0.06
    roi = [15, 12, 1113, 748]
    support = np.ones((736, 1098), bool)
    support[227 - 12 : 365 - 12, 312 - 15] = False
    report = highlight_evidence(source, roi, [-1] * 3, [0] * 3, support=support)
    selection = build_metering_mask(
        source.shape, roi, include=[r["shape"] for r in report["regions"]]
    )
    assert report["sample_step"] > 1
    assert not (selection.mask & ~support).any()
    assert selection.mask[267 - 12, 307 - 15]
    assert selection.mask[267 - 12, 319 - 15]


def test_legacy_window_uses_actual_leaf_rejections():
    source = np.full((95, 130, 3), 0.08, np.float32)
    roi = [10, 5, 116, 92]
    box = [31, 37, 60, 59]
    window = dict(
        log_dense=[-1] * 3,
        log_thin=[0] * 3,
        metadata=dict(
            zonal_metering=dict(
                requested_roi=roi,
                leaf_records=[dict(source_xyxy=box, excluded_intersection=True)],
            )
        ),
    )
    result = legacy_highlight_evidence(source, window)
    selection = build_metering_mask(
        source.shape, roi, include=[r["shape"] for r in result["regions"]]
    )
    assert not selection.mask[37 - 5 : 59 - 5, 31 - 10 : 60 - 10].any()
    assert selection.mask[36 - 5, 32 - 10]


pytest_plugins = ("headroom_preview_fixtures",)


@pytest.mark.parametrize("smart", (False, True))
@pytest.mark.parametrize("legacy_evidence", (False, True), ids=("no-evidence", "build79-rectangles"))
def test_old_saved_film_gains_highlight_receipt_on_review_without_a_new_render(
    smart, legacy_evidence, generated_triplet, tmp_path, monkeypatch
):
    from pure_rgb.draft_preview import DraftPreview, _controls
    from pure_rgb.native import sha256
    from pure_rgb.preview_data import verified_pixels
    from pure_rgb.smart_metering_report import _digest
    from pure_rgb.workflow_render import render
    from pure_rgb.workflow_ui_model import (
        metering_document,
        smart_meter_document,
        spatial_document,
    )
    from pure_rgb.workspace import checked_recipe

    base, inputs = generated_triplet
    mode = "smart_zonal" if smart else "zonal"
    meter = metering_document()
    name = "smart_metering" if smart else "native_spatial_controls"
    doc = (
        smart_meter_document(meter, "off", [])
        if smart
        else spatial_document(meter, "off")
    )
    recipe = checked_recipe({
        **base, "measurement_method": mode, name: doc,
        "output_orientation": dict(version=1, quarter_turns=1, flip_horizontal=True, flip_vertical=False),
    })
    directory = tmp_path / "saved"
    manifest = render(
        dict(inputs=inputs, recipe=recipe, directory=str(directory), only_mode="native")
    )
    processing = manifest[
        "smart_density_processing" if smart else "native_spatial_processing"
    ]
    expected = processing.pop("highlight_evidence")
    assert expected["regions"]
    if legacy_evidence:
        processing["highlight_evidence"] = {k: v for k, v in expected.items() if k != "matte"}
    if smart:
        processing["sha256"] = _digest(
            {k: v for k, v in processing.items() if k != "sha256"}
        )
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    preview = DraftPreview(path, sha256(path), tmp_path / "draft")
    crop = checked_recipe({**recipe, "crop": True, "output_roi": [128, 12, 1100, 80]})
    request = dict(
        mode="native",
        full_resolution=False,
        draft_recipe=crop,
        controls=_controls(crop, "native"),
    )
    monkeypatch.setattr(
        "pure_rgb.workflow_render.render",
        lambda *_a, **_kw: pytest.fail("Unnecessary full render"),
    )
    try:
        ordinary, _, icc = preview.render(request)
        assert "highlight_evidence" not in preview.metering_receipt
        with monkeypatch.context() as guards:
            for function in (
                "pure_rgb.density_preview_v44.DensityPreviewCache.try_render",
                "pure_rgb.native_original_preview.try_original_density_screen",
            ):
                guards.setattr(function, lambda *_a, **_kw: pytest.fail("Unexpected density/print render"))
            unchanged = {**request, "controls": _controls(recipe, "native"), "draft_recipe": recipe,
                         "review_zonal_highlights": True, "defer_reference": True}
            reopened, _, reopened_icc = preview.render(unchanged)
            saved, saved_icc = verified_pixels(manifest["results"]["native"])
            assert reopened_icc == saved_icc and preview.reference_deferred
            np.testing.assert_array_equal(reopened, saved[::preview.sample_step, ::preview.sample_step])
            assert expected == preview.metering_receipt["highlight_evidence"]
            reviewed, _, reviewed_icc = preview.render({**request, "review_zonal_highlights": True})
        np.testing.assert_array_equal(ordinary, reviewed)
        assert reviewed_icc == icc
        assert expected == preview.metering_receipt["highlight_evidence"]
        monkeypatch.setattr(
            preview.density_preview,
            "prepare_source",
            lambda: pytest.fail("Unnecessary source preparation"),
        )
        preview.render({**request, "review_zonal_highlights": True})
        assert expected == preview.metering_receipt["highlight_evidence"]
    finally:
        preview.close()
