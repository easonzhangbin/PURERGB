"""Smart density masks must agree between a full Native export and viewport replay."""

from copy import deepcopy
import json

import numpy as np
import pytest

from pure_rgb.draft_preview import (
    DraftPreview,
    _controls,
    _replay_setup,
    _saved_measurement_valid,
)
from pure_rgb.live_worker import Session, _checked_preview_request
from pure_rgb.native import sha256
from pure_rgb.preview_data import verified_pixels
from pure_rgb.workflow_crop_saved import _same_metering_source
from pure_rgb.workflow_render import render
from pure_rgb.workflow_ui_model import metering_document
from pure_rgb.workspace import checked_recipe

pytest_plugins = ("headroom_preview_fixtures",)


def test_smart_native_identity_and_mask_changes_in_one_preview(
    generated_triplet, tmp_path, monkeypatch
):
    native, inputs = generated_triplet
    recipes = {"original": native}
    outputs = {}
    for label, boxes in (
        ("empty", []),
        ("left", [[30, 9, 310, 78]]),
        ("right", [[1120, 15, 1450, 84]]),
    ):
        recipes[label] = checked_recipe(
            {
                **native,
                "measurement_method": "smart_zonal",
                "smart_metering": {
                    "version": 1,
                    "metering": metering_document(excluded_rois=boxes),
                },
            }
        )
    for label, recipe in recipes.items():
        manifest = render(
            dict(
                inputs=inputs,
                recipe=recipe,
                directory=str(tmp_path / label),
                only_mode="native",
            )
        )
        outputs[label], icc = verified_pixels(manifest["results"]["native"])
        if label != "original":
            manifest = json.loads((tmp_path / label / "manifest.json").read_text())
            assert _saved_measurement_valid(manifest)
            changed = deepcopy(manifest)
            changed["smart_density_processing"]["sha256"] = "0" * 64
            assert not _saved_measurement_valid(changed)
    assert np.array_equal(outputs["original"], outputs["empty"])
    assert not np.array_equal(outputs["left"], outputs["right"])
    assert not _same_metering_source(recipes["left"], recipes["right"])
    controls = _controls(recipes["left"], "native")
    assert controls["smart_metering"] == recipes["left"]["smart_metering"]
    assert _replay_setup(recipes["left"], "native") != _replay_setup(
        recipes["right"], "native"
    )
    path = tmp_path / "left/manifest.json"
    session = Session(path, sha256(path), tmp_path / "frozen")
    try:
        for edit in (controls, {}, {"measurement_method": "smart_zonal"}):
            actual, _, _ = session.render(
                dict(mode="native", controls=edit, full_resolution=True)
            )
            assert np.array_equal(actual, outputs["left"])
        with pytest.raises(ValueError, match="智能分区测量范围已改变"):
            session.render(
                dict(mode="native", controls=_controls(recipes["right"], "native"))
            )
        with pytest.raises(ValueError):
            _checked_preview_request(
                dict(mode="native", controls={"smart_metering": {}})
            )
    finally:
        if session.processor is not None:
            session.processor.cleanup()
            session.processor.destroy_all()
    h, w = outputs["empty"].shape[:2]
    viewport = dict(
        x=3, y=2, width=w - 5, height=h - 4, output_size=[w, h], sample_step=2
    )
    path = tmp_path / "original/manifest.json"
    preview = DraftPreview(path, sha256(path), tmp_path / "draft")
    monkeypatch.setattr(
        "pure_rgb.workflow_render.render",
        lambda *args, **kw: pytest.fail("Unexpected full-frame fallback"),
    )
    try:
        for label in ("left", "right", "empty", "left"):
            pixels, _, actual_icc = preview.render(
                dict(
                    mode="native",
                    controls=_controls(recipes[label], "native"),
                    draft_recipe=recipes[label],
                    viewport=viewport,
                    defer_reference=True,
                )
            )
            assert np.array_equal(pixels, outputs[label][2 : h - 2 : 2, 3 : w - 2 : 2])
            assert actual_icc == icc
            receipt = preview.metering_receipt
            assert receipt["metering"] == recipes[label]["smart_metering"]["metering"]
            assert receipt["provider"] == (
                "negpy-original" if label == "empty" else "smart-masked-native-v1"
            )
        # The display grid changes only the annotation. Reuse the exact masked
        # analysis while returning fresh per-zone statistics for the new grid.
        grid_only = deepcopy(recipes["left"])
        grid_only["smart_metering"]["metering"]["zones"] = [4, 6]
        pixels, _, _ = preview.render(
            dict(
                mode="native",
                controls=_controls(grid_only, "native"),
                draft_recipe=grid_only,
                viewport=viewport,
                defer_reference=True,
            )
        )
        assert np.array_equal(pixels, outputs["left"][2 : h - 2 : 2, 3 : w - 2 : 2])
        assert len(preview.metering_receipt["zones"]) == 24
        assert len(preview.density_preview.smart_measurements) == 2
        assert len(preview.density_preview.smart_reviews) == 4
    finally:
        preview.close()
