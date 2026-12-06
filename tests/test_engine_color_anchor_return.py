"""A fallback print must survive an engine round trip within the same RAW session."""

from pathlib import Path

import numpy as np
import pytest

from pure_rgb import workflow_render
from pure_rgb.draft_preview import DraftPreview, _controls
from pure_rgb.native import sha256
from pure_rgb.workflow_ui_model import metering_document
from pure_rgb.workspace import checked_recipe

pytest_plugins = ("headroom_preview_fixtures",)


@pytest.mark.parametrize("invalidate", [False, True])
def test_return_to_full_grid_color_anchor(generated_triplet, tmp_path, monkeypatch, invalidate):
    base, inputs = generated_triplet
    root = tmp_path / "saved"
    workflow_render.render(dict(inputs=inputs, recipe=base, directory=str(root), only_mode="native"))
    edited = checked_recipe({
        **base, "measurement_method": "smart_zonal",
        "smart_metering": {"version": 1, "metering": metering_document(excluded_rois=[[30, 9, 310, 78]])},
    })
    path = root / "manifest.json"
    preview = DraftPreview(path, sha256(path), tmp_path / "state")
    built = []
    build = preview._build_anchor

    def count(recipe, mode, key):
        build(recipe, mode, key)
        built.append(mode)

    def full(mode):
        return preview.render(dict(mode=mode, draft_recipe=edited, controls=_controls(edited, mode),
                                   full_resolution=True))

    monkeypatch.setattr(preview, "_build_anchor", count)
    try:
        first, _, icc = full("native")
        first_dir = preview.anchor["directory"]
        full("cool-shared-rgb")
        assert built == ["native", "cool-shared-rgb"]
        assert "pixels" not in preview.inactive_anchors["native"]
        if invalidate:
            Path(preview.inactive_anchors["native"]["record"]["path"]).unlink()
        returned, _, returned_icc = full("native")
        assert built.count("native") == (2 if invalidate else 1)
        assert (preview.anchor["directory"] == first_dir) is (not invalidate)
        assert returned_icc == icc
        np.testing.assert_array_equal(returned, first)
    finally:
        preview.close()
    assert not list((tmp_path / "state/draft-analysis").iterdir())
