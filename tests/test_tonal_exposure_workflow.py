"""Follow tonal exposure through complete prints, saved edits and interactive views."""

from copy import deepcopy

import numpy as np
import pytest

from pure_rgb.common_positive import apply_common_positive, checked_common_positive_controls, finishing_positive_controls
from pure_rgb.draft_preview import DraftPreview, _anchor_recipe, _controls
from pure_rgb.native import sha256
from pure_rgb.preview_data import verified_pixels
from pure_rgb.tonal_exposure import apply_tonal_exposure_codes
from pure_rgb.workflow_advanced import apply_advanced
from pure_rgb.workflow_render import render
from pure_rgb.workflow_ui_model import common_positive_controls
from pure_rgb.workspace import checked_recipe

pytest_plugins = ("headroom_preview_fixtures",)


def test_advanced_edits_and_pre_ev_documents_preserve_compatible_values(generated_triplet):
    recipe, _ = generated_triplet
    old = dict(version=1, enabled=True, highlight=12., shadow=0., tone=7.)
    assert checked_common_positive_controls({**old, "shadow_ev": 0, "midtone_ev": 0., "highlight_ev": 0.}) == old
    legacy_codes = np.arange(12, dtype=np.uint16).reshape(2, 2, 3) * 4500
    affects = common_positive_controls(12., 0., 7., midtone_ev=-.65)
    fallback = apply_common_positive(legacy_codes, affects)
    np.testing.assert_array_equal(fallback, apply_common_positive(apply_tonal_exposure_codes(legacy_codes, midtone_ev=-.65), old))
    edited = checked_recipe({**recipe, "common_positive_controls": affects})
    assert finishing_positive_controls(edited, "native") == old
    assert finishing_positive_controls(edited, "flex-endpoint") == affects
    changed = apply_advanced(edited, "native", False, {"common_positive": {"tone": -15}})
    assert changed["common_positive_controls"]["midtone_ev"] == -.65
    assert changed["common_positive_controls"]["tone"] == -15
    assert _anchor_recipe(edited, "native") != _anchor_recipe(recipe, "native")
    assert _anchor_recipe(edited, "flex-endpoint") == _anchor_recipe(recipe, "flex-endpoint")
    for invalid in (True, "1", 2.01, -2.01):
        with pytest.raises(ValueError):
            checked_common_positive_controls({**old, "shadow_ev": invalid})


@pytest.mark.parametrize(("mode", "research"), [
    ("native", False), ("cool-shared-rgb", False), ("flex-endpoint", False),
    pytest.param("cool-shared-rgb", True, id="nikon-cms"), pytest.param("flex-endpoint", True, id="flex-research"),
])
def test_previews_and_full_rgb16_tiffs_use_the_same_tonal_stage(mode, research, generated_triplet, tmp_path):
    base, inputs = generated_triplet
    if research:
        from pure_rgb.workflow_ui_model import flex_controls, nikon_controls
        if mode == "cool-shared-rgb":
            from pure_rgb.nikon_research_workflow import checked_nikon_resources
            from pure_rgb.nikon_resource_probe import DEFAULT_VENDOR

            if not (DEFAULT_VENDOR / "assets" / "nikon_cml4").is_dir():
                pytest.skip("Requires installed Nikon CMS resources")
            checked_nikon_resources()
            base = {**base, "nikon_research_controls": nikon_controls()}
        else:
            installed = flex_controls()
            if installed is None:
                pytest.skip("Requires installed Flex research resources")
            base = {**base, "flex_research_controls": installed}
    base = checked_recipe({**base, "cool_tone": "conservative", "native_controls":
                          {"version": 1, "values": {"lab.chroma_denoise": 0., "lab.sharpen": 0.}}})
    controls = common_positive_controls(shadow_ev=.45, midtone_ev=.3, highlight_ev=-.6)
    edited = checked_recipe({**base, "common_positive_controls": controls})

    def print_tiff(name, recipe):
        return render(dict(recipe=recipe, inputs=inputs, only_mode=mode, directory=str(tmp_path / name)))

    saved, adjusted = print_tiff("base", base), print_tiff("adjusted", edited)
    original, icc = verified_pixels(saved["results"][mode])
    expected, profile = verified_pixels(adjusted["results"][mode])
    assert profile == icc and expected.dtype == np.uint16 and not np.array_equal(original, expected)
    if mode == "native":
        assert adjusted["results"][mode]["native_tonal_exposure"]["domain"] == "pre-paper-negative-density"
    else:
        np.testing.assert_array_equal(expected, apply_common_positive(original, controls))
    path = tmp_path / "base/manifest.json"
    preview = DraftPreview(path, sha256(path), tmp_path / "draft")
    try:
        request = dict(mode=mode, draft_recipe=edited, controls=_controls(edited, mode), full_resolution=True)
        if mode == "native":
            for view in (dict(interactive_edge=384), dict(fit_edge=1400, release_priority=True)):
                fit, _, fit_icc = preview.render({**request, **view, "tone_edit": True, "full_resolution": False})
                assert fit_icc == icc
                np.testing.assert_array_equal(fit, expected[::preview.sample_step, ::preview.sample_step])
        full, _, full_icc = preview.render(request)
        assert full_icc == icc
        np.testing.assert_array_equal(full, expected)
        h, w = expected.shape[:2]
        region = dict(x=37, y=7, width=731, height=64, output_size=[w, h], sample_step=1)
        tile, _, tile_icc = preview.render({**request, "full_resolution": False, "viewport": region})
        assert tile_icc == icc
        np.testing.assert_array_equal(tile, expected[7:71, 37:768])
        # Changing settings again must invalidate a previously retained Native print.
        neutral = deepcopy(request)
        neutral.update(draft_recipe=base, controls=_controls(base, mode))
        restored, _, _ = preview.render(neutral)
        np.testing.assert_array_equal(restored, original)
    finally:
        preview.close()
    # Reopening an already adjusted TIFF and setting the bands to zero must
    # recover its source, including for engines whose adjustments were baked.
    edited_path = tmp_path / "adjusted/manifest.json"
    reopened = DraftPreview(edited_path, sha256(edited_path), tmp_path / "reopened")
    try:
        restored, _, restored_icc = reopened.render(neutral)
        assert restored_icc == icc
        np.testing.assert_array_equal(restored, original)
    finally:
        reopened.close()
