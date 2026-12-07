"""A neutral saved Native output is an exact base for a final positive exposure."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from pure_rgb.draft_preview import _controls
from pure_rgb.live_worker import Session
from pure_rgb.native import sha256
from pure_rgb.output_orientation_cache import saved_exposure_preview
from pure_rgb.preview_data import verified_pixels
from pure_rgb.workflow_render import render
from pure_rgb.workspace import checked_recipe

pytest_plugins = ("headroom_preview_fixtures",)


@pytest.mark.parametrize("ev,flip", [(0.4, False), (-0.7, True)])
def test_saved_exposure_matches_independent_full_render_and_validates_file(generated_triplet, tmp_path, ev, flip):
    base, inputs = generated_triplet
    recipe = checked_recipe({**base, "crop": True, "output_roi": [2, 1, 1513, 91],
                             "output_orientation": dict(version=1, quarter_turns=0, flip_horizontal=False,
                                                        flip_vertical=flip)})
    changed = {**recipe, "exposure_ev": ev}
    roots = []
    for index, settings in enumerate((recipe, changed)):
        target = tmp_path / f"saved-{index}"
        render(dict(inputs=inputs, recipe=settings, directory=str(target), only_mode="native"))
        roots.append(target / "manifest.json")
    frozen, oracle = [json.loads(path.read_text()) for path in roots]
    saved, icc = verified_pixels(frozen["results"]["native"])
    expected, expected_icc = verified_pixels(oracle["results"]["native"])
    assert icc == expected_icc
    owner = Session(roots[0], sha256(roots[0]), tmp_path / "worker")
    current, reference, actual_icc = owner.render(dict(controls=_controls(changed, "native"), mode="native",
                                                      full_resolution=False))
    step = owner.sample_step
    np.testing.assert_array_equal(current, expected[::step, ::step])
    np.testing.assert_array_equal(reference, saved[::step, ::step])
    assert actual_icc == icc and owner.processor is None
    assert saved_exposure_preview(owner, {**changed, "paper": "other"}, "native") is None
    assert saved_exposure_preview(owner, {**changed, "post_controls": {"native": {"values": {"x": 1}}}}, "native") is None
    assert saved_exposure_preview(owner, changed, "flex-endpoint") is None
    assert saved_exposure_preview(owner, {**changed, "native_controls": {"values": {"exposure.print_ev": 0.4}}}, "native") is None
    if flip:
        assert saved_exposure_preview(owner, {**changed, "output_orientation": None}, "native") is None
    original = deepcopy(owner.recipe)
    owner.recipe["exposure_ev"] = 0.1
    assert saved_exposure_preview(owner, changed, "native") is None
    owner.recipe = original
    Path(frozen["results"]["native"]["path"]).write_bytes(b"modified")
    with pytest.raises(ValueError):
        owner.render(dict(controls=_controls(changed, "native"), mode="native", full_resolution=False))
