"""Protect tone order, color, and old completed prints when updating positive curves."""
import numpy as np
import pytest

from pure_rgb.common_positive import CURVE_POLICY, apply_common_positive, saved_positive_curve_current
from pure_rgb.draft_preview import _saved_color_valid
from pure_rgb.positive_float import LUMA
from pure_rgb.tone_study import GAMMA


def _apply(codes, h=0, s=0, t=0):
    return apply_common_positive(codes, dict(highlight=h, shadow=s, tone=t))


def test_white_rolls_off_and_middle_grey_is_bit_exact():
    ramp = np.repeat(np.arange(65536, dtype=np.uint16)[:, None], 3, axis=1)[None]
    old = ramp
    middle = ramp[0, :, 0] < 65535 * .5**(1/GAMMA)
    for strength in (1, 12, 50, 100):
        adjusted = _apply(ramp, h=strength)
        np.testing.assert_array_equal(adjusted[0, middle], ramp[0, middle])
        assert (adjusted <= old).all() and adjusted[0, -1, 0] < old[0, -1, 0]
        assert np.all(np.diff(adjusted[0, :, 0].astype(int)) >= 0)
        old = adjusted


@pytest.mark.parametrize("settings", [(100, 0, 0), (12, 57, -37), (0, 100, 100), (0, 0, -100)])
def test_adjusted_saturated_and_neutral_pixels_keep_one_rgb_gain(settings):
    rng = np.random.default_rng(81)
    codes = rng.integers(0, 65536, (5, 400, 3), dtype=np.uint16)
    codes[0, :3] = [[65535, 4000, 0], [0, 65535, 19000], [2000, 500, 65535]]
    adjusted = _apply(codes, *settings)
    reference = np.max(codes, axis=-1, keepdims=True)
    ratio = np.max(adjusted, axis=-1, keepdims=True) / reference
    # One final rounding step in encoded Adobe RGB accounts for one code.
    assert np.max(np.abs(codes * ratio - adjusted)) <= 1
    if settings == (100, 0, 0):
        mid = ((codes / 65535.)**GAMMA @ LUMA) <= .499
        np.testing.assert_array_equal(adjusted[mid], codes[mid])


def test_saved_policy_is_per_engine_and_only_required_for_the_three_curves():
    recipe = {"common_positive_controls": {"version": 1, "highlight": 12}}
    doc = {"recipe": recipe, "results": {"native": {"positive_curve_policy": CURVE_POLICY},
                                         "cool-shared-rgb": {}, "flex-endpoint": {}}}
    assert _saved_color_valid(doc, "native")
    assert not _saved_color_valid(doc, "cool-shared-rgb")
    assert not saved_positive_curve_current(doc, "flex-endpoint")
    recipe["common_positive_controls"] = {"version": 1, "highlight_ev": -.5}
    assert saved_positive_curve_current(doc, "cool-shared-rgb")


@pytest.mark.parametrize("engine, mode", [("native", "native"), ("nikon", "cool-shared-rgb"), ("flex", "flex-endpoint")])
def test_old_common_curve_requests_a_fresh_export_for_each_engine(tmp_path, engine, mode):
    from pure_rgb.workflow_ui_model import WorkflowProject
    from pure_rgb.workspace import write_json
    from smart_zonal_fixtures import add_photo

    project = WorkflowProject(tmp_path / "project", create=True)
    photo = add_photo(project, tmp_path, "negative")
    project.select_engine(engine)
    recipe = project.recipe()
    recipe.pop("nikon_research_controls", None)
    recipe.pop("flex_research_controls", None)
    recipe["common_positive_controls"] = dict(version=1, shadow=57, highlight=12, tone=-37)
    project.set_recipe(recipe)
    job = project.enqueue()
    folder = project.workspace.root / "runs" / job["id"]
    record = dict(path=str(folder / (mode + ".tiff")), sha256="1"*64, icc_sha256="2"*64, shape=photo["source_shape"])
    manifest = dict(state="complete", recipe=job["recipe"], inputs=job["inputs"], roi=photo["analysis_roi"],
                    results={mode: record}, source_shape=photo["source_shape"])
    path = folder / "manifest.json"
    write_json(path, manifest)
    project.completed(job["id"])
    assert project.native_render_updates() == ("positive_curve",)
    assert "render" in project.export_items(tmp_path)[0]
    record["positive_curve_policy"] = CURVE_POLICY
    write_json(path, manifest)
    assert project.native_render_updates() == ()
    assert "record" in project.export_items(tmp_path)[0]
