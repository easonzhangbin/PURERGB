"""Keep Native highlight recovery chromatically stable from the slider to the TIFF."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtGui import QImage

from pure_rgb import workflow_render
from pure_rgb.draft_preview import DraftPreview
from pure_rgb.film_profiles import generic_film
from pure_rgb.native_headroom import HEADROOM_STRENGTH, native_headroom_strength
from pure_rgb.preview_data import verified_pixels
from pure_rgb.professional_controls import PRINT_EXPOSURE_EV
from pure_rgb.tone_study import GAMMA, ICC_SHA256, LUMA

pytest_plugins = ("headroom_preview_fixtures",)


def color_metrics(pixels):
    assert pixels.dtype == np.uint16
    linear = (pixels.astype(np.float64) / 65535) ** GAMMA
    green_share = linear[..., 1] / np.maximum(linear.sum(axis=-1), 1.e-12)
    return linear @ LUMA, green_share


def assert_no_green_cast(reference, actual, *, point_only, increasing_strength=False):
    light, green = color_metrics(reference)
    other_light, other_green = color_metrics(actual)
    delta = other_green - green
    # In linear working RGB, allow 0.2 percentage points of median green-share
    # drift per tonal band when the spatial filters see different resolutions.
    # Test signed bias separately in midtones and highlights, avoiding both
    # near-black integer noise and dilution of a highlight-only cast.
    lit = np.minimum(light, other_light) > .015
    boundary = np.quantile(light[lit], .75)
    regions = [lit & (light <= boundary), lit & (light > boundary)]
    if increasing_strength:
        # The shoulder may affect fewer than half of the bright samples.
        # Check the pixels that darkened visibly, even when most are untouched.
        regions.append(lit & (light - other_light > .01))
    for mask in regions:
        assert mask.sum() > 100
        assert abs(np.median(delta[mask])) < (2.e-4 if point_only else .002)


@pytest.mark.parametrize("point_only", [False, True], ids=["default-spatial", "point-only"])
@pytest.mark.parametrize("print_ev", [0., -.30], ids=["default-ev", "minus-030ev"])
def test_native_2393_headroom_slider_drag_release_and_export(
    headroom_window, generated_triplet, tmp_path, monkeypatch, point_only, print_ev,
):
    base, inputs = generated_triplet
    window = headroom_window
    window.project.add_photo(base["raw"], "rgb")
    window.project.set_recipe(base)
    job = window.project.enqueue()
    directory = window.project.workspace.root / "runs" / job["id"]
    workflow_render.render(dict(recipe=job["recipe"], inputs=job["inputs"],
                                directory=str(directory), only_mode="native"))
    window.project.completed(job["id"])

    values = {"exposure.grade": 132., "exposure.density": .83, HEADROOM_STRENGTH: .68}
    if print_ev:
        values[PRINT_EXPOSURE_EV] = print_ev
    if point_only:
        values.update({"lab.chroma_denoise": 0., "lab.sharpen": 0.})
    window.project.set_recipe({**base, "paper": "kodak_2393",
                               "native_film": {**generic_film(), "strength": .73},
                               "native_controls": {"version": 1, "values": values}})
    requests = []
    monkeypatch.setattr(window.live, "submit", requests.append)
    window.set_stage(3)
    window.canvas.set_images(QImage(16, 12, QImage.Format.Format_RGB32), None, "Native")
    window.native_fit_edge = 1500
    requests.clear()

    for percent in (0, 50, 100):
        window.begin_tone_drag(window.headroom_strength.slider)
        window.headroom_strength.slider.setValue(percent)
        window.end_tone_drag()
        window.dispatch_tone_preview()
    assert len(requests) == 6
    preview = DraftPreview(Path(requests[0]["manifest"]), requests[0]["manifest_sha256"], tmp_path / "worker")
    previous = {}
    try:
        for index, percent in enumerate((0, 50, 100)):
            drag, release = requests[2 * index:2 * index + 2]
            assert drag["interactive_edge"] < release["fit_edge"]
            assert release["release_priority"] and "interactive_edge" not in release
            recipe = drag["draft_recipe"]
            assert recipe == release["draft_recipe"]
            assert recipe["paper"] == "kodak_2393"
            assert native_headroom_strength(recipe) == percent / 100
            report = workflow_render.render(dict(recipe=recipe, inputs=inputs, only_mode="native",
                                                 directory=str(tmp_path / f"export-{percent}")))
            full, icc = verified_pixels(report["results"]["native"])
            assert hashlib.sha256(icc).hexdigest() == ICC_SHA256
            frames = {"export": full}
            steps = {}
            for name, request in (("drag", drag), ("release", release)):
                frame, _, frame_icc = preview.render(request)
                assert frame_icc == icc
                steps[name] = preview.sample_step
                sampled = full[::preview.sample_step, ::preview.sample_step]
                assert frame.shape == sampled.shape
                if point_only:
                    np.testing.assert_array_equal(frame, sampled)
                else:
                    assert_no_green_cast(sampled, frame, point_only=False)
                frames[name] = frame.copy()
            assert steps["drag"] > steps["release"] > 1
            for name in previous:
                assert_no_green_cast(previous[name], frames[name], point_only=point_only,
                                     increasing_strength=True)
            previous = frames
    finally:
        preview.close()
