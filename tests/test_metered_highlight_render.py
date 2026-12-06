"""Source-bound highlight recovery in the print, proxy and exact viewport paths."""

from copy import deepcopy

import numpy as np
import pytest

from pure_rgb import workflow_render
from pure_rgb.draft_preview import DraftPreview
from pure_rgb.film_profiles import generic_film
from pure_rgb.measurement_method import native_recipe
from pure_rgb.metered_highlights import metering_binding, scope_weights
from pure_rgb.native import sha256
from pure_rgb.native_headroom import HEADROOM_STRENGTH
from pure_rgb.preview_data import verified_pixels
from pure_rgb.workflow_ui_model import metering_document, spatial_document
from pure_rgb.workspace import checked_recipe


pytest_plugins = ("headroom_preview_fixtures",)


@pytest.mark.parametrize("method", ["zonal", "smart_zonal"])
def test_reopening_build79_detection_matches_a_fresh_area_in_tiff_and_viewport(
    method, generated_triplet, tmp_path
):
    from pure_rgb.metered_highlights import from_evidence

    base, inputs = generated_triplet
    meter = metering_document()
    smart = method == "smart_zonal"
    field = "smart_metering" if smart else "native_spatial_controls"
    document = dict(version=1, metering=meter) if smart else spatial_document(meter, "off")
    controls = {"lab.sharpen": 0., "lab.chroma_denoise": 0.} if smart else {}
    recipe = checked_recipe({**base, field: document, "measurement_method": method,
                             "native_controls": dict(version=1, values=controls)})

    def render(settings, name):
        return workflow_render.render(dict(recipe=settings, inputs=inputs, only_mode="native",
                                           directory=str(tmp_path / name)))

    saved = render(recipe, "saved")
    evidence = saved["smart_density_processing" if smart else "native_spatial_processing"]["highlight_evidence"]
    receipt = dict(roi=recipe["roi"], metering=recipe[field]["metering"], automatic=recipe[field].get("automatic_avoidance"),
                   highlight_evidence=evidence)
    current = from_evidence(recipe, saved["source_shape"], receipt)
    assert current["version"] == 2
    previous = dict(version=1, binding=current["binding"], source_shape=current["source_shape"],
                    include=[region["shape"] for region in evidence["regions"]])

    def with_area(area):
        return checked_recipe({**recipe, "metered_highlight_area": {**area, "base_strength": .2},
                               "native_controls": dict(version=1, values={**controls, HEADROOM_STRENGTH: .85})})

    expected, icc = verified_pixels(render(with_area(current), "current")["results"]["native"])
    restored, restored_icc = verified_pixels(render(with_area(previous), "previous")["results"]["native"])
    np.testing.assert_array_equal(restored, expected)
    assert restored_icc == icc
    saved_pixels, _ = verified_pixels(saved["results"]["native"])
    assert np.any(expected != saved_pixels)
    path = tmp_path / "saved/manifest.json"
    preview = DraftPreview(path, sha256(path), tmp_path / "live")
    try:
        h, w = expected.shape[:2]
        region = dict(x=11, y=5, width=741, height=72, output_size=[w, h], sample_step=1)
        pixels, _, profile = preview.render(dict(mode="native", controls={},
                                                 draft_recipe=with_area(previous), viewport=region))
        assert profile == icc
        np.testing.assert_array_equal(pixels, expected[5:77, 11:752])
    finally:
        preview.close()


def test_copying_highlight_strengths_keeps_the_target_frame_geometry():
    from pure_rgb.workflow_adjustment_clipboard import _copy_highlight_adjustments

    def settings(strength):
        return {"measurement_method": "smart_zonal",
                "native_controls": {"version": 1, "values": {HEADROOM_STRENGTH: strength}}}

    source, target = settings(.5), settings(.4)
    target["metered_highlight_area"] = {"binding": "target", "base_strength": .15}
    _copy_highlight_adjustments(target, {"recipe": source}, {})
    assert target["metered_highlight_area"] == {"binding": "target", "base_strength": .5}
    assert target["native_controls"]["values"][HEADROOM_STRENGTH] == .4
    source["metered_highlight_area"] = {"binding": "source", "base_strength": .3}
    _copy_highlight_adjustments(target, {"recipe": source}, {})
    assert target["metered_highlight_area"] == {"binding": "target", "base_strength": .3}
    assert target["native_controls"]["values"][HEADROOM_STRENGTH] == .5


def test_scope_resampling_uses_source_centres_and_preserves_holes():
    h, w = 1203, 1927
    # Two touching bands and a third isolated patch, all on the source raster.
    area = dict(
        source_shape=[h, w, 3],
        include=[
            dict(type="rectangle", bounds=[27, 11, 981, 1160]),
            dict(type="rectangle", bounds=[981, 11, 1691, 417]),
            dict(type="ellipse", bounds=[1231, 691, 1723, 1097]),
        ],
    )
    full = scope_weights(area, (h, w, 3))
    assert full[29, 980] == full[29, 981] == 255
    assert full[796, 1111] == full[6, 54] == 0
    assert 0 < full[11, 128] < 255
    # An area-resized interaction proxy and a stepped fit preview have
    # different sampling grids when the source dimensions are not divisible.
    ph, pw = 197, 319
    actual = scope_weights(area, (h, w, 3), proxy_shape=(ph, pw, 3))
    ys = ((np.arange(ph) * 2 + 1) * h) // (2 * ph)
    xs = ((np.arange(pw) * 2 + 1) * w) // (2 * pw)
    np.testing.assert_array_equal(actual, full[np.ix_(ys, xs)])
    for step in (1, 7):
        actual = scope_weights(area, (h, w, 3), (43, 119, 1885, 1153), step)
        np.testing.assert_array_equal(actual, full[119:1153:step, 43:1885:step])
    with pytest.raises(ValueError, match="尺寸"):
        scope_weights(area, (h + 1, w, 3), proxy_shape=(ph, pw, 3))


@pytest.mark.parametrize("method", ["zonal", "smart_zonal"])
def test_scoped_print_and_exact_viewport_follow_the_same_raw_positions(
    generated_triplet, tmp_path, monkeypatch, method
):
    from pure_rgb.metered_highlights import encode_matte

    base, inputs = generated_triplet

    def render(recipe, name):
        manifest = workflow_render.render(dict(
            recipe=recipe, inputs=inputs, only_mode="native", directory=str(tmp_path / name),
        ))
        pixels, icc = verified_pixels(manifest["results"]["native"])
        return pixels, icc, manifest["source_shape"]

    controls = {"lab.sharpen": 0.0, "lab.chroma_denoise": 0.0} if method == "smart_zonal" else {}
    draft = dict(base, measurement_method=method, native_controls=dict(version=1, values=controls))
    meter = metering_document()
    if method == "smart_zonal":
        draft["smart_metering"] = dict(version=1, metering=meter)
    else:
        draft["native_spatial_controls"] = spatial_document(meter, "off")
    recipe = checked_recipe(draft)
    regular, icc, shape = render(recipe, "saved")
    assert regular.shape == tuple(shape)
    h, w = shape[:2]
    bounds = [w // 30, h // 8, 2 * w // 3, 5 * h // 8]
    def rectangle_area(box):
        left, top, right, bottom = box
        step = max(right-left, bottom-top)
        matte = encode_matte(np.full((1, 1), 255, np.uint8), box, step)
        return dict(version=2, binding=metering_binding(recipe), source_shape=shape, matte=matte,
                    include=[dict(type="rectangle", bounds=box)])

    area = rectangle_area(bounds)

    def scoped(strength, *, base_strength=None, include=None):
        settings = {**controls, HEADROOM_STRENGTH: strength}
        scope = dict(area)
        if include is not None:
            scope = rectangle_area(include[0]["bounds"])
        if base_strength is not None:
            scope["base_strength"] = base_strength
        return checked_recipe({**recipe, "metered_highlight_area": scope,
                               "native_controls": dict(version=1, values=settings)})

    def global_print(strength, name):
        if method == "smart_zonal":
            document = deepcopy(recipe)
            document["native_controls"]["values"][HEADROOM_STRENGTH] = strength
        else:
            # Legacy zonal prints offer the new shoulder through a measured area.
            # Cover every source pixel so its single strength acts across the print.
            document = scoped(strength, include=[dict(type="rectangle", bounds=[0, 0, w, h])])
        return render(document, name)[0]

    zero, zero_icc, _ = render(scoped(0), "zero")
    np.testing.assert_array_equal(zero, regular)
    full, full_icc, _ = render(scoped(1), "local")
    assert zero_icc == full_icc == icc
    x0, y0, x1, y1 = bounds
    # Leave room for downstream paper/Lab spatial filtering at the mask edge.
    assert np.any(full[y0+2:y1-2, x0+2:x1-2] != regular[y0+2:y1-2, x0+2:x1-2])
    np.testing.assert_array_equal(full[y1+2:], regular[y1+2:])
    np.testing.assert_array_equal(full[:, :x0-2], regular[:, :x0-2])

    # A single shoulder at 25% globally, with 50% of the remaining headroom
    # applied locally, equals a single 62.5% shoulder inside the contour.
    base_only = global_print(.25, "global-quarter")
    combined_oracle = global_print(.625, "global-five-eighths")
    contour = scope_weights(area, shape)
    interior, exterior = contour == 255, contour == 0
    assert np.any(base_only[exterior] != regular[exterior])
    assert np.any(base_only[interior] != combined_oracle[interior])
    combined_recipe = scoped(.5, base_strength=.25)
    combined, profile, _ = render(combined_recipe, "global-plus-local")
    assert profile == icc
    np.testing.assert_array_equal(combined[interior], combined_oracle[interior])
    np.testing.assert_array_equal(combined[exterior], base_only[exterior])
    no_extra = scoped(0, base_strength=.25)
    np.testing.assert_array_equal(render(no_extra, "no-extra")[0], base_only)
    maximum = global_print(1, "global-maximum")
    at_limit = scoped(.5, base_strength=1)
    np.testing.assert_array_equal(render(at_limit, "saturated-global")[0], maximum)
    stale = deepcopy(combined_recipe)
    stale["metered_highlight_area"]["binding"] = "0" * 64
    np.testing.assert_array_equal(render(stale, "stale-keeps-global")[0], base_only)

    path = tmp_path / "saved/manifest.json"
    live = DraftPreview(path, sha256(path), tmp_path / "live")
    try:
        with monkeypatch.context() as guard:
            guard.setattr(workflow_render, "render", lambda *a, **kw: pytest.fail("full TIFF fallback"))
            for document, expected in ((scoped(1), full), (combined_recipe, combined),
                                       (no_extra, base_only), (at_limit, maximum), (stale, base_only)):
                fit, _, fit_icc = live.render(dict(mode="native", controls={}, draft_recipe=document,
                                                   fit_edge=1400, tone_edit=True))
                stride = live.sample_step
                assert stride > 1 and fit_icc == icc
                np.testing.assert_array_equal(fit, expected[::stride, ::stride])
            for step in (1, 3):
                region = dict(x=19, y=7, width=807, height=67, output_size=[w, h], sample_step=step)
                pixels, _, profile = live.render(dict(
                    mode="native", controls={}, draft_recipe=combined_recipe, viewport=region,
                ))
                assert profile == icc
                np.testing.assert_array_equal(pixels, combined[7:74:step, 19:826:step])
    finally:
        live.close()

    if method != "smart_zonal":
        return
    # Both a new rectangle and a new source-density calibration invalidate the
    # previous contour, even on reopening a recipe which still contains it.
    for label, change in (("roi", {"roi": [97, 13, 1003, 72]}),
                          ("film", {"native_film": {**generic_film(), "strength": 0.26}})):
        moved = checked_recipe({**scoped(1), **change})
        plain = deepcopy(moved)
        plain.pop("metered_highlight_area")
        plain["native_controls"]["values"].pop(HEADROOM_STRENGTH)
        ordinary, _, _ = render(plain, label + "-ordinary")
        after_change, _, _ = render(moved, label + "-bound")
        np.testing.assert_array_equal(after_change, ordinary)

    # Reading a user's existing global recipe must still render globally;
    # switching a *linked* photo to plain NegPy must not activate that route.
    global_recipe = native_recipe(scoped(1))
    original = deepcopy(global_recipe)
    original.pop("metered_highlight_area", None)
    original["native_controls"]["values"].pop(HEADROOM_STRENGTH, None)
    unlinked_global = deepcopy(original)
    unlinked_global["native_controls"]["values"][HEADROOM_STRENGTH] = 1.0
    ordinary, _, _ = render(original, "native-ordinary")
    existing_global, _, _ = render(unlinked_global, "native-global")
    assert np.any(existing_global[:y0-2] != ordinary[:y0-2])
    switched, _, _ = render(global_recipe, "native-switched")
    np.testing.assert_array_equal(switched, ordinary)
    global_quarter = deepcopy(unlinked_global)
    global_quarter["native_controls"]["values"][HEADROOM_STRENGTH] = .25
    expected, _, _ = render(global_quarter, "native-global-quarter")
    switched, _, _ = render(native_recipe(combined_recipe), "native-switched-with-base")
    np.testing.assert_array_equal(switched, expected)
