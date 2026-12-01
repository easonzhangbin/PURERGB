"""Exercise smart measurement through the controls users use and saved recipes."""

from copy import deepcopy
from unittest.mock import Mock

import pytest

from pure_rgb.workflow_ui_model import WorkflowProject
from pure_rgb.workspace import checked_recipe
from smart_zonal_fixtures import (
    add_photo,
    positive_frame,
    ready_photo,
    send_mouse,
    viewport_point,
)

pytest_plugins = ("headroom_preview_fixtures",)


@pytest.fixture
def smart_window(headroom_window, monkeypatch):
    window = headroom_window
    window.preview_timer.timeout.disconnect()
    window.preview_timer.timeout.connect(lambda: None)
    monkeypatch.setattr(window, "load_records", lambda *args, **kwargs: None)
    monkeypatch.setattr(window, "request_preview", Mock())
    yield window
    for panel in window.advanced_panels.values():
        panel.cancel_pending()


def choose(window, method):
    window.measurement_method.setCurrentIndex(
        window.measurement_method.findData(method)
    )


def test_smart_shapes_protections_and_grid_survive_drafts_and_engines(
    smart_window, tmp_path, monkeypatch
):
    window = smart_window
    ready_photo(window, tmp_path)
    window.set_stage(2)
    choose(window, "smart_zonal")
    assert window.project.recipe()["measurement_method"] == "smart_zonal"
    assert window.meter_grid_button.isEnabled()
    assert window.exclude_meter_button.isEnabled()
    assert window.protect_meter_button.isEnabled()
    assert (
        not window.avoidance.model()
        .item(window.avoidance.findData("exclude"))
        .isEnabled()
    )
    assert not window.confirm_candidates_button.isEnabled()
    assert "native_metering" in window.advanced_panel.pages
    assert "density" in window.advanced_panel.pages
    monkeypatch.setattr(
        window, "begin_selection", lambda role: setattr(window, "geometry_role", role)
    )
    for role, shape in (
        ("include", dict(type="ellipse", bounds=[16, 16, 128, 112])),
        ("exclude", dict(type="rectangle", bounds=[26, 26, 42, 44])),
        ("protect", dict(type="rectangle", bounds=[70, 76, 85, 94])),
    ):
        window.geometry_role = role
        window.shape_selected(shape)
    recipe = window.project.recipe()
    assert recipe["roi"] == [16, 16, 128, 112]
    smart = recipe["smart_metering"]
    assert smart["metering"]["include"][0]["type"] == "ellipse"
    assert smart["metering"]["exclude"][0]["bounds"] == [26, 26, 42, 44]
    assert smart["automatic_avoidance"]["protected_rois"] == [[70, 76, 85, 94]]
    assert smart["automatic_avoidance"]["action"] == "suggest"
    assert "native_spatial_controls" not in recipe and "density_metering" not in recipe
    for engine in ["nikon", "flex", "native"]:
        window.project.select_engine(engine)
        assert window.project.recipe()["smart_metering"] == smart
    window.geometry_role = None
    choose(window, "negpy")
    assert "smart_metering" not in window.project.recipe()
    reopened = WorkflowProject(window.project.workspace.root)
    assert reopened.photo()["measurement"]["smart_metering"] == smart
    choose(window, "smart_zonal")
    assert window.project.recipe()["smart_metering"] == smart
    assert (
        WorkflowProject(window.project.workspace.root).recipe()
        == window.project.recipe()
    )


def test_smart_never_activates_old_automatic_exclude_or_local_masks(
    smart_window, tmp_path
):
    window = smart_window
    ready_photo(window, tmp_path)
    window.set_stage(2)
    choose(window, "zonal")
    window.avoidance.setCurrentIndex(window.avoidance.findData("exclude"))

    old = window.project.recipe()
    old["native_spatial_controls"]["local_masks"] = [
        dict(
            shape="polygon",
            vertices=[[0.08, 0.12], [0.4, 0.12], [0.4, 0.8], [0.08, 0.8]],
            stops=0.65,
            feather=0.02,
        )
    ]
    old["native_spatial_controls"]["lab"]["sharpen"] = 0.6
    window.project.set_recipe(old)
    window.sync_controls()
    assert old["native_spatial_controls"]["automatic_avoidance"]["action"] == "exclude"
    choose(window, "smart_zonal")
    recipe = window.project.recipe()
    assert recipe["smart_metering"]["automatic_avoidance"]["action"] == "suggest"
    assert not recipe.get("native_spatial_controls")
    assert recipe["native_controls"]["values"]["lab.sharpen"] == 0.6
    assert "暂存" in window.measurement_method_note.text()
    damaged = deepcopy(recipe)
    damaged["smart_metering"]["automatic_avoidance"]["action"] = "exclude"
    with pytest.raises(ValueError):
        checked_recipe(damaged)
    choose(window, "zonal")
    restored = window.project.recipe()["native_spatial_controls"]
    assert restored["automatic_avoidance"]["action"] == "exclude"
    assert restored["local_masks"] == old["native_spatial_controls"]["local_masks"]
    assert restored["lab"]["sharpen"] == 0.6


def test_exact_smart_receipt_updates_status_and_reports_samples_instead_of_leaf_counts(
    smart_window, tmp_path
):
    from pure_rgb.metering_hover_v45 import (
        build_metering_hover,
        grid_hover,
        smart_receipt_fields,
    )
    from pure_rgb.workflow_advanced import advanced_groups, apply_advanced

    window = smart_window
    ready_photo(window, tmp_path)
    window.set_stage(2)
    choose(window, "smart_zonal")
    recipe = window.project.recipe()
    density = next(
        g for g in advanced_groups(recipe, "native", False, 2) if g.key == "density"
    )
    assert "blocks_rows" not in {s.key for s in density.specs}
    recipe = apply_advanced(
        recipe, "native", False, {"density": {"zones_rows": 1, "zones_columns": 1}}
    )
    window.project.set_recipe(recipe)
    space = recipe["smart_metering"]
    rec = dict(
        source_xyxy=recipe["roi"],
        supported_pixel_area=400,
        total_pixel_area=500,
        diagnostic_sample_count=48,
        median_log_rgb=[-1.0, -0.9, -0.8],
        low_log_rgb=[-1.1, -1.0, -0.9],
        high_log_rgb=[-0.9, -0.8, -0.7],
    )
    impact = dict(
        units="optical-density",
        dense_delta=[-0.11, 0.02, 0.03],
        thin_delta=[0.001, -0.006, 0.004],
    )
    summary = smart_receipt_fields(
        dict(
            provider="smart-masked-native-v1",
            metadata=dict(retained_fraction=0.8, endpoint_impact=impact),
        )
    )
    receipt = dict(
        **summary,
        metering=space["metering"],
        automatic=space["automatic_avoidance"],
        roi=recipe["roi"],
        report={"candidate_exclusions": [], "application_action": "suggest"},
        zones=[rec],
    )
    window.project.remember_preview_metering(recipe, receipt)
    window.sync_controls()
    assert "80.0%" in window.meter_note.text()
    assert (
        "0.110 D" in window.meter_note.text() and "0.006 D" in window.meter_note.text()
    )
    grid = build_metering_hover(
        recipe, receipt, recipe, recipe["roi"], review_grid=True
    )["grid"]
    hover = grid_hover(grid, recipe["roi"][:2])
    assert "抽样 48 点" in " ".join(hover["details"])
    assert "有效子区" not in " ".join(hover["details"])
    receipt["report"].update(
        candidate_exclusions=[[26, 26, 42, 44]], candidate_impact=impact
    )

    def candidate_text(shown):
        regions = build_metering_hover(recipe, receipt, shown, recipe["roi"])["regions"]
        return " ".join(
            next(region for region in regions if region["kind"] == "auto_candidate")[
                "details"
            ]
        )

    assert (
        "若排除全部候选，厚端最多改变 0.110 D，薄端最多改变 0.006 D"
        in candidate_text(recipe)
    )
    assert "若排除全部候选" not in candidate_text(None)
    for bad in (float("nan"), float("inf")):
        impact["dense_delta"][0] = bad
        assert "endpoint_impact_max" not in smart_receipt_fields(
            dict(
                provider="smart-masked-native-v1", metadata=dict(endpoint_impact=impact)
            )
        )


def test_canvas_review_uses_sampled_pixels_and_manual_zone_edits(
    smart_window, preview_application, tmp_path
):
    import numpy as np
    from PyQt6.QtCore import QEvent, Qt
    from pure_rgb.smart_metering_report import _zone_readings

    window = smart_window
    positive_frame(window, tmp_path)
    choose(window, "smart_zonal")
    recipe = window.project.recipe()
    space = recipe["smart_metering"]
    space["metering"]["zones"] = [2, 2]
    window.project.set_recipe(recipe)
    recipe = window.project.recipe()
    roi = recipe["roi"]
    shape = tuple(window.project.photo()["source_shape"][:2])
    actual = _zone_readings(
        np.full((*shape, 3), 0.25, dtype=np.float32), roi, space["metering"]
    )
    window.project.remember_preview_metering(
        recipe,
        dict(
            provider="negpy-original",
            roi=roi,
            metering=space["metering"],
            automatic=space["automatic_avoidance"],
            report=dict(
                application_action="suggest",
                candidate_exclusions=[],
                automatic_exclusions=[],
            ),
            zones=actual,
        ),
    )
    window.shown_context["recipe"] = deepcopy(recipe)
    window.sync_controls()
    assert "NegPy 原生端点" in window.meter_note.text()
    window.show_meter_grid()
    preview_application.processEvents()
    view = window.selection
    assert view.hover_model["grid"]["records"] == actual
    assert not view.viewport().grab().isNull()
    a, b, c, d = actual[0]["source_xyxy"]
    pos = viewport_point(view, ((a + c) / 2, (b + d) / 2))
    send_mouse(
        view,
        QEvent.Type.MouseButtonPress,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
    )
    assert "抽样" in window.zone_note.toolTip()
    window.zone_exclude_action.trigger()
    assert window.project.recipe()["smart_metering"]["metering"]["exclude"] == [
        dict(type="rectangle", bounds=actual[0]["source_xyxy"])
    ]
    window.zone_restore_action.trigger()
    assert window.project.recipe()["smart_metering"]["metering"]["exclude"] == []


def test_batch_confirmation_needs_matching_receipt_and_adds_only_new_boxes(
    smart_window, tmp_path
):
    window = smart_window
    ready_photo(window, tmp_path)
    window.set_stage(2)
    choose(window, "smart_zonal")
    recipe = window.project.recipe()
    space = recipe["smart_metering"]
    shape1, shape2 = [62, 30, 73, 45], [75, 31, 84, 46]
    space["metering"]["padding"] = 2
    space["metering"]["excluded_rois"] = [shape1]
    window.project.set_recipe(recipe)
    receipt = dict(
        roi=recipe["roi"],
        metering=space["metering"],
        automatic=space["automatic_avoidance"],
        report=dict(
            application_action="suggest",
            candidate_exclusions=[shape1, shape2, shape2],
            fallback="area-budget-exceeded",
            automatic_exclusions=[],
        ),
    )
    window.project.remember_preview_metering(recipe, receipt)
    window.sync_controls()
    assert not window.confirm_candidates_button.isEnabled()
    with pytest.raises(ValueError):
        window.project.confirm_candidates()
    receipt["report"]["fallback"] = None
    window.project.remember_preview_metering(recipe, receipt)
    window.sync_controls()
    assert window.confirm_candidates_button.isEnabled()
    assert window.project.recipe()["smart_metering"]["metering"]["excluded_rois"] == [
        shape1
    ]
    window.confirm_candidates_button.click()
    confirmed = window.project.recipe()
    assert confirmed["smart_metering"]["metering"]["excluded_rois"] == [shape1, shape2]
    assert confirmed["smart_metering"]["metering"]["padding"] == 2
    assert not window.confirm_candidates_button.isEnabled()
    # A subsequent fresh run may suggest the same rectangles. Confirming again is an idempotent edit.
    receipt["metering"] = confirmed["smart_metering"]["metering"]
    window.project.remember_preview_metering(confirmed, receipt)
    window.sync_controls()
    assert not window.confirm_candidates_button.isEnabled()
    assert window.project.confirm_candidates() == confirmed


@pytest.mark.parametrize("smart_source", [False, True])
def test_copy_native_highlight_between_smart_and_original_preserves_target_mask(
    tmp_path, smart_source
):
    from pure_rgb.native_headroom import HEADROOM_STRENGTH
    from pure_rgb.workflow_adjustment_clipboard import copy_adjustments
    from pure_rgb.workflow_ui_model import metering_document, smart_meter_document

    project = WorkflowProject(tmp_path / "project", create=True)
    source = add_photo(project, tmp_path, "source")
    smart = smart_meter_document(
        metering_document(exclude=[dict(type="rectangle", bounds=[10, 20, 30, 40])]),
        "suggest",
        [],
    )
    source_recipe = project.recipe()
    if smart_source:
        source_recipe.update(measurement_method="smart_zonal", smart_metering=smart)
    source_recipe["native_controls"] = dict(version=1, values={HEADROOM_STRENGTH: 0.7})
    project.set_recipe(source_recipe)
    copied = copy_adjustments(project, source)
    target = add_photo(project, tmp_path, "target")
    if not smart_source:
        project.set_recipe(
            {
                **project.recipe(),
                "measurement_method": "smart_zonal",
                "smart_metering": smart,
            }
        )
    before = project.recipe()
    assert project.paste_adjustments(copied, [target["id"]], {"highlight"}) == [
        target["id"]
    ]
    after = project.recipe()
    assert after["native_controls"]["values"][HEADROOM_STRENGTH] == 0.7
    assert after["measurement_method"] == before["measurement_method"]
    assert after.get("smart_metering") == before.get("smart_metering")


def test_monochrome_photo_disables_smart_choice(smart_window, tmp_path):
    window = smart_window
    add_photo(window.project, tmp_path, "monochrome", bw=True)
    window.set_stage(2)
    index = window.measurement_method.findData("smart_zonal")
    assert not window.measurement_method.model().item(index).isEnabled()
    assert window.measurement_method.currentData() == "negpy"
