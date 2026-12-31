"""Exercise the same point, list, brush and keyboard routes as the desktop."""

from copy import deepcopy
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from pure_rgb.repair_ui import RepairDialog


@pytest.fixture
def dialog(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent.pool = SimpleNamespace(waitForDone=lambda: None)
    parent.display_icc = None
    spans = tmp_path / "regions-runs.bin"
    # The two bounding boxes overlap, but each sparse span belongs to one spot.
    spans.write_bytes(struct.pack("<8s16I", b"FDRUNS01", 3, 240, 160, 2,
                                  1, 35, 60, 64, 2, 40, 60, 64, 1, 45, 60, 64))
    regions = [dict(id=i, kinds=[kind], x=60, y=35, width=4, height=11)
               for i, kind in enumerate(("fibers", "dust"), 1)]
    receipt = dict(state="ready", revision="a" * 64, source=dict(path=str(tmp_path / "source.tiff")),
                   review=dict(width=240, height=160, regions=regions, runsPath=str(spans)),
                   edits=dict(strokes=[], excludedRegions=[]))
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    monkeypatch.setattr(RepairDialog, "load_images", lambda self: None)
    monkeypatch.setattr("pure_rgb.repair_ui.REPAIR_TOOL_PREFERENCES", tmp_path / "preferences.json")
    window = RepairDialog(path, tmp_path / "requests", parent)
    window.show()
    app.processEvents()
    canvas = window.canvas
    window.original = window.clean = QImage(240, 160, QImage.Format.Format_RGB32)
    window.change_view()
    canvas.set_mask(np.ones((160, 240), np.uint8))
    canvas.fit_mode, canvas.zoom, canvas.origin = False, 2., QPointF(20, 20)
    yield window
    window.close()
    parent.close()


def test_click_exact_span_toggles_recognition_without_recentering(dialog):
    d, c = dialog, dialog.canvas
    before = (c.zoom, QPointF(c.origin))
    QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=QPoint(143, 101))
    assert (c.zoom, c.origin) == before
    assert d.region_index == 1 and c.selected_id == 2 and d.inspection.bubble.isVisible()
    assert "灰尘" in d.inspection.label.text() and d.inspection.action.text() == "撤销识别"
    QTest.mouseClick(d.inspection.action, Qt.MouseButton.LeftButton)
    assert d.edits["excludedRegions"] == [2] and d.inspection.action.text() == "恢复识别"
    assert d.regions.item(1).checkState() == Qt.CheckState.Unchecked
    d.inspection.action.click()
    assert d.edits["excludedRegions"] == [] and (c.zoom, c.origin) == before


def test_source_blank_protection_and_pan_never_hit_a_spot(dialog):
    d, c = dialog, dialog.canvas
    click = lambda pos: QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=pos)
    point = QPoint(143, 101)
    d.markers_toggle.setChecked(True)
    click(QPoint(143, 97))
    assert not d.inspection.bubble.isVisible()
    d.inspection.set_protected([2])
    click(point)
    assert not d.inspection.bubble.isVisible()
    d.inspection.set_protected([])
    for mode in (0, 2):
        d.view.setCurrentIndex(mode)
        d.change_view()
        click(point)
        assert not d.inspection.bubble.isVisible()
    d.view.setCurrentIndex(1)
    d.change_view()
    QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=point)
    QTest.mouseMove(c, point + QPoint(55, 0))
    QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=point + QPoint(55, 0))
    assert not d.inspection.bubble.isVisible() and not d.dirty
    assert c.origin == QPointF(75, 20)


def test_mixed_history_and_new_detection_never_replay_old_ids(dialog):
    d = dialog
    item = d.regions.item(0)
    first = dict(kind="add", radius=5, points=[[12, 20]])
    second = dict(kind="erase", radius=5, points=[[12, 22]])
    d.stroke(first)
    item.setCheckState(Qt.CheckState.Unchecked)
    d.stroke(second)
    d.undo_button.click()
    assert d.edits == dict(strokes=[first], excludedRegions=[1])
    d.undo()
    assert d.edits == dict(strokes=[first], excludedRegions=[])
    d.redo_button.click()
    assert d.edits == dict(strokes=[first], excludedRegions=[1])
    assert item.checkState() == Qt.CheckState.Unchecked
    new = deepcopy(d.receipt)
    new["edits"] = dict(strokes=[first], excludedRegions=[2])
    d.finished_task(dict(action="repair_redetect"), dict(receipt=new))
    d.redo()
    assert d.edits == dict(strokes=[first, second], excludedRegions=[2])
    d.undo()
    d.undo()
    assert d.edits == dict(strokes=[], excludedRegions=[2]) and not d.undo_button.isEnabled()


def test_space_pan_and_zoom_keys_with_brush_never_generate_strokes(dialog):
    d, c = dialog, dialog.canvas
    d._pick_tool(1)
    QTest.keyClick(c, Qt.Key.Key_BracketRight)
    assert c.radius == 9
    QTest.keyPress(c, Qt.Key.Key_Space)
    QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=QPoint(143, 101))
    QTest.mouseMove(c, QPoint(180, 101))
    QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=QPoint(180, 101))
    QTest.keyRelease(c, Qt.Key.Key_Space)
    assert c.origin == QPointF(57, 20) and not d.edits["strokes"]
    QTest.keyClick(c, Qt.Key.Key_Equal)
    assert c.zoom == 2.5
    QTest.keyClick(c, Qt.Key.Key_0)
    assert c.fit_mode


def test_fit_uses_nearest_real_span_and_refresh_keeps_restore_action(dialog):
    d, c = dialog, dialog.canvas
    c.zoom = .1
    c.origin = QPointF(0, 0)
    assert d.inspection.pick(QPointF(6.2, 4.4)) == 0
    assert d.inspection.pick(QPointF(6.2, 4.1)) == 1
    c.fit()
    pos = c.origin + QPointF(61.5, 40.5) * c.zoom
    QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=pos.toPoint())
    d.inspection.action.click()
    assert d.edits["excludedRegions"] == [2]
    d.change_view()
    assert d.inspection.bubble.isVisible() and d.inspection.action.text() == "恢复识别"
    d.inspection.action.click()
    assert not d.edits["excludedRegions"]


def test_split_grip_takes_priority_over_brush(dialog):
    d, c = dialog, dialog.canvas
    d.view.setCurrentIndex(2)
    d.change_view()
    d._pick_tool(1)
    grip = QPoint(round(c.width() * c.fraction), 100)
    QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=grip)
    QTest.mouseMove(c, grip + QPoint(60, 0))
    QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=grip + QPoint(60, 0))
    assert c.fraction > .5 and not d.edits["strokes"] and not d.dirty
    QTest.mouseClick(c, Qt.MouseButton.LeftButton, pos=QPoint(55, 110))
    assert not d.edits["strokes"] and not d.dirty


def test_rebate_preview_recall_stale_results_and_confirmation(dialog, monkeypatch):
    from unittest.mock import Mock

    d = dialog
    binding = ("review",)
    monkeypatch.setattr(d, "_review_binding", lambda: binding)
    d.tasks.start = Mock()
    def frame(value):
        return dict(clean=d.clean.copy(), alpha=np.zeros((160, 240), np.uint8), binding=binding,
                    edits=dict(strokes=[], excludedRegions=[]), keep_rebate=value,
                    protected_regions=[2] if value else [], record=dict(changed_pixels=0))
    d._present_review(frame(False))
    d.keep_rebate.click()
    assert d.dirty and d.preview_timer.isActive() and not d.confirm_button.isEnabled()
    d.update_preview()
    request = d.tasks.start.call_args.args[0]
    assert request["action"] == "repair_preview" and request["keep_rebate"]
    assert json.loads(d.draft_path.read_text())["keep_rebate"] is True
    # An old preview can finish after a different selection.
    d.keep_rebate.click()
    result = dict(receipt={**d.receipt, "keep_rebate": True, "protected_regions": [2]})
    d.finished_task(request, result)
    assert not d.dirty and not d.canvas.protected_ids and not d.preview_timer.isActive()
    d.keep_rebate.click()
    d._present_review(frame(True))
    assert d.canvas.protected_ids == {2}
    assert "自动 1 处" in d.counts.text()
    d.keep_rebate.click()
    assert not d.dirty and not d.canvas.protected_ids
    assert "自动 2 处" in d.counts.text()
    assert d.tasks.start.call_count == 1
    d.confirm()
    request = d.tasks.start.call_args.args[0]
    assert request["action"] == "repair_confirm" and not request["keep_rebate"]


def test_redetect_can_be_cancelled_without_dropping_a_review(dialog, monkeypatch):
    from unittest.mock import Mock

    d = dialog
    d.loading = False
    d.tasks.request = {"action": "repair_redetect"}
    monkeypatch.setattr(d.tasks, "process", object())
    monkeypatch.setattr(d.tasks, "cancel", Mock())
    d.refresh_actions()
    assert d.redetect_button.isEnabled() and "取消" in d.redetect_button.text()
    assert not d.keep_rebate.isEnabled()
    d.redetect_button.click()
    d.tasks.cancel.assert_called_once()
    d.tasks.process = None
    d.failed_task(d.tasks.request, "任务已取消", True)
    assert d.receipt["state"] == "ready" and d.redetect_button.text() == "重新检测"

def test_draft_is_bound_to_the_detection_pass(dialog, tmp_path):
    d = dialog
    d.receipt["review_path"] = "first/review.json"
    d.regions.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert json.loads(d.draft_path.read_text())["review_path"] == "first/review.json"
    d.receipt["review_path"] = "second/review.json"
    d.path.write_text(json.dumps(d.receipt))
    reopened = RepairDialog(d.path, tmp_path / "requests", d.parent())
    assert not reopened.edits["excludedRegions"]
    reopened.close()
