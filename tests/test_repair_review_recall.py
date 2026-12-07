"""Recall a verified dust preview while confirmation still uses the visible edits."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtWidgets import QApplication, QWidget

from pure_rgb.repair_ui import RepairDialog


def test_recall_undo_redo_recolor_confirm_and_invalidation(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent.pool = SimpleNamespace(waitForDone=lambda: None)
    parent.display_icc = None
    clean = dict(strokes=[], excludedRegions=[])
    brush = dict(kind="add", radius=3, points=[[2, 2]])
    painted = dict(strokes=[brush], excludedRegions=[])
    doc = dict(state="ready", revision="a" * 64, review=dict(width=16, height=12, regions=[]),
               source=dict(path="/test-source"), edits=clean)
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(RepairDialog, "load_images", lambda self: None)
    dlg = RepairDialog(path, tmp_path / "requests", parent)
    binding = ["verified review 1"]
    monkeypatch.setattr(dlg, "_review_binding", lambda: binding[0])

    def frame(edits, value):
        image = QImage(16, 12, QImage.Format.Format_RGB888)
        image.fill(QColor(value, value, value))
        alpha = np.zeros((12, 16), np.uint8)
        alpha[1, 1] = 255 if edits["strokes"] else 0
        return dict(clean=image, alpha=alpha, binding=binding[0], edits=deepcopy(edits),
                    record=dict(changed_pixels=int(bool(edits["strokes"])), outside_mask_changed_pixels=0))

    base, revised = frame(clean, 12), frame(painted, 24)
    dlg.images_ready(0, (base["clean"], base))
    dlg.stroke(brush)
    dlg.preview_timer.stop()
    dlg.receipt["edits"] = deepcopy(painted)
    dlg.images_ready(0, (base["clean"], revised))
    dlg.tasks.start = Mock()
    dlg.canvas.set_mask_color(QColor("green"))
    dlg.undo()
    assert not dlg.dirty and not dlg.preview_timer.isActive()
    assert dlg.clean.pixelColor(0, 0).red() == 12
    assert dlg.canvas.mask.pixelColor(1, 1).alpha() == 0
    assert json.loads(dlg.draft_path.read_text())["edits"] == clean
    dlg.confirm()
    assert dlg.tasks.start.call_args.args[0]["edits"] == clean

    dlg.redo()
    assert not dlg.dirty and not dlg.draft_path.exists()
    assert dlg.clean.pixelColor(0, 0).red() == 24
    assert dlg.canvas.mask.pixelColor(1, 1) == QColor("green")
    assert dlg.tasks.start.call_count == 1
    binding[0] = "review or source changed"
    dlg.undo()
    assert dlg.dirty and dlg.preview_timer.isActive()
    assert dlg.clean.pixelColor(0, 0).red() == 24
    dlg.close()
    parent.close()


def test_detection_concurrency_respects_settings_and_memory(tmp_path, monkeypatch):
    import tifffile
    from pure_rgb import workflow_performance
    from pure_rgb.repair_bridge import _detection_environment

    source = tmp_path / "source.tiff"
    tifffile.imwrite(source, np.zeros((8, 12, 3), dtype=np.uint16), photometric="rgb")
    monkeypatch.setattr(workflow_performance, "hardware_info", lambda: dict(cpu_count=8, total_memory_bytes=32 * 1024**3))
    monkeypatch.setattr(workflow_performance, "system_memory_pressure", lambda: "normal")
    for key in ("PURENEG_TIFF_WORKERS", "PURENEG_OVERLAP_MODELS", "PURENEG_CONSERVE_MEMORY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PURE_RGB_IO_THREADS", "3")
    assert _detection_environment(source)["PURENEG_TIFF_WORKERS"] == "3"
    assert _detection_environment(source)["PURENEG_OVERLAP_MODELS"] == "1"
    monkeypatch.setenv("PURENEG_OVERLAP_MODELS", "0")
    assert _detection_environment(source)["PURENEG_OVERLAP_MODELS"] == "0"
    monkeypatch.setenv("PURENEG_CONSERVE_MEMORY", "1")
    assert "PURENEG_TIFF_WORKERS" not in _detection_environment(source)
    monkeypatch.delenv("PURENEG_CONSERVE_MEMORY")
    monkeypatch.setattr(workflow_performance, "system_memory_pressure", lambda: "warning")
    assert "PURENEG_TIFF_WORKERS" not in _detection_environment(source)
