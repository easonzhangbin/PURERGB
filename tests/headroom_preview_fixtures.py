"""Temporary Qt workspace and generated sensor planes for Native preview checks."""

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from pure_rgb import raw_import
from pure_rgb.native import sha256
from pure_rgb.raw_validity import StandardCropPlan
from pure_rgb.workspace import checked_recipe


@pytest.fixture
def generated_triplet(tmp_path, monkeypatch):
    """Substitute the camera reader, retaining triplet registration and rendering."""
    from negpy.features.rgbscan.logic import FrameProbe
    from negpy.services.rendering.image_processor import ImageProcessor

    height, width = 104, 1728
    y, x = np.mgrid[:height, :width]
    x = x // 12
    checker = (x // 13 + y // 9) % 2
    signal = 1800 + x * 170 + y * 115 + checker * 2500
    signature = (2 * checker[::4, ::12] - 1).astype(np.float32)
    frames, probes, inputs = {}, {}, []
    for band, role in enumerate("RGB"):
        file = tmp_path / f"{role}.RW2"
        file.write_bytes(f"Generated sensor plane {role}".encode())
        path = str(file)
        primary = signal * (.8 + .08 * band) + band * (120 + 95 * band)
        frame = np.repeat((primary * .2)[..., None], 3, axis=-1).astype(np.uint16)
        frame[..., band] = primary.astype(np.uint16)
        frames[path] = frame
        probes[path] = FrameProbe(tuple(frame.mean(axis=(0, 1))), signature)
        inputs.append({"role": role, "path": path, "sha256": sha256(file)})
    rect = (48, 4, width - 96, height - 4)
    plan = StandardCropPlan((height, width, 3), (height, width), (0, 0), rect, rect)
    header = {"plan": plan, "orientation": 1, "camera": ["synthetic", "triplet"]}

    def decode(processor, path, linear_raw, **options):
        assert linear_raw and options["highlight_mode"] == 0 and not options["fast"]
        return frames[path], {"orientation": 1, "cam_xyz": None}

    monkeypatch.setattr(ImageProcessor, "_decode_sensor_rgb", decode)
    monkeypatch.setattr(raw_import, "inspect_raw_header", lambda path: header)
    monkeypatch.setattr(raw_import, "probe_standard_frame", probes.__getitem__)
    base = checked_recipe(dict(raw=list(frames), raw_import="standard-crop-v1", density="negpy",
                               measurement_method="negpy", roi=[30, 9, 1450, 84], crop=False))
    return base, inputs


@pytest.fixture(scope="module")
def preview_application():
    from pure_rgb.preview_ui import prepare_plugins

    prepare_plugins()
    application = QApplication.instance() or QApplication([])
    application.setQuitOnLastWindowClosed(False)
    return application


@pytest.fixture
def headroom_window(tmp_path, monkeypatch, preview_application):
    from pure_rgb import live_preview, tasks, workflow_desktop, workflow_ui_model

    monkeypatch.setenv("NEGPY_USER_DIR", str(tmp_path / "negpy"))
    for module in (workflow_desktop, live_preview, tasks, workflow_ui_model):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(workflow_desktop, "setup", lambda *args: None)
    monkeypatch.setattr(workflow_desktop.WorkflowWindow, "install_glass", lambda self: None)
    window = workflow_desktop.WorkflowWindow(tmp_path / "project", srgb=True)
    window.show()
    preview_application.processEvents()
    window.maintenance_timer.stop()
    try:
        yield window
    finally:
        window.close()
        preview_application.processEvents()
