from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtGui import QColor, QColorSpace, QImage

from pure_rgb.repair_geometry import _transform, frame_descriptor
from pure_rgb.workflow_crop_preview import show_straighten_feedback
from pure_rgb.workflow_ui_model import with_straighten


@pytest.mark.parametrize("turned,trim", [(False, False), (True, False), (False, True)])
def test_feedback_moves_the_current_colour_managed_image_to_the_target_grid(turned, trim):
    photo = dict(id="one", engine="native", analysis_roi=[0, 0, 100, 60], source_shape=[60, 100, 3])
    before = dict(crop=False)
    if turned:
        before["output_orientation"] = dict(version=1, quarter_turns=1, flip_horizontal=True, flip_vertical=False)
    target = with_straighten(before, "native", {"geometry.fine_rotation": 25, "geometry.crop_to_valid": trim})
    doc = dict(roi=photo["analysis_roi"], source_shape=photo["source_shape"])
    old_matrix, size = _transform(frame_descriptor(before, doc, "native"))
    target_matrix, new_size = _transform(frame_descriptor(target, doc, "native"))
    point = np.array([61., 28., 1.])
    ox, oy, _ = old_matrix @ point
    tx, ty, _ = target_matrix @ point
    image = QImage(*size, QImage.Format.Format_RGB32)
    image.fill(QColor("black"))
    for x in range(-2, 3):
        for y in range(-2, 3):
            image.setPixelColor(round(ox) + x, round(oy) + y, QColor("red"))
    profile = QColorSpace(QColorSpace.NamedColorSpace.AdobeRgb)
    image.setColorSpace(profile)
    shown = dict(photo="one", engine="native", recipe=before, output_size=size)
    frames = []
    canvas = SimpleNamespace(current=image, fit_mode=True, split=False, photo_lens=None,
                             set_interactive_image=lambda frame, label: frames.append(frame))
    window = SimpleNamespace(canvas=canvas, current_photo=lambda: photo, shown_context=shown,
                             shown_display=(1, "off"), display_revision=1, proof_space="off",
                             compare=SimpleNamespace(isChecked=lambda: False),
                             canvas_stack=SimpleNamespace(currentWidget=lambda: canvas),
                             project=SimpleNamespace(repair_context=lambda: None))
    assert show_straighten_feedback(window, target)
    output, = frames
    assert [output.width(), output.height()] == new_size
    assert output.colorSpace() == profile
    assert output.pixelColor(round(tx), round(ty)).red() >= 235
    assert canvas.current is image and window.shown_context is shown
    assert not show_straighten_feedback(window, {**target, "exposure_ev": 0.5})
    shown["repair_plan_sha256"] = "repaired"
    assert not show_straighten_feedback(window, target)
    assert len(frames) == 1
