"""Zoom upgrades only the visible grid without moving the photograph."""

from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QWheelEvent
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication

from pure_rgb.preview_ui import Canvas, prepare_plugins


@pytest.fixture(scope="module")
def app():
    prepare_plugins()
    return QApplication.instance() or QApplication([])


def image(width, height, color):
    result = QImage(width, height, QImage.Format.Format_RGB888)
    result.fill(QColor(color))
    return result


@pytest.fixture
def detail_canvas(app, monkeypatch):
    canvas = Canvas()
    canvas.resize(800, 500)
    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: 2.0)
    canvas.set_detail_enabled(True)
    canvas.sample_scale = 9
    canvas.set_output_size(11994, 7994)
    base = image(1333, 889, "#404040")
    canvas.set_images(base, base, "generated", reset=True)
    canvas.show()
    app.processEvents()
    yield canvas
    canvas.clear_detail()
    canvas.close()
    app.processEvents()


def wheel(canvas, point, amount=120):
    event = QWheelEvent(point, point, QPoint(), QPoint(0, amount),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(canvas, event)


def source_at(canvas, point):
    return (point - canvas.origin) * (canvas.sample_scale / canvas.zoom)


def tile_for(request, color):
    x0, y0, x1, y1 = request["roi"]
    step = request["sample_step"]
    return image((x1 - x0 + step - 1) // step,
                 (y1 - y0 + step - 1) // step, color)


def test_wheel_debounces_detail_and_keeps_pointer_source_position(detail_canvas):
    canvas = detail_canvas
    spy = QSignalSpy(canvas.detail_requested)
    full = QSignalSpy(canvas.full_resolution_requested)
    point = QPointF(275, 180)
    before = source_at(canvas, point)
    for _ in range(4):
        wheel(canvas, point)
        after = source_at(canvas, point)
        assert after.x() == pytest.approx(before.x())
        assert after.y() == pytest.approx(before.y())
    assert not spy
    QTest.qWait(220)
    assert len(spy) == 1 and not full
    request = spy[0][0]
    assert request["sample_step"] < canvas.sample_scale
    assert request["source_size"] == [11994, 7994]
    assert request["roi"][2] <= 11994 and request["roi"][3] <= 7994
    assert canvas.current.width() == 1333


def test_actual_requests_only_viewport_and_preserves_its_center(detail_canvas):
    canvas = detail_canvas
    full = QSignalSpy(canvas.full_resolution_requested)
    details = QSignalSpy(canvas.detail_requested)
    center = QPointF(canvas.width() / 2, canvas.height() / 2)
    before = source_at(canvas, center)
    canvas.actual()
    QTest.qWait(20)
    request = details[0][0]
    assert not full and request["sample_step"] == 1
    assert canvas.zoom * canvas.devicePixelRatioF() / canvas.sample_scale == 1
    assert request["roi"][2] - request["roi"][0] < 11994
    assert source_at(canvas, center).x() == pytest.approx(before.x(), abs=0.5)
    assert source_at(canvas, center).y() == pytest.approx(before.y(), abs=0.5)


def test_preview_double_click_toggles_pointer_anchored_100_percent_and_fit(detail_canvas):
    canvas = detail_canvas
    click = QPoint(275, 180)
    fit = (canvas.zoom, QPointF(canvas.origin))
    before = source_at(canvas, QPointF(click))
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=click)
    assert not canvas.fit_mode
    assert canvas.zoom * canvas.devicePixelRatioF() / canvas.sample_scale == 1
    after = source_at(canvas, QPointF(click))
    assert after.x() == pytest.approx(before.x(), abs=0.5)
    assert after.y() == pytest.approx(before.y(), abs=0.5)
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=click)
    assert canvas.fit_mode and (canvas.zoom, canvas.origin) == fit


def test_detail_arrival_changes_neither_zoom_origin_nor_base(detail_canvas):
    canvas = detail_canvas
    canvas.actual()
    canvas._request_detail()
    request = dict(canvas._detail_pending)
    base = canvas.current.cacheKey()
    pose = (canvas.zoom, QPointF(canvas.origin))
    high = tile_for(request, "#ffb000")
    assert canvas.set_detail_images(high, high, request["roi"],
                                    request["sample_step"], request["request_id"])
    assert canvas.current.cacheKey() == base
    assert canvas.zoom == pose[0] and canvas.origin == pose[1]


def test_clear_and_new_base_reject_late_detail(detail_canvas):
    canvas = detail_canvas
    canvas.actual()
    canvas._request_detail()
    request = dict(canvas._detail_pending)
    high = tile_for(request, "#ffffff")
    canvas.clear_detail()
    assert not canvas.set_detail_images(high, high, request["roi"], 1, request["request_id"])
    canvas._request_detail()
    newer = dict(canvas._detail_pending)
    canvas.set_images(image(1333, 889, "#202020"), None, "new recipe")
    assert not canvas.set_detail_images(tile_for(newer, "#ffffff"), None,
                                        newer["roi"], newer["sample_step"], newer["request_id"])


def test_pan_uses_old_detail_until_new_viewport_is_ready(detail_canvas):
    canvas = detail_canvas
    canvas.actual()
    canvas._request_detail()
    first = dict(canvas._detail_pending)
    high = tile_for(first, "#ffff00")
    canvas.set_detail_images(high, high, first["roi"], 1, first["request_id"])
    old_detail = canvas._detail_current.cacheKey()
    canvas.mousePressEvent(SimpleNamespace(button=lambda: Qt.MouseButton.LeftButton,
                                           position=lambda: QPointF(300, 200)))
    canvas.mouseMoveEvent(SimpleNamespace(position=lambda: QPointF(700, 200)))
    canvas.mouseReleaseEvent(SimpleNamespace())
    QTest.qWait(20)
    second = canvas._detail_pending
    assert second is not None and second["roi"] != first["roi"]
    assert canvas._detail_current.cacheKey() == old_detail


def test_same_view_does_not_request_duplicate_and_failure_allows_retry(detail_canvas):
    canvas = detail_canvas
    spy = QSignalSpy(canvas.detail_requested)
    canvas.actual()
    canvas._request_detail()
    first = dict(canvas._detail_pending)
    canvas._request_detail()
    assert len(spy) == 1
    canvas.detail_failed(first["request_id"])
    canvas._request_detail()
    assert len(spy) == 2 and spy[1][0]["request_id"] > first["request_id"]


def test_tile_budget_covers_view_by_coarser_lod(detail_canvas):
    canvas = detail_canvas
    canvas.detail_max_pixels = 500_000
    canvas.zoom, canvas.fit_mode = canvas.sample_scale / 4, False
    canvas._request_detail()
    request = canvas._detail_pending
    assert request["sample_step"] > 1
    x0, y0, x1, y1 = request["roi"]
    step = request["sample_step"]
    assert ((x1 - x0 + step - 1) // step) * ((y1 - y0 + step - 1) // step) <= 500_000
    visible = canvas._detail_view()
    assert x0 <= visible["roi"][0] and y0 <= visible["roi"][1]
    assert x1 >= visible["roi"][2] and y1 >= visible["roi"][3]


def test_nonmultiple_tile_extent_is_clipped_without_rescaling(detail_canvas):
    canvas = detail_canvas
    canvas.actual()
    canvas._request_detail()
    request = canvas._detail_pending
    request.update(roi=[100, 100, 105, 104], sample_step=2)
    assert canvas.set_detail_images(image(3, 2, "#f0f0f0"), None,
                                    [100, 100, 105, 104], 2, request["request_id"])
    calls = []
    painter = SimpleNamespace(save=lambda: None, restore=lambda: None,
                              setClipRect=lambda rect, _: calls.append(("clip", QRectF(rect))),
                              drawImage=lambda rect, _: calls.append(("image", QRectF(rect))))
    canvas._paint_detail(painter, canvas._detail_current)
    scale = canvas.zoom / canvas.sample_scale
    assert calls[0][1].width() == pytest.approx(5 * scale)
    assert calls[1][1].width() == pytest.approx(6 * scale)


def test_ab_comparison_overlays_corresponding_high_resolution_tile(app):
    canvas = Canvas()
    canvas.resize(200, 180)
    canvas.set_detail_enabled(True)
    canvas.sample_scale = 5
    canvas.set_output_size(100, 100)
    canvas.set_images(image(20, 20, "#ff0000"), image(20, 20, "#0000ff"), "generated")
    canvas.show()
    app.processEvents()
    canvas.zoom, canvas.origin, canvas.fit_mode = 5, QPointF(50, 40), False
    canvas.split, canvas.fraction = True, 0.5
    canvas._request_detail()
    request = canvas._detail_pending
    canvas.set_detail_images(tile_for(request, "#ffff00"), tile_for(request, "#00ffff"),
                             request["roi"], 1, request["request_id"])
    app.processEvents()
    painted = canvas.grab().toImage()
    dpr = painted.devicePixelRatio()
    assert painted.pixelColor(round(90 * dpr), round(90 * dpr)).name() == "#00ffff"
    assert painted.pixelColor(round(110 * dpr), round(90 * dpr)).name() == "#ffff00"
    canvas.close()


def test_legacy_canvas_actual_protocol_remains_unchanged(app):
    canvas = Canvas()
    canvas.sample_scale = 9
    canvas.set_images(image(100, 80, "#202020"), None, "legacy")
    full, details = QSignalSpy(canvas.full_resolution_requested), QSignalSpy(canvas.detail_requested)
    canvas.actual()
    assert len(full) == 1 and not details
    canvas.close()


def test_actual_keeps_one_to_one_when_view_is_larger_than_tile_budget(detail_canvas):
    canvas = detail_canvas
    canvas.detail_max_pixels = 32_000
    canvas.actual()
    canvas._request_detail()
    request = canvas._detail_pending
    assert request["sample_step"] == 1 and request["center_only"] is True
    x0, y0, x1, y1 = request["roi"]
    assert (x1 - x0) * (y1 - y0) <= 32_000
    center = source_at(canvas, QPointF(canvas.width() / 2, canvas.height() / 2))
    assert x0 <= center.x() < x1 and y0 <= center.y() < y1


def test_unknown_output_grid_uses_one_legacy_full_request_not_guessed_size(detail_canvas):
    canvas = detail_canvas
    canvas.set_output_size(None, None)
    full, details = QSignalSpy(canvas.full_resolution_requested), QSignalSpy(canvas.detail_requested)
    canvas.actual()
    canvas._request_detail()
    canvas._request_detail()
    assert len(full) == 1 and not details
    canvas.clear_detail()
    canvas._request_detail()
    assert len(full) == 2


def test_detail_metadata_must_match_requested_grid(detail_canvas):
    canvas = detail_canvas
    canvas.actual()
    canvas._request_detail()
    request = canvas._detail_pending
    high = tile_for(request, "#ffffff")
    wrong = list(request["roi"])
    wrong[0] += 1
    with pytest.raises(ValueError, match="不一致"):
        canvas.set_detail_images(high, high, wrong, request["sample_step"], request["request_id"])


def test_return_to_previous_exact_view_uses_tile_and_rejects_late_request(detail_canvas):
    canvas = detail_canvas
    canvas.actual()
    origin = QPointF(canvas.origin)
    requests = QSignalSpy(canvas.detail_requested)

    def settle(color):
        canvas._request_detail()
        req = canvas._detail_pending
        tile = tile_for(req, color)
        assert canvas.set_detail_images(tile, tile, req["roi"], req["sample_step"], req["request_id"])
        return tile.cacheKey()

    first = settle("#aa00aa")
    canvas.origin += QPointF(400, 0)
    settle("#aabbaa")
    canvas.origin += QPointF(400, 0)
    canvas._request_detail()
    pending = canvas._detail_pending.copy()
    canvas.origin = origin
    canvas._request_detail()
    assert len(requests) == 3 and canvas._detail_current.cacheKey() == first
    assert not canvas.detail_pending(pending["request_id"])
    assert not canvas.set_detail_images(tile_for(pending, "red"), None, pending["roi"],
                                        pending["sample_step"], pending["request_id"])
    canvas.clear_detail()
    canvas._request_detail()
    assert len(requests) == 4


def test_fit_round_trip_restores_tile_only_for_same_base(detail_canvas):
    canvas = detail_canvas
    requests = QSignalSpy(canvas.detail_requested)
    reused = QSignalSpy(canvas.detail_reused)
    canvas.actual()
    canvas._request_detail()
    req = requests[0][0]
    tile = tile_for(req, "#775511")
    assert canvas.set_detail_images(tile, None, req["roi"], 1, req["request_id"])

    canvas.fit()
    assert canvas._detail_current is None
    canvas.actual()
    canvas._request_detail()
    assert len(requests) == 1 and len(reused) == 1
    assert canvas._detail_current.cacheKey() == tile.cacheKey()

    canvas.fit()
    base = image(1333, 889, "#808080")
    canvas.set_images(base, base, "next edit")
    canvas.actual()
    canvas._request_detail()
    assert len(requests) == 2 and canvas._detail_current is None
