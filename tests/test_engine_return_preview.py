"""Exercise engine switches through the desktop selector with a real retained RGB16 fit."""

import time

import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest

from pure_rgb import workflow_render
from pure_rgb.preview_data import verified_pixels
from pure_rgb.preview_fit_transport import write_fit_records
from pure_rgb.workflow_desktop import WorkflowWindow
from pure_rgb.workflow_retained_fit import fit_key


pytest_plugins = ("headroom_preview_fixtures",)


def wait_until(predicate):
    deadline = time.monotonic() + 5
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate()


@pytest.fixture
def engine_return(headroom_window, generated_triplet, tmp_path, monkeypatch):
    window = headroom_window
    recipe, _ = generated_triplet
    requests = []
    monkeypatch.setattr(window.live, "submit", requests.append)
    monkeypatch.setattr(window.capture_feedback, "submit", lambda request: False)
    monkeypatch.setattr(window, "queue_idle_previews", lambda *args: None)
    window.project.add_photo(recipe["raw"], "rgb")
    window.project.set_recipe(recipe)
    job = window.project.enqueue()
    directory = window.project.workspace.root / "runs" / job["id"]
    report = workflow_render.render(dict(recipe=job["recipe"], inputs=job["inputs"],
                                         directory=str(directory), only_mode="native"))
    window.project.completed(job["id"])
    window.set_stage(3)
    pixels, profile = verified_pixels(report["results"]["native"])
    context = window.preview_context()
    height, width = pixels.shape[:2]
    context["output_size"] = [width, height]
    context["reference_deferred"] = True
    key = fit_key(window.project.preview_base(), context, None, window.native_fit_edge)
    assert key
    variant = window.retained_fits.variant(key, False)
    fit = pixels[::4, ::4]
    records = write_fit_records(tmp_path, 890, fit, fit, profile)
    lease = window.snapshot_store.prepare(*records, context, 4, own_files=False)
    try:
        window.retained_fits.save(variant, lease)
    finally:
        lease.release()
    window.engine_choice.setCurrentIndex(window.engine_choice.findData("flex"))
    assert window.project.photo()["engine"] == "flex"
    requests.clear()
    return window, requests, variant


@pytest.mark.parametrize("idle_previews", [True, False])
def test_return_in_fit_view_displays_cached_engine_without_rendering(engine_return, idle_previews, monkeypatch):
    window, requests, variant = engine_return
    window.performance["idle_previews"] = idle_previews
    starts = []
    monkeypatch.setattr(window.live, "prepare_runtime", lambda: starts.append(True))
    window.engine_choice.setCurrentIndex(window.engine_choice.findData("native"))
    wait_until(lambda: (window.shown_context or {}).get("retained_fit") == variant)
    assert window.canvas.fit_mode and window.canvas.sample_scale == 4
    assert window.shown_context["recipe_sha256"] == window.preview_context()["recipe_sha256"]
    assert not requests
    assert bool(starts) is idle_previews


def test_preparing_runtime_does_not_read_a_photo_and_is_released_on_close(headroom_window, monkeypatch):
    from PyQt6.QtCore import QProcess
    from pure_rgb import live_preview

    class WaitingProcess(QProcess):
        def start(self, program, arguments):
            super().start("/bin/cat", [])

    monkeypatch.setattr(live_preview, "QProcess", WaitingProcess)
    live = headroom_window.live
    live.prepare_runtime()
    wait_until(lambda: live.process.state() == QProcess.ProcessState.Running)
    worker = live.process
    live.invalidate(live.latest + 1)
    live.prepare_runtime()
    assert live.process is worker and not live.active and not live.pending and not live.cached_source_context
    assert not worker.bytesToWrite() and not worker.bytesAvailable()
    live.shutdown()
    wait_until(lambda: live.process is None)


def test_return_uses_verified_fit_then_requests_only_visible_pixels_at_100_percent(engine_return):
    window, requests, variant = engine_return
    image = QImage(400, 30, QImage.Format.Format_RGB32)
    image.fill(0)
    window.canvas.set_images(image, None, "Flex", reset=True)
    window.canvas.sample_scale = 4
    window.canvas.actual(QPointF(120, 90))
    origin = QPointF(window.canvas.origin)

    window.engine_choice.setCurrentIndex(window.engine_choice.findData("native"))
    wait_until(lambda: (window.shown_context or {}).get("retained_fit") == variant)
    assert window.shown_context["engine"] == "native"
    assert window.canvas.sample_scale == 4 and not window.canvas.fit_mode and window.canvas.origin == origin
    assert window.current_record is None and "NegPy" in window.canvas.mode_text
    wait_until(lambda: bool(requests))
    assert all(p.get("viewport") and p["mode"] == "native" and not p["full_resolution"] for p in requests)
    assert requests[-1]["viewport"]["sample_step"] == 1


def test_return_to_cached_engine_never_requests_a_second_frame(engine_return):
    window, requests, variant = engine_return
    window.engine_choice.setCurrentIndex(window.engine_choice.findData("native"))
    wait_until(lambda: (window.shown_context or {}).get("retained_fit") == variant)
    from PyQt6.QtCore import QCoreApplication
    QCoreApplication.processEvents()
    assert window.canvas.reference is None and not window.canvas.split
    assert not requests and not window.preview_timer.isActive()


def test_late_cached_display_cannot_replace_new_engine_or_its_metering(engine_return, monkeypatch):
    window, _, variant = engine_return
    work = []
    latest = window.retained_fits.latest
    monkeypatch.setattr(window.retained_fits, "latest",
                        lambda key, *, review: {**latest(key, review=review), "metering": "late-receipt"})
    monkeypatch.setattr(window.retained_fits, "metering", lambda *args: {"from": "superseded Native fit"})
    monkeypatch.setattr(WorkflowWindow, "_start_display_work",
                        lambda host, reader, *callbacks: work.append(reader))
    window.engine_choice.setCurrentIndex(window.engine_choice.findData("native"))
    assert len(work) == 1, window.last_error
    monkeypatch.setattr(window.retained_fits, "latest", latest)
    window.engine_choice.setCurrentIndex(window.engine_choice.findData("flex"))
    calls = []
    monkeypatch.setattr(window.project, "remember_preview_metering", lambda *args: calls.append(args))
    work[0].run()
    assert (window.shown_context or {}).get("retained_fit") != variant
    assert window.project.photo()["engine"] == "flex" and not calls


def test_changed_native_recipe_requests_a_fresh_preview(engine_return):
    window, requests, variant = engine_return
    photo = window.project.photo()
    photo["drafts"]["native"]["exposure_ev"] = -0.5
    window.engine_choice.setCurrentIndex(window.engine_choice.findData("native"))
    assert requests and requests[-1]["draft_recipe"]["exposure_ev"] == -0.5
    assert not requests[-1]["full_resolution"]
    assert (window.shown_context or {}).get("retained_fit") != variant


def test_undo_restores_exact_edit_without_new_render_and_redo_renders_uncached_value(engine_return):
    window, requests, variant = engine_return
    window.engine_choice.setCurrentIndex(window.engine_choice.findData("native"))
    wait_until(lambda: (window.shown_context or {}).get("retained_fit") == variant)
    original = window.canvas.current.copy()
    changed = {**window.project.recipe(), "exposure_ev": -0.5}
    window.project.set_recipe(changed, label="测试曝光")
    window.schedule_preview()
    wait_until(lambda: bool(requests))
    assert requests[-1]["draft_recipe"]["exposure_ev"] == -0.5

    requests.clear()
    window.undo_edit()
    wait_until(lambda: window.shown_context["generation"] == window.token)
    assert window.shown_context["retained_fit"] == variant and window.canvas.current == original
    assert not window.preview_timer.isActive() and not requests

    window.redo_edit()
    wait_until(lambda: bool(requests))
    assert requests[-1]["draft_recipe"]["exposure_ev"] == -0.5
