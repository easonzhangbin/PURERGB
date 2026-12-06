"""Display snapshots survive worker handoff and remain independent of edits."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import threading
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtGui import QImage
import tifffile

from pure_rgb.workflow_display import named_reference_profile, resolve_display_target
from pure_rgb.workflow_display_cache import DisplayImageCache
from pure_rgb.workflow_preview_snapshot import PreviewSnapshotStore


def record(tmp_path, name="source", value=65535):
    path = tmp_path / (name + ".tiff")
    pixels = np.zeros((8, 12, 3), dtype=np.uint16)
    pixels[..., 0], pixels[..., 1], pixels[..., 2] = value, 2000, 16000
    icc = named_reference_profile("adobe-rgb")
    tifffile.imwrite(path, pixels, photometric="rgb", metadata=None,
                     extratags=[(34675, "B", len(icc), icc, False)])
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def context(generation=1, photo="photo-a"):
    return dict(photo=photo, engine="native", recipe_sha256="fixture-recipe",
                recipe={}, generation=generation)


def test_owned_snapshot_survives_original_preview_deletion_and_owns_one_copy(tmp_path):
    source = record(tmp_path)
    store = PreviewSnapshotStore(tmp_path / "snapshots")
    lease = store.prepare(source, source, context(), 3)
    assert lease.current["path"] == lease.reference["path"]
    assert len(list(lease.entry.directory.iterdir())) == 1
    assert store.publish(lease)
    lease.release()
    Path(source["path"]).unlink()
    reader = store.acquire()
    assert reader.sample_step == 3 and reader.context == context()
    assert hashlib.sha256(Path(reader.current["path"]).read_bytes()).hexdigest() == source["sha256"]
    reader.release()
    store.close()
    assert not list(store.root.iterdir())


def test_lease_metadata_isolated_from_callers_and_replacement_waits_for_readers(tmp_path):
    source = record(tmp_path)
    other = record(tmp_path, "other", value=45000)
    store = PreviewSnapshotStore(tmp_path / "snapshots")
    first = store.prepare(source, source, context())
    store.publish(first)
    first.release()
    reader = store.acquire()
    directory = reader.entry.directory
    reader.current["path"] = "changed"
    reader.context["recipe"]["exposure"] = 99
    assert reader.current["path"] != "changed" and reader.context["recipe"] == {}
    second = store.prepare(other, source, context(2))
    assert store.publish(second)
    second.release()
    assert directory.exists()
    reader.release()
    reader.release()
    assert not directory.exists()
    store.close()


def test_out_of_order_render_completion_cannot_replace_newer_snapshot(tmp_path):
    source = record(tmp_path)
    store = PreviewSnapshotStore(tmp_path / "snapshots")
    older = store.prepare(source, source, context(1))
    newer = store.prepare(source, source, context(2))
    assert store.publish(newer)
    assert not store.publish(older)
    older.release()
    newer.release()
    active = store.acquire()
    assert active.context["generation"] == 2
    active.release()
    store.close()


def test_clear_rejects_late_publication_but_preserves_an_active_reader(tmp_path):
    source = record(tmp_path)
    store = PreviewSnapshotStore(tmp_path / "snapshots")
    pending = store.prepare(source, source, context())
    store.publish(pending)
    reader = store.acquire()
    store.clear()
    assert store.acquire() is None
    assert not store.publish(pending)
    pending.release()
    assert Path(reader.current["path"]).exists()
    reader.release()
    assert not list(store.root.iterdir())


@pytest.mark.parametrize("operation", ["clear", "close"])
def test_clear_or_close_during_copy_cancels_handoff_without_leaking_files(
    tmp_path, monkeypatch, operation,
):
    source = record(tmp_path)
    store = PreviewSnapshotStore(tmp_path / "snapshots")
    copied, resume = threading.Event(), threading.Event()
    original = store._copy

    def paused_copy(*args):
        result = original(*args)
        copied.set()
        assert resume.wait(5)
        return result

    monkeypatch.setattr(store, "_copy", paused_copy)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(store.prepare, source, source, context())
        assert copied.wait(5)
        getattr(store, operation)()
        resume.set()
        with pytest.raises(ValueError, match="取消"):
            pending.result(timeout=5)
    assert not store.entries and not list(store.root.iterdir())


def test_copy_detects_changed_source_and_cleans_partial_handoff(tmp_path):
    source = record(tmp_path)
    Path(source["path"]).write_bytes(b"changed after render")
    store = PreviewSnapshotStore(tmp_path / "snapshots")
    with pytest.raises(ValueError, match="改变"):
        store.prepare(source, source, context())
    assert not store.entries and not list(store.root.iterdir())


def test_saved_records_are_borrowed_and_never_removed_on_close(tmp_path):
    source = record(tmp_path)
    expected = Path(source["path"]).read_bytes()
    store = PreviewSnapshotStore(tmp_path / "snapshots")
    lease = store.prepare(source, source, context(), own_files=False)
    assert lease.current == source and not list(lease.entry.directory.iterdir())
    store.publish(lease)
    store.close(force=True)
    lease.release()
    lease.release()
    assert Path(source["path"]).read_bytes() == expected
    assert store.acquire() is None and not store.publish(lease)
    with pytest.raises(ValueError, match="关闭"):
        store.prepare(source, source, context())


class CapturedPool:
    def __init__(self):
        self.work = []

    def start(self, work):
        self.work.append(work)


def display_host(tmp_path):
    """Exercise the actual async display callbacks without native UI lifetime."""
    from pure_rgb.workflow_desktop import WorkflowWindow

    display = resolve_display_target(object(), native_reader=lambda _: dict(
        surface_icc=named_reference_profile("display-p3"),
        monitor_icc=named_reference_profile("display-p3"),
        screen_name="fixture", screen_id=1,
    ))
    host = SimpleNamespace(
        geometry_role=None,
        token=1, display_serial=0, display_revision=0, closing=False,
        current_record=None, display_icc=display.icc, display_target=display,
        proof_space="off", display_preferences=tmp_path / "display.json",
        display_cache=DisplayImageCache(), pool=CapturedPool(),
        snapshot_store=PreviewSnapshotStore(tmp_path / "snapshots"),
        pending_actual=False, shown_context=None, tone_visible_context=None, errors=[], discarded=[],
        project=SimpleNamespace(photo=lambda: dict(engine="native")),
        live=SimpleNamespace(active=None, pending=None),
    )
    host.current_photo = lambda: dict(id="photo-a", engine="native", initial_job=None)
    host.preview_context = lambda: context(host.token)
    host.canvas = SimpleNamespace(current=None, reference=None, fit_mode=True, zoom=1,
                                  sample_scale=1, clear_detail=lambda: None,
                                  set_interactive_image=lambda _image: None,
                                  set_output_size=lambda *args: None)

    def set_images(current, reference, label, **kwargs):
        host.canvas.current, host.canvas.reference = current, reference

    host.canvas.set_images = set_images
    host.preview_failed = lambda *args: host.errors.append(args)
    host.base_display_failed = host.preview_failed
    host.error = host.preview_failed
    host.show_preview_notice = lambda *args: None
    host.status_message = lambda *args: None
    host.mark_preview_pending = lambda: None
    host.set_preview_updating = lambda *args: None
    host.image_presented = SimpleNamespace(emit=lambda: None)
    host.queue_idle_previews = lambda: None
    host.live.discard = host.discarded.append
    for name in ("load_records", "refresh_display_snapshot", "proof_changed"):
        setattr(host, name, MethodType(getattr(WorkflowWindow, name), host))
    return host


def test_proof_switch_uses_owned_snapshot_during_unsaved_edits_without_render(tmp_path):
    host = display_host(tmp_path)
    source = record(tmp_path)
    lease = host.snapshot_store.prepare(source, source, context())
    host.snapshot_store.publish(lease)
    lease.release()
    Path(source["path"]).unlink()
    host.proof_changed("srgb")
    assert host.token == 1 and len(host.pool.work) == 1
    host.pool.work[0].run()
    assert not host.errors and isinstance(host.canvas.current, QImage)
    assert host.canvas.current.colorSpace().iccProfile() == host.display_target.icc
    assert host.shown_context == context()
    assert not host.discarded
    host.snapshot_store.close()


def test_deferred_comparison_stays_hidden_until_matching_reference_is_loaded(tmp_path, monkeypatch):
    from pure_rgb.workflow_desktop import QTimer, WorkflowWindow

    host = display_host(tmp_path)
    source, reference = record(tmp_path), record(tmp_path, "reference", 5000)
    host.compare = SimpleNamespace(checked=False, isChecked=lambda: host.compare.checked)
    host.tasks = SimpleNamespace(busy=False)
    host.preview_timer = SimpleNamespace(isActive=lambda: False)
    host.canvas.update = lambda: None
    host.canvas.refresh_detail_comparison = lambda: None
    requests, queued = [], []
    host.request_preview = lambda **kwargs: requests.append(kwargs)
    monkeypatch.setattr(QTimer, "singleShot", lambda _, callback: queued.append(callback))
    for name in ("_comparison_frame_matches", "_sync_comparison", "_request_comparison", "toggle_compare"):
        setattr(host, name, MethodType(getattr(WorkflowWindow, name), host))

    host.load_records(source, source, temporary=dict(token=1, reference_deferred=True), context=context())
    host.compare.checked = True
    host.toggle_compare()
    assert not requests and not host.canvas.split
    host.pool.work[-1].run()
    assert host.shown_context["reference_deferred"] and host.canvas.current is not None
    assert host.canvas.reference is None and not host.canvas.split and not requests
    assert len(queued) == 1
    host.compare.checked = False
    host.toggle_compare()
    queued.pop()()
    assert not requests and not host.canvas.split
    host.proof_changed("srgb")
    host.pool.work[-1].run()
    assert host.canvas.reference is None and host.shown_context["reference_deferred"]

    host.compare.checked = True
    host.toggle_compare()
    assert requests == [{"tone_edit": False}]
    assert host.canvas.reference is None and not host.canvas.split

    host.token = 2
    host.load_records(source, reference, temporary=dict(token=2), context=context(2))
    late = host.pool.work[-1]
    host.token = 3
    late.run()
    assert not host.canvas.split and host.canvas.reference is None

    host.load_records(source, reference, temporary=dict(token=3), context=context(3))
    host.pool.work[-1].run()
    assert host.canvas.split and host.canvas.reference != host.canvas.current
    assert host.canvas.reference.colorSpace().iccProfile() == host.display_target.icc
    assert host.shown_context == context(3)
    host.compare.checked = False
    host.toggle_compare()
    assert not host.canvas.split and requests == [{"tone_edit": False}]
    host.snapshot_store.close()


def test_repeated_proof_change_rejects_late_old_conversion_and_releases_leases(tmp_path):
    host = display_host(tmp_path)
    source = record(tmp_path)
    lease = host.snapshot_store.prepare(source, source, context())
    host.snapshot_store.publish(lease)
    lease.release()
    host.proof_changed("srgb")
    host.proof_changed("adobe-rgb")
    assert host.token == 1 and len(host.pool.work) == 2
    host.pool.work[0].run()
    assert host.canvas.current is None
    host.pool.work[1].run()
    expected = host.display_cache.get_image(source, host.display_target, proof="adobe-rgb")
    assert host.canvas.current == expected and not host.errors
    assert host.snapshot_store.latest.readers == 1
    host.snapshot_store.close()


def test_render_handoff_finishing_after_proof_switch_refreshes_newest_display(tmp_path):
    host = display_host(tmp_path)
    source = record(tmp_path)
    host.load_records(source, source, temporary=dict(token=1), context=context())
    # There is no published snapshot until this read finishes. Its old proof
    # conversion must publish only its source, then schedule the latest proof.
    host.proof_changed("srgb")
    host.pool.work[0].run()
    assert host.canvas.current is None
    assert len(host.pool.work) == 2
    host.pool.work[1].run()
    expected = host.display_cache.get_image(source, host.display_target, proof="srgb")
    assert host.canvas.current == expected and not host.errors
    assert host.discarded == [dict(token=1)]
    assert host.snapshot_store.latest.readers == 1
    host.snapshot_store.close()


def test_photo_change_clear_prevents_old_display_refresh(tmp_path):
    host = display_host(tmp_path)
    source = record(tmp_path)
    lease = host.snapshot_store.prepare(source, source, context(photo="previous-photo"))
    host.snapshot_store.publish(lease)
    lease.release()
    # The caller also clears at selection. The context check protects the
    # interval before that selection work and future callers of this method.
    assert not host.refresh_display_snapshot()
    assert not host.pool.work
    host.snapshot_store.clear()
    assert not host.refresh_display_snapshot()
    host.snapshot_store.close()


def test_proof_of_shown_snapshot_can_finish_while_new_draft_is_pending(tmp_path):
    host = display_host(tmp_path)
    source = record(tmp_path)
    lease = host.snapshot_store.prepare(source, source, context())
    host.snapshot_store.publish(lease)
    lease.release()
    host.proof_changed("srgb")
    host.token += 1
    host.preview_context = lambda: {**context(host.token), "recipe_sha256": "edited-draft"}
    host.live.active = dict(token=host.token)
    stale_notices = []
    host.mark_preview_pending = lambda: stale_notices.append(True)
    host.pool.work[0].run()
    assert not host.errors and host.canvas.current is not None
    assert host.shown_context["recipe_sha256"] == "fixture-recipe"
    assert stale_notices == [True]
    host.snapshot_store.close()


def test_photo_change_while_display_reads_rejects_old_photo_completion(tmp_path):
    host = display_host(tmp_path)
    source = record(tmp_path)
    lease = host.snapshot_store.prepare(source, source, context())
    host.snapshot_store.publish(lease)
    lease.release()
    host.proof_changed("srgb")
    host.current_photo = lambda: dict(id="photo-b", engine="native", initial_job=None)
    host.token += 1
    host.snapshot_store.clear()
    host.pool.work[0].run()
    assert host.canvas.current is None and not host.errors
    assert not host.snapshot_store.entries


def test_borrowed_saved_file_is_still_verified_when_proof_changes(tmp_path):
    host = display_host(tmp_path)
    source = record(tmp_path)
    lease = host.snapshot_store.prepare(source, source, context(), own_files=False)
    host.snapshot_store.publish(lease)
    lease.release()
    Path(source["path"]).write_bytes(b"changed saved image")
    host.proof_changed("srgb")
    host.pool.work[0].run()
    assert host.errors and host.canvas.current is None
    assert host.snapshot_store.latest.readers == 1
    host.snapshot_store.close()


def test_released_verified_tiff_is_painted_before_the_deferred_panel_sync(tmp_path):
    host = display_host(tmp_path)
    source = record(tmp_path)
    events = []
    host.canvas.split = False
    host._tone_sync_pending = True
    host._tone_drag = None
    host.canvas.repaint = lambda: events.append(("paint", host.shown_context["generation"], host.canvas.current.size()))
    host.tone_control_sync_timer = SimpleNamespace(start=lambda delay: events.append(("panel", delay)))

    host.load_records(source, source, temporary={"token": 1}, context={**context(), "settled_drag": True})
    host.pool.work[-1].run()

    assert not host.errors
    assert [event[0] for event in events] == ["paint", "panel"]
    assert events[0][1] == host.token and events[0][2].width() == 12
    assert events[1] == ("panel", 0)
