"""Confirmed-mask repair survives new tones without importing old RGB values."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import ImageCms
import pytest
import tifffile

from pure_rgb import repair_replay as replay
from pure_rgb.native import sha256
from pure_rgb.preview_data import verified_pixels
from pure_rgb.preview_requests_v44 import PreviewSuperseded
from pure_rgb.repair_bridge import DEFAULT_BACKEND, backend_identity


@pytest.fixture(scope="module")
def backend():
    if not (DEFAULT_BACKEND / "runtime/node").is_file():
        pytest.skip("Installed PURE Neg runtime is required for the actual healer integration")
    return backend_identity()


@pytest.fixture
def case(tmp_path, backend):
    y, x = np.mgrid[:64, :64]
    old = np.stack([10000 + 20 * x + 30 * y + 1500 * c for c in range(3)], axis=-1).astype(np.uint16)
    current = np.rint(old * np.array([1.7, 1.4, 1.1]) + np.array([1500, 2400, 3300])).astype(np.uint16)
    mask = np.zeros((64, 64), np.uint8)
    mask[30:34, 30:34] = 255
    old[mask > 0] = current[mask > 0] = 65535
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    source_path, cleaned_path, mask_path = (tmp_path / name for name in ("old.tiff", "old-cleaned.tiff", "mask.tiff"))
    replay._write_tiff(source_path, old, icc)
    cleaned = old.copy()
    cleaned[mask > 0] = 18000
    replay._write_tiff(cleaned_path, cleaned, icc)
    tifffile.imwrite(mask_path, mask, photometric="minisblack", metadata=None)
    source = dict(path=str(source_path), sha256=sha256(source_path))
    receipt = dict(state="confirmed", source=source, revision=source["sha256"], backend=backend,
                   preview=dict(path=str(cleaned_path), sha256=sha256(cleaned_path),
                                shape=[64, 64, 3], mask_path=str(mask_path), mask_sha256=sha256(mask_path),
                                outside_mask_changed_pixels=0))
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"state": "complete", "source_shape": [64, 64, 3],
                                    "results": {"native": source}}))
    plan = dict(version=1, receipt_path=str(receipt_path), receipt_sha256=sha256(receipt_path),
                mask_path=str(mask_path), mask_sha256=sha256(mask_path), shape=[64, 64, 3],
                backend=backend, binding=dict(mode="native", inputs=[], calibration=None,
                                             geometry_key="a" * 64, source_shape=[64, 64, 3]),
                parent_manifest=dict(path=str(manifest), sha256=sha256(manifest)))
    return dict(plan=plan, old=old, pixels=current, icc=icc, mask=mask, root=tmp_path,
                receipt=receipt, preserved=[source_path, cleaned_path, mask_path, receipt_path, manifest])


def test_installed_healer_reuses_final_mask_on_new_tones_without_detection(case):
    snapshots = {path: path.read_bytes() for path in case["preserved"]}
    before = case["pixels"].copy()
    start = time.monotonic()
    actual, evidence = replay.replay_pixels(before, case["icc"], case["plan"], directory=case["root"] / "scratch")
    assert np.array_equal(before, case["pixels"])
    assert np.array_equal(actual[case["mask"] == 0], before[case["mask"] == 0])
    assert np.all(np.any(actual[case["mask"] > 0] != before[case["mask"] > 0], axis=1))
    old_healed, _ = replay.replay_pixels(case["old"], case["icc"], case["plan"], directory=case["root"] / "scratch")
    assert np.all(np.any(actual[case["mask"] > 0] != old_healed[case["mask"] > 0], axis=1))
    assert evidence["detector_calls"] == 0 and evidence["outside_mask_changed_pixels"] == 0
    assert evidence["mask_pixels"] == evidence["changed_pixels"] == 16
    assert evidence["quality"] == "full-resolution" and evidence["plan_hash"]
    assert {path: path.read_bytes() for path in snapshots} == snapshots
    assert not list((case["root"] / "scratch").iterdir())
    # A tiny preview must not inherit the tens-of-seconds detector latency.
    assert time.monotonic() - start < 10


def test_record_publishes_new_verified_tiff_and_receipt_preserving_baseline(case):
    baseline = case["root"] / "new-tone.tiff"
    replay._write_tiff(baseline, case["pixels"], case["icc"])
    source = dict(path=str(baseline), sha256=sha256(baseline))
    record = replay.replay_record(source, case["plan"], directory=case["root"] / "derived")
    pixels, icc = verified_pixels(record)
    assert icc == case["icc"] and pixels.dtype == np.uint16
    assert np.array_equal(pixels[case["mask"] == 0], case["pixels"][case["mask"] == 0])
    assert sha256(baseline) == source["sha256"] and record["path"] != source["path"]
    assert record["repair_replay"]["source_sha256"] == source["sha256"]
    assert record["source_sha256"] == source["sha256"] and record["repair_plan"] == case["plan"]
    receipt = json.loads(Path(record["replay_receipt"]).read_text())
    assert receipt["state"] == "confirmed" and receipt["revision"] == source["sha256"]
    assert receipt["preview"]["sha256"] == record["sha256"]
    assert receipt["provenance"]["plan_hash"] == record["repair_replay"]["plan_hash"]


def test_helper_metadata_changes_do_not_discard_an_authenticated_repair(case, monkeypatch):
    original = replay._run_helper

    def metadata_changed(root, scratch, request, progress):
        result = original(root, scratch, request, progress)
        for key in ("input", "mask"):
            Path(request[key]).chmod(0o600)
        return result

    monkeypatch.setattr(replay, "_run_helper", metadata_changed)
    actual, evidence = replay.replay_pixels(case["pixels"], case["icc"], case["plan"],
                                            directory=case["root"] / "metadata")
    assert evidence["changed_pixels"] == 16 and evidence["outside_mask_changed_pixels"] == 0
    np.testing.assert_array_equal(actual[case["mask"] == 0], case["pixels"][case["mask"] == 0])


def test_byte_changes_still_fail_after_a_file_identity_change(tmp_path):
    path = tmp_path / "evidence.bin"
    path.write_bytes(b"original evidence")
    evidence = [(path, replay._identity(path), sha256(path))]
    path.write_bytes(b"changed evidence!")
    with pytest.raises(ValueError, match="内容发生变化"):
        replay._unchanged(evidence)


@pytest.mark.parametrize("field", ["receipt_sha256", "mask_sha256"])
def test_bad_plan_hash_is_rejected_before_node(case, monkeypatch, field):
    plan = deepcopy(case["plan"])
    plan[field] = "0" * 64
    monkeypatch.setattr(replay, "_run_helper", lambda *args: pytest.fail("Node must not start"))
    with pytest.raises(ValueError):
        replay.replay_pixels(case["pixels"], case["icc"], plan, directory=case["root"])


def test_receipt_content_change_invalidates_identity_cache(case, monkeypatch):
    replay._verified_plan(case["plan"])
    path = Path(case["plan"]["receipt_path"])
    receipt = json.loads(path.read_text())
    receipt["state"] = "ready"
    path.write_text(json.dumps(receipt))
    monkeypatch.setattr(replay, "_run_helper", lambda *args: pytest.fail("Node must not start"))
    with pytest.raises(ValueError):
        replay.replay_pixels(case["pixels"], case["icc"], case["plan"], directory=case["root"])


def test_mask_change_invalidates_identity_cache(case):
    replay._verified_plan(case["plan"])
    mask = case["mask"].copy()
    mask[2, 2] = 255
    tifffile.imwrite(case["plan"]["mask_path"], mask, photometric="minisblack", metadata=None)
    with pytest.raises(ValueError):
        replay.replay_pixels(case["pixels"], case["icc"], case["plan"], directory=case["root"])


def test_invalid_original_shape_cannot_authenticate_a_plan(case):
    plan = deepcopy(case["plan"])
    plan["shape"] = [32, 64, 3]
    receipt = deepcopy(case["receipt"])
    receipt["preview"]["shape"] = plan["shape"]
    path = Path(plan["receipt_path"])
    path.write_text(json.dumps(receipt))
    plan["receipt_sha256"] = sha256(path)
    with pytest.raises(ValueError, match="原审核成片尺寸"):
        replay.replay_pixels(case["pixels"][:32], case["icc"], plan, directory=case["root"])


def test_backend_change_fails_before_node(case, monkeypatch):
    expected = deepcopy(case["plan"])
    expected["backend"]["fingerprint"] = "0" * 64
    receipt = deepcopy(case["receipt"])
    receipt["backend"] = expected["backend"]
    path = Path(expected["receipt_path"])
    path.write_text(json.dumps(receipt))
    expected["receipt_sha256"] = sha256(path)
    monkeypatch.setattr(replay, "_run_helper", lambda *args: pytest.fail("Node must not start"))
    with pytest.raises(ValueError, match="引擎自确认后发生变化"):
        replay.replay_pixels(case["pixels"], case["icc"], expected, directory=case["root"])


def test_preview_uses_exact_global_and_viewport_phase():
    mask = np.arange(11 * 13, dtype=np.uint8).reshape(11, 13)
    sampled, grid = replay._sample_mask(mask, np.zeros((4, 5, 3), np.uint16), [13, 11], 3, None)
    assert np.array_equal(sampled, mask[::3, ::3]) and grid["x"] == grid["y"] == 0
    viewport = dict(x=2, y=1, width=8, height=7, sample_step=3, output_size=[13, 11])
    sampled, grid = replay._sample_mask(mask, np.zeros((3, 3, 3), np.uint16), [13, 11], 3, viewport)
    assert np.array_equal(sampled, mask[1:8:3, 2:10:3])
    assert sampled[0, 0] == mask[1, 2] and grid["x"] == 2 and grid["y"] == 1
    with pytest.raises(ValueError):
        replay._sample_mask(mask, np.zeros((3, 3, 3), np.uint16), [13, 11], 2, viewport)


def test_changed_pixels_checks_each_channel_on_strided_rows():
    original = np.zeros((129, 7, 3), dtype=np.uint16)
    actual = original.copy()
    mask = np.zeros(original.shape[:2], dtype=np.uint8)
    rows, columns, channels = (0, 64, 128), (1, 3, 5), (0, 1, 2)
    actual[rows, columns, channels] = 65535
    mask[rows, columns] = 255
    view = np.s_[::-1, 1::2]
    assert replay._changed_pixels(actual[view], original[view], mask[view]) == 3
    for row, column in zip(rows, columns):
        mask[row, column] = 0
        with pytest.raises(ValueError, match="蒙版外"):
            replay._changed_pixels(actual[view], original[view], mask[view])
        mask[row, column] = 255


def test_sampled_empty_mask_returns_without_node(case, monkeypatch):
    monkeypatch.setattr(replay, "_run_helper", lambda *args: pytest.fail("empty sampled mask must skip Node"))
    viewport = dict(x=1, y=1, width=8, height=7, sample_step=2, output_size=[64, 64])
    pixels = case["pixels"][1:8:2, 1:9:2]
    result, evidence = replay.replay_pixels(pixels, case["icc"], case["plan"], directory=case["root"],
                                           output_size=[64, 64], sample_step=2, viewport=viewport)
    assert result is pixels and evidence["algorithm"] == "empty-mask"
    assert evidence["quality"] == "screen-approximation" and evidence["grid"]["x"] == 1


def test_cancel_stops_helper_and_removes_temporary_files(case):
    def cancel(event):
        if event.get("fraction", 0) > 0:
            raise RuntimeError("cancelled for test")

    directory = case["root"] / "cancelled"
    with pytest.raises(RuntimeError, match="cancelled for test"):
        replay.replay_pixels(case["pixels"], case["icc"], case["plan"], directory=directory, on_progress=cancel)
    assert not list(directory.iterdir())


@pytest.mark.parametrize("partial", [False, True])
def test_superseded_preview_interrupts_a_quiet_helper(case, monkeypatch, partial):
    started = case["root"] / "helper-started"
    directory = case["root"] / "superseded"
    program = """
from pathlib import Path
import sys
import time

if sys.argv[2] == 'partial':
    sys.stdout.write('{"type":')
    sys.stdout.flush()
time.sleep(0.05)
Path(sys.argv[1]).touch()
time.sleep(4)
"""
    start_process = subprocess.Popen
    children = []

    def start(*args, **options):
        process = start_process(
            [sys.executable, "-c", program, str(started), "partial" if partial else "quiet"],
            **options,
        )
        children.append(process)
        return process

    def checkpoint():
        if started.exists():
            raise PreviewSuperseded("superseded")

    monkeypatch.setattr(replay.subprocess, "Popen", start)
    start_time = time.monotonic()
    with pytest.raises(PreviewSuperseded, match="superseded"):
        replay.replay_pixels(
            case["pixels"], case["icc"], case["plan"], directory=directory, checkpoint=checkpoint,
        )
    assert time.monotonic() - start_time < 3
    child, = children
    assert child.returncode is not None and child.returncode < 0
    assert not list(directory.iterdir())


def test_live_checkpoint_preserves_pixels_progress_and_evidence(case):
    progress, checked_progress = [], []
    directory = case["root"] / "parity"
    expected, evidence = replay.replay_pixels(
        case["pixels"], case["icc"], case["plan"], directory=directory, on_progress=progress.append,
    )
    actual, checked_evidence = replay.replay_pixels(
        case["pixels"], case["icc"], case["plan"], directory=directory,
        on_progress=checked_progress.append, checkpoint=lambda: None,
    )
    np.testing.assert_array_equal(actual, expected)
    assert checked_evidence == evidence and checked_progress == progress
    assert not list(directory.iterdir())


def test_input_changed_by_progress_callback_is_rejected(case):
    pixels = case["pixels"].copy()

    def mutate(event):
        if event.get("fraction") == 0:
            pixels[0, 0] = 1234

    directory = case["root"] / "changed-input"
    with pytest.raises(ValueError, match="输入像素发生变化"):
        replay.replay_pixels(pixels, case["icc"], case["plan"], directory=directory, on_progress=mutate)
    assert not list(directory.iterdir())


def test_replay_rejects_mask_outside_changes_and_cleans_stage(case, monkeypatch):
    def corrupted(root, scratch, request, on_progress):
        pixels = case["pixels"].copy()
        pixels[0, 0] = 0
        replay._write_tiff(request["output"], pixels, case["icc"])
        return dict(algorithm="bad", detector_calls=0)

    monkeypatch.setattr(replay, "_run_helper", corrupted)
    directory = case["root"] / "invalid"
    with pytest.raises(ValueError, match="蒙版外"):
        replay.replay_pixels(case["pixels"], case["icc"], case["plan"], directory=directory)
    assert not list(directory.iterdir())


def test_viewport_phase_reaches_helper_mask_without_resize(case, monkeypatch):
    viewport = dict(x=29, y=28, width=12, height=12, sample_step=3, output_size=[64, 64])
    pixels = case["pixels"][28:40:3, 29:41:3]

    def checked(root, scratch, request, on_progress):
        mask = tifffile.imread(request["mask"])
        assert np.array_equal(mask, case["mask"][28:40:3, 29:41:3])
        assert np.argwhere(mask).tolist() == [[1, 1]]
        actual = pixels.copy()
        actual[mask > 0] = 22000
        replay._write_tiff(request["output"], actual, case["icc"])
        return dict(algorithm="test mask phase", detector_calls=0)

    monkeypatch.setattr(replay, "_run_helper", checked)
    actual, provenance = replay.replay_pixels(pixels, case["icc"], case["plan"], directory=case["root"],
                                              sample_step=3, output_size=[64, 64], viewport=viewport)
    assert provenance["mask_pixels"] == 1 and provenance["changed_pixels"] == 1
    assert provenance["grid"] == viewport and provenance["quality"] == "screen-approximation"
    assert np.all(actual[1, 1] == 22000)


def test_record_failure_removes_partial_published_directory(case, monkeypatch):
    source = case["receipt"]["source"]
    monkeypatch.setattr(replay, "replay_pixels", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("failed")))
    destination = case["root"] / "failed-record"
    with pytest.raises(RuntimeError, match="failed"):
        replay.replay_record(source, case["plan"], directory=destination)
    assert destination.is_dir() and not list(destination.iterdir())


def test_actual_heal_large_k1_crosses_cell_boundary_without_outside_changes(case):
    height, width = 2048, 2051  # Exceeds the 4,194,304-pixel tiled threshold.
    x = np.arange(width, dtype=np.uint32)[None, :]
    y = np.arange(height, dtype=np.uint32)[:, None]
    original = np.empty((height, width, 3), np.uint16)
    for channel in range(3):
        original[..., channel] = 12000 + (x * 7 + y * 11) % 6000 + 500 * channel
    current = np.empty_like(original)
    for channel, (gain, offset) in enumerate(((1.2, 800), (1.5, 1200), (1.1, 2400))):
        current[..., channel] = np.rint(original[..., channel] * gain + offset).astype(np.uint16)
    mask = np.zeros((height, width), np.uint8)
    mask[100:104, 2046:2051] = 255  # One defect crosses the 2048-cell boundary and image edge.
    mask[500:504, 2039:2043] = 255
    mask[500:504, 2049:2051] = 255  # Adjacent cells' donor halos overlap.
    mask[1022:1026, 1022:1026] = 255
    original[mask > 0] = current[mask > 0] = 65535
    plan = deepcopy(case["plan"])
    replay._write_tiff(case["receipt"]["source"]["path"], original, case["icc"])
    tifffile.imwrite(plan["mask_path"], mask, photometric="minisblack", metadata=None)
    receipt = deepcopy(case["receipt"])
    receipt["source"]["sha256"] = sha256(receipt["source"]["path"])
    receipt["revision"] = receipt["source"]["sha256"]
    receipt["preview"].update(shape=list(current.shape), mask_sha256=sha256(plan["mask_path"]))
    Path(plan["receipt_path"]).write_text(json.dumps(receipt))
    plan.update(shape=list(current.shape), receipt_sha256=sha256(plan["receipt_path"]),
                mask_sha256=receipt["preview"]["mask_sha256"])
    original_bytes = {key: sha256(path) for key, path in (("source", receipt["source"]["path"]),
                      ("mask", plan["mask_path"]), ("receipt", plan["receipt_path"]))}
    start = time.monotonic()
    actual, evidence = replay.replay_pixels(current, case["icc"], plan, directory=case["root"] / "tiled")
    elapsed = time.monotonic() - start
    assert evidence["algorithm"] == "PURE Neg healLarge k=1"
    assert evidence["healed"]["cells"] >= 2
    assert evidence["detector_calls"] == evidence["outside_mask_changed_pixels"] == 0
    assert np.all(np.any(actual[mask > 0] != current[mask > 0], axis=1))
    assert np.array_equal(actual[mask == 0], current[mask == 0])
    assert evidence["icc_sha256"] == replay.hashlib.sha256(case["icc"]).hexdigest()
    for key, path in (("source", receipt["source"]["path"]), ("mask", plan["mask_path"]),
                      ("receipt", plan["receipt_path"])):
        assert sha256(path) == original_bytes[key]
    assert not list((case["root"] / "tiled").iterdir())
    assert elapsed < 15


def test_automatic_replay_only_uses_installed_backend(case, monkeypatch):
    alternate = case["root"] / "other-engine"
    alternate.mkdir()
    identity = dict(case["plan"]["backend"], root=str(alternate))
    monkeypatch.setattr(replay, "_backend_files", lambda *args: pytest.fail("must not inspect another runtime"))
    with pytest.raises(ValueError, match="其他引擎安装位置"):
        replay._verify_backend(identity)


def test_resident_preview_matches_file_replay_and_reheals_after_exposure_changes(case, monkeypatch):
    from pure_rgb.repair_preview_worker import RepairPreviewWorker

    images = [case["pixels"], case["old"]]
    expected = [replay.replay_pixels(arr, case["icc"], case["plan"], directory=case["root"])
                for arr in images]
    monkeypatch.setattr(replay, "_file_repair", lambda *args: pytest.fail("unexpected TIFF fallback"))
    worker = RepairPreviewWorker()
    try:
        for index in (0, 1, 0):
            actual, proof = replay.replay_pixels(images[index], case["icc"], case["plan"],
                                                 directory=case["root"], preview_worker=worker)
            if index == 1:
                assert worker.process is process
            process = worker.process
            np.testing.assert_array_equal(actual, expected[index][0])
            assert proof == expected[index][1]
    finally:
        worker.close()
    assert process.poll() is not None


def test_resident_preview_supersession_closes_child_and_restarts(case, monkeypatch):
    from pure_rgb.repair_preview_worker import RepairPreviewWorker

    worker = RepairPreviewWorker()
    options = dict(directory=case["root"], preview_worker=worker)
    expected, _ = replay.replay_pixels(case["pixels"], case["icc"], case["plan"], **options)
    process = worker.process
    monkeypatch.setattr(replay, "_file_repair", lambda *args: pytest.fail("superseded work must not retry"))
    checks = 0

    def cancel():
        nonlocal checks
        checks += 1
        if checks >= 6:
            raise PreviewSuperseded("newer exposure")

    try:
        with pytest.raises(PreviewSuperseded):
            replay.replay_pixels(case["old"], case["icc"], case["plan"], checkpoint=cancel, **options)
        assert worker.process is None and process.poll() is not None
        actual, _ = replay.replay_pixels(case["pixels"], case["icc"], case["plan"], **options)
        np.testing.assert_array_equal(actual, expected)
    finally:
        worker.close()


def test_resident_socket_loss_falls_back_on_current_pixels(case, monkeypatch):
    from pure_rgb.repair_preview_worker import RepairPreviewWorker

    worker = RepairPreviewWorker()
    expected, proof = replay.replay_pixels(case["pixels"], case["icc"], case["plan"], directory=case["root"])
    try:
        worker.heal(*replay._verified_plan(case["plan"])[1:3], case["old"], case["mask"], None)
        # Inject the disconnect after _connect has selected the live child. If
        # the peer exits before selection, restarting the child is also valid.
        transfer = worker._transfer

        def disconnect_during_send(buffer, *, receive, checkpoint):
            worker.connection.shutdown(2)
            monkeypatch.setattr(worker, "_transfer", transfer)
            return transfer(buffer, receive=receive, checkpoint=checkpoint)

        monkeypatch.setattr(worker, "_transfer", disconnect_during_send)
        actual, evidence = replay.replay_pixels(case["pixels"], case["icc"], case["plan"],
                                               directory=case["root"], preview_worker=worker)
        assert worker.process is None
        np.testing.assert_array_equal(actual, expected)
        assert evidence == proof
    finally:
        worker.close()


def test_already_exited_resident_child_uses_verified_file_fallback(case, monkeypatch):
    from pure_rgb.repair_preview_worker import RepairPreviewWorker

    worker = RepairPreviewWorker()
    pixels, icc, plan = case["pixels"], case["icc"], case["plan"]
    expected, proof = replay.replay_pixels(pixels, icc, plan, directory=case["root"])
    try:
        worker.heal(*replay._verified_plan(plan)[1:3], case["old"], case["mask"], None)
        # Force the already-exited state independently of socket EOF timing.
        original = worker.process
        original.kill()
        original.wait(timeout=5)
        calls = []
        repair = replay._file_repair

        def fallback(*args):
            calls.append(1)
            return repair(*args)

        monkeypatch.setattr(replay, "_file_repair", fallback)
        actual, evidence = replay.replay_pixels(pixels, icc, plan, directory=case["root"], preview_worker=worker)
        assert worker.process is None and calls == [1]
        np.testing.assert_array_equal(actual, expected)
        assert evidence == proof
    finally:
        worker.close()


def test_repeated_fit_uses_only_verified_sparse_repairs(case, monkeypatch):
    from pure_rgb.repair_preview_worker import RepairPreviewWorker

    worker = RepairPreviewWorker()
    calls = []
    heal = worker.heal

    def counted(*args):
        calls.append(1)
        return heal(*args)

    monkeypatch.setattr(worker, "heal", counted)

    def frame(image, profile=case["icc"]):
        return replay.replay_pixels(image, profile, case["plan"], directory=case["root"], preview_worker=worker)

    try:
        image = case["pixels"]
        first, proof = frame(image)
        expected = first.copy()
        first[:] = 0
        second, other = frame(image.copy())
        np.testing.assert_array_equal(second, expected)
        assert proof == other and len(calls) == 1
        assert len(next(iter(worker.patches.values()))[0]) == 16 * 6
        changed = image.copy()
        changed[0, 0] += 1
        frame(changed)
        frame(image, case["icc"] + b"new profile")
        assert len(calls) == 3
        tifffile.imwrite(case["plan"]["mask_path"], np.zeros((64, 64), np.uint8))
        with pytest.raises(ValueError):
            frame(image)
    finally:
        worker.close()
    assert not worker.patches


def test_patch_history_survives_session_release_but_is_bound_to_review(case, monkeypatch):
    from pure_rgb.repair_preview_worker import RepairPreviewWorker

    worker = RepairPreviewWorker()
    options = dict(directory=case["root"], preview_worker=worker)
    image, icc = case["pixels"], case["icc"]
    plan = case["plan"]
    try:
        expected, proof = replay.replay_pixels(image, icc, plan, **options)
        process = worker.process
        worker.release_session()
        assert process.poll() is not None and worker.process is None
        assert worker.connection is None and worker.mapped_mask is None
        # A different review may share identical pixels, mask and ICC.
        receipt = case["root"] / "other-review.json"
        receipt.write_bytes(Path(plan["receipt_path"]).read_bytes())
        other = dict(plan, receipt_path=str(receipt))
        _, other_proof = replay.replay_pixels(image, icc, other, **options)
        assert worker.process is not None and other_proof["plan_hash"] != proof["plan_hash"]
        worker.release_session()
        monkeypatch.setattr(worker, "heal", lambda *args: pytest.fail("repeated repair"))
        monkeypatch.setattr(replay, "_file_repair", lambda *args: pytest.fail("file fallback"))
        actual, evidence = replay.replay_pixels(image, icc, plan, **options)
        np.testing.assert_array_equal(actual, expected)
        assert evidence == proof
        Path(plan["receipt_path"]).write_bytes(b"{}")
        with pytest.raises(ValueError):
            replay.replay_pixels(image, icc, plan, **options)
    finally:
        worker.close()
    assert not worker.patches


@pytest.mark.parametrize("budget, expected", [(16 * 6 * 5, 5), (1024 * 1024, 16), (0, 0)])
def test_sparse_patch_budget_covers_multiple_grids_and_evicts_lru(case, monkeypatch, budget, expected):
    from pure_rgb.repair_preview_worker import RepairPreviewWorker

    worker = RepairPreviewWorker()
    monkeypatch.setenv("PURE_RGB_PREVIEW_CACHE_BYTES", str(budget))
    calls = []

    def heal(root, stamp, pixels, mask, checkpoint):
        calls.append(1)
        result = pixels.copy()
        result[mask != 0] = 0
        return result, dict(algorithm="test")

    def frame(index):
        pixels = case["pixels"].copy()
        pixels[0, 0, 0] += index
        replay.replay_pixels(pixels, case["icc"], case["plan"],
                             directory=case["root"], preview_worker=worker)

    monkeypatch.setattr(worker, "heal", heal)
    for index in range(expected + 1):
        frame(index)
    assert len(worker.patches) == expected
    assert sum(len(data) for data, _ in worker.patches.values()) <= budget
    for index in range(1, expected + 1):
        frame(index)
    assert len(calls) == expected + 1
    frame(0)
    assert len(calls) == expected + 2
