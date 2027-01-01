"""Monochrome DNG enters as a reference and leaves as a frozen sensor gain."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rawpy

from pure_rgb import flatfield as ff, raw_mono_import as mono, workflow_flatfield as ui
from pure_rgb.raw_import import file_identity


def test_choose_mono_reference_and_freeze_selection(tmp_path, monkeypatch):
    reference = tmp_path / "flat.DNG"
    reference.write_bytes(b"reference")
    photo = dict(id="first", source_mode="rgb",
                 base=dict(raw_import="standard-mono-v1", raw=["red", "green", "blue"]))
    sent = []
    class Window:
        current_photo = lambda self: photo
        flush_advanced = lambda self: True
        stop_preview = sync_controls = lambda self: None
        error = lambda self, error: pytest.fail(str(error))
        import_flatfield = ui.FlatfieldUI.import_flatfield
        tasks = SimpleNamespace(busy=False, start=sent.append)
        flatfield_messages = {}
        project = SimpleNamespace(workspace=SimpleNamespace(root=tmp_path))

    def choose(owner, title, directory, filters):
        assert "*.dng" in filters and "*.DNG" in filters and "*.npz" in filters
        return str(reference), filters

    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", choose)
    ui.FlatfieldUI.choose_flatfield(Window())
    request, = sent
    assert request["freeze_gain"] and request["calibration"]["mono"]
    assert request["targets"] == photo["base"]["raw"]
    reference.write_bytes(b"changed reference")
    with pytest.raises(ValueError, match="发生变化"):
        ff.prepare_calibration(request["calibration"], request["directory"])


def test_linear_plane_frozen_once_in_sensor_coordinates(tmp_path, monkeypatch):
    from contextlib import nullcontext
    path = tmp_path / "ref.dng"
    path.write_bytes(b"sample")
    width, height = 96, 64
    shape = (height, width, 3)
    capture = dict(sensor_shape=list(shape), monochrome_dng=True, model="body")
    plan = SimpleNamespace(source_shape=shape, visible_roi=(0, 0, width, height))
    samples = np.broadcast_to(np.arange(width, dtype=np.uint16) + 400, shape[:2])
    sensor = SimpleNamespace(raw_image_visible=samples, num_colors=1, raw_pattern=np.array([[6]]),
                             black_level_per_channel=[64] * 4, white_level=4095,
                             camera_white_level_per_channel=None)
    monkeypatch.setattr(ff, "capture_info", lambda p: capture.copy())
    monkeypatch.setattr(mono, "inspect_mono_header", lambda p: dict(plan=plan, orientation=6))
    monkeypatch.setattr(rawpy, "imread", lambda p: nullcontext(sensor))
    selected = dict(path=str(path), file_identity=file_identity(path), mono=True)
    gain, report = ff.prepare_calibration(selected, tmp_path / "profile", [path])
    assert np.array_equal(gain[..., 0], gain[..., 1]) and np.array_equal(gain[..., 1], gain[..., 2])
    assert not np.allclose(gain, 1)
    metadata = report["provenance"]
    assert metadata["capture"]["sensor_shape"] == list(shape) and metadata["orientation"] == 6
    np.testing.assert_allclose(metadata["quality"]["channel_medians"], (np.median(samples[::8, ::8]) - 64) / (4095 - 64), rtol=1e-6)
    frozen = Path(report["gain_path"])
    monkeypatch.setattr(rawpy, "imread", lambda *_: pytest.fail("decoded an existing gain"))
    reused, _ = ff.prepare_calibration(dict(path=str(frozen), sha256=report["gain_sha256"]), tmp_path)
    np.testing.assert_array_equal(gain, reused)


def test_mono_selection_rejects_color_dng(tmp_path, monkeypatch):
    path = tmp_path / "bayer.dng"
    path.write_bytes(b"sample")
    monkeypatch.setattr(ff, "capture_info", lambda p: dict(sensor_shape=[64, 96, 3]))
    with pytest.raises(ValueError, match="单通道"):
        ff.prepare_calibration(dict(path=str(path), file_identity=file_identity(path), mono=True), tmp_path)
    assert not (tmp_path / "flatfield-gain.npz").exists()


@pytest.mark.parametrize("policy, suffix", [("standard-crop-v1", ".RW2"), ("standard-mono-v1", ".npz")])
def test_existing_imports_keep_original_request(tmp_path, policy, suffix):
    path = tmp_path / ("existing" + suffix)
    path.touch()
    assert ff.calibration_source(path, policy) == {"path": str(path), "file_identity": file_identity(path)}
