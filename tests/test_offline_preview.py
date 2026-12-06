"""A previously decoded negative can still be graded after disconnecting its RAW drive."""

from pathlib import Path

import numpy as np
import pytest

from pure_rgb import decoded_cache, workflow_render
from pure_rgb.draft_preview import DraftPreview
from pure_rgb.native import sha256
from pure_rgb.workspace import checked_recipe

pytest_plugins = ("headroom_preview_fixtures",)


@pytest.fixture
def captured(generated_triplet, tmp_path, monkeypatch):
    monkeypatch.setattr(decoded_cache, "ROOT", tmp_path)
    monkeypatch.setenv("PURE_RGB_DECODED_CACHE", "1")
    recipe, inputs = generated_triplet
    job = tmp_path / "capture"
    manifest = workflow_render.render(dict(recipe=recipe, inputs=inputs, auto_import=True,
                                           only_mode="native", directory=str(job)))
    path = job / "manifest.json"
    draft = checked_recipe({**manifest["recipe"],
                            "native_controls": dict(version=1, values={"exposure.density": 1.23})})
    request = dict(mode="native", controls={}, tone_edit=True, draft_recipe=draft)
    return path, sha256(path), request, [Path(r["path"]) for r in inputs]


def test_offline_native_print_matches_online_and_authenticates_reconnected_raw(captured, tmp_path):
    path, digest, request, files = captured
    online = DraftPreview(path, digest, tmp_path / "online")
    try:
        expected, _, icc = online.render(request)
    finally:
        online.close()
    original = files[0].read_bytes()
    files[0].unlink()
    offline = DraftPreview(path, digest, tmp_path / "offline")
    try:
        actual, _, actual_icc = offline.render(request)
        np.testing.assert_array_equal(expected, actual)
        assert actual.dtype == np.uint16 and icc == actual_icc
        assert offline.offline_raw_paths == (str(files[0]),)
        files[0].write_bytes(b"another negative")
        with pytest.raises(ValueError, match="重新连接的 RAW"):
            offline.render(request)
        files[0].write_bytes(original)
        reconnected, _, reconnected_icc = offline.render(request)
        assert offline.offline_raw_paths == ()
        np.testing.assert_array_equal(expected, reconnected)
        assert reconnected_icc == icc
    finally:
        offline.close()


@pytest.mark.parametrize("wrong_source", [False, True])
def test_missing_or_mismatched_capture_is_never_substituted(captured, tmp_path, wrong_source):
    path, digest, request, files = captured
    for original in files:
        original.unlink()
    directory = tmp_path / "outputs/decoded-cache"
    pixels = next(directory.glob("*.npy"))
    if wrong_source:
        source = np.load(pixels, mmap_mode="r+")
        source[0, 0, 0] += 1.
        source.flush()
        del source
    else:
        pixels.unlink()
    offline = DraftPreview(path, digest, tmp_path / "offline")
    try:
        with pytest.raises(ValueError, match="原始 RAW 离线.*R.RW2.*原位置"):
            offline.render(request)
        assert pixels.exists() is wrong_source
        assert pixels.with_suffix(".pkl").is_file()
    finally:
        offline.close()


def test_reuse_requires_the_same_proven_geometry_and_availability(captured, tmp_path):
    from copy import deepcopy

    path, digest, request, files = captured
    session = DraftPreview(path, digest, tmp_path / "edit")
    expected, _, icc = session.render(request)
    cache = session.density_preview
    comparer = DraftPreview(path, digest, tmp_path / "compare")
    try:
        assert cache.rebind(comparer)
        assert cache.rebind(session)
        comparer.manifest = deepcopy(comparer.manifest)
        for field in ("source_pixels_sha256", "geometry_token"):
            saved = comparer.manifest["raw_import_receipt"][field]
            comparer.manifest["raw_import_receipt"][field] = "0" * 64
            assert not cache.rebind(comparer)
            comparer.manifest["raw_import_receipt"][field] = saved
        files[1].unlink()
        comparer._validate(request)
        assert not cache.rebind(comparer)
        actual, _, actual_icc = session.render(request)
        assert session.offline_raw_paths == (str(files[1]),)
        np.testing.assert_array_equal(expected, actual)
        assert icc == actual_icc
    finally:
        session.close()
        comparer.close()
