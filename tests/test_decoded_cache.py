"""Decoded RAW disk cache: content keys, validation, eviction."""

import hashlib
import os
import pickle
import time
from types import SimpleNamespace

import numpy as np
import pytest

from pure_rgb import decoded_cache
from pure_rgb.raw_import import STANDARD_IMPORT, STANDARD_MONO_IMPORT


def test_restore_rebinds_gain_handle_but_not_gain_content(monkeypatch, tmp_path):
    from negpy.features.flatfield import logic

    path = tmp_path / "input.RW2"
    path.write_bytes(b"RAW")
    path = str(path)
    fields = [path, 0.0, "|embedded-lens-v3-d1-ca0|ff:old:same:ref", *([False] * 13)]
    fields[10] = "|ff:old:same:ref"
    processor = FakeProcessor(tuple(fields), (None, None), tmp_path)
    source = _source()
    meta = dict(negpy_cache_key=tuple(fields), camera_metadata=(None, None), color_space="working")
    params = SimpleNamespace(flatfield=SimpleNamespace())
    monkeypatch.setattr(logic, "flatfield_token", lambda config: "|ff:new:same:ref")
    decoded_cache._rebind(processor, meta, source, path, params)
    assert processor._source_cache_key[10] == "|ff:new:same:ref"
    assert processor._source_cache_key[2] == "|embedded-lens-v3-d1-ca0|ff:new:same:ref"
    assert processor._source_cache_value[0] is source
    monkeypatch.setattr(logic, "flatfield_token", lambda config: "|ff:other:different:ref")
    with pytest.raises(ValueError, match="gain differs"):
        decoded_cache._rebind(processor, meta, source, path, params)


class FakeProcessor:
    """Minimal decode-state surface used by the cache."""

    def __init__(self, key, camera, tmp_path, standard=False):
        self._source_cache_key = key
        self._source_cache_value = None
        self._cam_xyz_by_path = {key[0]: camera}
        if standard:
            self.pure_raw_import_receipt = None
            self.pure_raw_import_token = ""
            self.pure_flatfield_sampled_source_mean_absolute_change = None
            self.pure_flatfield_reference_shape = None
            self._pure_source_identity = None
            raw = tmp_path / "r.rw2"
            self._paths_value = (str(raw), str(tmp_path / "g.rw2"), str(tmp_path / "b.rw2"))

    def _paths(self, file_path, params):
        return self._paths_value


def _source(shape=(4, 5, 3), seed=1.0):
    rng = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) * seed
    source = np.ascontiguousarray(rng, dtype=np.float32)
    source.setflags(write=False)
    return source


def _manifest(tmp_path, source, standard=False):
    raw = tmp_path / "r.rw2"
    raw.write_bytes(b"red")
    digest = hashlib.sha256(memoryview(source).cast("B")).hexdigest()
    manifest = {
        "inputs": [{"path": str(raw), "sha256": hashlib.sha256(b"red").hexdigest()}],
        "source_shape": list(source.shape),
    }
    if standard:
        manifest["raw_import_receipt"] = {
            "source_pixels_sha256": digest,
            "geometry_token": "geo",
        }
    return manifest, str(raw)


def _setup(monkeypatch, tmp_path, standard=False, shape=(4, 5, 3)):
    monkeypatch.setattr(decoded_cache, "ROOT", tmp_path)
    monkeypatch.setenv("PURE_RGB_DECODED_CACHE", "1")
    source = _source(shape)
    manifest, file_path = _manifest(tmp_path, source, standard)
    recipe = {
        "flatfield": False,
        "raw": [file_path],
        "raw_import": STANDARD_IMPORT if standard else "legacy-v1",
    }
    key = (file_path, 1.5, "tok", "tok2")
    if standard:
        (tmp_path / "g.rw2").write_bytes(b"green")
        (tmp_path / "b.rw2").write_bytes(b"blue")
    processor = FakeProcessor(key, ([[1.0]], None), tmp_path, standard)
    if standard:
        processor.pure_raw_import_receipt = {
            "source_pixels_sha256": hashlib.sha256(
                memoryview(source).cast("B")
            ).hexdigest(),
            "geometry_token": "geo",
        }
        processor.pure_raw_import_token = "tok"
    config_document = {"process": {"demosaic_export": "AHD"}}
    return source, manifest, recipe, processor, file_path, config_document


def test_miss_when_absent(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path
    )
    assert (
        decoded_cache.restore_source(
            processor, manifest, recipe, config_document, None, file_path, None
        )
        is None
    )


@pytest.mark.parametrize("reason", ["", "incomplete", "roles", "source", "receipt"])
def test_import_cache_requires_completed_original_decode(monkeypatch, tmp_path, reason):
    source, manifest, recipe, processor, file_path, config = _setup(
        monkeypatch, tmp_path, standard=True
    )
    context = decoded_cache.ImportDecodeCache(manifest, recipe)
    context.store(processor, config, file_path, source, None, "linear")
    assert not (tmp_path / "outputs" / "decoded-cache").exists()
    assert context.restore(processor, config, file_path, None) is None

    # Rendering may release the original processor state before the commit.
    original_key = processor._source_cache_key
    processor._source_cache_key = None
    processor.pure_raw_import_receipt = None
    manifest.update(state="complete", raw_hashes_unchanged=True,
                    automatic_roles=manifest["inputs"])
    if reason == "incomplete":
        manifest["state"] = "running"
    elif reason == "roles":
        manifest["automatic_roles"] = []
    elif reason == "source":
        source = source.copy()
    elif reason == "receipt":
        manifest["raw_import_receipt"]["source_pixels_sha256"] = "other"

    context.commit(manifest, source)
    reader = decoded_cache.render_decode_context(
        manifest, recipe, decoded_cache.source_anchor(manifest)
    )
    restored = reader.restore(processor, config, file_path, None)
    if reason:
        assert restored is None
        assert not (tmp_path / "outputs" / "decoded-cache").exists()
    else:
        assert np.array_equal(restored, source)
        assert processor._source_cache_key[2:] == original_key[2:]
        assert processor.pure_raw_import_receipt == manifest["raw_import_receipt"]


def test_mono_cache_requires_current_normalization_receipt(monkeypatch, tmp_path):
    from copy import deepcopy
    from pure_rgb.raw_mono_import import MONO_NORMALIZATION_VERSION

    source, manifest, recipe, processor, file_path, config = _setup(
        monkeypatch, tmp_path, standard=True
    )
    recipe["raw_import"] = STANDARD_MONO_IMPORT
    receipt = {
        **processor.pure_raw_import_receipt,
        "policy": STANDARD_MONO_IMPORT,
        "decode": {"normalization": MONO_NORMALIZATION_VERSION},
        "bands": [{"monochrome_sensor": {"normalization": MONO_NORMALIZATION_VERSION}}
                  for _ in range(3)],
    }
    manifest["raw_import_receipt"] = deepcopy(receipt)
    processor.pure_raw_import_receipt = deepcopy(receipt)
    args = (processor, manifest, recipe, config, None, file_path)
    decoded_cache.store_source(*args, source, None, "linear")
    assert np.array_equal(decoded_cache.restore_source(*args, None), source)

    manifest["raw_import_receipt"]["decode"].pop("normalization")
    assert decoded_cache.restore_source(*args, None) is None


def test_mono_render_anchor_requires_all_channel_versions():
    from copy import deepcopy
    from pure_rgb.raw_mono_import import MONO_NORMALIZATION_VERSION

    receipt = {
        "policy": STANDARD_MONO_IMPORT,
        "source_pixels_sha256": "digest",
        "geometry_token": "geometry",
        "decode": {"normalization": MONO_NORMALIZATION_VERSION},
        "bands": [{"monochrome_sensor": {"normalization": MONO_NORMALIZATION_VERSION}}
                  for _ in range(3)],
    }
    request = {"inputs": []}
    recipe = {"raw_import": STANDARD_MONO_IMPORT, "flatfield": False}
    anchor = {"source_shape": [4, 5, 3], "raw_import_receipt": receipt}
    assert decoded_cache.render_decode_context(request, recipe, anchor) is not None

    stale = deepcopy(anchor)
    stale["raw_import_receipt"]["bands"][1]["monochrome_sensor"]["normalization"] = "older"
    assert decoded_cache.render_decode_context(request, recipe, stale) is None


def test_mono_normalization_version_is_part_of_cache_key(monkeypatch, tmp_path):
    from pure_rgb import raw_mono_import

    _, manifest, recipe, _, _, config = _setup(monkeypatch, tmp_path)
    recipe["raw_import"] = STANDARD_MONO_IMPORT
    key = decoded_cache.cache_key(manifest, recipe, config, None)
    monkeypatch.setattr(raw_mono_import, "MONO_NORMALIZATION_VERSION", "future-version")
    assert decoded_cache.cache_key(manifest, recipe, config, None) != key


def test_undersized_cache_skips_write(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(monkeypatch, tmp_path)
    monkeypatch.setenv("PURE_RGB_DECODED_CACHE_BYTES", "1")
    decoded_cache.store_source(processor, manifest, recipe, config_document, None,
                               file_path, source, None, "linear")
    assert not (tmp_path / "outputs" / "decoded-cache").exists()


def test_insufficient_disk_space_skips_optional_cache_write(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(decoded_cache.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 0})())
    monkeypatch.setattr(decoded_cache.np, "save", lambda *args: pytest.fail("unexpected cache write"))
    decoded_cache.store_source(processor, manifest, recipe, config_document, None,
                               file_path, source, None, "linear")
    assert not (tmp_path / "outputs" / "decoded-cache").exists()


def test_unknown_disk_space_preserves_cache_write(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(monkeypatch, tmp_path)

    def unavailable(_):
        raise OSError("space unavailable")

    monkeypatch.setattr(decoded_cache.shutil, "disk_usage", unavailable)
    args = (processor, manifest, recipe, config_document, None, file_path)
    decoded_cache.store_source(*args, source, None, "linear")
    assert np.array_equal(decoded_cache.restore_source(*args, None), source)


def test_existing_cache_can_restore_when_disk_is_full(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(monkeypatch, tmp_path)
    args = (processor, manifest, recipe, config_document, None, file_path)
    decoded_cache.store_source(*args, source, None, "linear")
    monkeypatch.setattr(decoded_cache.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 0})())
    assert np.array_equal(decoded_cache.restore_source(*args, None), source)


def test_foreground_hit_keeps_prewarm_index_valid(monkeypatch, tmp_path):
    import json
    from pure_rgb.decode_prewarm import _index_entry_matches

    source, manifest, recipe, processor, file_path, config_document = _setup(monkeypatch, tmp_path)
    args = (processor, manifest, recipe, config_document, None, file_path)
    receipt = tmp_path / "prewarm-result.json"
    monkeypatch.setenv("PURE_RGB_PREWARM_RESULT", str(receipt))
    decoded_cache.store_source(*args, source, None, "linear")
    index = json.loads(receipt.read_text())
    directory = tmp_path / "outputs" / "decoded-cache"
    assert _index_entry_matches(directory, index)
    for _ in range(2):
        assert np.array_equal(decoded_cache.restore_source(*args, None), source)
        assert _index_entry_matches(directory, index)
    assert (directory / (index["key"] + ".used")).exists()
    data, _meta = decoded_cache._entry_paths(directory, index["key"])
    with data.open("ab") as stream:
        stream.write(b"changed")
    assert not _index_entry_matches(directory, index)


def test_eviction_cleans_only_old_cache_temporaries(tmp_path):
    old = tmp_path / ".decoded-cache-tmp-old"
    new = tmp_path / ".decoded-cache-tmp-new"
    unrelated = tmp_path / "unrelated"
    stale_marker = tmp_path / "prewarm-old.json"
    current_marker = tmp_path / "prewarm-new.json"
    for path in (old, new, unrelated, stale_marker, current_marker):
        path.write_bytes(b"data")
    timestamp = time.time() - 2 * 24 * 60 * 60
    os.utime(old, (timestamp, timestamp))
    os.utime(unrelated, (timestamp, timestamp))
    old_marker_time = time.time() - 31 * 24 * 60 * 60
    os.utime(stale_marker, (old_marker_time, old_marker_time))
    decoded_cache._evict_overflow(tmp_path, 0)
    assert not old.exists()
    assert not stale_marker.exists() and current_marker.exists()
    assert new.exists() and unrelated.exists()


def test_interrupted_write_removes_temporary_file(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(monkeypatch, tmp_path)

    def interrupt(stream, value):
        stream.write(b"incomplete")
        raise SystemExit(0)

    monkeypatch.setattr(decoded_cache.np, "save", interrupt)
    with pytest.raises(SystemExit):
        decoded_cache.store_source(processor, manifest, recipe, config_document, None,
                                   file_path, source, None, "linear")
    directory = tmp_path / "outputs" / "decoded-cache"
    assert list(directory.iterdir()) == []


def test_store_then_restore_roundtrip(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path
    )
    decoded_cache.store_source(
        processor, manifest, recipe, config_document, None, file_path,
        source, None, "linear",
    )
    fresh = FakeProcessor((file_path, 0.0), None, tmp_path)
    restored = decoded_cache.restore_source(
        fresh, manifest, recipe, config_document, None, file_path, None
    )
    assert restored is not None
    assert restored.dtype == np.float32
    assert not restored.flags.writeable
    assert np.array_equal(restored, source)
    assert fresh._source_cache_key[0] == file_path
    assert fresh._source_cache_key[1] == os.path.getmtime(file_path)
    assert fresh._source_cache_key[2:] == ("tok", "tok2")
    assert fresh._source_cache_value[0] is restored
    assert fresh._source_cache_value[1] is None
    assert fresh._source_cache_value[2] == "linear"
    assert fresh._cam_xyz_by_path[file_path] == ([[1.0]], None)


def test_disabled_flatfield_strength_reuses_decode_but_enabled_strength_does_not(
    monkeypatch, tmp_path
):
    source, manifest, recipe, processor, file_path, config = _setup(monkeypatch, tmp_path)
    decoded_cache.store_source(
        processor, manifest, {**recipe, "flatfield_strength": 0.5}, config,
        None, file_path, source, None, "linear",
    )
    restored = decoded_cache.restore_source(
        processor, manifest, {**recipe, "flatfield_strength": 2.0}, config,
        None, file_path, None,
    )
    assert np.array_equal(restored, source)

    manifest["calibration"] = {"sha256": "gain-hash"}
    enabled = {**recipe, "flatfield": "gain.npz", "flatfield_strength": 0.5}
    decoded_cache.store_source(
        processor, manifest, enabled, config, None, file_path, source, None, "linear"
    )
    assert decoded_cache.restore_source(
        processor, manifest, {**enabled, "flatfield_strength": 2.0}, config,
        None, file_path, None,
    ) is None
    assert np.array_equal(decoded_cache.restore_source(
        processor, manifest, enabled, config, None, file_path, None,
    ), source)


def test_identical_raw_at_different_paths_keeps_independent_cache_entries(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config = _setup(monkeypatch, tmp_path)
    other = tmp_path / "copy" / "r.rw2"
    other.parent.mkdir()
    other.write_bytes(b"red")
    other_path = str(other)
    other_manifest = {**manifest, "inputs": [{**manifest["inputs"][0], "path": other_path}]}
    other_recipe = {**recipe, "raw": [other_path]}
    other_processor = FakeProcessor((other_path, 1.5, "tok", "tok2"), ([[1.0]], None), tmp_path)

    decoded_cache.store_source(processor, manifest, recipe, config, None, file_path,
                               source, None, "linear")
    assert decoded_cache.restore_source(
        other_processor, other_manifest, other_recipe, config, None, other_path, None
    ) is None
    decoded_cache.store_source(other_processor, other_manifest, other_recipe, config,
                               None, other_path, source, None, "linear")
    for _ in range(2):
        assert np.array_equal(decoded_cache.restore_source(
            processor, manifest, recipe, config, None, file_path, None
        ), source)
        assert np.array_equal(decoded_cache.restore_source(
            other_processor, other_manifest, other_recipe, config, None, other_path, None
        ), source)
    assert len(list((tmp_path / "outputs" / "decoded-cache").glob("*.npy"))) == 2


@pytest.mark.parametrize("missing_suffix", [".npy", ".pkl"])
def test_interrupted_cache_write_is_rebuilt(monkeypatch, tmp_path, missing_suffix):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path
    )
    args = (processor, manifest, recipe, config_document, None, file_path)
    decoded_cache.store_source(*args, source, None, "linear")
    directory = tmp_path / "outputs" / "decoded-cache"
    next(directory.glob(f"*{missing_suffix}")).unlink()
    decoded_cache.store_source(*args, source, None, "linear")
    restored = decoded_cache.restore_source(*args, None)
    assert np.array_equal(restored, source)


def test_eviction_failure_does_not_interrupt_decoding(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path
    )

    def unavailable(*args):
        raise OSError("cache directory changed during eviction")

    monkeypatch.setattr(decoded_cache, "_evict_overflow", unavailable)
    args = (processor, manifest, recipe, config_document, None, file_path)
    decoded_cache.store_source(*args, source, None, "linear")
    assert np.array_equal(decoded_cache.restore_source(*args, None), source)


def test_bad_cache_metadata_cannot_partially_bind_a_processor(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config = _setup(
        monkeypatch, tmp_path, standard=True
    )
    args = (processor, manifest, recipe, config, None, file_path)
    decoded_cache.store_source(*args, source, None, "linear")
    path = next((tmp_path / "outputs" / "decoded-cache").glob("*.pkl"))
    metadata = pickle.loads(path.read_bytes())
    del metadata["flatfield_sampled_change"]
    path.write_bytes(pickle.dumps(metadata))

    prior_key = processor._source_cache_key
    prior_receipt = processor.pure_raw_import_receipt
    assert decoded_cache.restore_source(*args, None, frozen=True) is None
    assert processor._source_cache_value is None
    assert processor._source_cache_key == prior_key
    assert processor.pure_raw_import_receipt is prior_receipt
    assert not path.exists()


def test_corrupt_pixels_fall_back_and_evict(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path
    )
    decoded_cache.store_source(
        processor, manifest, recipe, config_document, None, file_path,
        source, None, "linear",
    )
    directory = tmp_path / "outputs" / "decoded-cache"
    data_path = next(directory.glob("*.npy"))
    blob = bytearray(data_path.read_bytes())
    blob[-1] ^= 0xFF
    data_path.write_bytes(bytes(blob))
    assert (
        decoded_cache.restore_source(
            processor, manifest, recipe, config_document, None, file_path, None
        )
        is None
    )
    assert not data_path.exists()
    assert not list(directory.glob("*.pkl"))


def test_geometry_mismatch_falls_back(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path
    )
    decoded_cache.store_source(
        processor, manifest, recipe, config_document, None, file_path,
        source, None, "linear",
    )
    manifest["source_shape"] = [9, 9, 3]
    assert (
        decoded_cache.restore_source(
            processor, manifest, recipe, config_document, None, file_path, None
        )
        is None
    )


def test_standard_receipt_mismatch_falls_back(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path, standard=True
    )
    decoded_cache.store_source(
        processor, manifest, recipe, config_document, None, file_path,
        source, None, "linear",
    )
    manifest["raw_import_receipt"]["geometry_token"] = "other"
    assert (
        decoded_cache.restore_source(
            processor, manifest, recipe, config_document, None, file_path, None
        )
        is None
    )
    assert not list((tmp_path / "outputs" / "decoded-cache").glob("*.npy"))


def test_standard_roundtrip_rebinds_import_state(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path, standard=True
    )
    decoded_cache.store_source(
        processor, manifest, recipe, config_document, None, file_path,
        source, None, "linear",
    )
    fresh = FakeProcessor((file_path, 0.0), None, tmp_path, standard=True)
    restored = decoded_cache.restore_source(
        fresh, manifest, recipe, config_document, None, file_path, None
    )
    assert restored is not None
    assert fresh.pure_raw_import_token == "tok"
    assert fresh.pure_raw_import_receipt["geometry_token"] == "geo"
    assert fresh._pure_source_identity is not None
    assert len(fresh._pure_source_identity[0]) == 3
    assert fresh._pure_source_identity[0][0][0] == file_path


def test_key_changes_with_config_and_inputs(monkeypatch, tmp_path):
    source, manifest, recipe, _, _, config_document = _setup(monkeypatch, tmp_path)
    base = decoded_cache.cache_key(manifest, recipe, config_document, None)
    assert base != decoded_cache.cache_key(
        manifest, recipe, {**config_document, "x": 1}, None
    )
    changed = dict(manifest)
    changed["inputs"] = [
        {**manifest["inputs"][0], "sha256": "0" * 64}
    ]
    assert base != decoded_cache.cache_key(changed, recipe, config_document, None)


def test_disabled_by_environment(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path
    )
    monkeypatch.setenv("PURE_RGB_DECODED_CACHE", "0")
    decoded_cache.store_source(
        processor, manifest, recipe, config_document, None, file_path,
        source, None, "linear",
    )
    assert not (tmp_path / "outputs" / "decoded-cache").exists()
    assert (
        decoded_cache.restore_source(
            processor, manifest, recipe, config_document, None, file_path, None
        )
        is None
    )


def test_eviction_respects_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(decoded_cache, "ROOT", tmp_path)
    monkeypatch.setenv("PURE_RGB_DECODED_CACHE", "1")
    directory = tmp_path / "outputs" / "decoded-cache"
    directory.mkdir(parents=True)
    kept = []
    for index in range(3):
        stem = f"{index:064x}"
        data = directory / f"{stem}.npy"
        meta = directory / f"{stem}.pkl"
        data.write_bytes(b"x" * 100)
        meta.write_bytes(b"m")
        os.utime(data, (index + 1, index + 1))
        os.utime(meta, (index + 1, index + 1))
        kept.append((data, meta))
    decoded_cache._evict_overflow(directory, 150)
    assert not kept[0][0].exists() and not kept[0][1].exists()
    assert not kept[1][0].exists() and not kept[1][1].exists()
    assert kept[2][0].exists() and kept[2][1].exists()


def test_reused_older_decode_survives_eviction(tmp_path):
    old, new = "a" * 64, "b" * 64
    for stem, timestamp in [(old, 1), (new, 2)]:
        for path in decoded_cache._entry_paths(tmp_path, stem):
            path.write_bytes(b"1234")
            os.utime(path, (timestamp, timestamp))
    receipt = tmp_path / (old + ".used")
    receipt.touch()
    decoded_cache._evict_overflow(tmp_path, 8)
    assert all(path.exists() for path in decoded_cache._entry_paths(tmp_path, old))
    assert not any(path.exists() for path in decoded_cache._entry_paths(tmp_path, new))
    decoded_cache._evict_overflow(tmp_path, 0)
    assert not receipt.exists()


def test_store_skips_ir_and_refuses_symlinked_cache(monkeypatch, tmp_path):
    source, manifest, recipe, processor, file_path, config_document = _setup(
        monkeypatch, tmp_path
    )
    decoded_cache.store_source(
        processor, manifest, recipe, config_document, None, file_path,
        source, np.zeros((2, 2), np.float32), "linear",
    )
    assert not (tmp_path / "outputs" / "decoded-cache").exists()
    outputs = tmp_path / "outputs"
    outputs.mkdir(exist_ok=True)
    target = tmp_path / "elsewhere"
    target.mkdir()
    (outputs / "decoded-cache").symlink_to(target)
    assert decoded_cache._directory() is None


def test_negpy_revision_invalidates_raw_decode_and_prewarm(monkeypatch, tmp_path):
    from pure_rgb import native

    _, manifest, recipe, _, _, config = _setup(monkeypatch, tmp_path, standard=True)
    stamp = decoded_cache._decoder_stamp()
    key = decoded_cache.cache_key(manifest, recipe, config, None)
    monkeypatch.setattr(native, "NEGPY_SHA", "another-decoder")
    assert stamp != decoded_cache._decoder_stamp()
    assert key != decoded_cache.cache_key(manifest, recipe, config, None)
