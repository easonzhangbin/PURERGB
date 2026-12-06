import json

import pytest

import numpy as np

from pure_rgb.preview_fit_transport import read_fit_record, write_fit_records
from pure_rgb.workflow_display import named_reference_profile
from pure_rgb.workflow_preview_snapshot import PreviewSnapshotStore
from pure_rgb.workflow_retained_fit import RetainedFitStore, fit_key


def test_persistent_fit_keeps_rgb16_profile_and_live_lease_through_eviction(tmp_path):
    disk = RetainedFitStore(tmp_path / "cache", max_entries=1)
    live = PreviewSnapshotStore(tmp_path / "live")
    pixels = np.arange(45, dtype=np.uint16).reshape(3, 5, 3)
    profile = named_reference_profile("adobe-rgb")
    context = {"output_size": [320, 192], "preview_quality": {"approximate": True}, "reference_deferred": True}
    for i in (1, 2):
        current, reference = write_fit_records(tmp_path, i, pixels + i, pixels + i, profile)
        source = live.prepare(current, reference, context, 64, worker_directory=tmp_path)
        receipt = {"roi": [100, 101, 600, 700], "report": {"candidate_exclusions": [[1, 1, 5, 5]]}}
        disk.save(str(i)*64, source, receipt)
        source.release()
        if i == 1:
            restarted = RetainedFitStore(disk.root)
            frame = restarted.load("1"*64)
            assert restarted.metering("1"*64, frame["metering"]) == receipt
            (disk.root / ("1"*64) / "metering.json").write_bytes(b"{}")
            with pytest.raises(ValueError, match="回执校验失败"):
                restarted.metering("1"*64, frame["metering"])
            active = live.prepare(*frame["records"], frame["context"], frame["step"], own_files=False, pin_files=True)
    assert disk.load("1"*64) is None and disk.load("2"*64)
    decoded, embedded = read_fit_record(active.current)
    assert np.array_equal(decoded, pixels + 1) and embedded == profile and active.sample_step == 64
    active.release()
    live.close()


def test_fit_key_changes_with_sources_recipe_repair_and_manifest(tmp_path):
    raw = tmp_path / "raw"
    raw.write_bytes(b"raw1")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(inputs=[str(raw)], results={})))
    context = dict(recipe={}, recipe_sha256="draft-a", photo="one", engine="native")
    mask = tmp_path / "mask"
    mask.write_bytes(b"mask")
    repair = {"mask_path": str(mask)}
    key = fit_key(manifest, context, repair, 1400)
    assert key and key == fit_key(manifest, {**context, "generation": 2}, repair, 1400)
    assert key != fit_key(manifest, {**context, "recipe_sha256": "draft-b"}, repair, 1400)
    assert key != fit_key(manifest, {**context, "engine": "flex"}, repair, 1400)
    assert key != fit_key(manifest, context, repair, 1400, review=True)
    mask.write_bytes(b"mskx")
    assert fit_key(manifest, context, repair, 1400) != key
    before = fit_key(manifest, context, repair, 1400)
    raw.write_bytes(b"raw2")
    assert fit_key(manifest, context, repair, 1400) != before
    assert fit_key(manifest, context, repair, 1600) != fit_key(manifest, context, repair, 1400)
    raw.unlink()
    assert fit_key(manifest, context, repair, 1400) is None


def test_regular_and_tone_refinement_reopen_last_displayed_grid(tmp_path):
    live = PreviewSnapshotStore(tmp_path / "live")
    disk = RetainedFitStore(tmp_path / "fit")
    pixels = np.ones((12, 14, 3), dtype=np.uint16)
    last = []
    for token, (tone, step) in enumerate([(False, 5), (True, 4), (False, 5)], 1):
        key = disk.variant("binding", tone)
        records = write_fit_records(tmp_path, token, pixels, pixels, named_reference_profile("srgb"))
        lease = live.prepare(*records, {"output_size": [70, 60]}, step, worker_directory=tmp_path)
        disk.save(key, lease)
        assert disk.latest("binding")["step"] == step
        last.append(key)
        lease.release()
    assert last[0] != last[1] and last[0] == last[2]
    live.close()


def test_repair_engine_change_invalidates_raw_fit(tmp_path, monkeypatch):
    from pure_rgb import repair_bridge

    backend = tmp_path / "engine"
    names = ("runtime/node", "runtime/image-codec", "src/cli.cjs", "src/processor.cjs",
             "src/review.cjs", "src/tiff.cjs", "src/brush.cjs", "vendor/film-dust/engine/heal.js")
    for name in names:
        path = backend / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"1")
    monkeypatch.setattr(repair_bridge, "DEFAULT_BACKEND", backend)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(inputs=[], results={})))
    context = dict(recipe={}, recipe_sha256="draft", photo="one", engine="native")
    plan = dict(backend={"root": str(backend)})
    before = fit_key(manifest, context, plan, 1400)
    (backend / names[-1]).write_bytes(b"2")
    assert before and fit_key(manifest, context, plan, 1400) != before
