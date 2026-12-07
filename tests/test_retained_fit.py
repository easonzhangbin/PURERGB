import json

import pytest

import numpy as np

from pure_rgb.preview_fit_transport import read_fit_record, write_fit_records
from pure_rgb.workflow_display import named_reference_profile
from pure_rgb.workflow_preview_snapshot import PreviewSnapshotStore
from pure_rgb.workflow_retained_fit import RetainedFitStore, _digest, fit_key

pytest_plugins = ("headroom_preview_fixtures",)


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
    context = dict(recipe={}, recipe_sha256=_digest({}), photo="one", engine="native")
    mask = tmp_path / "mask"
    mask.write_bytes(b"mask")
    repair = {"mask_path": str(mask)}
    key = fit_key(manifest, context, repair, 1400)
    assert key and key == fit_key(manifest, {**context, "generation": 2}, repair, 1400)
    assert fit_key(manifest, {**context, "recipe_sha256": "draft-b"}, repair, 1400) is None
    changed = {"exposure_ev": .5}
    assert fit_key(manifest, {**context, "recipe": changed, "recipe_sha256": _digest(changed)}, repair, 1400) != key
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


def test_saving_after_renderer_change_replaces_stale_disk_fit(tmp_path, monkeypatch):
    from pure_rgb import workflow_retained_fit

    live = PreviewSnapshotStore(tmp_path / "live")
    disk = RetainedFitStore(tmp_path / "fit")
    codes = np.ones((4, 5, 3), dtype=np.uint16)
    records = write_fit_records(tmp_path, 1, codes, codes, named_reference_profile("srgb"))
    lease = live.prepare(*records, {"output_size": [50, 40]}, 10, worker_directory=tmp_path)
    try:
        key = disk.variant("identity", False)
        for renderer in ("before", "after"):
            monkeypatch.setattr(workflow_retained_fit, "_renderer_identity", lambda: renderer)
            disk.save(key, lease)
            assert disk.load(key)["renderer"] == renderer
    finally:
        lease.release()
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
    context = dict(recipe={}, recipe_sha256=_digest({}), photo="one", engine="native")
    plan = dict(backend={"root": str(backend)})
    before = fit_key(manifest, context, plan, 1400)
    (backend / names[-1]).write_bytes(b"2")
    assert before and fit_key(manifest, context, plan, 1400) != before


def test_only_current_engine_paths_and_controls_affect_fit(tmp_path):
    source = tmp_path / "R.RW2"
    source.write_bytes(b"R")
    old_flex = tmp_path / "archived-flex-profile.plist"
    flex_tiff = tmp_path / "flex.tiff"
    flex_tiff.write_bytes(b"flex")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"inputs": [str(source)], "results": {"flex-endpoint": {"path": str(flex_tiff)}}}))
    recipe = {"flex_profile": {"path": str(old_flex), "sha256": "e" * 64}, "exposure_ev": .1}

    def key(mode, recipe):
        return fit_key(manifest, dict(photo="one", engine=mode, recipe=recipe, recipe_sha256=_digest(recipe)), None, 1400)

    native = key("native", recipe)
    assert native and key("flex", recipe) is None
    old_flex.write_bytes(b"f")
    flex = key("flex", recipe)
    assert flex and key("native", recipe) == native
    old_flex.write_bytes(b"g")
    assert key("flex", recipe) != flex
    flex_tiff.unlink()
    assert key("flex", recipe) is None and key("native", recipe) == native
    assert key("native", {**recipe, "flex_profile": {"path": str(tmp_path / "other.plist")}}) == native
    assert key("native", {**recipe, "output_orientation": {"rotation": 90}}) != native


def test_alternate_engine_key_tracks_native_reference_and_flex_fallback(tmp_path):
    manifest = tmp_path / "manifest.json"
    native, cool, flex = (tmp_path / name for name in ("native.tiff", "nikon.tiff", "flex.tiff"))
    for path in (native, cool, flex):
        path.write_bytes(path.name.encode())
    results = {"native": {"path": str(native)}, "cool-shared-rgb": {"path": str(cool)},
               "flex-endpoint": {"path": str(flex)}}
    manifest.write_text(json.dumps(dict(inputs=[], results=results)))

    def key(engine, recipe=None):
        recipe = recipe or {}
        context = dict(photo="one", engine=engine, recipe=recipe, recipe_sha256=_digest(recipe))
        return fit_key(manifest, context, None, 1400)

    nikon, original_flex = key("nikon"), key("flex")
    assert nikon and original_flex
    native.write_bytes(b"replaced Native RGB16")
    assert key("nikon") != nikon and key("flex") != original_flex
    nikon = key("nikon")
    flex.unlink()
    assert key("nikon") == nikon and key("flex") is None
    native.unlink()
    assert key("nikon") is None
    # Without either Native or Flex, the first other result supplies Flex's ICC.
    manifest.write_text(json.dumps(dict(inputs=[], results={"cool-shared-rgb": results["cool-shared-rgb"]})))
    fallback = key("flex")
    assert fallback
    cool.write_bytes(b"changed ICC source")
    assert key("flex") != fallback
    neutral = {"density_metering": {"version": 1}}
    altered = {**neutral, "native_controls": {"version": 1, "values": {"process.white_point_offset": .1}}}
    assert key("flex", neutral) != key("flex", altered)
    cool.unlink()
    assert key("flex") is None


def test_only_worker_verified_offline_capture_can_publish_a_retained_fit(generated_triplet, tmp_path, monkeypatch):
    from pathlib import Path
    from pure_rgb import decoded_cache
    from pure_rgb.draft_preview import DraftPreview
    from pure_rgb.native import sha256
    from pure_rgb.workflow_render import render

    monkeypatch.setattr(decoded_cache, "ROOT", tmp_path)
    monkeypatch.setenv("PURE_RGB_DECODED_CACHE", "1")
    recipe, inputs = generated_triplet
    job = tmp_path / "capture"
    manifest = render(dict(recipe=recipe, inputs=inputs, auto_import=True, only_mode="native", directory=str(job)))
    path = job / "manifest.json"
    draft = {**manifest["recipe"], "native_controls": {"version": 1, "values": {"exposure.density": 1.23}}}
    context = dict(photo="one", engine="native", recipe=draft, recipe_sha256=_digest(draft))
    online_key = fit_key(path, context, None, 1400)
    assert online_key
    Path(inputs[1]["path"]).unlink()
    key = fit_key(path, context, None, 1400)
    assert key and key != online_key and context["fit_offline_binding"]
    preview = DraftPreview(path, sha256(path), tmp_path / "draft")
    live = PreviewSnapshotStore(tmp_path / "live")
    disk = RetainedFitStore(tmp_path / "fit")
    try:
        pixels, reference, icc = preview.render(dict(mode="native", draft_recipe=draft, controls={}, tone_edit=True))
        verified = preview.density_preview.session.retained_fit_binding
        assert verified == context["fit_offline_binding"]
        quality = dict(offline_raw=True, offline_fit_binding=verified)
        records = write_fit_records(tmp_path, 1, pixels, reference, icc)
        lease = live.prepare(*records, {**context, "output_size": preview.output_size,
                                        "preview_quality": quality}, preview.sample_step, worker_directory=tmp_path)
        disk.save(disk.variant(key, False), lease)
        assert disk.latest(key)
        # A changed capture must invalidate lookup with stat only; even when
        # the worker still holds old verified pixels it cannot bless a new key.
        cache = tmp_path / "outputs/decoded-cache"
        meta = next(cache.glob("*.pkl"))
        meta.write_bytes(meta.read_bytes())
        monkeypatch.setattr(np, "load", lambda *_a, **_kw: pytest.fail("cache key read source pixels"))
        new_key = fit_key(path, context, None, 1400)
        assert new_key and new_key != key and disk.latest(new_key) is None
        records = write_fit_records(tmp_path, 2, pixels, reference, icc)
        stale = live.prepare(*records, {**context, "output_size": preview.output_size,
                                        "preview_quality": quality}, preview.sample_step, worker_directory=tmp_path)
        disk.save(disk.variant(new_key, False), stale)
        assert disk.latest(new_key) is None
        meta.unlink()
        assert fit_key(path, context, None, 1400) is None
        lease.release()
        stale.release()
    finally:
        preview.close()
        live.close()


@pytest.mark.parametrize("step,quality,matte,width,eligible", [
    (2, {}, True, 701, True),
    (1, {}, True, 701, False),
    (2, {}, True, 700, False),
    (2, {"approximate": True}, True, 701, False),
    (2, {}, False, 701, False),
])
def test_edit_fit_is_reviewable_only_with_exact_grid_and_source_matte(tmp_path, step, quality, matte, width, eligible):
    from pure_rgb.metered_highlights import encode_matte

    disk = RetainedFitStore(tmp_path / "fit")
    live = PreviewSnapshotStore(tmp_path / "live")
    pixels = np.full((8, width, 3), 100, dtype=np.uint16)
    records = write_fit_records(tmp_path, 3, pixels, pixels, named_reference_profile("srgb"))
    context = dict(engine="native", recipe={"measurement_method": "smart_zonal"},
                   preview_quality=quality, output_size=[1401, 15])
    roi = [0, 0, 16, 16]
    evidence = {"regions": [], "roi": roi, "sample_step": 1}
    if matte:
        evidence["matte"] = encode_matte(np.zeros((16, 16), dtype=np.uint8), roi, 1)
    receipt = {"roi": roi, "highlight_evidence": evidence, "zones": [{"source_xyxy": roi}],
               "report": {"application_action": "suggest", "candidate_exclusions": []}}
    lease = live.prepare(*records, context, step, worker_directory=tmp_path)
    try:
        key = disk.variant("same-photo-and-recipe", True)
        disk.save(key, lease, receipt)
        frame = disk.latest("same-photo-and-recipe", require_review_evidence=True)
        assert bool(frame) == eligible
        if eligible:
            assert frame["records"][0]["sha256"] == records[0]["sha256"]
            assert disk.metering(key, frame["metering"]) == receipt
        assert disk.latest("changed-recipe", require_review_evidence=True) is None
    finally:
        lease.release()
        live.close()
