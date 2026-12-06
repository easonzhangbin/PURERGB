from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from pure_rgb import workflow_render
from pure_rgb.draft_preview import DraftPreview
from pure_rgb.native import sha256
from pure_rgb.native_capture_proxy import read_capture_proxy
from pure_rgb.workspace import checked_recipe


pytest_plugins = ("native_sensor_fixtures",)


def test_cold_capture_uses_linear_source_and_matches_resident_proxy(wide_standard_input, tmp_path, monkeypatch):
    from pure_rgb.density_preview_v44 import DensityPreviewCache
    from pure_rgb import native_capture_proxy

    recipe, inputs = wide_standard_input
    directory = tmp_path / "import"
    saved = workflow_render.render(dict(recipe=recipe, inputs=inputs, only_mode="native",
                                        auto_import=True, directory=str(directory)))
    manifest = directory / "manifest.json"
    path = directory / "linear-capture-preview-v1.bin"
    assert saved["native_capture_proxy_sha256"] == sha256(path)
    proxy = read_capture_proxy(directory, saved)
    assert proxy is not None and proxy.pixels.dtype == np.float32 and not proxy.pixels.flags.writeable
    assert read_capture_proxy(directory, {**saved, "recipe": {**saved["recipe"], "chromatic_aberration": True}}) is None
    digest = sha256(manifest)
    draft = checked_recipe({**recipe, "native_controls": dict(version=1, values={"exposure.density": 1.23})})
    request = dict(mode="native", controls={}, tone_edit=True, draft_recipe=draft, interactive_edge=704)
    cold = DraftPreview(manifest, digest, tmp_path / "cold")
    with monkeypatch.context() as patch:
        def forbidden(*_):
            raise AssertionError("A cold drag restored the full RAW")

        patch.setattr(DensityPreviewCache, "prepare_source", forbidden)
        actual, _, actual_icc = cold.render(request)
        assert cold.preview_quality["linear_capture_proxy"] and not cold.preview_quality["full_support_measurement"]
    assert cold.density_preview.certificate is None
    retained = cold.density_preview.cold_capture.base
    changed = {**request, "draft_recipe": {**draft, "exposure_ev": -0.75}}
    post_pixels, _, _ = cold.render(changed)
    assert cold.density_preview.cold_capture.base is retained
    assert np.any(post_pixels != actual)
    remeter = {**request, "draft_recipe": {**draft, "roi": [100, 25, 1240, 80]}}
    cold.render(remeter)
    assert cold.density_preview.cold_capture.base is not retained
    from pure_rgb.native_original_preview import try_original_density_screen
    narrow = {**request, "draft_recipe": {**draft, "roi": [90, 22, 96, 26]}}
    assert try_original_density_screen(cold, narrow, narrow["draft_recipe"], "native", capture_only=True) is None
    cold.close()

    warm = DraftPreview(manifest, digest, tmp_path / "warm")
    warm.density_preview = DensityPreviewCache(warm)
    warm.density_preview.prepare_source()
    warm_pixels, _, warm_icc = warm.render(request)
    assert warm_icc == actual_icc
    np.testing.assert_array_equal(warm_pixels, actual)
    warm.close()

    # Damaged optional data must fall back even if re-opening the project.
    damaged = bytearray(path.read_bytes())
    damaged[-10] ^= 43
    Path(path).write_bytes(damaged)
    assert native_capture_proxy.read_capture_proxy(directory, saved) is None
    fallback = DraftPreview(manifest, digest, tmp_path / "fallback")
    pixels, _, icc = fallback.render(request)
    assert not fallback.preview_quality.get("linear_capture_proxy")
    np.testing.assert_array_equal(pixels, actual)
    assert icc == actual_icc
    fallback.close()


def test_cold_display_retry_color_and_out_of_order_frames(wide_standard_input, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PyQt6.QtCore import QCoreApplication, QObject
    from PyQt6.QtGui import QImage

    from pure_rgb.native_capture_proxy import capture_binding_for_display
    from pure_rgb.workflow_capture_feedback import ColdCaptureFeedback
    from pure_rgb.workflow_desktop import WorkflowWindow
    from pure_rgb.workflow_display import named_reference_profile
    from pure_rgb.workflow_display_cache import _interactive_converted_image

    app = QApplication.instance()
    recipe, inputs = wide_standard_input
    directory = tmp_path / "work"
    saved = workflow_render.render(dict(recipe=recipe, inputs=inputs, only_mode="native",
                                        auto_import=True, directory=str(directory)))
    manifest = directory / "manifest.json"
    digest = sha256(manifest)
    draft = checked_recipe({**recipe, "native_controls": dict(version=1, values={"exposure.density": 1.23})})
    worker = DraftPreview(manifest, digest, tmp_path / "worker")
    binding = capture_binding_for_display(worker)
    w = QObject()
    w.display_target = SimpleNamespace(icc=named_reference_profile("display-p3"))
    w.closing = False
    w._tone_drag = None
    w.display_revision = 0
    w.proof_space = "srgb"
    w.compare = SimpleNamespace(isChecked=lambda: False)
    w.preview_contexts = {1: {}, 2: {}, 3: {}}
    submitted, painted, released = [], [], []
    w.live = SimpleNamespace(process=None, submit=submitted.append)
    w._can_show_tone_frame = lambda: True
    w._present_tone_image = lambda *args: painted.append(args)
    w._finish_pending_tone_release = released.append
    w.tone_preview_timer = SimpleNamespace(isActive=lambda: False)
    feedback = ColdCaptureFeedback(w)

    def flush():
        assert feedback.pool.waitForDone(5000)
        QCoreApplication.processEvents()

    try:
        path = directory / "linear-capture-preview-v1.bin"
        moved = path.with_suffix(".away")
        path.rename(moved)
        feedback.prime(binding)
        flush()
        assert feedback.owner is None and not feedback.priming
        moved.rename(path)
        feedback.prime(binding)
        flush()
        assert feedback.owner is not None

        request = dict(mode="native", controls={}, tone_edit=True, draft_recipe=draft, interactive_edge=704,
                       repair_plan=None, manifest=str(manifest), manifest_sha256=digest, token=1)
        from pure_rgb.density_preview_v44 import DensityPreviewCache
        from negpy.services.rendering.engine import DarkroomEngine

        displayed = w.shown_context = dict(engine="native", recipe=draft, repair_plan_sha256=None)
        feedback.warm_displayed_base(binding, {**displayed})
        assert feedback.warming is None
        displayed["repair_plan_sha256"] = "present"
        feedback.warm_displayed_base(binding, displayed)
        assert feedback.warming is None
        displayed["repair_plan_sha256"] = None
        assert not feedback.owner.density_preview.cold_capture.base

        def unexpected_full_source(*args):
            raise AssertionError("Warming the edit surface must not touch full RAW")

        with monkeypatch.context() as patch:
            patch.setattr(DensityPreviewCache, "prepare_source", unexpected_full_source)
            feedback.warm_displayed_base(binding, displayed)
            flush()
        assert feedback.prepared_base is not None
        base = feedback.owner.density_preview.cold_capture.base
        assert base is not None and not painted and not submitted

        # A change downstream of the SDK base neither queues more priming on
        # release nor runs another SDK render on the first local gesture.
        displayed = w.shown_context = {**displayed, "recipe": {**draft, "exposure_ev": -.25}}
        feedback.warm_displayed_base(binding, displayed)
        assert feedback.warming is None
        w.token = 1
        with monkeypatch.context() as patch:
            patch.setattr(DarkroomEngine, "process", unexpected_full_source)
            assert feedback.submit(request)
            flush()
        assert feedback.owner.density_preview.cold_capture.base is base
        flush()
        pixels, _, icc = worker.render(request)
        expected = _interactive_converted_image(pixels, icc, w.display_target, w.proof_space, 1)
        assert painted[0][0] == 1 and painted[0][1]["preview_quality"]["linear_capture_proxy"]
        assert painted[0][2] == expected

        # Changing the monitor during painting discards the completed old-ICC image.
        w.token = 2
        assert feedback.submit({**request, "token": 2})
        w.display_revision += 1
        flush()
        assert len(painted) == 1 and released == [2]

        # Changing the upstream measurement region builds exactly one new base.
        displayed = w.shown_context = {**displayed, "recipe": {**draft, "roi": [100, 25, 1240, 80]}}
        feedback.warm_displayed_base(binding, displayed)
        flush()
        assert feedback.owner.density_preview.cold_capture.base is not base

        # A stable restored image can prepare its unrepaired upstream small base
        # only after the same receipt and source pass ordinary geometry validation.
        import json
        from pure_rgb.repair_plan import make_plan

        original = saved["results"]["native"]
        mask = directory / "mask.tiff"
        mask.write_bytes(b"confirmed effective mask")
        receipt_path = directory / "receipt.json"
        receipt_path.write_text(json.dumps(dict(
            state="confirmed", revision=original["sha256"], source=original,
            preview=dict(path=str(directory / "healed.tiff"), sha256="d" * 64, shape=saved["source_shape"],
                         icc_sha256=saved["icc_sha256"], mask_path=str(mask), mask_sha256=sha256(mask)),
            backend=dict(root=str(directory), fingerprint="c" * 64, files={}),
            edits=dict(excludedRegions=[], strokes=[]),
        )))
        repair = make_plan(receipt_path, manifest, "native")
        w.project = SimpleNamespace(repair_context=lambda **_: repair)
        displayed = w.shown_context = dict(engine="native", recipe=draft, repair_plan_sha256=repair["receipt_sha256"],
                                           preview_quality={"repair_replay": {"version": 1}})
        w._can_show_tone_frame = lambda: False
        feedback.warm_displayed_base(binding, displayed)
        assert feedback.warming is None
        w._can_show_tone_frame = lambda: True
        feedback.schedule_displayed_base()
        flush()
        assert feedback.prepared_base[0][1] == repair["receipt_sha256"]
        repaired_request = {**request, "token": 1, "repair_plan": repair}
        assert not feedback.submit(repaired_request)
        w.token = 1
        assert feedback.submit({**repaired_request, "defer_repair": True})
        flush()
        assert painted[-1][1]["preview_quality"]["repair_deferred"]
        painted.pop()

        # Certified source identity must be checked again even when a proxy is resident.
        source = Path(saved["inputs"][0]["path"])
        source.touch()
        w.token = 3
        assert feedback.submit({**request, "token": 3})
        flush()
        assert len(painted) == 1 and [req["token"] for req in submitted] == [3]

        # Interleaved worker and local jobs cannot rewind the same gesture.
        images = []
        fake = SimpleNamespace(_last_tone_paint_token=-1, _tone_release_token=None,
                               _accept_tone_frame=lambda *_: True,
                               canvas=SimpleNamespace(set_interactive_image=lambda *a, **kw: images.append(a[0])),
                               image_presented=SimpleNamespace(emit=lambda: None))
        red = QImage(1, 1, QImage.Format.Format_RGB32)
        WorkflowWindow._present_tone_image(fake, 10, {}, red)
        WorkflowWindow._present_tone_image(fake, 9, {}, expected)
        assert images == [red]
        assert app is QApplication.instance()
    finally:
        w.closing = True
        feedback.close()
        worker.close()


def test_capture_prime_generation_ignores_late_callbacks(tmp_path):
    from PyQt6.QtCore import QObject
    from pure_rgb.workflow_capture_feedback import ColdCaptureFeedback

    w = QObject()
    w.closing = False
    feedback = ColdCaptureFeedback(w)
    jobs = []
    feedback.pool.start = jobs.append
    binding = dict(manifest=str(tmp_path / "manifest"), digest="a", capture_sha256="a", inputs=[])
    feedback.prime(binding)
    feedback.prime(binding)
    assert len(jobs) == 1
    feedback.prime({**binding, "capture_sha256": "b"})
    feedback.prime(binding)
    assert len(jobs) == 3
    jobs[2].signals.done.emit(0, "new")
    jobs[0].signals.done.emit(0, "old")
    jobs[1].signals.failed.emit(0, "outdated")
    assert feedback.owner == "new" and feedback.priming is False


def test_legacy_capture_needs_independent_signature(wide_standard_input, tmp_path):
    recipe, inputs = wide_standard_input
    directory = tmp_path / "legacy"
    saved = workflow_render.render(dict(recipe=recipe, inputs=inputs, only_mode="native",
                                        auto_import=True, directory=str(directory)))
    old = dict(saved)
    trusted = old.pop("native_capture_proxy_sha256")
    assert read_capture_proxy(directory, old) is None
    assert read_capture_proxy(directory, old, attested_digest="0" * 64) is None
    assert read_capture_proxy(directory, old, attested_digest=trusted) is not None


def test_frozen_flatfield_gain_is_rechecked_after_prime(wide_standard_input, tmp_path):
    import json

    recipe, inputs = wide_standard_input
    directory = tmp_path / "gain"
    saved = workflow_render.render(dict(recipe=recipe, inputs=inputs, only_mode="native",
                                        auto_import=True, directory=str(directory)))
    source = directory / "flat.rw2"
    gain = directory / "gain.npz"
    source.write_bytes(b"reference fixture")
    gain.write_bytes(b"derived gain fixture")
    saved["recipe"]["flatfield"] = str(source)
    saved["calibration"] = dict(path=str(source), sha256=sha256(source), gain_path=str(gain), gain_sha256=sha256(gain))
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps(saved))
    owner = DraftPreview(manifest, sha256(manifest), directory)
    request = dict(mode="native", controls={}, draft_recipe=saved["recipe"])
    owner._validate(request)
    gain.write_bytes(b"changed gain")
    with pytest.raises(ValueError):
        owner._validate(request)
    with pytest.raises(ValueError):
        DraftPreview(manifest, sha256(manifest), directory, authenticated_inputs=owner.authenticated_inputs)
    owner.close()


def test_incomplete_optional_cache_metadata_cannot_interrupt_render(tmp_path):
    from types import SimpleNamespace

    from pure_rgb.native_capture_proxy import capture_binding_for_display, write_capture_proxy

    partial = dict(raw_import_receipt={"source_pixels_sha256": "a" * 64},
                   source_shape=[800, 3, 3], native_capture_proxy_sha256="b" * 64)
    assert read_capture_proxy(tmp_path, partial) is None
    assert write_capture_proxy(tmp_path, partial, np.zeros((800, 3, 3), np.float32), SimpleNamespace()) is None
    assert capture_binding_for_display(SimpleNamespace()) is None
    assert capture_binding_for_display(SimpleNamespace(manifest=partial)) is None


def test_film_tonal_drag_on_capture_matches_freshly_reduced_linear_source(wide_standard_input, tmp_path):
    from dataclasses import replace
    from pure_rgb.workflow_ui_model import common_positive_controls
    from pure_rgb.density_preview_v44 import DensityPreviewCache
    from pure_rgb.film_profiles import film_config, generic_film
    from pure_rgb.native_original_preview import _render_meter_drag
    from pure_rgb.professional_controls import native_config
    from pure_rgb.workspace import output_rectangle

    recipe, inputs = wide_standard_input
    directory = tmp_path / "saved"
    workflow_render.render(dict(recipe=recipe, inputs=inputs, only_mode="native",
                                auto_import=True, directory=str(directory)))
    manifest = directory / "manifest.json"
    digest = sha256(manifest)
    owner = DraftPreview(manifest, digest, tmp_path / "cold")
    resident = DraftPreview(manifest, digest, tmp_path / "warm")
    try:
        cache = resident.density_preview = DensityPreviewCache(resident)
        cache.prepare_source()
        films = [{**generic_film(), "strength": strength} for strength in (.25, .9)]
        images = []
        for film in films:
            draft = checked_recipe({**recipe, "native_film": film,
                                    "common_positive_controls": common_positive_controls(highlight_ev=-.5)})
            request = dict(mode="native", controls={}, tone_edit=True, draft_recipe=draft, interactive_edge=704)
            actual, _, icc = owner.render(request)
            assert owner.preview_quality["linear_capture_proxy"]
            assert owner.density_preview.certificate is None
            shape = resident.manifest["source_shape"]
            rectangle = output_rectangle(draft, draft["roi"], shape)
            base = cache.pristine_config
            config = native_config(replace(base, exposure=replace(base.exposure, paper_profile=draft["paper"])),
                                   draft.get("native_controls") or {"version": 1, "values": {}})
            expected, _, expected_icc = _render_meter_drag(resident, request, draft, cache, film_config(config, film),
                                                            rectangle, owner.output_size, 704, tonal_evs=(0., 0., -.5))
            np.testing.assert_array_equal(actual, expected)
            assert icc == expected_icc
            images.append(actual)
        assert np.any(images[0] != images[1])
    finally:
        resident.close()
        owner.close()
