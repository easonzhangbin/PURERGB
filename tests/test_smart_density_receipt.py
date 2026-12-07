from copy import deepcopy
from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from pure_rgb.measurement_method import (
    checked_method,
    original_window,
    smart_metering_receipt,
    smart_render_config,
    validate_saved_smart_measurement,
)
from pure_rgb.workflow_ui_model import metering_document, smart_meter_document
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG


def example():
    y, x = np.mgrid[:160, :240]
    rgb = np.stack((x + y / 3, y + x / 2, x * 0.7 + y * 0.3), axis=-1)
    source = np.ascontiguousarray(0.08 + 0.8 * rgb / np.max(rgb), dtype=np.float32)
    return source, (5, 7, 236, 150)


def recipe(meter, action="off"):
    return dict(
        measurement_method="smart_zonal",
        smart_metering=smart_meter_document(meter, action, []),
    )


def test_effect_receipt_matches_native_and_the_exact_selected_area():
    src, roi = example()
    rect = [117, 17, 220, 110]
    cfg = DEFAULT_WORKSPACE_CONFIG
    cfg = replace(
        cfg,
        process=replace(cfg.process, white_point_offset=0.03, black_point_offset=0.01),
    )
    data = recipe(metering_document(excluded_rois=[rect]))
    adjusted, masked = smart_render_config(src, cfg, roi, data)
    native = original_window(src, cfg, roi)
    from negpy.domain.interfaces import PipelineContext
    from negpy.features.exposure.processor import NormalizationProcessor

    ctx = PipelineContext(
        original_size=src.shape[:2],
        scale_factor=1.0,
        process_mode=cfg.process.process_mode,
        cache_stages=False,
    )
    NormalizationProcessor(adjusted.process).process(src, ctx)
    for actual, measured in zip(ctx.metrics["final_bounds"].floors, masked.log_dense):
        assert actual == pytest.approx(measured, abs=1e-10)
    impact = masked.metadata["endpoint_impact"]
    np.testing.assert_allclose(
        impact["dense_delta"],
        np.subtract(native.log_dense, masked.log_dense),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        impact["thin_delta"], np.subtract(native.log_thin, masked.log_thin), atol=1e-7
    )
    receipt = smart_metering_receipt(src, roi, data, masked, config=adjusted)
    records = receipt["metering_window"]["metadata"]["zonal_metering"]["zone_records"]
    assert sum(r["supported_pixel_area"] for r in records) == (roi[2] - roi[0]) * (
        roi[3] - roi[1]
    ) - (rect[2] - rect[0]) * (rect[3] - rect[1])
    assert records[0]["source_xyxy"][:2] == list(roi[:2])
    manifest = dict(
        recipe=data,
        roi=roi,
        smart_density_processing=receipt,
        density_window=asdict(masked),
    )
    assert validate_saved_smart_measurement(manifest)
    assert validate_saved_smart_measurement(json.loads(json.dumps(manifest)))
    forged = deepcopy(manifest)
    forged["recipe"]["smart_metering"]["metering"]["excluded_rois"] = []
    assert not validate_saved_smart_measurement(forged)
    forged = deepcopy(manifest)
    forged["density_window"]["log_thin"] = [1.0, 1.0, 1.0]
    assert not validate_saved_smart_measurement(forged)


def test_candidate_trial_is_joint_and_advisory(monkeypatch):
    from pure_rgb import smart_metering_report

    src, roi = example()
    cfg = DEFAULT_WORKSPACE_CONFIG
    initial = recipe(metering_document(), "suggest")
    before = deepcopy(initial)
    boxes = [[120, 15, 190, 87], [190, 15, 215, 87]]
    monkeypatch.setattr(
        smart_metering_report,
        "_suggestions",
        lambda *args: dict(
            candidate_exclusions=deepcopy(boxes),
            automatic_exclusions=[],
            application_action="suggest",
        ),
    )
    adjusted, window = smart_render_config(src, cfg, roi, initial)
    report = smart_metering_receipt(src, roi, initial, window, config=adjusted)
    assert (
        initial == before and report["metering_window"]["provider"] == "negpy-original"
    )
    assert report["automatic_avoidance"]["automatic_exclusions"] == []
    impact = report["automatic_avoidance"]["candidate_impact"]
    assert report["automatic_avoidance"]["candidate_exclusions"] == boxes
    _, confirmed = smart_render_config(
        src, cfg, roi, recipe(metering_document(excluded_rois=boxes))
    )
    np.testing.assert_allclose(
        impact["dense_delta"], np.subtract(window.log_dense, confirmed.log_dense)
    )
    np.testing.assert_allclose(
        impact["thin_delta"], np.subtract(window.log_thin, confirmed.log_thin)
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("measurement_method", "zonal"),
        ("native_spatial_controls", {"enabled": True}),
        ("density", "percentile"),
    ],
)
def test_no_ambiguous_smart_recipes(field, value):
    data = recipe(metering_document())
    data[field] = value
    with pytest.raises(ValueError):
        checked_method(data)


def test_only_identical_certified_metering_inputs_share_diagnostics(monkeypatch):
    from pure_rgb import smart_metering_report
    from pure_rgb.immutable_source_v44 import ImmutableSourceCertificate

    source, roi = example()
    cert = ImmutableSourceCertificate.create(source)
    calls = []
    original = smart_metering_report.make_receipt

    def counted(*args, **kwargs):
        calls.append(tuple(args[1]))
        return original(*args, **kwargs)

    monkeypatch.setattr(smart_metering_report, "make_receipt", counted)
    cfg = DEFAULT_WORKSPACE_CONFIG
    data = recipe(metering_document())
    try:
        config, window = smart_render_config(cert.source, cfg, roi, data)
        baseline = smart_metering_receipt(cert.source, roi, data, window, config=config)
        expected = deepcopy(baseline)
        baseline["highlight_evidence"].clear()
        for ev in (0.2, -0.3):
            got = smart_metering_receipt(cert.source, roi, dict(data, exposure_ev=ev), window, config=config)
            assert got == expected
            got["metering_window"].clear()
        assert len(calls) == 1

        changed = replace(config, process=replace(config.process, white_point_offset=0.03))
        smart_metering_receipt(cert.source, roi, data, window, config=changed)
        assert len(calls) == 2
        roi2 = (roi[0] + 5, *roi[1:])
        config2, window2 = smart_render_config(cert.source, cfg, roi2, data)
        smart_metering_receipt(cert.source, roi2, data, window2, config=config2)
        assert len(calls) == 3
        excluded = recipe(metering_document(excluded_rois=[[48, 30, 80, 90]]))
        config3, window3 = smart_render_config(cert.source, cfg, roi2, excluded)
        smart_metering_receipt(cert.source, roi2, excluded, window3, config=config3)
        assert len(calls) == 4
        for _ in range(2):
            smart_metering_receipt(source, roi2, excluded, window3, config=config3)
        assert len(calls) == 6
    finally:
        cert.close()
    assert cert.smart_diagnostic is None


def test_flatfield_draft_binds_corrected_bytes_and_measurement_inputs(monkeypatch):
    from pure_rgb import smart_metering_report
    from pure_rgb.measurement_method import FlatfieldDraftDiagnostics

    source, roi = example()
    data = dict(recipe(metering_document()), flatfield="gain-A", flatfield_strength=0.8,
                raw=["capture-R", "capture-G", "capture-B"])
    cfg, window = smart_render_config(source, DEFAULT_WORKSPACE_CONFIG, roi, data)
    holder = FlatfieldDraftDiagnostics("manifest-with-authenticated-raw-and-gain")
    original = smart_metering_report.make_receipt
    calls = []

    def counted(*args, **kwargs):
        calls.append(tuple(args[1]))
        return original(*args, **kwargs)

    monkeypatch.setattr(smart_metering_report, "make_receipt", counted)

    def measure(pixels=source, recipe=data, bounds=roi, config=cfg, window=window, session=holder):
        return smart_metering_receipt(pixels, bounds, recipe, window, config=config, flatfield_draft=session)

    expected = measure()
    returned = measure(source.copy(), {**data, "exposure_ev": 0.2})
    assert returned == expected and len(calls) == 1
    returned["highlight_evidence"].clear()
    assert measure() == expected and len(calls) == 1

    cases = [
        {"recipe": {**data, "flatfield_strength": 0.81}},
        {"recipe": {**data, "raw": ["other-R", *data["raw"][1:]]}},
        {"bounds": (roi[0] + 1, *roi[1:])},
        {"config": replace(cfg, process=replace(cfg.process, white_point_offset=0.03))},
        {"recipe": {**data, **recipe(metering_document(excluded_rois=[[40, 25, 80, 40]]))}},
        {"session": FlatfieldDraftDiagnostics("replacement-manifest")},
    ]
    changed_pixel = source.copy()
    changed_pixel[1, 1, 1] = 0.123
    cases.append({"pixels": changed_pixel})
    for change in cases:
        measure()
        before = len(calls)
        measure(**change)
        assert len(calls) == before + 1
    before = len(calls)
    for _ in range(2):
        measure(session=None)
    assert len(calls) == before + 2
