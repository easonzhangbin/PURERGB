"""Companion reports bind the measurement to its actual source contents."""

from dataclasses import replace
import hashlib
import json

import pytest

from pure_rgb.rgb_balance_reference import BalanceReference, REFERENCE_BEGIN
from pure_rgb.rgb_light_balance import (
    CHANNELS, MEASUREMENT_BEGIN, MEASUREMENT_END, CaptureSettings, ChannelReading, RawExposure, combine_readings,
)


def readings(signals=(0.72, 0.80, 0.88), **overrides):
    settings = CaptureSettings(("Camera", "Body"), 100, 1 / 60, 8.0, (200, 300))
    return tuple(ChannelReading(channel, f"{channel}.raw", settings, 1000,
                                signal, signal, 0.0, 0.0,
                                source=dict(name=f"{channel}.raw",
                                            sha256=hashlib.sha256(f"synthetic-{channel}".encode()).hexdigest(),
                                            size_bytes=len(f"synthetic-{channel}")), **overrides)
                 for channel, signal in zip(CHANNELS, signals))


def analysis():
    exposure = RawExposure(.8, 40000, 0, 0, False, (), peak_signal=.85)
    return combine_readings(readings((.4, .6, .8), capture=exposure, full_capture=exposure),
                            reference_confirmed=True)


def test_measurement_report_preserves_the_full_analysis_and_median_contract():
    result = analysis()
    payload = result.measurement_report()
    assert result.to_dict()["schema"] == "rgb-film-base-exposure-v2"
    assert payload["schema"] == "pure-rgb-film-base-balance"
    assert payload["schema_version"] == 1
    assert payload["producer"] == "PURE RGB" and payload["producer_version"]
    assert payload["generated_at"] == result.generated_at
    assert payload["target"] == dict(method="median", signal=.6, pass_deviation_percent=5,
                                      retest_limit_percent=10)
    for key in ("analysis_id", "capture_set_id"):
        assert len(payload[key]) == 64 and int(payload[key], 16) >= 0
    assert payload["reference_confirmed"] and payload["capture_confirmed"] and payload["usable"]
    assert not payload["exposure_risk"]
    assert payload["deviations_percent"] == pytest.approx((-100 / 3, 0, 100 / 3))
    for channel, row in zip(CHANNELS, payload["readings"]):
        assert row["source"]["name"] == f"{channel}.raw"
        assert row["capture"]["peak_signal"] == .85
        assert row["capture"]["sample_count"] == 40000
        assert row["settings"]["camera"] == ("Camera", "Body")
    decoded = json.loads(result.measurement_json())
    assert decoded["readings"][0]["settings"]["camera"] == ["Camera", "Body"]


def test_export_does_not_refresh_measurement_time_or_identity():
    result = analysis()
    original = result.measurement_report()
    assert result.measurement_report() == original
    pending = combine_readings(result.readings, reference_confirmed=False, capture_confirmed=False)
    pending = replace(pending, generated_at=result.generated_at)
    exported = pending.measurement_report()
    assert exported["generated_at"] == original["generated_at"]
    assert exported["analysis_id"] == original["analysis_id"]
    assert exported["capture_set_id"] == original["capture_set_id"]
    assert not exported["usable"] and not exported["reference_confirmed"]
    assert not exported["capture_confirmed"]
    # A new analysis of the same files is distinguishable, but remains the same capture set.
    again = replace(result, generated_at="2026-11-27T11:12:13.000000Z").measurement_report()
    assert again["analysis_id"] != original["analysis_id"]
    assert again["capture_set_id"] == original["capture_set_id"]


def test_source_identity_detects_new_content_without_trusting_names():
    result = analysis()
    original = result.measurement_report()
    renamed = tuple(replace(row, path=f"/moved/new-{row.channel}.raw",
                            source=dict(row.source, name=f"new-{row.channel}.raw")) for row in result.readings)
    assert replace(result, readings=renamed).measurement_report()["capture_set_id"] == original["capture_set_id"]
    changed = list(result.readings)
    changed[0] = replace(changed[0], source=dict(changed[0].source,
                                               sha256=hashlib.sha256(b"new camera exposure").hexdigest()))
    assert replace(result, readings=tuple(changed)).measurement_report()["capture_set_id"] != original["capture_set_id"]


@pytest.mark.parametrize("source", [None, {}, dict(name="R.raw", sha256="x" * 64, size_bytes=1),
                                   dict(name="R.raw", sha256="a" * 64, size_bytes=True)])
def test_missing_or_unverified_source_cannot_be_exported_as_a_companion_report(source):
    result = analysis()
    bad = replace(result, readings=(replace(result.readings[0], source=source), *result.readings[1:]))
    with pytest.raises(ValueError, match="内容身份"):
        bad.measurement_report()
    assert bad.to_dict()["schema"] == "rgb-film-base-exposure-v2"


def test_txt_and_json_keep_the_existing_lamp_reference_readable():
    result = analysis()
    reference = BalanceReference.from_analysis(result, ("24", "42%", "69"))
    text = reference.append_to_report(result.report_text()) + "\n" + result.measurement_text_block(
        capture_reference=reference.to_dict())
    assert REFERENCE_BEGIN in text and MEASUREMENT_BEGIN in text and MEASUREMENT_END in text
    assert BalanceReference.from_report(text) == reference
    block = text.split(MEASUREMENT_BEGIN + "\n", 1)[1].split("\n" + MEASUREMENT_END, 1)[0]
    assert json.loads(block)["analysis_id"] == result.measurement_report()["analysis_id"]
    assert BalanceReference.from_report(result.measurement_json(capture_reference=reference.to_dict())) == reference
    with pytest.raises(ValueError, match="没有可载入"):
        BalanceReference.from_report(result.measurement_json())


def test_invalid_measurement_remains_invalid_in_the_structured_report():
    result = analysis()
    bad = replace(result, readings=(replace(result.readings[0], issues=("片基信号过弱",)), *result.readings[1:]))
    payload = bad.measurement_report()
    assert not payload["usable"]
    assert payload["readings"][0]["issues"] == ("片基信号过弱",)
    clipped = replace(result, readings=(replace(result.readings[0], capture=RawExposure(1., 40000, 100, 100,
                                                                                   True, (), peak_signal=1.)),
                                       *result.readings[1:]))
    assert clipped.measurement_report()["exposure_risk"] is True


def test_returned_payload_cannot_mutate_frozen_source_or_statistics():
    result = analysis()
    payload = result.measurement_report()
    original = result.readings[0].source["sha256"]
    payload["readings"][0]["source"]["sha256"] = "0" * 64
    assert result.readings[0].source["sha256"] == original


def test_ui_confirmation_does_not_claim_a_new_camera_analysis_time():
    # The UI delegates numerical confirmation changes to combine_readings;
    # retaining this field is what prevents confirmation from becoming a re-shoot.
    result = analysis()
    refreshed = replace(combine_readings(result.readings, reference_confirmed=False),
                        generated_at=result.generated_at)
    assert refreshed.measurement_report()["analysis_id"] == result.measurement_report()["analysis_id"]
