"""Historical and repeated measurements must not create a false roll drift."""

from dataclasses import replace
import json

import pytest

from pure_rgb.rgb_balance_reference import BalanceReference
from pure_rgb.workflow_roll_preflight import FrameCheck, base_columns, merge_reports, read_base_report
from test_rgb_balance_measurement_report import analysis
from test_roll_preflight import frame


def write_report(path, a, lamps=None):
    capture = BalanceReference.from_analysis(a, lamps).to_dict() if lamps else None
    path.write_text(a.measurement_json(capture_reference=capture))
    return read_base_report(path)


def test_flag_cannot_promote_a_failed_measurement(tmp_path):
    a = analysis()
    bad = replace(a, readings=(replace(a.readings[0], issues=("样本不足",)), *a.readings[1:]))
    p = json.loads(bad.measurement_json())
    p["usable"] = True
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError, match="采样异常"):
        read_base_report(path)
    p = json.loads(a.measurement_json())
    p["deviations_percent"] = None
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError, match="偏差记录"):
        read_base_report(path)


def test_legacy_report_joins_only_unambiguous_confirmed_lamps(tmp_path):
    a = analysis()
    stored = write_report(tmp_path / "old.json", a)
    newer = replace(write_report(tmp_path / "new.json", a, ("40", "50", "60")),
                    hashes=("1", "2", "3"), values=(.2, .3, .4))
    contrary = replace(write_report(tmp_path / "other.json", a, ("40", "70", "60")),
                       hashes=("4", "5", "6"))
    rows = [FrameCheck(str(i), "", "", b.hashes) for i, b in enumerate((stored, newer, contrary))]
    reports = {b.hashes: b for b in (stored, newer)}
    assert base_columns(rows, reports, False)[0][1] == "待确认同卷"
    assert base_columns(rows, reports, True)[0][1].startswith("+0.42")
    reports[contrary.hashes] = contrary
    assert all(drift == "缺少同条件对照" for _, drift in base_columns(rows, reports, True))


def test_same_raw_uses_latest_measurement_regardless_of_selection_order(tmp_path):
    a = analysis()
    early = write_report(tmp_path / "a.json", replace(a, generated_at="2026-12-07T00:01:00.00Z"))
    late = write_report(tmp_path / "b.json", replace(a, generated_at="2026-12-07T00:02:00Z"))
    for sequence in ([early, late, late], [late, early]):
        selected, messages = merge_reports({}, sequence)
        assert selected == {early.hashes: late} and "最近" in messages[0]
    assert merge_reports({late.hashes: late}, [early])[0] == {late.hashes: late}
    conflict = write_report(tmp_path / "c.json", replace(a, generated_at="2026-12-07T00:02:00Z",
                                                         region=(.1, .2, .3, .4)))
    selected, messages = merge_reports({late.hashes: late}, [conflict])
    assert not selected and "冲突" in messages[0]


def test_malformed_applied_flat_and_bad_registration_remain_local(tmp_path):
    a = analysis()
    flat = dict(applied=True, gain_sha256="a"*64, strength=1, strength_curve=["bad"])
    p = tmp_path / "invalid-flat.json"
    p.write_text(replace(a, flatfield=flat).measurement_json())
    with pytest.raises(ValueError, match="平场"):
        read_base_report(p)
    assert "复查" in frame(["invalid"]).state


def test_reference_settings_cannot_override_frozen_raw_exposure(tmp_path):
    a = analysis()
    ref = BalanceReference.from_analysis(a).to_dict()
    ref["channels"][0]["iso"] *= 2
    p = tmp_path / "mismatch.json"
    p.write_text(a.measurement_json(capture_reference=ref))
    assert read_base_report(p).conditions is None
