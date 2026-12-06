from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import json

import pytest

from pure_rgb.rgb_balance_reference import BalanceReference
from pure_rgb.workflow_roll_preflight import FrameCheck, base_columns, inspect_frame, read_base_report
from test_rgb_balance_measurement_report import analysis


def registration():
    return dict(schema="pure-rgb-raw-registration", version=1, status="registered", align=True,
                input_shape_h_w=[100, 200], common_valid_roi_sensor_xyxy=[2, 2, 198, 98],
                response_threshold=.05, channels=dict(red=dict(response=.7, shift_xy=[3, 4]),
                                                      blue=dict(response=.8, shift_xy=[0, 2])))


def frame(reg, requirement=None):
    raw = {} if reg is None else {"registration": reg}
    manifest = dict(inputs=[dict(role=k, sha256=k.lower()*64) for k in "RGB"], raw_import_receipt=raw)
    workspace = SimpleNamespace(completed_manifest=lambda _: manifest)
    return inspect_frame(workspace, ("id", "frame", "rgb", {"recipe": {"registration_check": requirement}}, ""))


def test_read_receipt_and_separate_unmeasured_from_low_and_invalid():
    reg = registration()
    row = frame(reg)
    assert (row.state, row.shift, row.support, row.weak_response) == ("已配准", "5.00 / 2.00", "94.08%", .7)
    assert frame(None).state == "无配准记录"
    assert "复查" in frame(None, "check").state
    reg["channels"]["blue"]["response"] = .01
    assert "复查" in frame(reg).state
    bad = deepcopy(reg)
    bad["common_valid_roi_sensor_xyxy"][-1] = 102
    assert frame(bad).weak_response is None
    assert frame(dict(status="disabled", align=False)).state == "配准已关闭"
    assert inspect_frame(None, ("id", "mono", "bw", None, "未处理")).state == "黑白单张"
    assert inspect_frame(None, ("id", "rgb", "rgb", None, "等待处理")).state == "等待处理"


@pytest.mark.parametrize("fmt", ("txt", "json"))
def test_base_reports_bound_by_actual_measurement_and_confirmations(tmp_path, fmt):
    a = analysis()
    ref = BalanceReference.from_analysis(a, ("20", "21", "30")).to_dict()
    path = tmp_path / ("report." + fmt)
    contents = (a.measurement_json(capture_reference=ref) if fmt == "json"
                else a.report_text() + "\n" + a.measurement_text_block(capture_reference=ref))
    path.write_text(contents)
    b = read_base_report(path)
    assert b.hashes == tuple(r.source["sha256"] for r in a.readings)
    assert b.conditions and b.values == (.4, .6, .8)
    payload = json.loads(a.measurement_json(capture_reference=ref))
    payload["readings"][0]["median"] = .9
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        read_base_report(path)
    path.write_text(replace(a, reference_confirmed=False).measurement_json())
    with pytest.raises(ValueError):
        read_base_report(path)


def test_base_drift_requires_two_distinct_matching_capture_sets_and_same_roll(tmp_path):
    a = analysis()
    p = tmp_path / "report.json"
    p.write_text(a.measurement_json(capture_reference=BalanceReference.from_analysis(a).to_dict()))
    b = read_base_report(p)
    other = replace(b, hashes=("a"*64, "b"*64, "c"*64), values=(.2, .3, .4))
    rows = [FrameCheck(str(i), "", "", x.hashes) for i, x in enumerate((b, other, b))]
    reports = {x.hashes: x for x in (b, other)}
    assert base_columns(rows, reports, False)[0][1] == "待确认同卷"
    checked = base_columns(rows, reports, True)
    assert [x[1].split(" / ")[0] for x in checked] == ["+0.42", "-0.58", "+0.42"]
    reports[other.hashes] = replace(other, conditions=None)
    assert base_columns(rows, reports, True)[0][1] == "缺少同条件对照"
    assert base_columns(rows, {}, True) == [("—", "—")] * 3
