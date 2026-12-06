"""Read-only roll inspection using frozen import receipts and confirmed film-base reports."""
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median

from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QHeaderView,
    QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from .preview_ui import Work
from .raw_import import validate_registration_requirement
from .rgb_balance_reference import BalanceReference, MAX_REPORT_BYTES, _unique_object
from .rgb_light_balance import (
    CHANNELS, MEASUREMENT_BEGIN, MEASUREMENT_END, MEASUREMENT_SCHEMA, MEASUREMENT_SCHEMA_VERSION,
    CaptureSettings, _checked_source, measurement_ids, measurement_time,
)


@dataclass
class FrameCheck:
    photo_id: str
    name: str
    state: str
    hashes: tuple = ()
    weak_response: float | None = None
    response: str = "—"
    shift: str = "—"
    support: str = "—"


def inspect_frame(workspace, descriptor):
    photo_id, name, mode, job, state = descriptor
    row = FrameCheck(photo_id, name, state)
    if mode == "bw":
        row.state = "黑白单张"
        return row
    if job is None:
        return row
    try:
        manifest = workspace.completed_manifest(job)
        inputs = {record["role"]: record["sha256"] for record in manifest["inputs"]}
        row.hashes = tuple(inputs[key] for key in CHANNELS)
        raw = manifest.get("raw_import_receipt")
        if raw is None:
            raw = {}
        reg = raw.get("registration")
        if reg is None and not job["recipe"].get("registration_check"):
            row.state = "无配准记录"
            return row
        validate_registration_requirement(raw, job["recipe"].get("registration_check"))
        if reg.get("align") is False and reg.get("status") == "disabled":
            row.state = "配准已关闭"
            return row
        if (reg["schema"] != "pure-rgb-raw-registration" or reg.get("version") not in (1, 2, 3)
                or reg["status"] != "registered" or reg["align"] is not True):
            raise ValueError("配准状态异常")
        red, blue = (reg["channels"][k] for k in ("red", "blue"))
        responses = [float(c["response"]) for c in (red, blue)]
        shifts = [math.hypot(*c["shift_xy"]) for c in (red, blue)]
        h, w = reg["input_shape_h_w"]
        x0, y0, x1, y1 = reg["common_valid_roi_sensor_xyxy"]
        threshold = reg["response_threshold"]
        if (not all(math.isfinite(v) for v in (*responses, *shifts, threshold))
                or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)):
            raise ValueError("配准证据异常")
        row.weak_response = min(responses)
        row.response = " / ".join(f"{v:.3f}" for v in responses)
        row.shift = " / ".join(f"{v:.2f}" for v in shifts)
        row.support = f"{100 * (x1-x0) * (y1-y0) / (w*h):.2f}%"
        row.state = ("相关性低，需复查" if min(responses) < threshold else
                     "已验证平移模型" if reg.get("model_check") else "已配准")
    except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError, AttributeError):
        row.state = "记录异常，需复查"
    return row


@dataclass(frozen=True)
class BaseReading:
    hashes: tuple
    values: tuple
    conditions: tuple | None
    measured_at: datetime | None = None
    analysis_id: str = ""


def _capture_conditions(payload, readings):
    flat = payload["flatfield"]
    field = ()
    if flat is not None:
        if type(flat["applied"]) is not bool:
            raise ValueError("平场启用状态无效")
        if flat["applied"]:
            digest, strength = flat["gain_sha256"], flat["strength"]
            curve = flat.get("strength_curve")
            if (not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                    or type(strength) not in (float, int) or not 0 < strength <= 2
                    or (curve is not None and not isinstance(curve, str))):
                raise ValueError("用于片基测量的平场信息无效")
            field = (digest, strength, curve)
    measured = BalanceReference(tuple(CaptureSettings(**r["settings"]) for r in readings))
    if any(not (s.iso and s.aperture and s.shutter and all(s.camera)) for s in measured.settings):
        return None
    lamps = measured.lamp_values
    if payload.get("capture_reference") is not None:
        ref = BalanceReference.from_dict(payload["capture_reference"])
        if ref.settings is not None and ref.settings != measured.settings:
            return None
        lamps = ref.lamp_values
    return measured.settings, lamps, field


def read_base_report(path):
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_REPORT_BYTES + 1)
    if len(data) > MAX_REPORT_BYTES:
        raise ValueError("报告过大")
    data = data.decode("utf-8-sig").strip()
    if not data.startswith("{"):
        lines = [line.strip() for line in data.splitlines()]
        if lines.count(MEASUREMENT_BEGIN) != 1 or lines.count(MEASUREMENT_END) != 1:
            raise ValueError("缺少三色测量区块")
        data = "\n".join(lines[lines.index(MEASUREMENT_BEGIN)+1:lines.index(MEASUREMENT_END)])
    try:
        p = json.loads(data, object_pairs_hook=_unique_object)
        if (p["schema"] != MEASUREMENT_SCHEMA or type(p["schema_version"]) is not int
                or p["schema_version"] != MEASUREMENT_SCHEMA_VERSION
                or not all(p[key] is True for key in ("usable", "reference_confirmed", "capture_confirmed"))):
            raise ValueError("需要已确认片基、已确认保留画幅的可用实测报告")
        readings = p["readings"]
        if tuple(r["channel"] for r in readings) != CHANNELS:
            raise ValueError("通道顺序无效")
        sources = [_checked_source(r["source"]) for r in readings]
        capture_id, analysis_id = measurement_ids(p, p["generated_at"])
        if (capture_id, analysis_id) != (p["capture_set_id"], p["analysis_id"]):
            raise ValueError("RAW 身份、测量回执与读数不符")
        measured_at = measurement_time(p["generated_at"])
        values = tuple(r["median"] for r in readings)
        if not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in values):
            raise ValueError("片基读数无效")
        deviations = p["deviations_percent"]
        if (p["issues"] != [] or any(r["issues"] != [] for r in readings)
                or not isinstance(deviations, list) or len(deviations) != len(values)
                or any(type(d) not in (int, float) or not math.isclose(d, 100 * (v / median(values) - 1),
                       abs_tol=1e-9) for d, v in zip(deviations, values))):
            raise ValueError("片基测量存在采样异常或偏差记录不一致")
        return BaseReading(tuple(s["sha256"] for s in sources), values, _capture_conditions(p, readings),
                           measured_at, analysis_id)
    except (TypeError, KeyError, AttributeError, IndexError, RecursionError, OverflowError) as error:
        raise ValueError("片基报告字段无效") from error


def merge_reports(existing, incoming):
    """Keep one latest measurement per ordered triplet, independent of file-picker order."""
    grouped = {}
    for report in incoming:
        grouped.setdefault(report.hashes, []).append(report)
    merged, messages = existing.copy(), []
    for hashes, reports in grouped.items():
        if existing.get(hashes) is not None:
            reports.append(existing[hashes])
        latest_time = max(r.measured_at for r in reports)
        latest = {r for r in reports if r.measured_at == latest_time}
        if len(latest) != 1:
            merged.pop(hashes, None)
            messages.append(f"RAW {hashes[0][:8]} 的同一时刻有冲突报告，请单独载入要采用的一份。")
        else:
            merged[hashes] = latest.pop()
            if any(r.measured_at < latest_time for r in reports):
                messages.append(f"RAW {hashes[0][:8]} 已采用最近一次测量。")
    return merged, messages


def base_columns(rows, reports, confirmed_roll):
    captures = {}
    for hashes in {r.hashes for r in rows}:
        base = reports.get(hashes)
        if base and base.conditions is not None:
            settings, lamps, flat = base.conditions
            captures.setdefault((settings, flat), []).append(base)
    groups = {}
    for group in captures.values():
        # A missing lamp reading can join the human-confirmed group only if no
        # recorded lamp setting in this capture configuration contradicts it.
        lamp_channels = zip(*(r.conditions[1] for r in group))
        conflicting = any(len({v for v in channel if v is not None}) > 1 for channel in lamp_channels)
        if conflicting:
            for r in group:
                if all(v is not None for v in r.conditions[1]):
                    groups.setdefault(r.conditions, []).append(r.values)
        else:
            values = [r.values for r in group]
            for r in group:
                groups[r.conditions] = values
    result = []
    for row in rows:
        base = reports.get(row.hashes)
        if base is None:
            result.append(("—", "—"))
            continue
        label = " / ".join(f"{100*v:.2f}%" for v in base.values)
        group = groups.get(base.conditions, ())
        if confirmed_roll and len(group) >= 2:
            centers = [median(channel) for channel in zip(*group)]
            shift = " / ".join(f"{math.log2(v) - math.log2(c):+.2f}" for v, c in zip(base.values, centers))
        else:
            shift = "待确认同卷" if not confirmed_roll else "缺少同条件对照"
        result.append((label, shift))
    return result


class RollPreflightDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("整卷预检")
        self.resize(980, 470)
        self.selected_photo_id = None
        self.rows = []
        self.reports = {}
        self.note = QLabel("正在读取已保存的配准记录…")
        self.note.setWordWrap(True)
        self.table = QTableWidget(0, 7)
        self.table.setAccessibleName("整卷配准与片基")
        self.table.setHorizontalHeaderLabels(("照片", "配准状态", "R / B 相关性", "R / B 位移 (px)",
                                             "共同画幅", "片基 R / G / B", "较组中位数 (EV)"))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.cellDoubleClicked.connect(lambda *_: self.open_frame())
        self.same_roll = QCheckBox("确认载入报告来自同一卷、相同灯光设置")
        self.same_roll.toggled.connect(self.populate)
        self.load_reports = QPushButton("载入已确认的片基报告…")
        self.load_reports.clicked.connect(self.import_reports)
        self.load_reports.setEnabled(False)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.go = buttons.addButton("查看所选照片", QDialogButtonBox.ButtonRole.ActionRole)
        self.go.setEnabled(False)
        self.go.clicked.connect(self.open_frame)
        self.table.itemSelectionChanged.connect(lambda: self.go.setEnabled(self.table.currentRow() >= 0))
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        for widget in (self.note, self.table, self.load_reports, self.same_roll, self.feedback, buttons):
            layout.addWidget(widget)
        project = window.project
        frames = [(p["id"], Path(p["base"]["raw"][0]).stem, p["source_mode"], project.source_job(p),
                   "缺少当前配准记录" if p.get("initial_job") else window.auto_import.state(p))
                  for p in project.photos]
        workspace = project.workspace
        self.work = Work(0, lambda: [inspect_frame(workspace, frame) for frame in frames])
        self.work.signals.done.connect(self.loaded)
        self.work.signals.failed.connect(self.failed)
        window.pool.start(self.work)

    def failed(self, _, message):
        self.note.setText("预检未完成 · " + message)

    def loaded(self, _, rows):
        self.rows = sorted(rows, key=lambda r: (0 if "复查" in r.state else 1 if r.weak_response is None else 2,
                                                 r.weak_response or 0))
        self.note.setText("按需复查、无配准数值、相关性从低到高排列。位移为对齐到绿色通道所用的源像素距离。")
        self.load_reports.setEnabled(True)
        self.populate()

    def populate(self, *_):
        self.table.setRowCount(len(self.rows))
        for index, (row, base) in enumerate(zip(self.rows, base_columns(self.rows, self.reports,
                                                                        self.same_roll.isChecked()))):
            for col, value in enumerate((row.name, row.state, row.response, row.shift, row.support, *base)):
                self.table.setItem(index, col, QTableWidgetItem(value))

    def import_reports(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "载入本卷片基报告", "", "配平报告 (*.json *.txt)")
        if not paths:
            return
        known = {row.hashes for row in self.rows if row.hashes}
        errors = []
        incoming = []
        for path in paths:
            try:
                base = read_base_report(path)
                if base.hashes not in known:
                    raise ValueError("三路 RAW 与已导入照片不匹配")
                incoming.append(base)
            except (OSError, ValueError) as error:
                errors.append(f"{Path(path).name} · {error}")
        updated, notices = merge_reports(self.reports, incoming)
        if updated != self.reports:
            self.reports = updated
            self.same_roll.setChecked(False)
        self.feedback.setText("\n".join([f"已核对 {len(incoming)} 份，本卷已采用 {len(updated)} 组。",
                                          *notices, *errors]))
        self.populate()

    def open_frame(self):
        index = self.table.currentRow()
        if 0 <= index < len(self.rows):
            self.selected_photo_id = self.rows[index].photo_id
            self.accept()
