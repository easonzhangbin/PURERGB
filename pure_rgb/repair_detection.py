"""Controls for a new software review. The installed engine owns detection."""
from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QLabel, QWidget


class DetectionSettings(QWidget):
    selection_changed = pyqtSignal()

    def __init__(self, settings=None):
        super().__init__()
        from .repair_bridge import DEFAULT_BACKEND
        from .repair_ui import KIND_LABELS, ThresholdRow

        settings = settings or {}
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(6)
        title = QLabel("PURE Neg · 检测设置")
        title.setObjectName("section")
        grid.addWidget(title, 0, 0, 1, 2)
        self.polarity = QComboBox()
        self.polarity.setAccessibleName("灰尘类型")
        for name, key in (("自动判断灰尘类型", "auto"), ("白色灰尘 · 已反相负片", "bright"),
                          ("黑色灰尘 · 正片 / 未反相", "dark")):
            self.polarity.addItem(name, key)
        self.polarity.setCurrentIndex(max(0, self.polarity.findData(settings.get("polarity", "auto"))))
        grid.addWidget(self.polarity, 1, 0, 1, 2)
        self.sensitivity = ThresholdRow("初始灵敏度", 50, 200, 1, round(settings.get("sensitivity", 1) * 100))
        self.sensitivity.setToolTip("灰尘和毛发／纤维的检测灵敏度。审核中可分别调整各项目。")
        grid.addWidget(self.sensitivity, 2, 0, 1, 2)
        self.choices = {}
        selected = settings.get("detect", "dust,scratches,fibers").split(",")
        for i, (kind, name) in enumerate(KIND_LABELS.items()):
            box = QCheckBox("斑块（试验）" if kind == "patches" else name)
            box.setChecked(kind in selected)
            box.toggled.connect(self._update)
            grid.addWidget(box, 3 + i // 2, i % 2)
            self.choices[kind] = box
        self.choices["patches"].setToolTip("斑块检测适用于亮斑。选黑色灰尘时暂停此项。")
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setObjectName("muted")
        grid.addWidget(self.hint, 5, 0, 1, 2)
        self.backend = Path(settings.get("backend") or DEFAULT_BACKEND)
        self.polarity.currentIndexChanged.connect(self._update)
        self._update()

    def options(self):
        polarity = self.polarity.currentData()
        kinds = [k for k, box in self.choices.items() if box.isChecked()
                 and not (k == "patches" and polarity == "dark")]
        return dict(polarity=polarity, detect=",".join(kinds), sensitivity=self.sensitivity.value() / 100)

    def showEvent(self, event):
        super().showEvent(event)
        self._update()

    def _update(self):
        options = self.options()
        dark = options["polarity"] == "dark"
        self.choices["patches"].setEnabled(not dark)
        selected = set(options["detect"].split(",")) if options["detect"] else set()
        use_model = bool(selected & {"dust", "fibers"})
        self.sensitivity.setEnabled(use_model)
        tip = ""
        if not selected:
            hint = "请至少勾选一项。" if not dark else "黑尘不支持斑块，请选择其他项目。"
        elif not use_model:
            hint = "当前项目不使用 Film Dust v8"
        elif not (self.backend / "src/film-dust-v8.cjs").is_file():
            hint = "使用 FibreNet + v8 需安装 PURE Neg 0.4.11 或更新版本。"
        else:
            hint = "FibreNet + v8 · 灰尘与纤维辅助检测"
            tip = "已反相负片采用反色近似，请在 100% 下复核高光和细节。实际模型状态见审核窗口。"
        self.hint.setText(hint)
        self.hint.setToolTip(tip)
        self.selection_changed.emit()


def detection_summary(review):
    """Only report inference and reuse when confirmed by the review receipt."""
    stats = review.get("stats") or {}
    model = stats.get("film_dust") or {}
    kinds = stats.get("detection_types") or ()
    direction = model.get("polarity") or next(iter(stats.get("polarity") or ()), None)
    parts = [{"bright": "白色灰尘", "dark": "黑色灰尘"}.get(direction, "软件除尘")]
    if stats.get("learned_fibre_map"):
        parts.append("FibreNet")
    if model.get("status") == "predicted":
        parts.append("v8 已检测")
    elif model.get("status") == "cached":
        parts.append("v8 已复用")
    elif model.get("status") == "unavailable":
        parts.append("v8 不可用，已回退")
    elif {"dust", "fibers"}.intersection(kinds):
        parts.append("未报告 v8 状态")
    notes = []
    if model.get("input") == "complement-proxy":
        notes.append("已反相负片采用反色近似，请复核细小高光和纹理。")
    if "v8_dust" in stats:
        notes.append(f"v8 补充细尘 {stats['v8_dust']} 处。")
    return " · ".join(parts), "\n".join(notes)
