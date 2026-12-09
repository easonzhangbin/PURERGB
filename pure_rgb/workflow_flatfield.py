"""Optional source flat-field calibration in the staged desktop workflow."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import uuid

from .workflow_disclosure import DisclosureButton
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .flatfield import FILE_FILTER, FLATFIELD_STRENGTH_MAX, FLATFIELD_STRENGTH_MIN, RAW_EXTENSIONS
from .native import sha256
from .raw_import import file_identity
from .workflow_combo import WorkflowComboBox as QComboBox
from .motion_sliders import ScrubberControl


def _display_flatfield_name(name):
    text = str(name or "")
    stem, suffix = os.path.splitext(text)
    if len(stem) >= 32 and all(ch in "0123456789abcdefABCDEF" for ch in stem):
        return f"{stem[:8]}…{stem[-6:]}{suffix}"
    return text


def flatfield_support(photo):
    if not photo:
        return False, "先导入照片，再选择匹配的平场参考。"
    if photo["source_mode"] == "bw":
        return False, "黑白单张尚未接通此平场链；当前不启用。"
    if photo["base"].get("raw_import") == "standard-cfa-dng-v1":
        return False, "CFA DNG 尚未接通此平场链；RGB RW2 可用。"
    if photo["base"].get("raw_import") == "standard-mono-v1":
        return True, "单色 RGB 可使用带完整传感器画幅记录的平场增益 NPZ。"
    return True, "使用同机位、镜头、光圈与对焦状态的均匀白光参考；先移开底片。"


class FlatfieldUI:
    def restore_flatfield_defaults(self):
        """Read the previous import choice before a new photo is created."""
        path = getattr(self, "flatfield_defaults_path", None)
        if path is None:
            return
        setting = self.project.flatfield_default()
        if setting is None:
            try:
                setting = json.loads(path.read_text())
            except (OSError, ValueError):
                setting = None
        if setting is None:
            try:
                preferences = json.loads((path.parent / "preferences.json").read_text())
                for name in ("workspace", "last_task_workspace"):
                    prior = Path(preferences.get(name, "")) / "ui-workflow.json"
                    if not prior.is_file() or prior.resolve() == self.project.path.resolve():
                        continue
                    data = json.loads(prior.read_text())
                    setting = data.get("flatfield_default")
                    if setting is None:
                        for photo in reversed(data.get("photos", [])):
                            recipe = photo.get("drafts", {}).get(photo.get("engine"), photo.get("base", {}))
                            gain = photo.get("flatfield_input", recipe.get("flatfield"))
                            if gain:
                                entry = next((e for e in data.get("flatfield_library", [])
                                              if e.get("gain_path") == gain), {})
                                setting = dict(path=gain, enabled=True, strength=recipe.get("flatfield_strength", 1.0),
                                               name=entry.get("name") or Path(gain).name)
                                if "flatfield_color_strength" in recipe:
                                    setting["color_strength"] = recipe["flatfield_color_strength"]
                                break
                    if setting is not None:
                        break
            except (OSError, ValueError, TypeError):
                setting = None
        if not isinstance(setting, dict):
            return
        gain = setting.get("path")
        strength = setting.get("strength", 1.0)
        color_strength = setting.get("color_strength")
        if (
            not isinstance(gain, (str, type(None)))
            or isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or not FLATFIELD_STRENGTH_MIN <= strength <= FLATFIELD_STRENGTH_MAX
        ):
            return
        if color_strength is not None and (
            isinstance(color_strength, bool)
            or not isinstance(color_strength, (int, float))
            or not FLATFIELD_STRENGTH_MIN <= color_strength <= FLATFIELD_STRENGTH_MAX
        ):
            return
        self.project.data.setdefault("flatfield_default", deepcopy(setting))
        if gain and not Path(gain).is_file():
            return
        self.remember_flatfield_default(setting)

    def remember_flatfield_default(self, setting):
        """Keep a frozen gain available after switching or removing a project."""
        path = getattr(self, "flatfield_defaults_path", None)
        if path is None:
            return
        from .workspace import write_json

        saved = deepcopy(setting)
        gain = saved.get("path")
        if gain and saved.get("enabled"):
            source = Path(gain)
            digest = sha256(source)
            directory = path.parent / "flatfield-presets"
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / (digest + ".npz")
            if source.absolute() != target.absolute() and (not target.is_file() or sha256(target) != digest):
                temporary = directory / (uuid.uuid4().hex + ".npz")
                try:
                    shutil.copyfile(source, temporary)
                    if sha256(temporary) != digest:
                        raise ValueError("平场增益复制期间发生变化")
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
            saved["path"] = str(target)
        write_json(path, saved)

    def build_flatfield_tools(self, layout):
        self.restore_flatfield_defaults()
        self.flatfield_pending = {}
        self.flatfield_messages = {}
        self.flatfield_toggle = DisclosureButton("平场矫正（可选）")
        self.flatfield_toggle.setAccessibleName("平场矫正")
        layout.addWidget(self.flatfield_toggle)
        self.flatfield_tools = QWidget()
        column = QVBoxLayout(self.flatfield_tools)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)
        self.flatfield_source = QLabel("未启用平场")
        self.flatfield_source.setWordWrap(True)
        self.flatfield_source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        column.addWidget(self.flatfield_source)
        self.flatfield_choose = QPushButton("选择平场 RAW / 增益 NPZ…")
        self.flatfield_choose.clicked.connect(self.choose_flatfield)
        column.addWidget(self.flatfield_choose)
        self.flatfield_library_choice = QComboBox()
        self.flatfield_library_choice.setAccessibleName("已保存平场")
        self.flatfield_library_choice.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.flatfield_library_choice.setMinimumContentsLength(10)
        self._flatfield_library_syncing = False
        self.flatfield_library_choice.currentIndexChanged.connect(self.flatfield_library_changed)
        column.addWidget(self.flatfield_library_choice)
        library_row = QHBoxLayout()
        self.flatfield_use = QPushButton("从库中选用")
        self.flatfield_use.clicked.connect(self.use_library_flatfield)
        library_row.addWidget(self.flatfield_use)
        self.flatfield_remove = QPushButton("从库中移除")
        self.flatfield_remove.clicked.connect(self.remove_library_flatfield)
        library_row.addWidget(self.flatfield_remove)
        column.addLayout(library_row)
        self.flatfield_strength = ScrubberControl("平场亮度强度（%）", 0, 400, 1, 100)
        self.flatfield_strength.label.setToolTip(
            "0 为旁路，100 为 NegPy 标准校正，最高 400 为四倍曝光档位暗角补偿"
        )
        self.flatfield_strength.slider.setToolTip(
            "0 为旁路，100 为 NegPy 标准校正，最高 400 为四倍曝光档位暗角补偿；调整后自动实时刷新。"
        )
        self.flatfield_strength.valueChanged.connect(self.flatfield_strength_changed)
        self.flatfield_strength.slider.sliderReleased.connect(self._flatfield_slider_released)
        column.addWidget(self.flatfield_strength)
        self.flatfield_color_strength = ScrubberControl("平场色彩强度（%）", 0, 400, 1, 100)
        self.flatfield_color_strength.label.setToolTip(
            "独立控制边缘色偏均匀度校正（0–400%）；强力去暗角时可保持 100% 或更低，避免放大边缘偏色"
        )
        self.flatfield_color_strength.slider.setToolTip(
            "独立控制边缘色偏均匀度校正（0–400%）；调整后自动实时刷新。"
        )
        self.flatfield_color_strength.valueChanged.connect(self.flatfield_strength_changed)
        self.flatfield_color_strength.slider.sliderReleased.connect(self._flatfield_slider_released)
        column.addWidget(self.flatfield_color_strength)
        self.flatfield_edge_h = ScrubberControl("平场左右补强（%）", 0, 300, 1, 0)
        self.flatfield_edge_h.label.setToolTip(
            "独立加强左右两侧边缘暗角补偿（0–300%），不影响中心与上下边缘；专治左右片夹阴影"
        )
        self.flatfield_edge_h.slider.setToolTip(
            "独立加强左右边缘暗角补偿；调整后自动实时刷新。"
        )
        self.flatfield_edge_h.valueChanged.connect(self.flatfield_strength_changed)
        self.flatfield_edge_h.slider.sliderReleased.connect(self._flatfield_slider_released)
        column.addWidget(self.flatfield_edge_h)
        self.flatfield_edge_v = ScrubberControl("平场上下补强（%）", 0, 300, 1, 0)
        self.flatfield_edge_v.label.setToolTip(
            "独立加强上下两侧齿孔边暗角补偿（0–300%），不影响中心与左右边缘"
        )
        self.flatfield_edge_v.slider.setToolTip(
            "独立加强上下边缘暗角补偿；调整后自动实时刷新。"
        )
        self.flatfield_edge_v.valueChanged.connect(self.flatfield_strength_changed)
        self.flatfield_edge_v.slider.sliderReleased.connect(self._flatfield_slider_released)
        column.addWidget(self.flatfield_edge_v)
        self.flatfield_border_flatten = ScrubberControl("片基残差拉平（%）", 0, 100, 1, 0)
        self.flatfield_border_flatten.label.setToolTip(
            "自动跳过片夹与齿孔、等权采样上下左右四边未曝光片基并拟合二维平滑残差曲面，将整圈片基拉平至统一纯黑水平（中心曝光不变）"
        )
        self.flatfield_border_flatten.slider.setToolTip(
            "自动等权采样上下左右四边片基并拟合平滑残差曲面，压实边缘发灰；调整后自动实时刷新。"
        )
        self.flatfield_border_flatten.valueChanged.connect(self.flatfield_strength_changed)
        self.flatfield_border_flatten.slider.sliderReleased.connect(self._flatfield_slider_released)
        column.addWidget(self.flatfield_border_flatten)
        self._flatfield_strength_syncing = False
        self._flatfield_strength_photo = None
        self._flatfield_strength_value = 1.0
        self._flatfield_color_strength_value = 1.0
        self._flatfield_edge_h_value = 0.0
        self._flatfield_edge_v_value = 0.0
        self._flatfield_border_flatten_value = 0.0
        self._flatfield_commit_timer = QTimer(self)
        self._flatfield_commit_timer.setSingleShot(True)
        self._flatfield_commit_timer.setInterval(400)
        self._flatfield_commit_timer.timeout.connect(self._commit_flatfield_live)
        from .workflow_flatfield_preview import FlatfieldLivePreview

        self.flatfield_preview = FlatfieldLivePreview(self)
        self.flatfield_clear = QPushButton("移除平场")
        self.flatfield_clear.clicked.connect(self.clear_flatfield)
        column.addWidget(self.flatfield_clear)
        self.flatfield_apply = QPushButton("应用到整卷并重新处理")
        self.flatfield_apply.clicked.connect(self.apply_flatfield)
        column.addWidget(self.flatfield_apply)
        self.flatfield_status = QLabel()
        self.flatfield_status.setWordWrap(True)
        self.flatfield_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.flatfield_status.setObjectName("muted")
        column.addWidget(self.flatfield_status)
        self.flatfield_note = QLabel()
        self.flatfield_note.setWordWrap(True)
        self.flatfield_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.flatfield_note.setObjectName("muted")
        column.addWidget(self.flatfield_note)
        scope = QLabel("应用后整卷兼容照片及后续导入组共用此平场；更换机位、镜头或光圈后请重新核对参考。")
        scope.setWordWrap(True)
        scope.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scope.setObjectName("muted")
        column.addWidget(scope)
        layout.addWidget(self.flatfield_tools)
        self.flatfield_tools.hide()
        self.flatfield_toggle.toggled.connect(self.flatfield_tools.setVisible)

    def open_flatfield_tools(self):
        if self.tasks.busy:
            return
        self.set_stage(0)
        self.flatfield_toggle.setChecked(True)
        self.pages.widget(0).ensureWidgetVisible(self.flatfield_tools)

    def sync_flatfield_controls(self):
        if not hasattr(self, "flatfield_tools"):
            return
        photo = self.current_photo()
        supported, note = flatfield_support(photo)
        self.flatfield_note.setText(note)
        pending = self.flatfield_pending.get(photo["id"]) if photo else None
        recipe = self.project.recipe() if photo else {}
        setting = self.project.flatfield_default()
        current = recipe.get("flatfield") if photo else None
        current_strength = float(recipe.get("flatfield_strength", 1.0)) if current else 1.0
        current_color_strength = (
            float(recipe.get("flatfield_color_strength", current_strength)) if current else 1.0
        )
        current_edge_h = float(recipe.get("flatfield_edge_h", 0.0)) if current else 0.0
        current_edge_v = float(recipe.get("flatfield_edge_v", 0.0)) if current else 0.0
        current_border_flatten = float(recipe.get("flatfield_border_flatten", 0.0)) if current else 0.0
        selected = pending.get("path") if pending is not None else current
        library = getattr(self.project, "data", {}).get("flatfield_library") or []
        entries = []
        for entry in library:
            make, model = entry.get("camera") or [None, None]
            label = " · ".join(
                str(part) for part in (entry.get("name"), make, model) if part
            )
            entries.append((label, entry))
        current_entry = self.flatfield_library_choice.currentData()
        photo_changed = bool(photo and self._flatfield_strength_photo != photo["id"])
        self._flatfield_library_syncing = True
        try:
            self.flatfield_library_choice.syncItems(entries or [("暂无平场配置", None)])
            target_index = -1
            if (photo_changed or current_entry is None) and selected:
                for idx, (_, entry) in enumerate(entries):
                    if entry and entry.get("gain_path") == selected:
                        target_index = idx
                        break
            if target_index < 0 and current_entry is not None:
                target_index = self.flatfield_library_choice.findData(current_entry)
            if target_index >= 0:
                self.flatfield_library_choice.setCurrentIndex(target_index)
        finally:
            self._flatfield_library_syncing = False
        has_library = bool(library)
        self.flatfield_library_choice.setEnabled(
            bool(has_library and supported and not self.tasks.busy)
        )
        self.flatfield_use.setEnabled(
            bool(has_library and supported and not self.tasks.busy)
        )
        self.flatfield_remove.setEnabled(bool(has_library and not self.tasks.busy))
        if (
            photo
            and (
                self._flatfield_strength_photo != photo["id"]
                or self._flatfield_strength_value != current_strength
                or self._flatfield_color_strength_value != current_color_strength
                or self._flatfield_edge_h_value != current_edge_h
                or self._flatfield_edge_v_value != current_edge_v
                or self._flatfield_border_flatten_value != current_border_flatten
            )
        ) or (
            photo is None
            and (
                self._flatfield_strength_value != 1.0
                or self._flatfield_color_strength_value != 1.0
                or self._flatfield_edge_h_value != 0.0
                or self._flatfield_edge_v_value != 0.0
                or self._flatfield_border_flatten_value != 0.0
            )
        ):
            self._flatfield_strength_photo = photo["id"] if photo else None
            self._flatfield_strength_value = current_strength
            self._flatfield_color_strength_value = current_color_strength
            self._flatfield_edge_h_value = current_edge_h
            self._flatfield_edge_v_value = current_edge_v
            self._flatfield_border_flatten_value = current_border_flatten
            self._flatfield_strength_syncing = True
            try:
                self.flatfield_strength.setValue(round(current_strength * 100))
                self.flatfield_color_strength.setValue(round(current_color_strength * 100))
                self.flatfield_edge_h.setValue(round(current_edge_h * 100))
                self.flatfield_edge_v.setValue(round(current_edge_v * 100))
                self.flatfield_border_flatten.setValue(round(current_border_flatten * 100))
            finally:
                self._flatfield_strength_syncing = False
        slider_strength = self.flatfield_strength.value() / 100.0
        slider_color_strength = self.flatfield_color_strength.value() / 100.0
        slider_edge_h = self.flatfield_edge_h.value() / 100.0
        slider_edge_v = self.flatfield_edge_v.value() / 100.0
        slider_border_flatten = self.flatfield_border_flatten.value() / 100.0
        strength_pending = bool(
            selected
            and (
                slider_strength != current_strength
                or slider_color_strength != current_color_strength
                or slider_edge_h != current_edge_h
                or slider_edge_v != current_edge_v
                or slider_border_flatten != current_border_flatten
            )
        )
        self.flatfield_strength.setEnabled(bool(supported and selected and not self.tasks.busy))
        self.flatfield_color_strength.setEnabled(bool(supported and selected and not self.tasks.busy))
        self.flatfield_edge_h.setEnabled(bool(supported and selected and not self.tasks.busy))
        self.flatfield_edge_v.setEnabled(bool(supported and selected and not self.tasks.busy))
        self.flatfield_border_flatten.setEnabled(bool(supported and selected and not self.tasks.busy))
        self.flatfield_choose.setEnabled(supported and not self.tasks.busy)
        self.flatfield_clear.setEnabled(bool(supported and not self.tasks.busy and
                                            (current or pending and pending.get("path")
                                             or setting and setting.get("enabled"))))
        self.flatfield_apply.setEnabled(bool(supported and not self.tasks.busy and
                                             (pending is not None or strength_pending)))
        if pending is not None:
            path = pending.get("path")
            self.flatfield_source.setText(
                "待应用：" + (_display_flatfield_name(Path(path).name) if path else "移除当前平场")
            )
            self.flatfield_source.setToolTip(path or "")
        else:
            if current:
                strength_text = (
                    f"{current_strength:.0%}"
                    if current_color_strength == current_strength
                    else f"亮度 {current_strength:.0%} / 色彩 {current_color_strength:.0%}"
                )
                self.flatfield_source.setText(
                    f"当前平场：{_display_flatfield_name(self.project.flatfield_name(current))} · {strength_text}"
                )
            else:
                self.flatfield_source.setText("未启用平场。请选择或从库中选用参考。")
            self.flatfield_source.setToolTip(current or "")
            if photo is None and setting and setting.get("enabled"):
                name = _display_flatfield_name(setting.get("name") or Path(setting["path"]).name)
                def_s = float(setting.get("strength", 1.0))
                def_c = float(setting.get("color_strength", def_s))
                def_text = f"{def_s:.0%}" if def_c == def_s else f"亮度 {def_s:.0%} / 色彩 {def_c:.0%}"
                self.flatfield_source.setText(f"后续导入平场：{name} · {def_text}")
                self.flatfield_source.setToolTip(setting["path"])
        self.flatfield_apply.setText(
            ("移除整卷平场并重新处理" if pending is not None and not pending.get("path")
             else "应用到整卷并重新处理") if photo and photo["initial_job"] else "用于整卷及后续导入"
        )
        status = self.flatfield_messages.get(photo["id"], "") if photo else ""
        if photo and photo.get("flatfield_inheritance_warning"):
            status += "\n" + photo["flatfield_inheritance_warning"]
        elif setting:
            def_s = float(setting.get("strength", 1.0))
            def_c = float(setting.get("color_strength", def_s))
            if setting.get("enabled") and not Path(setting.get("path", "")).is_file():
                status += "\n默认平场文件已不存在，请重新选择参考。"
            elif photo and (
                current != setting.get("path")
                or current_strength != def_s
                or current_color_strength != def_c
            ):
                status += "\n此照片的平场与卷默认不同；后续新组仍继承卷默认。"
            elif not status:
                status = "整卷及后续新组沿用此平场。" if setting.get("enabled") else "整卷平场已关闭，后续新组沿用关闭状态。"
        self.flatfield_status.setText(status.strip())

    def choose_flatfield(self):
        if self.tasks.busy or not flatfield_support(self.current_photo())[0]:
            return
        mono = self.current_photo()["base"].get("raw_import") == "standard-mono-v1"
        title = "选择平场增益 NPZ" if mono else "选择单张白光平场 RAW 或增益 NPZ"
        file_filter = "增益 NPZ (*.npz *.NPZ)" if mono else FILE_FILTER
        path, _ = QFileDialog.getOpenFileName(self, title, "", file_filter)
        if path:
            self.import_flatfield(path)

    def import_flatfield(self, path):
        photo = self.current_photo()
        supported, note = flatfield_support(photo)
        if not supported or self.tasks.busy:
            self.error(note if not supported else "请先完成当前处理。")
            return
        if not self.flush_advanced():
            self.status_message("请先修正左侧参数组合。")
            return
        try:
            path = Path(path).resolve(strict=True)
            if photo["base"].get("raw_import") == "standard-mono-v1" and path.suffix.lower() != ".npz":
                raise ValueError("单色 RGB 需要带传感器画幅记录的增益 NPZ。")
            if path.suffix.lower() not in (*RAW_EXTENSIONS, ".npz"):
                raise ValueError("请选择平场 RAW 或增益 NPZ。")
            request = dict(action="flatfield_import", photo=photo["id"],
                calibration=dict(path=str(path), file_identity=file_identity(path)), freeze_gain=True,
                directory=str(self.project.workspace.root / "calibrations" / uuid.uuid4().hex),
                targets=deepcopy(photo["base"]["raw"]))
            self.stop_preview()
            self.flatfield_messages[photo["id"]] = "正在读取参考并检查平场增益，原配置保留。"
            self.tasks.start(request)
            self.sync_controls()
        except Exception as error:
            self.error(error)

    def flatfield_imported(self, request, result):
        identifier = request["photo"]
        report = result["calibration"]
        photo = self.project.photo(identifier)
        capture = (report.get("provenance") or {}).get("capture", {})
        if photo["base"].get("raw_import") in ("standard-crop-v1", "standard-mono-v1") and not capture.get("sensor_shape"):
            raise ValueError("增益配置缺少完整传感器尺寸，不能对标准裁切源定位。请选择平场 RAW 重新生成。")
        self.flatfield_pending[identifier] = dict(path=report["gain_path"], report=deepcopy(report))
        self.project.register_flatfield(report)
        warnings = report.get("compatibility", {}).get("warnings", [])
        self.flatfield_messages[identifier] = "平场参考已加载，正在自动实时刷新。" + (
            "\n" + "\n".join(warnings) if warnings else ""
        )
        self.status_message("平场参考已加载，正在自动实时刷新。")
        self._schedule_flatfield_live_preview()
        self._schedule_flatfield_commit(400)

    def clear_flatfield(self):
        photo = self.current_photo()
        if not photo or self.tasks.busy:
            return
        self.flatfield_pending[photo["id"]] = dict(path=None)
        self.flatfield_messages[photo["id"]] = "正在移除平场并自动刷新…"
        self.sync_controls()
        self._schedule_flatfield_live_preview()
        self._schedule_flatfield_commit(400)

    def flatfield_library_changed(self, _index=None):
        if getattr(self, "_flatfield_library_syncing", False) or getattr(self, "loading", False):
            return
        photo = self.current_photo()
        if not photo or self.tasks.busy or not flatfield_support(photo)[0]:
            return
        if photo["base"].get("raw_import") == "standard-mono-v1":
            return
        entry = self.flatfield_library_choice.currentData()
        if not entry or not entry.get("gain_path"):
            return
        self._select_library_flatfield_entry(photo, entry)

    def _select_library_flatfield_entry(self, photo, entry):
        target = str(entry["gain_path"])
        current = self.project.recipe().get("flatfield")
        if target == current:
            self.flatfield_pending.pop(photo["id"], None)
            self.flatfield_messages[photo["id"]] = "已切回当前平场配置。"
        else:
            self.flatfield_pending[photo["id"]] = dict(path=target)
            self.flatfield_messages[photo["id"]] = "平场实时预览中…"
        self.sync_flatfield_controls()
        self._schedule_flatfield_live_preview()
        if target != current:
            self._schedule_flatfield_commit(400)

    def use_library_flatfield(self):
        photo = self.current_photo()
        if not photo or self.tasks.busy or not flatfield_support(photo)[0]:
            return
        entry = self.flatfield_library_choice.currentData()
        if not entry or not entry.get("gain_path"):
            return
        if photo["base"].get("raw_import") == "standard-mono-v1":
            self.import_flatfield(str(entry["gain_path"]))
            return
        self._select_library_flatfield_entry(photo, entry)

    def remove_library_flatfield(self):
        if self.tasks.busy:
            return
        entry = self.flatfield_library_choice.currentData()
        if not entry:
            return
        if self.project.remove_flatfield_entry(entry.get("id")):
            self.status_message("已从平场库移除该项；正在使用中的平场文件不受影响。")
            self.sync_controls()

    def _has_pending_flatfield_preview(self):
        if not hasattr(self, "flatfield_strength"):
            return False
        photo = self.current_photo()
        if not photo or self.tasks.busy:
            return False
        pending = self.flatfield_pending.get(photo["id"])
        if pending is not None:
            return True
        recipe = self.project.recipe()
        current = recipe.get("flatfield")
        if not current:
            return False
        current_s = float(recipe.get("flatfield_strength", 1.0))
        current_c = float(recipe.get("flatfield_color_strength", current_s))
        current_eh = float(recipe.get("flatfield_edge_h", 0.0))
        current_ev = float(recipe.get("flatfield_edge_v", 0.0))
        current_b = float(recipe.get("flatfield_border_flatten", 0.0))
        strength = self.flatfield_strength.value() / 100.0
        color_strength = self.flatfield_color_strength.value() / 100.0
        edge_h = self.flatfield_edge_h.value() / 100.0
        edge_v = self.flatfield_edge_v.value() / 100.0
        border_flatten = self.flatfield_border_flatten.value() / 100.0
        return (
            strength != current_s
            or color_strength != current_c
            or edge_h != current_eh
            or edge_v != current_ev
            or border_flatten != current_b
        )

    def _schedule_flatfield_live_preview(self):
        preview = getattr(self, "flatfield_preview", None)
        if preview is None:
            return
        photo = self.current_photo()
        if not photo or self.tasks.busy:
            preview.cancel()
            return
        recipe = self.project.recipe()
        pending = self.flatfield_pending.get(photo["id"])
        current = recipe.get("flatfield")
        current_s = float(recipe.get("flatfield_strength", 1.0)) if current else 1.0
        current_c = float(recipe.get("flatfield_color_strength", current_s)) if current else 1.0
        current_eh = float(recipe.get("flatfield_edge_h", 0.0)) if current else 0.0
        current_ev = float(recipe.get("flatfield_edge_v", 0.0)) if current else 0.0
        current_b = float(recipe.get("flatfield_border_flatten", 0.0)) if current else 0.0
        target_path = pending.get("path") if pending is not None else current
        strength = self.flatfield_strength.value() / 100.0
        color_strength = self.flatfield_color_strength.value() / 100.0
        edge_h = self.flatfield_edge_h.value() / 100.0
        edge_v = self.flatfield_edge_v.value() / 100.0
        border_flatten = self.flatfield_border_flatten.value() / 100.0
        if (
            pending is None
            and target_path == current
            and strength == current_s
            and color_strength == current_c
            and edge_h == current_eh
            and edge_v == current_ev
            and border_flatten == current_b
        ):
            preview.cancel()
            canvas = getattr(self, "canvas", None)
            if canvas is not None:
                canvas.set_interactive_image(None)
            shown = getattr(self, "shown_context", None) or {}
            desired = self.preview_context() if hasattr(self, "preview_context") else None
            matches = bool(
                canvas is not None
                and canvas.current is not None
                and desired
                and shown.get("photo") == desired.get("photo")
                and shown.get("engine") == desired.get("engine")
                and shown.get("recipe_sha256") == desired.get("recipe_sha256")
                and shown.get("repair_plan_sha256") == desired.get("repair_plan_sha256")
            )
            live = getattr(self, "live", None)
            live_busy = bool(live is not None and (live.active or live.pending))
            if matches:
                timer = getattr(self, "preview_timer", None)
                if timer is not None and timer.isActive() and not live_busy:
                    timer.stop()
                if not live_busy and hasattr(self, "show_preview_notice"):
                    self.show_preview_notice(None)
            elif hasattr(self, "schedule_preview") and not live_busy:
                self.schedule_preview()
            return
        preview.schedule(
            photo,
            recipe,
            target_path=target_path,
            strength=strength,
            color_strength=color_strength,
            edge_h=edge_h,
            edge_v=edge_v,
            border_flatten=border_flatten,
            high_res=False,
        )

    def _schedule_flatfield_hd_preview(self):
        """Render a crisp ~1600px HD flat-field preview without blocking the UI."""
        preview = getattr(self, "flatfield_preview", None)
        if preview is None:
            return False
        photo = self.current_photo()
        if not photo or not photo.get("initial_job") or self.tasks.busy:
            return False
        recipe = self.project.recipe()
        pending = self.flatfield_pending.get(photo["id"])
        current = recipe.get("flatfield")
        target_path = pending.get("path") if pending is not None else current
        if hasattr(self, "flatfield_strength"):
            strength = self.flatfield_strength.value() / 100.0
            color_strength = self.flatfield_color_strength.value() / 100.0
            edge_h = self.flatfield_edge_h.value() / 100.0
            edge_v = self.flatfield_edge_v.value() / 100.0
            border_flatten = self.flatfield_border_flatten.value() / 100.0
        else:
            strength = float(recipe.get("flatfield_strength", 1.0)) if target_path else 1.0
            color_strength = float(recipe.get("flatfield_color_strength", strength)) if target_path else 1.0
            edge_h = float(recipe.get("flatfield_edge_h", 0.0)) if target_path else 0.0
            edge_v = float(recipe.get("flatfield_edge_v", 0.0)) if target_path else 0.0
            border_flatten = float(recipe.get("flatfield_border_flatten", 0.0)) if target_path else 0.0
        return preview.schedule(
            photo,
            recipe,
            target_path=target_path,
            strength=strength,
            color_strength=color_strength,
            edge_h=edge_h,
            edge_v=edge_v,
            border_flatten=border_flatten,
            high_res=True,
        )

    def _schedule_flatfield_commit(self, delay_ms=400):
        timer = getattr(self, "_flatfield_commit_timer", None)
        if timer is not None:
            timer.start(delay_ms)

    def _flatfield_slider_released(self):
        if self._has_pending_flatfield_preview():
            self._schedule_flatfield_commit(400)

    def _any_flatfield_slider_down(self):
        return (
            self.flatfield_strength.slider.isSliderDown()
            or self.flatfield_color_strength.slider.isSliderDown()
            or self.flatfield_edge_h.slider.isSliderDown()
            or self.flatfield_edge_v.slider.isSliderDown()
            or self.flatfield_border_flatten.slider.isSliderDown()
        )

    def _commit_flatfield_live(self, *, trigger_render=False):
        if getattr(self, "closing", False) or self.tasks.busy:
            return
        photo = self.current_photo()
        if not photo:
            return
        if self._any_flatfield_slider_down():
            self._schedule_flatfield_commit(300)
            return
        if not self.flush_advanced():
            return
        pending = self.flatfield_pending.get(photo["id"])
        strength = self.flatfield_strength.value() / 100.0
        color_strength = self.flatfield_color_strength.value() / 100.0
        edge_h = self.flatfield_edge_h.value() / 100.0
        edge_v = self.flatfield_edge_v.value() / 100.0
        border_flatten = self.flatfield_border_flatten.value() / 100.0
        recipe = self.project.recipe()
        current = recipe.get("flatfield")
        current_strength = float(recipe.get("flatfield_strength", 1.0)) if current else 1.0
        current_color_strength = (
            float(recipe.get("flatfield_color_strength", current_strength)) if current else 1.0
        )
        current_edge_h = float(recipe.get("flatfield_edge_h", 0.0)) if current else 0.0
        current_edge_v = float(recipe.get("flatfield_edge_v", 0.0)) if current else 0.0
        current_border_flatten = float(recipe.get("flatfield_border_flatten", 0.0)) if current else 0.0
        if pending is None and (
            not current
            or (
                strength == current_strength
                and color_strength == current_color_strength
                and edge_h == current_edge_h
                and edge_v == current_edge_v
                and border_flatten == current_border_flatten
            )
        ):
            return
        try:
            if pending is not None:
                path = pending["path"]
                self.project.apply_flatfield_default(
                    path,
                    strength=strength if path else 1.0,
                    color_strength=color_strength if path else None,
                    edge_h=edge_h if path else 0.0,
                    edge_v=edge_v if path else 0.0,
                    border_flatten=border_flatten if path else 0.0,
                )
                self.flatfield_pending.pop(photo["id"], None)
            else:
                self.project.apply_flatfield_default(
                    current,
                    strength=strength,
                    color_strength=color_strength,
                    edge_h=edge_h,
                    edge_v=edge_v,
                    border_flatten=border_flatten,
                )
            self.remember_flatfield_default(self.project.flatfield_default())
            has_source = bool(photo["initial_job"] and self.project.source_job(photo) is not None)
            self.flatfield_messages[photo["id"]] = (
                "平场参数已自动保存，正在刷新预览…"
                if has_source
                else "平场参数已自动保存（高清预览中；切换下一步或导出时生成完整来源）。"
                if photo["initial_job"]
                else "平场已自动同步到整卷，核对并导入时生效。"
            )
            self.crop_locator_cache = None
            self.snapshot_store.clear()
            self.sync_controls()
            self.refresh_photos()
            if photo["initial_job"]:
                if has_source and hasattr(self, "schedule_preview"):
                    self.schedule_preview()
                elif trigger_render:
                    self.save_version()
                else:
                    self._schedule_flatfield_hd_preview()
        except Exception as error:
            self.error(error)

    def flatfield_strength_changed(self, value):
        if self._flatfield_strength_syncing:
            return
        photo = self.current_photo()
        if photo:
            self.flatfield_messages[photo["id"]] = "平场实时预览中…"
        self.sync_flatfield_controls()
        self._schedule_flatfield_live_preview()
        if not self._any_flatfield_slider_down():
            self._schedule_flatfield_commit(400)

    def apply_flatfield(self):
        timer = getattr(self, "_flatfield_commit_timer", None)
        if timer is not None:
            timer.stop()
        photo = self.current_photo()
        if not photo or self.tasks.busy:
            return
        if not self.flush_advanced():
            self.status_message("请先修正左侧参数组合。")
            return
        preview = getattr(self, "flatfield_preview", None)
        if preview is not None:
            preview.cancel()
        pending = self.flatfield_pending.get(photo["id"])
        strength = self.flatfield_strength.value() / 100.0
        color_strength = self.flatfield_color_strength.value() / 100.0
        edge_h = self.flatfield_edge_h.value() / 100.0
        edge_v = self.flatfield_edge_v.value() / 100.0
        border_flatten = self.flatfield_border_flatten.value() / 100.0
        recipe = self.project.recipe()
        current = recipe.get("flatfield")
        current_strength = float(recipe.get("flatfield_strength", 1.0)) if current else 1.0
        current_color_strength = (
            float(recipe.get("flatfield_color_strength", current_strength)) if current else 1.0
        )
        current_edge_h = float(recipe.get("flatfield_edge_h", 0.0)) if current else 0.0
        current_edge_v = float(recipe.get("flatfield_edge_v", 0.0)) if current else 0.0
        current_border_flatten = float(recipe.get("flatfield_border_flatten", 0.0)) if current else 0.0
        if pending is None and (
            not current
            or (
                strength == current_strength
                and color_strength == current_color_strength
                and edge_h == current_edge_h
                and edge_v == current_edge_v
                and border_flatten == current_border_flatten
            )
        ):
            return
        try:
            if pending is not None:
                path = pending["path"]
                self.project.apply_flatfield_default(
                    path,
                    strength=strength if path else 1.0,
                    color_strength=color_strength if path else None,
                    edge_h=edge_h if path else 0.0,
                    edge_v=edge_v if path else 0.0,
                    border_flatten=border_flatten if path else 0.0,
                )
                self.flatfield_pending.pop(photo["id"], None)
            else:
                self.project.apply_flatfield_default(
                    current,
                    strength=strength,
                    color_strength=color_strength,
                    edge_h=edge_h,
                    edge_v=edge_v,
                    border_flatten=border_flatten,
                )
            self.remember_flatfield_default(self.project.flatfield_default())
            self.flatfield_messages[photo["id"]] = "整卷兼容照片及后续新组已更新平场；需要时按新来源重新处理。"
            self.crop_locator_cache = None
            self.snapshot_store.clear()
            self.sync_controls()
            self.refresh_photos()
            if photo["initial_job"]:
                self.save_version()
            else:
                if hasattr(self, "canvas"):
                    self.canvas.set_interactive_image(None)
                self.status_message("平场已设置，核对并导入时生效。")
        except Exception as error:
            self.error(error)

    def flatfield_failed(self, request, message, cancelled):
        self.flatfield_messages[request["photo"]] = (
            "平场导入已取消；原配置保留。" if cancelled else "平场导入失败：" + str(message)
        )

    def flatfield_rendered(self, request, manifest):
        binding = self.project.data["jobs"][request["id"]]
        identifier = binding["photo"]
        if manifest.get("calibration"):
            calibration = manifest["calibration"]
            warnings = calibration.get("compatibility", {}).get("warnings", [])
            strength = calibration.get("strength", 1.0)
            color_strength = calibration.get("color_strength")
            if color_strength is None:
                color_strength = strength
            if strength == 0 and color_strength == 0:
                detail = "当前完整源按 0% 旁路平场。"
            elif color_strength == strength:
                detail = f"当前完整源已应用 {strength:.0%} 平场。测量和各色彩引擎共用此来源。"
            else:
                detail = (
                    f"当前完整源已应用 亮度 {strength:.0%} / 色彩 {color_strength:.0%} 平场。"
                    "测量和各色彩引擎共用此来源。"
                )
            self.flatfield_messages[identifier] = (
                detail + ("\n" + "\n".join(warnings) if warnings else "")
            )
        elif identifier in self.flatfield_messages:
            self.flatfield_messages[identifier] = "完整源已恢复为未应用平场的版本。"
