"""Staged desktop test entry, connected to the existing isolated RAW workflow."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
import uuid

from . import WORKSPACE_ROOT as ROOT
if __name__ == "__main__":
    os.environ.setdefault(
        "NEGPY_USER_DIR", str(ROOT / "outputs/workflow-ui-state/native")
    )
    from .workflow_application import prepare_application_identity

    prepare_application_identity()

from PyQt6.QtCore import QEvent, QItemSelectionModel, QLockFile, QPointF, QSize, Qt, QThreadPool, QTimer, pyqtSignal  # noqa: E402
from PyQt6.QtGui import QAction, QActionGroup, QColor, QIcon, QKeySequence, QPainter, QPen  # noqa: E402
from PyQt6.QtWidgets import (  # noqa: E402
    QApplication,
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListView,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .branding import application_icon  # noqa: E402
from .diagnostics import event as diagnostic_event, set_debug_logging, setup  # noqa: E402
from .live_preview import LivePreview  # noqa: E402
from .live_worker import EDITING_DOCUMENT_KEYS  # noqa: E402
from .native import sha256  # noqa: E402
from .native_headroom import (  # noqa: E402
    HEADROOM_CONTROL, HEADROOM_STRENGTH, headroom_selected, native_headroom_active,
    native_headroom_strength, native_headroom_supported, native_tonal_evs, native_tonal_supported,
)
from .positive_post import HUE_SPEC, TEMPERATURE_SPEC  # noqa: E402
from .professional_controls import NATIVE_SPECS, PRINT_EXPOSURE_SPEC, auto_sharpen_enabled  # noqa: E402
from .preview_ui import Canvas, Work, display_image, prepare_plugins  # noqa: E402
from .tasks import Tasks  # noqa: E402
from .workflow_glass import (  # noqa: E402
    GlassMenu,
    GlassMessageBox,
    WORKSPACE_GAP, WORKSPACE_INSET, apply_solid_window_chrome, attach_glass,
    detach_glass, install_glass_surfaces, prepare_glass, set_obsidian_enabled, stylesheet,
)
from .workflow_border_beam import WorkflowBorderBeam  # noqa: E402
from .workflow_progress import WorkflowProgressBar  # noqa: E402
from .workflow_notices import NoticeLabel, center_notice_text  # noqa: E402
from .workflow_selection import SelectionView  # noqa: E402
from .measurement_method import uses_native_endpoints
from .workflow_ui_model import (  # noqa: E402
    ENGINES,
    RESULT_MODES,
    STAGES,
    LIGHT_TABLE_STAGE,
    VISIBLE_STAGE_INDICES,
    VISIBLE_STAGE_LABELS,
    canonical_stage,
    stage_presentation,
    experimental_repair_block_reason,
    WorkflowProject,
    metering_document,
    meter_space,
    set_meter_space,
    smart_meter_document,
    nikon_controls,
    shape_bounds,
    spatial_document,
    fit_manual_highlight_reference,
)
from .workspace import source_recipe_identity, write_json  # noqa: E402
from .workflow_advanced import advanced_groups  # noqa: E402
from .workflow_advanced_ui import AdvancedPanel  # noqa: E402
from .workflow_disclosure import DisclosureButton  # noqa: E402
from .workflow_scroll import WorkflowScrollArea  # noqa: E402
from .motion_sliders import ScrubberControl  # noqa: E402
from .workflow_branding import create_splash, header_logo  # noqa: E402
from .workflow_materials import attach_materials  # noqa: E402
from .workflow_canvas import RoundedPreviewStack  # noqa: E402
from .workflow_attention import AttentionButton  # noqa: E402
from .workflow_history_ui import EditHistoryUI, PreviewToolbar  # noqa: E402
from .workflow_flatfield import FlatfieldUI  # noqa: E402
from .workflow_combo import WorkflowComboBox as QComboBox  # noqa: E402
from .workflow_color_modes import ColorModes, commit_color  # noqa: E402
from .release import APP_VERSION, is_stable_package, version_description  # noqa: E402
from .workflow_display import DisplayTracker  # noqa: E402
from .workflow_performance import (  # noqa: E402
    load_performance_settings, save_performance_settings, resolve_performance,
    GIB, hardware_info, process_rss_bytes, should_release_preview, system_memory_pressure,
)


RGB_LIGHT_BALANCE_ENABLED = True
APPEARANCES = {"system": "跟随系统"}
if not is_stable_package():
    APPEARANCES["obsidian"] = "曜石黑"
APPEARANCE_PATH = Path("outputs/workflow-ui-state/appearance.json")
_NATIVE_RENDER_UPDATE_LABELS = {"highlight": "高光", "print_exposure": "印相曝光", "tonal_exposure": "三区明度",
                                "positive_curve": "正像亮度曲线"}
_TONE_REPAIR_PENDING = "拖动预览 · 松手后应用已确认除尘"
_TONE_REPAIR_SETTLING = "预览精化中 · 应用已确认除尘"


def _retryable_task(request):
    action = request.get("action")
    return (action in ("render", "probe", "geometry_prepare", "flatfield_import")
            or (action == "export_batch" and request.get("retry_partial_export") is True))


def _base_frame_in_flight(live, token):
    # A warm-up never delivers a frame, so it cannot trigger the usual
    # post-display retry of a viewport request.
    return any(packet and packet.get("token") == token
               and not packet.get("warm_source") and "viewport" not in packet
               for packet in (live.active, live.pending))


def native_fit_preview_edge(performance):
    if sys.platform != "darwin" or os.uname().machine != "arm64" or performance["backend"] == "cpu":
        return None
    memory = hardware_info().get("total_memory_bytes") or 0
    if memory >= (16 if performance["mode"] == "high" else 32) * GIB:
        return 1500
    return None


def _saved_appearance(path):
    try:
        appearance = json.loads(path.read_text())
    except (OSError, ValueError):
        return "system"
    return appearance if isinstance(appearance, str) and appearance in APPEARANCES else "system"


def text(value, muted=False):
    widget = QLabel(value)
    widget.setWordWrap(True)
    if muted:
        widget.setObjectName("muted")
    return widget


def button(value, action, primary=False):
    widget = QPushButton(value)
    widget.clicked.connect(action)
    if primary:
        widget.setObjectName("primary")
    return widget


def saved_display_source_step(record):
    """Exact fit grid for a full saved image; absent shapes keep old behavior."""
    shape = record.get("shape")
    if (isinstance(shape, (list, tuple)) and len(shape) == 3
            and all(type(value) is int and value > 0 for value in shape)
            and shape[2] == 3):
        return max(1, (max(shape[:2]) + 2047) // 2048)
    return None


class StraightenLineOverlay(QWidget):
    """画线拉直的直线浮层：真正的线段，而非 macOS 会画成矩形的选框。

    对鼠标事件透明；拖动由画布的 eventFilter 接管并驱动 set_line。
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.start = QPointF()
        self.end = QPointF()
        self._visible_line = False
        self.setGeometry(parent.rect())

    def set_line(self, start, end):
        self.start, self.end = start, end
        self._visible_line = True
        self.update()

    def clear_line(self):
        self._visible_line = False
        self.update()

    def paintEvent(self, event):
        if not self._visible_line:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor("#F0A055"), 2)
        painter.setPen(pen)
        painter.drawLine(self.start, self.end)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#F2EDE4"))
        for point in (self.start, self.end):
            painter.drawEllipse(point, 3.5, 3.5)


class WorkflowWindow(FlatfieldUI, EditHistoryUI, QMainWindow):
    job_saved = pyqtSignal(str)
    image_presented = pyqtSignal()

    def event(self, event):
        from .workflow_materials import material_frame_event

        return material_frame_event(self, event, super().event)

    def __init__(self, directory, *, srgb=False, import_settings_path=None):
        super().__init__()
        # A Qt event filter can outlive Python attributes briefly during GC.
        # Enable it only after build(), and disable before detaching filters.
        self._event_filters_active = False
        setup("workflow-ui")
        directory = Path(directory).resolve()
        create = not (directory / "workspace.json").exists()
        if create:
            # The new workspace reserves its directory via an exclusive mkdir.
            self.project = WorkflowProject(directory, create=True)
        self.lock = QLockFile(str(directory / ".ui.lock"))
        if not self.lock.tryLock(0):
            raise ValueError("此项目已在另一个窗口打开")
        if not create:
            try:
                # Loading a workspace can mark unfinished jobs interrupted.
                self.project = WorkflowProject(directory)
            except BaseException:
                self.lock.unlock()
                raise
        self.flatfield_defaults_path = Path(import_settings_path) if import_settings_path is not None else None
        self.closing = self.loading = False
        self.last_error = None
        self.token = 0
        self.display_serial = 0
        self.display_revision = 0
        self.base_display_pending = None
        self._displaying_fit = None
        self.shown_context = None
        self.preview_contexts = {}
        self.preview_reusable = False
        self._tone_drag = None
        self._tone_stroke = 0
        self._last_tone_paint_token = -1
        self._tone_releasing = False
        self._tone_needs_settle = False
        self._tone_settle_generation = None
        self._tone_settle_full = False
        self._tone_release_token = None
        self._tone_sync_pending = False
        self._print_kelvin_anchor = None
        self._tone_display_work = None
        self._tone_display_pending = None
        self.tone_display_pool = QThreadPool(self)
        self.tone_display_pool.setMaxThreadCount(1)
        self.tone_display_pool.setExpiryTimeout(-1)
        from .workflow_capture_feedback import ColdCaptureFeedback

        self.capture_feedback = ColdCaptureFeedback(self)
        self.tone_visible_context = None
        self.detail_contexts = {}
        self.pending_probe = []
        self.geometry_role = None
        self.adjustment_clipboard = None
        self.meter_grid_hidden = False
        self.current_record = None
        self.pending_actual = False
        self.display_icc = None
        self.force_srgb = srgb
        self.display_target = None
        self.display_description = "sRGB 测试显示" if srgb else "正在识别当前屏幕…"
        if srgb:
            from .workflow_display import DisplayTarget, named_reference_profile

            self.display_icc = named_reference_profile("srgb")
            self.display_target = DisplayTarget(
                icc=self.display_icc, description=self.display_description, profile_name="sRGB",
                monitor_icc=None, monitor_description="使用指定的 sRGB 绘图空间",
                screen_name="测试窗口", screen_id=None, source="explicit-srgb", assumed=True,
            )
        self.proof_space = "off"
        self.display_preferences = ROOT / "outputs/workflow-ui-state/display.json"
        if self.display_preferences.exists():
            proof = json.loads(self.display_preferences.read_text()).get("proof", "off")
            if proof in {"off", "srgb", "display-p3", "adobe-rgb"}:
                self.proof_space = proof
        self.appearance_path = ROOT / APPEARANCE_PATH
        self.appearance = _saved_appearance(self.appearance_path)
        set_obsidian_enabled(self.appearance == "obsidian")
        self.performance_path = ROOT / "outputs/workflow-ui-state/performance.json"
        self.performance = load_performance_settings(self.performance_path)
        self.native_fit_edge = native_fit_preview_edge(self.performance)
        set_debug_logging(self.performance["debug_logging"])
        self._logged_preview_wait = None
        self.session_events = []
        self.settings_open = False
        self.last_activity = time.monotonic()
        from .workflow_preview_activity import PreviewActivity

        self.preview_activity = PreviewActivity(self)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.tasks = Tasks(self.project.workspace.root / "requests", self)
        self.tasks.performance = self.performance
        self.tasks.started.connect(self.task_started)
        self.tasks.done.connect(self.task_done)
        self.tasks.failed.connect(self.task_failed)
        self.tasks.progress.connect(self.task_progress)
        self._make_live()
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(220)
        self.preview_timer.timeout.connect(self.request_edited_preview)
        self.tone_preview_timer = QTimer(self)
        self.tone_preview_timer.setSingleShot(True)
        self.tone_preview_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.tone_preview_timer.setInterval(16)
        self.tone_preview_timer.timeout.connect(self.dispatch_tone_preview)
        self.tone_settle_timer = QTimer(self)
        self.tone_settle_timer.setSingleShot(True)
        self.tone_settle_timer.setInterval(300)
        self.tone_settle_timer.timeout.connect(self.dispatch_tone_preview)
        self.tone_control_sync_timer = QTimer(self)
        self.tone_control_sync_timer.setSingleShot(True)
        self.tone_control_sync_timer.timeout.connect(self._flush_tone_control_sync)
        self._tone_preview_generation = None
        self.import_preview_timer = QTimer(self)
        self.import_preview_timer.setSingleShot(True)
        self.import_preview_timer.setInterval(70)
        self.import_preview_timer.timeout.connect(self.request_import_preview)
        self._measurement_hint_photo = None
        self._measurement_hint_text = ""
        self._measurement_hint_timer = QTimer(self)
        self._measurement_hint_timer.setSingleShot(True)
        self._measurement_hint_timer.timeout.connect(self.clear_measurement_hint)
        self.import_attention_photo = None
        self.import_lens_context = None
        version_label = version_description()
        self.setWindowTitle("PURE RGB 正式版" if version_label == APP_VERSION
                            else f"PURE RGB 正式版 · {version_label}")
        self.setWindowIcon(application_icon())
        self.resize(1400, 920)
        # 侧栏控件（滑杆读数 + 复位按钮）在窄于此宽度时会被截断。
        self.setMinimumSize(1000, 700)
        self.setMinimumSize(1000, 650)
        prepare_glass(self)
        self.build()
        self.preview_activity.changed.connect(self.preview_activity_changed)
        self.setup_background_previews()
        from .workflow_thumbnails import PhotoThumbnailLoader

        self.photo_thumbnails = PhotoThumbnailLoader(self)
        from .workflow_import_queue import AutoImport

        self.auto_import = AutoImport(self)
        from .workflow_preview_snapshot import PreviewSnapshotStore

        self.snapshot_store = PreviewSnapshotStore(self.live.directory / "display-snapshots")
        from .workflow_retained_fit import RetainedFitStore

        self.retained_fits = RetainedFitStore(self.project.workspace.root / "preview-cache" / "fit-v1")
        self.glass_report = dict(mode="pending", attached=False)
        self._apply_glass_palette()
        QApplication.styleHints().colorSchemeChanged.connect(self._apply_glass_palette)
        if not self.force_srgb:
            self.display_tracker = DisplayTracker(self)
            self.display_tracker.changed.connect(self.display_target_changed)
            self.display_tracker.refresh()
        self.refresh_photos()
        self.set_stage(self.project.data.get("stage", 0))
        if self.project.data["current"]:
            self.select_photo(self.project.data["current"])
        QTimer.singleShot(0, self.install_glass)

    def _make_live(self):
        self.live = LivePreview(self)
        self.live.fit_transport = True
        self.live.performance = self.performance
        self.live.prewarm_gate = getattr(self, "prewarm_gate", None)
        self.live.ready.connect(self.live_ready)
        self.live.failed.connect(self.preview_failed)
        self.live.progress.connect(self.preview_progress)
        self.live.progress_detail.connect(self.preview_activity.progress)

    def preview_context(self, *, recipe=None, repair_plan=None):
        photo = self.current_photo()
        if not photo:
            return None
        import hashlib

        if recipe is None:
            recipe = self.project.recipe()
            repair_plan = self.project.repair_context(recipe=recipe)
        return dict(
            photo=photo["id"], engine=photo["engine"],
            recipe_sha256=hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest(),
            recipe=deepcopy(recipe),
            repair_plan_sha256=repair_plan["receipt_sha256"] if repair_plan else None,
            generation=self.token,
        )

    def refresh_display_snapshot(self):
        lease = self.snapshot_store.acquire()
        if lease is not None:
            photo = self.current_photo()
            context = lease.context
            if not photo or context.get("photo") != photo["id"]:
                lease.release()
                return False
            shown = self.shown_context or {}
            if (shown.get("generation", -1) > context.get("generation", -1)
                    and shown.get("visible_engine_binding")
                    and all(shown.get(key) == context.get(key) for key in (
                        "photo", "engine", "recipe_sha256", "repair_plan_sha256", "visible_engine_binding",
                    ))):
                context["generation"] = shown["generation"]
            self.load_records(
                lease.current, lease.reference, sample_step=lease.sample_step,
                context=context, display_only=True, lease=lease,
            )
            return True
        if self.current_record is not None and hasattr(self, "last_display_records"):
            current, reference, sample_step = self.last_display_records
            self.load_records(
                current, reference, sample_step=sample_step,
                context=self.shown_context, display_only=True,
            )
            return True
        return False

    def preview_progress(self, message):
        if self.engine_choice.active:
            return
        if self.preview_activity.active:
            return  # The generation-bound progress handler updates the same widgets.
        if not self.tasks.busy:
            self.status_message(message)
        if self.preview_overlay.isVisible():
            self.preview_overlay.setText(str(message))
            self.set_preview_updating(True)

    def preview_activity_changed(self, event):
        if self.closing:
            return
        active = event["active"]
        elapsed = event["elapsed_seconds"]
        message = event["message"]
        if active:
            message += f" · 已用 {elapsed:.1f} 秒"
            if event["since_progress_seconds"] >= 12:
                message += " · 等待本阶段完成"
                marker = (event["token"], event["stage"])
                if self._logged_preview_wait != marker:
                    self._logged_preview_wait = marker
                    details = dict(
                        token=event["token"], stage=event["stage"],
                        seconds=round(event["elapsed_seconds"], 2),
                        worker_pid=int(self.live.process.processId()) if self.live.process else None,
                        worker_active=bool(self.live.active), queued=bool(self.live.pending),
                        display_pending=bool(self.base_display_pending),
                    )
                    diagnostic_event("preview_waiting", **details)
                    self.session_events.append(dict(event="preview_waiting", **details))
            context = self.preview_contexts.get(event["token"], {})
            refining = context.get("tone_stroke") is not None or context.get("settled_drag")
            if not refining or self.canvas.current is None:
                self.preview_overlay.setText(message)
                self.set_preview_updating(True)
            else:
                self.set_preview_updating(False)
        else:
            self.set_preview_updating(False)
            if event["state"] != "idle":
                message += f" · {elapsed:.1f} 秒"
        if not self.tasks.busy:
            self.progress.setRange(0, 0 if active and event["fraction"] is None else 1000)
            self.progress.setValue(round(1000 * (event["fraction"] or 0)))
            self.progress.setVisible(active)
            self.cancel_button.setEnabled(active)
            if active:
                self._failed_preview = False
            if event["state"] == "failed":
                self._failed_preview = True
            self.retry_button.setEnabled(not active and (
                getattr(self, "_failed_preview", False)
                or _retryable_task(getattr(self, "failed_request", {}))
            ))
            if message:
                self.status_message(message)

    def begin_preview_activity(self, token, message="正在准备预览…", *, stage="queued", quiet_for=0):
        queued = bool(self.live.active and self.live.active.get("token") != token)
        self.preview_activity.start(token, "正在等待上一项处理让出资源…" if queued else message,
                                    stage=stage, quiet_for=quiet_for)

    def show_preview_notice(self, message=None):
        if not hasattr(self, "preview_notice"):
            return
        if message is None and self.current_photo():
            repair = self.project.repair_status()
            if repair["state"] == "incompatible":
                message = repair["message"]
        self.preview_notice.setText(message or "")
        self.preview_notice.fit_to_width(max(150, self.canvas_stack.width() - 32))
        self.preview_notice.move(
            max(8, (self.canvas_stack.width() - self.preview_notice.width()) // 2),
            max(8, self.canvas_stack.height() - self.preview_notice.height() - 12),
        )
        self.preview_notice.setVisible(bool(message))
        self.preview_notice.raise_()

    def mark_preview_pending(self, *, clear_detail=True):
        if clear_detail:
            self.canvas.clear_detail()
        photo = self.current_photo()
        if photo and self.canvas.current is not None:
            if self.canvas.interactive_mode_text and self.canvas.displayed_image() is self.canvas.interactive_image:
                self.show_preview_notice("快速预览 · 正在准备精确画面")
                return
            old = ENGINES.get((self.shown_context or {}).get("engine"), "上一版本")
            self.show_preview_notice(f"当前显示：{old} · 最新调整正在更新")

    def _invalidate_edited_frame(self):
        self.token += 1
        if (self.live.active or {}).get("warm_source") and self.current_photo():
            self.live.invalidate(self.token, warm_recipe=self.project.recipe())
        else:
            self.live.invalidate(self.token)

    def invalidate_engine_preview(self):
        self.preview_timer.stop()
        self.tone_preview_timer.stop()
        self.tone_settle_timer.stop()
        self._discard_pending_tone_frame()
        self.canvas.set_interactive_image(None)
        self.tone_visible_context = None
        self.preview_reusable = False
        self.pending_actual = False
        self.preview_scopes.cancel()
        self.scope_panel.set_scope_data(None)
        self.scope_panel.caption.setText("正在更新当前引擎的 RGB 取样")
        self.display_serial += 1
        self.base_display_pending = None
        self._invalidate_edited_frame()
        self.mark_preview_pending()

    def schedule_preview(self):
        """Make an edit visible automatically; saving is a separate action."""
        self.tone_preview_timer.stop()
        self.tone_settle_timer.stop()
        if (self.geometry_role == "crop" or
                (self.geometry_role in ("highlight", "highlight_effect", "highlight_protect")
                 and getattr(self, "highlight_full_source", False))):
            self.request_preview()
            return
        self._invalidate_edited_frame()
        self.set_preview_updating(False)
        self.mark_preview_pending()
        if (self.step in (2, 3, 4) and self.geometry_role is None and not self.tasks.busy
                and self._tone_drag is None and self._history_slider is None
                and self.current_photo() and self.current_photo()["initial_job"]
                and self.restore_retained_fit(preserve_view=True)):
            self.preview_timer.stop()
            return
        self.begin_preview_activity(self.token, "正在准备当前调整…", stage="debounce")
        # A warm session reuses its transient anchor; waiting the full cold
        # debounce only adds latency to every slider tick.
        self.preview_timer.setInterval(70 if self.preview_reusable else 220)
        self.preview_timer.start()

    def _can_show_tone_frame(self):
        return self.step in (2, 3) and self._can_show_fit_proxy()

    def _can_show_fit_proxy(self):
        lens = self.canvas.photo_lens
        return (self.step in (2, 3, 4) and self.geometry_role is None
                and self.canvas_stack.currentWidget() is self.canvas
                and self.display_target is not None and self.canvas.current is not None
                and not self.canvas.split and not (lens and lens.active))

    def _is_native_print_slider(self, slider):
        photo = self.current_photo()
        return bool(self.step == 3 and photo and photo["engine"] == "native" and photo["source_mode"] == "rgb"
                    and slider.parentWidget() in (
                        self.print_exposure, self.print_kelvin, self.contrast, self.headroom_strength,
                        self.exposure, self.temperature, self.hue, *self.balance.values(),
                        self.local_headroom, self.highlight_strength, *self.tonal_controls.values(),
                        *self.split_grade_controls.values(),
                    ))

    def begin_tone_drag(self, slider):
        photo = self.current_photo()
        if photo and photo["engine"] == "native" and slider is self.print_kelvin.slider:
            self._print_kelvin_anchor = self._print_kelvin_pair(self.project.recipe())
        if photo and photo["initial_job"] and self._can_show_tone_frame():
            self.tone_control_sync_timer.stop()
            self._tone_drag = slider
            self._tone_stroke += 1
            self.tone_settle_timer.stop()
            # Once the final print proxy is visible, submit its refinement on the next event turn.
            self.tone_settle_timer.setInterval(0 if self._is_native_print_slider(slider) else 300)
            self._tone_needs_settle = self._tone_settle_generation == self.token
            if self._tone_needs_settle:
                # A newer stroke still owes the newest exact frame, but must
                # not let the previous stroke start it while the mouse is held.
                self._tone_settle_generation = self._tone_release_token = None
            self.canvas.suspend_detail(True)
            if not getattr(slider, "_tone_release_bound", False):
                slider._tone_release_bound = True
                slider.sliderReleased.connect(self.tone_slider_released)

    def tone_slider_released(self):
        if self.sender() is self._tone_drag:
            self.end_history_gesture(immediate_tone=True)

    def end_tone_drag(self, *, immediate=False):
        self._print_kelvin_anchor = None
        if self._tone_drag is None:
            return
        slider, self._tone_drag = self._tone_drag, None
        self.canvas.suspend_detail(False)
        if self.closing:
            return
        pending_value = self.tone_preview_timer.isActive()
        refining = self._tone_needs_settle or pending_value
        if refining:
            self._tone_preview_generation = self.token
            self._tone_settle_generation = self.token
            self._tone_settle_full = self._tone_needs_settle
            self.tone_preview_timer.stop()
            if immediate:
                visible = self.tone_visible_context
                if (self._is_final_tone_context(visible)
                        and self.canvas.displayed_image() is self.canvas.interactive_image):
                    self._present_released_fit(visible)
                    self._refine_after_tone_drag()
                elif (self._tone_frame_in_flight(self.token)
                      and self._is_final_tone_context(self.preview_contexts.get(self.token))):
                    self._wait_for_released_tone_frame()
                elif pending_value and self._can_show_tone_frame():
                    # A coalesced last movement still needs its fast frame.
                    # The refined render follows with the same final recipe.
                    self.request_preview(tone_edit=True, interactive_edge=self._tone_drag_edge(slider),
                                         released_proxy=True)
                    self._tone_preview_generation = self._tone_settle_generation = self.token
                    self._tone_settle_full = True
                    self._wait_for_released_tone_frame()
                else:
                    self._refine_after_tone_drag()
            else:
                QTimer.singleShot(0, self.dispatch_tone_preview)
        self._tone_needs_settle = False
        if self._tone_sync_pending:
            if immediate:
                # Full panel layout can hold the canvas backing store on Cocoa.
                # Give a pending final image priority, with a deadline if it never arrives.
                self.tone_control_sync_timer.start(250 if refining else 24)
            else:
                self.sync_controls()

    def _flush_tone_control_sync(self):
        if self._tone_sync_pending and self._tone_drag is None and not self.closing:
            self.sync_controls()

    def _is_final_tone_context(self, context):
        photo = self.current_photo()
        return bool(context and photo
                    and context.get("tone_stroke") == self._tone_stroke
                    and context.get("photo") == photo["id"] and context.get("engine") == photo["engine"]
                    and self._can_show_tone_frame()
                    and context.get("recipe") == self.project.recipe())

    def _present_released_fit(self, context):
        self.tone_visible_context = {**context, "released_fit": True}
        if context.get("preview_quality", {}).get("repair_deferred") is True:
            self.canvas.set_interactive_image(self.canvas.interactive_image, _TONE_REPAIR_SETTLING, keep_view=True)
        else:
            self.canvas.repaint_interactive_image()
        self.image_presented.emit()

    def _tone_source_is_resident(self):
        # A just-selected photo may still see the previous worker cache report.
        recipe = self.preview_contexts.get(self.token, {}).get("recipe")
        return (recipe is not None and self.live.cache_report.get("retained_source_bytes", 0) > 0
                and self.live.cached_source_context == self.live._source_context({"draft_recipe": recipe}))

    def _wait_for_released_tone_frame(self):
        token = self._tone_release_token = self.token
        # A fresh worker may still be authenticating the same RAW. Keep its
        # final small frame eligible to paint instead of replacing it mid-read.
        timeout = 350 if self._tone_source_is_resident() else 1800
        QTimer.singleShot(timeout, lambda: self._finish_pending_tone_release(token))

    def _finish_pending_tone_release(self, token):
        if self._tone_release_token != token:
            return
        self._tone_release_token = None
        if token == self.token:
            self._refine_after_tone_drag()

    def _refine_after_tone_drag(self):
        # Keep the last fast frame visible while giving a new stroke priority
        # over the refined fit, metering or original-pixel work.
        self.tone_settle_timer.start()

    def _tone_frame_in_flight(self, token):
        if self.capture_feedback.active == token or (self.capture_feedback.pending or {}).get("token") == token:
            return True
        return any(packet and packet["token"] == token for packet in (
            self.live.active, self.live.pending, self._tone_display_work,
            self._tone_display_pending[0] if self._tone_display_pending else None,
        ))

    def sync_tone_controls(self):
        if self._tone_drag is None:
            self.sync_controls()
        else:
            self._tone_sync_pending = True

    def schedule_tone_preview(self):
        if self.step not in (2, 3) or self.geometry_role is not None:
            self.schedule_preview()
            return
        self.preview_scopes.cancel()
        self.preview_timer.stop()
        self._tone_preview_generation = self.token
        # Continuous slider movement must not push back the first frame.
        if not self.tone_preview_timer.isActive():
            if self._tone_releasing:
                # Finish the release's pending edit before submitting its value.
                self.tone_preview_timer.start()
            else:
                self.dispatch_tone_preview()

    def dispatch_tone_preview(self):
        if self.closing or self._tone_preview_generation != self.token:
            return
        if self._tone_settle_generation == self.token:
            self._tone_settle_generation = None
            if self._tone_settle_full:
                self.request_preview(tone_edit=True, settled_drag=True)
            else:
                self.request_preview(tone_edit=True)
            return
        context = self.preview_contexts.get(self.token, {})
        useful_in_flight = (context.get("tone_edit") and (
            self._tone_drag is None or context.get("tone_stroke") == self._tone_stroke
        ) and (
            any(request and request["token"] == self.token
                for request in (self.live.active, self.live.pending))
            or self.capture_feedback.active == self.token
            or (self.base_display_pending and self.base_display_pending[1] == self.token)
        ))
        activity = self.preview_activity
        if (useful_in_flight and activity.token == self.token
                and activity.clock() - activity.started < (2.0 if self._tone_source_is_resident() else 8.0)):
            # Let a same-photo frame reach the canvas before submitting the
            # newest recipe. A stalled frame still reaches normal preemption.
            self.tone_preview_timer.start()
            return
        if self._tone_drag is not None:
            self.request_preview(tone_edit=True, interactive_edge=self._tone_drag_edge(self._tone_drag))
        else:
            photo = self.current_photo()
            recipe = self.project.recipe() if photo and photo["engine"] == "native" else {}
            previous = (self.shown_context or {}).get("recipe") or {}
            if (auto_sharpen_enabled(recipe) and recipe.get("measurement_method") in ("negpy", "smart_zonal")
                    and (previous.get("native_controls") != recipe.get("native_controls")
                         or native_tonal_evs(previous) != native_tonal_evs(recipe))
                    and self.canvas.fit_mode and self._can_show_tone_frame()
                    and not self.project.repair_context(recipe=recipe)):
                self.request_preview(tone_edit=True, interactive_edge=448, engine_proxy=True, refine_tone=True)
            else:
                self.request_preview(tone_edit=True)

    def _tone_drag_edge(self, slider):
        engine = self.project.photo()["engine"]
        control = slider.parentWidget() if isinstance(slider, QWidget) else None
        if engine == "native" and (
            control in self.tonal_controls.values()
            or (isinstance(control, ScrubberControl) and control.objectName() in self.split_grade_controls)
        ):
            # Keep the print controls responsive while dragging; release refines the same recipe.
            return 384
        if engine == "native" and slider in (
            self.print_exposure.slider, self.headroom_strength.slider, self.local_headroom.slider,
            self.highlight_strength.slider,
        ):
            return 448
        if engine == "nikon" and slider is self.fixed_strength.slider:
            # The pre-CMS fixed curve requires a fresh 3-D conversion at each value.
            return 320
        return 704

    def cancel_preview(self, *, release=False):
        """Invalidate old frames without discarding authenticated RAW and meters."""
        if hasattr(self, "engine_choice"):
            self.engine_choice.cancel()
            if release:
                self.engine_choice.cache.clear()
        self.end_tone_drag()
        self._discard_pending_tone_frame()
        ff_preview = getattr(self, "flatfield_preview", None)
        keep_ff = bool(
            getattr(self, "_keep_flatfield_on_stop", False)
            and ff_preview is not None
            and ff_preview.is_displaying()
        )
        if not keep_ff:
            self.canvas.set_interactive_image(None)
        self.tone_visible_context = None
        self.preview_timer.stop()
        self.tone_preview_timer.stop()
        self.tone_settle_timer.stop()
        self._tone_settle_generation = self._tone_release_token = None
        if self.preview_activity.active:
            self.preview_activity.finish(self.preview_activity.token, state="cancelled", message="已停止预览更新")
        self.set_preview_updating(False)
        if not getattr(self, "closing", False) and hasattr(self, "preview_notice"):
            notice = self.preview_notice.text()
            if "最新调整正在更新" in notice or "正在准备精确画面" in notice:
                self.show_preview_notice(None)
        self.token += 1
        self.live.invalidate(self.token)
        self.last_activity = time.monotonic()
        if not release and not self.closing:
            pressure = system_memory_pressure()
            if pressure not in ("warning", "critical"):
                return
        self.live.shutdown()
        self.live.deleteLater()
        if not self.closing:
            self._make_live()

    def stop_preview(self):
        self.cancel_preview(release=True)

    def install_glass(self):
        if self.closing:
            return
        if self.appearance == "obsidian":
            detach_glass(self)
            chrome = apply_solid_window_chrome(self)
            self.glass_report = dict(mode="obsidian", attached=False, chrome=chrome)
        elif not self.glass_report["attached"]:
            self.glass_report = attach_glass(self)
        self._apply_glass_palette()
        if self.glass_report["attached"]:
            self.glass_report["controls"] = attach_materials(self)

    def _apply_glass_palette(self, *_):
        obsidian = self.appearance == "obsidian"
        self.setStyleSheet(stylesheet(self.glass_report["attached"], obsidian=obsidian))
        self.header_beam.set_visible_for_theme(obsidian)

    def change_appearance(self, appearance):
        if appearance == self.appearance:
            return
        try:
            write_json(self.appearance_path, appearance)
        except OSError as error:
            self.appearance_actions[self.appearance].setChecked(True)
            self.status_message(f"无法保存外观设置：{error}")
            return
        self.appearance = appearance
        self.appearance_actions[appearance].setChecked(True)
        set_obsidian_enabled(appearance == "obsidian")
        self.install_glass()

    def display_target_changed(self, target):
        self.canvas.set_interactive_image(None)
        self.tone_visible_context = None
        self.canvas.clear_detail()
        self.display_target = target
        self.display_icc = target.icc
        self.display_description = target.description
        caption = ("sRGB 回退" if target.assumed else "自动 ICC") + " · " + target.screen_name
        self.display_status.setText(
            self.display_status.fontMetrics().elidedText(caption, Qt.TextElideMode.ElideRight, 240)
        )
        self.display_status.setToolTip(
            f"屏幕：{target.monitor_description}\n绘图空间：{target.profile_name}"
            + ("\n" + target.reason if target.reason else "")
        )
        if hasattr(self, "settings_panel"):
            self.settings_panel.set_display_status(target.description)
        self.display_revision += 1
        self.refresh_display_snapshot()
        if hasattr(self, "step"):
            self.schedule_import_preview()
        if self.geometry_role == "crop":
            self.request_preview()

    def show_about(self):
        from .workflow_about import show_about

        show_about(self)

    def _settings(self):
        if not hasattr(self, "settings_panel"):
            from .workflow_settings_window import SettingsWindow

            self.settings_window = SettingsWindow(self.performance, self)
            self.settings_panel = self.settings_window.panel
            self.settings_window.visibility_changed.connect(
                lambda visible: setattr(self, "settings_open", visible)
            )
            self.settings_panel.settings_changed.connect(self.performance_changed)
            self.settings_panel.proof_changed.connect(self.proof_changed)
            self.settings_panel.diagnostics_requested.connect(self.save_diagnostics)
            self.settings_panel.clear_cache_requested.connect(self.clear_preview_cache)
            self.settings_panel.release_memory_requested.connect(self.release_preview_memory)
            self.settings_panel.set_display_status(self.display_description)
            self.settings_panel.set_proof(self.proof_space)
        return self.settings_window

    def open_settings(self):
        if not self.flush_advanced():
            return
        self._settings().present()
        self.refresh_runtime_status()

    def check_updates(self):
        settings = self._settings()
        settings.panel.tabs.setCurrentIndex(0)
        settings.present()
        settings.check_updates()

    def performance_changed(self, settings):
        self.performance = save_performance_settings(self.performance_path, settings)
        self.native_fit_edge = native_fit_preview_edge(self.performance)
        self.tasks.performance = self.performance
        self.live.performance = self.performance
        set_debug_logging(self.performance["debug_logging"])
        if hasattr(self, "idle_scheduler"):
            self.idle_scheduler.set_enabled(self.performance["idle_previews"])
        policy = resolve_performance(self.performance, include_backend=False)
        if hasattr(self, "display_cache"):
            self.display_cache.set_budget(min(512 * 1024**2, policy["preview_cache_budget_bytes"] // 4))
            self.display_cache.set_workers(self.preview_display_workers(policy))
        self.session_events.append(dict(event="settings_changed", status="complete", mode=self.performance["mode"]))
        was_updating = bool(self.live.active or self.live.pending or self.pool.activeThreadCount())
        self.stop_preview()
        if was_updating:
            self.preview_timer.start()
        self.refresh_runtime_status()
        self.status_message("性能设置已保存，将用于后续处理与预览。")

    def proof_changed(self, space):
        if space not in {"off", "srgb", "display-p3", "adobe-rgb"}:
            self.error("未知软打样色域")
            return
        self.proof_space = space
        self.canvas.set_interactive_image(None)
        self.tone_visible_context = None
        self.canvas.clear_detail()
        write_json(self.display_preferences, dict(proof=space))
        self.display_revision += 1
        self.refresh_display_snapshot()
        if self.geometry_role == "crop":
            self.request_preview()

    def refresh_runtime_status(self):
        if not hasattr(self, "settings_panel"):
            return
        from .diagnostics import memory

        rss = memory().get("rss_bytes") or 0
        worker_rss = process_rss_bytes(int(self.live.process.processId())) if self.live.process else 0
        policy = resolve_performance(self.performance, include_backend=False)
        self.settings_panel.set_runtime_status(
            f"CPU · {policy['cpu_threads']} 线程\n"
            f"界面内存 {rss / 1024**2:.0f} MB · 预览进程 {(worker_rss or 0) / 1024**2:.0f} MB\n"
            f"预览缓存预算 {policy['preview_cache_budget_bytes'] / 1024**2:.0f} MB"
        )
        if hasattr(self, "display_cache"):
            stats = self.display_cache.stats()
            self.settings_panel.set_cache_status(
                f"显示缓存：{stats['entries']} 幅 · {stats['bytes'] / 1024**2:.0f} MB\n"
                "可将 7 天前的临时预览移到废纸篓。"
            )
        busy = bool(self.tasks.busy or self.live.active or self.live.pending or self.pool.activeThreadCount())
        self.settings_panel.clear_cache_button.setEnabled(not busy)
        self.settings_panel.release_memory_button.setEnabled(not busy)

    def release_preview_memory(self):
        if self.live.active or self.live.pending or self.tasks.busy or self.pool.activeThreadCount():
            self.status_message("处理完成后可释放预览内存。")
            return
        self.stop_preview()
        if hasattr(self, "display_cache"):
            self.display_cache.clear()
        self.refresh_runtime_status()
        self.status_message("已释放预览缓存；当前画面保留。")

    def clear_preview_cache(self):
        self.engine_choice.cache.clear()
        from .workflow_maintenance import cleanup_preview_cache

        if self.tasks.busy or self.live.active or self.live.pending:
            self.status_message("请等待当前处理完成后清理缓存。")
            return
        result = cleanup_preview_cache(ROOT, active_directories=[self.live.directory])
        self.session_events.append(dict(event="cache_cleanup", status=result["state"], cleared_count=result["cleared_count"], cleared_bytes=result["cleared_bytes"]))
        self.status_message(
            f"已将 {result['cleared_count']} 个旧预览文件移到废纸篓，"
            f"共 {result['cleared_bytes'] / 1024**2:.1f} MB。"
            if result["state"] != "unavailable"
            else "暂时无法访问废纸篓，缓存未清理。"
        )

    def save_diagnostics(self):
        from .workflow_maintenance import write_diagnostic_report

        path, _ = QFileDialog.getSaveFileName(
            self, "保存诊断报告", str(Path.home() / "Desktop/PURE-RGB-diagnostics.json"), "JSON (*.json)"
        )
        if path:
            write_diagnostic_report(path, self.performance, events=self.session_events[-100:])
            self.status_message("诊断报告已保存。")

    def preview_display_workers(self, policy):
        workers = policy["display_threads"]
        if self.native_fit_edge and not self.performance["cpu_threads"]:
            return max(workers, min(6, policy["cpu_count"] - 2))
        return workers

    def setup_background_previews(self):
        from .workflow_display_cache import DisplayImageCache
        from .workflow_idle import IdlePreviewScheduler, PrewarmGate

        policy = resolve_performance(self.performance, include_backend=False)
        self.display_cache = DisplayImageCache(
            budget_bytes=min(512 * 1024**2, policy["preview_cache_budget_bytes"] // 4),
            workers=self.preview_display_workers(policy),
        )
        self.idle_pool = QThreadPool(self)
        self.idle_pool.setMaxThreadCount(1)
        self.idle_cancelled = set()
        self.idle_scheduler = IdlePreviewScheduler(
            self.prefetch_display, self.cancel_prefetch, parent=self
        )
        self.prewarm_gate = PrewarmGate(self.idle_scheduler.user_activity, self)
        self.tasks.prewarm_gate = self.prewarm_gate
        self.live.prewarm_gate = self.prewarm_gate
        self.idle_scheduler.set_enabled(self.performance["idle_previews"])
        self._event_filters_active = True
        QApplication.instance().installEventFilter(self)
        self.maintenance_timer = QTimer(self)
        self.maintenance_timer.setInterval(2000)
        self.maintenance_timer.timeout.connect(self.service_background)
        self.maintenance_timer.start()

    def eventFilter(self, watched, event):
        if not getattr(self, "_event_filters_active", False) or getattr(self, "closing", True):
            return False
        if (event.type() in (QEvent.Type.KeyPress, QEvent.Type.WindowDeactivate, QEvent.Type.Wheel)
                and (self.engine_choice.active or self.engine_choice.pending)):
            self.engine_choice.cancel()
            if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                # Let the open paper menu dismiss itself on this same Escape.
                return not self.paper.view().isVisible()
        if (
            watched is self.canvas
            and self._straighten_panel is not None
            and self.straighten_draw_event(event)
        ):
            return True
        if hasattr(self, "_history_slider"):
            self.history_slider_event(watched, event)
        if (
            hasattr(self, "idle_scheduler")
            and isinstance(watched, QWidget)
            and (watched.window() is self or watched.window() is getattr(self, "repair_dialog", None))
            and (
                event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress, QEvent.Type.Wheel)
                or (event.type() == QEvent.Type.Resize and watched is self)
                or (event.type() == QEvent.Type.MouseMove and event.buttons() != Qt.MouseButton.NoButton)
            )
        ):
            self.last_activity = time.monotonic()
            self.idle_scheduler.user_activity()
        return super().eventFilter(watched, event)

    def queue_idle_previews(self, saved_jobs=None):
        if not hasattr(self, "idle_scheduler"):
            return
        photos = self.project.photos
        current = self.project.data.get("current")
        current_index = next(
            (index for index, photo in enumerate(photos) if photo["id"] == current),
            None,
        )
        ordered = list(enumerate(photos))
        if current_index is not None:
            ordered.sort(key=lambda item: (
                abs(item[0] - current_index), item[0] < current_index
            ))
        queue = []
        for _, photo in ordered:
            if photo["id"] == current:
                # Older projects may not yet have a decoded cache for this
                # photo. Prepare it while the user inspects the saved image.
                if getattr(self, "step", None) == 3 and (
                    self.live.cached_source_context is None or self.live.cached_source_context
                    != self.live._source_context({"draft_recipe": self.project.recipe(photo)})
                ):
                    job = self.project.source_job(photo)
                    if job:
                        queue.append((job["id"], None))
                continue
            job = (self.project.saved_job(photo) if saved_jobs is None
                   else saved_jobs.get(photo["id"]))
            if job:
                queue.append((job["id"], photo["engine"]))
        # Start preparing the selected RAW soon after its saved image appears.
        # Interaction cancels this timer; neighbouring frames retain the normal idle delay.
        warm_current = queue and queue[0][1] is None and self._tone_drag is None
        feedback = self.capture_feedback
        if warm_current and feedback.key and (feedback.owner is not None or feedback.priming):
            current_manifest = self.project.workspace.root / "runs" / queue[0][0] / "manifest.json"
            warm_current = Path(feedback.key[0]) != current_manifest.resolve()
        self.idle_scheduler.set_queue(queue, first_delay_ms=120 if warm_current else None)

    def cancel_prefetch(self, item, generation):
        self.idle_cancelled.add(generation)

    def prefetch_display(self, item, generation):
        ff = getattr(self, "flatfield_preview", None)
        ff_timer = getattr(self, "_flatfield_commit_timer", None)
        if (
            self.closing or self.tasks.busy or self.live.active or self.live.pending
            or getattr(self, "_tone_drag", None) is not None
            or getattr(self, "_tone_settle_generation", None) == self.token
            or getattr(self, "_tone_release_token", None) == self.token
            or any(timer is not None and timer.isActive() for timer in (
                getattr(self, "preview_timer", None), getattr(self, "tone_preview_timer", None),
            ))
            or getattr(self, "base_display_pending", False)
            or (ff is not None and (ff.active or ff.pending))
            or (ff_timer is not None and ff_timer.isActive())
            or self.pool.activeThreadCount() or self.display_target is None
        ):
            self.idle_scheduler.user_activity()
            self.idle_cancelled.discard(generation)
            return
        if item[1] is None and self.step == 3 and system_memory_pressure() not in ("warning", "critical"):
            recipe = self.project.recipe()
            job = self.project.source_job()
            if job and job["id"] == item[0] and not recipe.get("source_mode"):
                manifest = self.project.preview_base()
                self.idle_scheduler.complete(generation)
                self.live.warm_source(dict(token=self.token, mode="native", controls={},
                                           manifest=str(manifest), manifest_sha256=sha256(manifest),
                                           draft_recipe=recipe))
                return
        target, proof = self.display_target, self.proof_space

        def read():
            if generation in self.idle_cancelled or self.closing:
                return None
            if system_memory_pressure() in ("warning", "critical"):
                return None
            if item[1] is not None:
                sample = self.project.workspace.sample(self.project.workspace.job(item[0]))
                selected_mode = RESULT_MODES[item[1]]
                if f"baseline__{selected_mode}" in sample.results:
                    record = sample.record(selected_mode, "baseline")
                    self.display_cache.get_image(
                        record, target, proof=proof,
                        source_step=saved_display_source_step(record) or 1,
                        include_scopes=True,
                    )
            if hasattr(self.project.workspace, "root"):
                from .decode_prewarm import prewarm

                manifest = self.project.workspace.root / "runs" / item[0] / "manifest.json"
                def cancelled():
                    return generation in self.idle_cancelled or self.closing
                prewarm(manifest, cancelled,
                        start_guard=lambda: self.prewarm_gate.enter(cancelled),
                        end_guard=self.prewarm_gate.leave)
            return None

        work = Work(generation, read)
        work.signals.done.connect(lambda token, value: self.prefetch_finished(token))
        work.signals.failed.connect(lambda token, message: self.prefetch_finished(token))
        self.idle_pool.start(work)

    def prefetch_finished(self, generation):
        self.idle_cancelled.discard(generation)
        self.idle_scheduler.complete(generation)

    def service_background(self):
        if self.closing:
            return
        if self.settings_open:
            self.refresh_runtime_status()
        busy = bool(
            self.tasks.busy or self.live.active or self.live.pending
            or self.preview_timer.isActive()
            or getattr(getattr(self, "flatfield_preview", None), "active", False)
            or self.pool.activeThreadCount() or self.idle_pool.activeThreadCount()
            or self._tone_drag is not None or self._tone_display_work is not None
        )
        idle = time.monotonic() - self.last_activity
        if not busy and self.live.process and idle >= 8:
            rss = process_rss_bytes(int(self.live.process.processId()))
            if should_release_preview(
                self.performance, idle_seconds=idle, busy=False, rss_bytes=rss,
                retained_source_bytes=self.live.cache_report.get("retained_source_bytes", 0),
                memory_pressure=system_memory_pressure(),
            ):
                self._keep_flatfield_on_stop = True
                try:
                    self.stop_preview()
                finally:
                    self._keep_flatfield_on_stop = False

    def build(self):
        self.application_menu = self.menuBar().addMenu("PURE RGB")
        self.about_action = QAction("关于 PURE RGB", self)
        self.about_action.setMenuRole(QAction.MenuRole.AboutRole)
        self.about_action.triggered.connect(self.show_about)
        self.application_menu.addAction(self.about_action)
        for title, slot in (
            ("使用指南", lambda: self._settings().open_manual()),
            ("捐赠 StudioPURE 项目", lambda: self._settings().open_donation()),
            ("检查更新", self.check_updates),
        ):
            action = QAction(title, self)
            action.setMenuRole(QAction.MenuRole.ApplicationSpecificRole)
            action.triggered.connect(slot)
            self.application_menu.addAction(action)
        self.settings_action = QAction("设置…", self)
        self.settings_action.setShortcut(QKeySequence.StandardKey.Preferences)
        self.settings_action.setMenuRole(QAction.MenuRole.PreferencesRole)
        self.settings_action.triggered.connect(self.open_settings)
        self.application_menu.addAction(self.settings_action)
        self.application_menu.addSeparator()
        self.quit_action = QAction("退出 PURE RGB", self)
        self.quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        self.quit_action.setMenuRole(QAction.MenuRole.QuitRole)
        self.quit_action.triggered.connect(lambda: self.close())
        self.application_menu.addAction(self.quit_action)
        self.build_history_actions()
        from .workflow_application import ApplicationMenuTitles

        self.application_menu_titles = ApplicationMenuTitles(self)
        appearance_menu = self.menuBar().addMenu("外观")
        appearance_menu.menuAction().setVisible(len(APPEARANCES) > 1)
        appearance_group = QActionGroup(appearance_menu)
        self.appearance_actions = {}
        for mode, label in APPEARANCES.items():
            action = QAction(label, appearance_group)
            action.setCheckable(True)
            action.setChecked(mode == self.appearance)
            action.triggered.connect(lambda _checked, mode=mode: self.change_appearance(mode))
            appearance_group.addAction(action)
            appearance_menu.addAction(action)
            self.appearance_actions[mode] = action
        self.library_menu = self.menuBar().addMenu("图片库")
        self.library_action = QAction("打开图片库…", self)
        self.library_action.setShortcut(QKeySequence("Ctrl+Shift+L"))
        self.library_action.triggered.connect(self.open_image_library)
        self.library_menu.addAction(self.library_action)
        if RGB_LIGHT_BALANCE_ENABLED:
            capture_menu = self.menuBar().addMenu("采集工具")
            capture_menu.addAction("RGB 灯光配平（可选）…", self.open_rgb_balance)
        root = QWidget()
        root.setObjectName("workflowRoot")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(WORKSPACE_INSET, WORKSPACE_INSET, WORKSPACE_INSET, WORKSPACE_INSET)
        outer.setSpacing(WORKSPACE_GAP)
        header = QFrame()
        header.setObjectName("workflowHeader")
        header.setFixedHeight(64)
        head = QHBoxLayout(header)
        head.setContentsMargins(16, 8, 16, 8)
        head.setSpacing(16)
        self.header_logo = QLabel()
        self.header_logo.setPixmap(header_logo(32))
        self.header_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.header_logo.setAccessibleName("PURE RGB Logo")
        self.header_logo.setFixedSize(160, 40)
        head.addWidget(self.header_logo, 0, Qt.AlignmentFlag.AlignVCenter)
        self.context = text("请选择输入方式并导入素材", True)
        self.context.setParent(header)
        self.context.hide()
        outer.addWidget(header)
        stage_bar = QFrame()
        stage_bar.setObjectName("workflowStages")
        stage_bar.setFixedHeight(38)
        stage_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        stages = QHBoxLayout(stage_bar)
        stages.setContentsMargins(3, 3, 3, 3)
        stages.setSpacing(2)
        self.stage_buttons = []
        self.stage_group = QButtonGroup(self)
        for index, name in enumerate(STAGES):
            number, visible_name = stage_presentation(index)
            # macOS accessibility can select a checkable button by changing
            # its checked state without emitting clicked(). Route all input
            # methods through the group's checked-state transition instead.
            item = QPushButton(f"{number}  {visible_name}")
            item.setCheckable(True)
            item.setAccessibleName(visible_name)
            self.stage_group.addButton(item, index)
            if index not in VISIBLE_STAGE_INDICES:
                item.setParent(stage_bar)
                item.hide()
            self.stage_buttons.append(item)
        for index in VISIBLE_STAGE_INDICES:
            stages.addWidget(self.stage_buttons[index], 1)
        self.stage_group.idToggled.connect(self.stage_toggled)
        from .workflow_stage_navigation import StageNavigation

        self.stage_navigation = StageNavigation(stage_bar, {
            index: self.stage_buttons[index] for index in VISIBLE_STAGE_INDICES})
        self.stage_highlight = self.stage_navigation.indicator
        head.addWidget(stage_bar, 1, Qt.AlignmentFlag.AlignVCenter)
        self.header_beam = WorkflowBorderBeam(header)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setHandleWidth(WORKSPACE_GAP)
        outer.addWidget(split, 1)
        tools = QFrame()
        tools.setObjectName("glassPanel")
        tools.setMinimumWidth(320)
        tools.setMaximumWidth(390)
        left = QVBoxLayout(tools)
        left.setContentsMargins(15, 14, 15, 14)
        left.setSpacing(9)
        self.stage_title = text("")
        self.stage_title.setObjectName("section")
        left.addWidget(self.stage_title)
        self.engine_box = QWidget()
        engine_layout = QVBoxLayout(self.engine_box)
        engine_layout.setContentsMargins(0, 4, 0, 8)
        engine_layout.addWidget(text("转换引擎"))
        self.engine_choice = ColorModes(self)
        self.engine_choice.currentIndexChanged.connect(self.engine_changed)
        engine_layout.addWidget(self.engine_choice)
        left.addWidget(self.engine_box)
        self.pages = QStackedWidget()
        self.advanced_buttons = {}
        self.advanced_panels = {}
        self.advanced_contexts = {}
        self.advanced_applying = False
        left.addWidget(self.pages, 1)
        for index in range(len(STAGES)):
            host = QWidget()
            layout = QVBoxLayout(host)
            layout.setContentsMargins(0, 6, 0, 8)
            layout.setSpacing(12)
            getattr(self, f"build_stage_{index}")(layout)
            layout.addStretch()
            scroll = WorkflowScrollArea()
            scroll.setWidgetResizable(True)
            # Sidebar pages are single-column vertical layouts. A horizontal
            # bar only appears when a child overshoots the viewport; it steals
            # vertical space and clips the bottom controls, so forbid it and
            # let widget-resizable layout constrain widths instead.
            scroll.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            )
            scroll.setWidget(host)
            from .workflow_scroll_gutter_v45 import reserve_scrollbar_gutter

            reserve_scrollbar_gutter(scroll, 12)
            self.pages.addWidget(scroll)
        self.primary_stack = QStackedWidget()
        self.primary_stack.setFixedHeight(42)
        for action in (
            self.import_button,
            self.frame_next,
            self.meter_apply,
            self.save_button,
            self.retouch_save,
            self.export_button,
            self.light_table_current,
        ):
            self.primary_stack.addWidget(action)
        left.addWidget(self.primary_stack)
        split.addWidget(tools)
        center = QWidget()
        middle = QVBoxLayout(center)
        middle.setContentsMargins(0, 0, 0, 0)
        middle.setSpacing(WORKSPACE_GAP)
        preview_toolbar = PreviewToolbar()
        bar = preview_toolbar.edit_row
        self.canvas_title = text("尚未载入照片", True)
        self.canvas_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas_title.setWordWrap(False)
        self.canvas_title.setMinimumWidth(80)
        self.canvas_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bar.addWidget(self.canvas_title, 1)
        self.history_toolbar_buttons(bar)
        bar = preview_toolbar.view_row
        self.fit_button = button("适应", self.fit_visible_preview)
        self.fit_button.setAccessibleName("适应画面")
        bar.addWidget(self.fit_button)
        self.actual_button = button("100%", lambda: self.canvas.actual())
        self.actual_button.setAccessibleName("100% 原始像素")
        bar.addWidget(self.actual_button)
        self.loupe_button = QPushButton()
        self.loupe_button.setObjectName("photoLoupe")
        self.loupe_button.setAccessibleName("照片放大镜")
        self.loupe_button.setToolTip("放大镜 · 点击照片定位，拖动镜面移动，按住临时放大。蓝点调大小，绿点或滚轮调倍率。方向键移动，Esc 退出。")
        self.loupe_button.setCheckable(True)
        self.loupe_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.loupe_button.setIcon(QIcon(str(Path(__file__).resolve().parents[1] / "assets/ui/loupe.svg")))
        self.loupe_button.setIconSize(QSize(20, 20))
        self.loupe_button.setFixedSize(32, 30)
        bar.addWidget(self.loupe_button)
        self.orientation_buttons = {}
        icon_directory = Path(__file__).resolve().parents[1] / "assets/ui"
        for action, icon_name, title in (
            ("left", "rotate-left", "向左旋转 90°"),
            ("right", "rotate-right", "向右旋转 90°"),
            ("flip_horizontal", "flip-horizontal", "水平翻转"),
            ("flip_vertical", "flip-vertical", "垂直翻转"),
        ):
            control = button(
                "",
                lambda checked=False, action=action: self.change_output_orientation(action),
            )
            control.setFixedSize(32, 30)
            control.setProperty("orientationControl", True)
            control.setIcon(QIcon(str(icon_directory / (icon_name + ".svg"))))
            control.setIconSize(QSize(22, 22))
            control.setObjectName("orientation_" + action)
            control.setAccessibleName(title)
            control.setToolTip(title + "；仅改变照片输出方向")
            control.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.orientation_buttons[action] = control
            bar.addWidget(control)
        middle.addWidget(preview_toolbar)
        self.canvas_stack = RoundedPreviewStack()
        self.canvas = Canvas()
        self.canvas.empty_message = "选择 RAW 文件或素材文件夹开始"
        from .motion_lens import PhotoLens

        self.canvas.photo_lens = PhotoLens(self.canvas, self.loupe_button)
        self.canvas.set_detail_enabled(True)
        self.canvas.installEventFilter(self)
        self._straighten_panel = None
        self._straighten_line = None
        self._straighten_anchor = None
        self.canvas.detail_requested.connect(self.request_detail_preview)
        self.canvas.detail_reused.connect(self.present_cached_detail)
        self.canvas.full_resolution_requested.connect(self.request_actual)
        self.canvas.returning_to_fit.connect(self._cancel_pending_zoom)
        self.canvas_stack.addWidget(self.canvas)
        self.selection = SelectionView()
        self.selection.stroke_changed.connect(self.sync_drawing_hint)
        self.selection.selected.connect(self.shape_selected)
        self.selection.crop_rotated.connect(self.crop_post_changed)
        self.selection.zone_selected.connect(self.open_meter_zone_menu)
        self.canvas_stack.addWidget(self.selection)
        self.canvas_stack.currentChanged.connect(lambda _: self.sync_loupe_button())
        self.preview_overlay = NoticeLabel("正在更新预览…", self.canvas_stack)
        self.preview_overlay.setObjectName("previewUpdateHUD")
        self.preview_overlay.setProperty("nativeHUD", True)
        self.preview_overlay.setAccessibleName("预览更新状态")
        self.preview_overlay.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )
        self.preview_overlay.adjustSize()
        self.preview_overlay.hide()
        self.preview_notice = NoticeLabel(self.canvas_stack)
        self.preview_notice.setObjectName("previewNoticeHUD")
        self.preview_notice.setProperty("nativeHUD", True)
        self.preview_notice.setWordWrap(True)
        self.preview_notice.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.preview_notice.hide()
        middle.addWidget(self.canvas_stack, 1)
        self.highlight_frame_toggle = button("显示完整源画面", self.toggle_highlight_frame)
        self.highlight_frame_toggle.hide()
        middle.addWidget(self.highlight_frame_toggle)
        self.region_done = AttentionButton("退出绘制")
        self.region_done.clicked.connect(self.leave_selection)
        self.region_done.hide()
        middle.addWidget(self.region_done)
        self.zone_note = text("点击网格选择分区", True)
        self.zone_note.hide()
        middle.addWidget(self.zone_note)
        self.zone_menu = GlassMenu(self.selection)
        self.zone_menu.setObjectName("meterZoneMenu")
        self.zone_menu.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.zone_exclude_action = self.zone_menu.addAction("排除该分区")
        self.zone_restore_action = self.zone_menu.addAction("恢复该分区")
        self.zone_exclude_action.setCheckable(True)
        self.zone_restore_action.setCheckable(True)
        self.zone_exclude_action.triggered.connect(lambda: self.change_meter_zone(exclude=True))
        self.zone_restore_action.triggered.connect(lambda: self.change_meter_zone(exclude=False))
        split.addWidget(center)
        photos = QFrame()
        photos.setObjectName("glassPanel")
        photos.setMinimumWidth(240)
        photos.setMaximumWidth(300)
        right = QVBoxLayout(photos)
        from .workflow_scopes import PreviewScopeRefresh, ScopePanel

        self.scope_panel = ScopePanel()
        self.preview_scopes = PreviewScopeRefresh(self)
        right.addWidget(self.scope_panel)
        self.photo_heading = text("照片")
        right.addWidget(self.photo_heading)
        self.photo_list = QListWidget()
        self.photo_list.setObjectName("workflowPhotos")
        self.photo_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.photo_list.setToolTip("单击单选；⌘／Ctrl 点击多选，Shift 点击连续选择；⌘A／Ctrl+A 全选")
        self.photo_list.setIconSize(QSize(48, 36))
        self.photo_list.setViewMode(QListView.ViewMode.ListMode)
        self.photo_list.setFlow(QListView.Flow.TopToBottom)
        self.photo_list.setWrapping(False)
        self.photo_list.setMovement(QListView.Movement.Static)
        self.photo_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.photo_list.setWordWrap(True)
        self.photo_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.photo_list.currentItemChanged.connect(self.photo_selected)
        self.photo_list.itemSelectionChanged.connect(self.photo_selection_changed)
        self.photo_list.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.photo_list.customContextMenuRequested.connect(self.photo_list_menu)
        right.addWidget(self.photo_list, 1)
        selection_actions = QHBoxLayout()
        self.photo_select_all = button("全选", self.photo_list.selectAll)
        self.photo_select_none = button("取消选择", self.photo_list.clearSelection)
        selection_actions.addWidget(self.photo_select_all)
        selection_actions.addWidget(self.photo_select_none)
        right.addLayout(selection_actions)
        self.batch_note = text("未选择照片", True)
        right.addWidget(self.batch_note)
        from .workflow_update_notice import UpdateNotice

        self.update_notice = UpdateNotice(photos)
        right.addWidget(self.update_notice)
        self.status = text("请选择素材开始导入。", True)
        center_notice_text(self.status)
        self.status.setAccessibleName("任务状态")
        self.status.setMaximumHeight(3 * self.status.fontMetrics().lineSpacing())
        right.addWidget(self.status)
        self.progress = WorkflowProgressBar()
        self.progress.setAccessibleName("任务进度")
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(10)
        self.progress.hide()
        right.addWidget(self.progress)
        self.cancel_button = button("取消当前任务", self.cancel_task)
        right.addWidget(self.cancel_button)
        self.retry_button = button("重试上次失败任务", self.retry_last)
        right.addWidget(self.retry_button)
        self.display_status = text(self.display_description, True)
        self.display_status.setWordWrap(False)
        self.display_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        right.addWidget(self.display_status)
        split.addWidget(photos)
        # 强制限制两侧栏宽度：不可拖拽折叠，窄窗口时由画布吸收空间。
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        split.setCollapsible(2, False)
        split.setStretchFactor(1, 1)
        split.setSizes([320, 840, 238])

    def build_stage_0(self, layout):
        layout.addWidget(button("图片库…", self.open_image_library))
        layout.addWidget(button("整卷预检…", self.open_roll_preflight))
        layout.addWidget(text("输入方式"))
        self.input_choice = QComboBox()
        self.input_choice.setAccessibleName("新素材输入方式")
        self.input_choice.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.input_choice.setMinimumContentsLength(8)
        self.input_choice.addItem("拜耳 RGB · 三张 RAW", "rgb")
        self.input_choice.addItem("单色 RGB · 三张 RAW", "mono_rgb")
        self.input_choice.addItem("黑白负片 · 单张 RAW", "bw")
        layout.addWidget(self.input_choice)
        layout.addWidget(button("选择 RAW 文件…", self.import_files))
        layout.addWidget(button("选择素材文件夹…", self.import_folder))
        layout.addWidget(
            text("选择素材后自动归组并处理全部照片。拜耳 RGB 自动识别通道；单色 RGB 按文件名顺序分配 R/G/B。", True)
        )
        self.source_note = text("尚未导入源文件", True)
        self.source_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.source_note)
        self.roles = []
        self.role_host = QWidget()
        roles = QFormLayout(self.role_host)
        roles.setContentsMargins(0, 0, 0, 0)
        roles.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        roles.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        roles.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for role in "RGB":
            choice = QComboBox()
            choice.setAccessibleName(role + " 通道文件")
            choice.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            choice.setMinimumContentsLength(8)
            choice.currentIndexChanged.connect(self.source_roles_changed)
            roles.addRow(role, choice)
            self.roles.append(choice)
        layout.addWidget(self.role_host)
        if RGB_LIGHT_BALANCE_ENABLED:
            layout.addWidget(button("RGB 灯光配平（可选）…", self.open_rgb_balance))
        layout.addWidget(text("机身与镜头"))
        self.equipment_note = text("选择 RAW 后读取器材与内嵌矫正参数。", True)
        self.equipment_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.equipment_note)
        self.lens_correction_button = button("镜头畸变矫正", self.change_lens_correction)
        self.lens_correction_button.setToolTip("使用选定 LCP 或 RAW 内嵌镜头参数；照明不均和暗角使用平场矫正。")
        self.lens_correction_button.setCheckable(True)
        layout.addWidget(self.lens_correction_button)
        self.chromatic_button = button("自动镜头色差矫正", self.change_chromatic_correction)
        self.chromatic_button.setCheckable(True)
        self.chromatic_button.setToolTip("校正边缘红绿、蓝紫通道错位；优先读取镜头配置，可随时关闭对照。")
        layout.addWidget(self.chromatic_button)
        self.lcp_note = text("镜头配置：自动匹配本机 Adobe Camera Raw 数据库，或手动选择 LCP。", True)
        self.lcp_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.lcp_note)
        profile_actions = QHBoxLayout()
        self.lcp_auto = button("自动匹配", self.match_lens_profile)
        self.lcp_choose = button("选择 LCP…", self.choose_lens_profile)
        self.lcp_clear = button("清除", self.clear_lens_profile)
        for control in (self.lcp_auto, self.lcp_choose, self.lcp_clear):
            profile_actions.addWidget(control)
        layout.addLayout(profile_actions)
        self.build_flatfield_tools(layout)
        self.import_button = AttentionButton("应用通道更改")
        self.import_button.setObjectName("primary")
        self.import_button.clicked.connect(self.confirm_import)
        self.import_button.setToolTip("仅在手动更改通道或重试异常照片时使用；正常导入自动继续。")
        self.import_button.hide()
        layout.addWidget(self.import_button)

    def build_stage_1(self, layout):
        # Keep the historical stack/primary-action slot for persisted IDs;
        # visible navigation maps this page to the combined stage below.
        layout.addWidget(text("画幅工具已合并到“画幅与测量”。", True))
        self.frame_next = button(
            "进入画幅与测量", lambda: self.navigate_stage(2), True
        )
        layout.addWidget(self.frame_next)

    def change_output_orientation(self, action):
        from .output_orientation import change_orientation

        photo = self.current_photo()
        if self.tasks.busy or not photo or not photo["initial_job"]:
            return
        self.end_history_gesture()
        if not self.flush_advanced():
            return
        if self.geometry_role != "crop":
            self.finish_selection()
        before = self.project.recipe()
        labels = {"left": "向左旋转 90°", "right": "向右旋转 90°",
                  "flip_horizontal": "水平翻转", "flip_vertical": "垂直翻转"}
        self.project.set_recipe(change_orientation(before, action), label=labels[action])
        self.sync_controls()
        if self.reuse_output_orientation(before):
            return
        self.canvas.fit()
        self.preview_timer.stop()
        self.token += 1
        self.live.invalidate(self.token)
        self.set_preview_updating(False)
        self.request_preview()

    def reuse_output_orientation(self, before):
        """Reorient the current authenticated fit frame and its display snapshot."""
        from .output_orientation import _relative_document
        from .output_orientation_cache import _color_recipe, write_oriented_display_records
        from .workflow_display_cache import orient_display_image

        canvas, shown = self.canvas, self.shown_context or {}
        old_recipe = shown.get("recipe")
        size = shown.get("output_size")
        if (self.closing or self.geometry_role is not None or not canvas.fit_mode
                or self.canvas_stack.currentWidget() is not canvas or canvas.current is None
                or (canvas.photo_lens and canvas.photo_lens.active)
                or getattr(self, "shown_display", None) != (self.display_revision, self.proof_space)
                or not old_recipe or not size):
            return False
        desired = self.preview_context()
        if not desired or any(shown.get(key) != desired.get(key) for key in (
            "photo", "engine", "repair_plan_sha256",
        )):
            return False
        recipe = desired["recipe"]
        previous, direction = old_recipe.get("output_orientation"), recipe.get("output_orientation")
        mode = RESULT_MODES[desired["engine"]]
        if (before.get("output_orientation") == direction
                or _color_recipe(before, mode) != _color_recipe(recipe, mode)
                or _color_recipe(old_recipe, mode) != _color_recipe(recipe, mode)):
            return False
        lease = self.snapshot_store.acquire()
        if lease is None:
            return False
        snapshot = lease.context
        if (any(snapshot.get(key) != shown.get(key) for key in (
            "photo", "engine", "recipe_sha256", "repair_plan_sha256",
        )) or (desired["repair_plan_sha256"] and lease.current.get("outside_mask_changed_pixels") != 0)):
            lease.release()
            return False

        self.preview_timer.stop()
        self.tone_preview_timer.stop()
        self.tone_settle_timer.stop()
        self._discard_pending_tone_frame()
        self.preview_scopes.cancel()
        self.token += 1
        token = self.token
        self.live.invalidate(token)
        self.set_preview_updating(False)
        self.preview_activity.start(token, "正在更新预览方向…", stage="display", quiet_for=.18)
        turn = _relative_document(previous, direction)["quarter_turns"]
        context = {**shown, **desired, "generation": token,
                   "output_size": list(size[::-1] if turn % 2 else size)}
        context.pop("visible_engine_binding", None)
        directory = self.live.directory
        image = orient_display_image(canvas.current, previous, direction)
        canvas.set_interactive_image(image, "输出方向预览")
        self.image_presented.emit()
        if (getattr(self, "step", None) == 0
                and hasattr(self, "_has_pending_flatfield_preview")
                and self._has_pending_flatfield_preview()):
            self._schedule_flatfield_live_preview()
        elif (
            (cur_photo := self.current_photo()) is not None
            and cur_photo.get("initial_job")
            and self.project.source_job(cur_photo) is None
            and hasattr(self, "_schedule_flatfield_hd_preview")
        ):
            self._schedule_flatfield_hd_preview()

        def read():
            try:
                return write_oriented_display_records(
                    directory, token, lease, previous, direction, reference_deferred=True,
                )
            finally:
                lease.release()

        def complete(_, result):
            records, step = result
            frame = {"token": token, "records": records}
            if self.closing or token != self.token or not self._preview_recipe_matches(context):
                self.live.discard(frame)
                return
            quality = dict(shown.get("preview_quality", {}))
            # The old replay receipt describes the pre-permutation grid.
            quality.pop("repair_replay", None)
            quality.update(
                orientation_proxy=step > 1,
                approximate=step > 1 or quality.get("approximate") is True,
                label="已更新预览方向",
            )
            context["preview_quality"] = quality
            diagnostic_event("preview_orientation_reused", token=token, sample_step=step)
            self.load_records(*records, sample_step=step, temporary=frame, context=context)

        def failed(_, message):
            if not self.closing and token == self.token and self._preview_recipe_matches(context):
                diagnostic_event("preview_orientation_reuse_failed", token=token, message=message)
                self.request_preview()

        work = Work(token, read)
        work.signals.done.connect(complete)
        work.signals.failed.connect(failed)
        self.pool.start(work)
        return True

    def build_stage_2(self, layout):
        from .workflow_parameter_reset import add_parameter_reset

        self.meter_tools = QWidget()
        body = QVBoxLayout(self.meter_tools)
        body.setContentsMargins(0, 0, 0, 0)
        self.frame_toggle = DisclosureButton("画幅与输出裁切")
        self.frame_toggle.setAccessibleName("展开画幅与输出裁切")
        body.addWidget(self.frame_toggle)
        self.frame_tools = QWidget()
        frame = QVBoxLayout(self.frame_tools)
        frame.setContentsMargins(0, 0, 0, 0)
        frame.setSpacing(9)
        self.source_info = text("完成首次导入后，可查看完整源画幅与实际尺寸。", True)
        frame.addWidget(self.source_info)
        frame.addWidget(button("平场矫正…", self.open_flatfield_tools))
        frame.addWidget(text("旋转与翻转也可使用画面上方工具栏。", True))
        self.orientation_note = text("输出方向：原始方向", True)
        frame.addWidget(self.orientation_note)
        self.frame_inspect = button("查看完整源画幅", lambda: self.begin_selection("inspect"))
        frame.addWidget(self.frame_inspect)
        self.frame_crop = button("裁切、拉直与旋转…", self.open_crop_tools)
        frame.addWidget(self.frame_crop)
        frame.addWidget(text("输出裁切在各色彩引擎间共用。", True))
        body.addWidget(self.frame_tools)
        self.frame_tools.hide()
        self.frame_toggle.toggled.connect(self.frame_tools.setVisible)
        self.measurement_method = QComboBox()
        self.measurement_method.setAccessibleName("密度测量算法")
        self.measurement_method.addItem("NegPy 原生测量 · 默认", "negpy")
        self.measurement_method.addItem("分区密度测量 · 实验", "zonal")
        self.measurement_method.addItem("智能分区测量", "smart_zonal")
        self.measurement_method.currentIndexChanged.connect(self.measurement_method_changed)
        body.addWidget(self.measurement_method)
        self.measurement_method_note = text(
            "默认使用 NegPy 完整原生测量。分区、非矩形选区与异常排除可在实验模式中选用。", True
        )
        body.addWidget(self.measurement_method_note)
        self.meter_highlight_summary = text("", True)
        body.addWidget(self.meter_highlight_summary)
        self.meter_highlight_actions = self.add_metered_highlight_actions(body)
        self.shape_choice = QComboBox()
        self.shape_choice.setAccessibleName("测量选区形状")
        for value, name in (
            ("rectangle", "矩形"),
            ("rounded_rectangle", "圆角矩形"),
            ("ellipse", "椭圆"),
            ("polygon", "手绘套索"),
        ):
            self.shape_choice.addItem(name, value)
        self.shape_choice.setCurrentIndex(0)
        self.shape_choice.currentIndexChanged.connect(self.selection_shape_changed)
        body.addWidget(self.shape_choice)
        body.addWidget(
            button("绘制密度测量区", lambda: self.begin_selection("include"))
        )
        self.frame_meter_button = button(
            "框选有效画幅并测量中心 80%", lambda: self.begin_selection("frame_meter")
        )
        body.addWidget(self.frame_meter_button)
        self.frame_meter_note = text("", True)
        body.addWidget(self.frame_meter_note)
        self.exclude_meter_button = button("减去不良区域", lambda: self.begin_selection("exclude"))
        body.addWidget(self.exclude_meter_button)
        self.advanced_button(body, 2, "密度测量高级参数…")
        self.protect_meter_button = button("保护正常区域（矩形）", lambda: self.begin_selection("protect"))
        body.addWidget(self.protect_meter_button)
        self.clear_meter_button = button("清除排除与保护", self.clear_exclusions)
        body.addWidget(self.clear_meter_button)
        self.confirm_candidates_button = AttentionButton("确认候选并加入排除")
        self.confirm_candidates_button.clicked.connect(self.confirm_candidates)
        body.addWidget(self.confirm_candidates_button)
        self.zones_note = text("分区密度 · 8 × 12；RGB 三通道共用支持区域。", True)
        body.addWidget(self.zones_note)
        grid_controls = QHBoxLayout()
        self.meter_grid_button = button("显示分区网格与数值", self.show_meter_grid)
        self.meter_grid_reset = button("复位默认", self.reset_meter_grid)
        self.meter_grid_reset.setToolTip("恢复 8 × 12 分区、每区 2 × 2 子块，保留测量范围与排除设置。")
        grid_controls.addWidget(self.meter_grid_button, 1)
        grid_controls.addWidget(self.meter_grid_reset)
        body.addLayout(grid_controls)
        self.avoidance = QComboBox()
        self.avoidance.setAccessibleName("异常处理方式")
        for value, name in (
            ("suggest", "只给建议 · 默认"),
            ("exclude", "自动避让 · 可选"),
            ("off", "关闭异常建议"),
        ):
            self.avoidance.addItem(name, value)
        self.avoidance.currentIndexChanged.connect(self.avoidance_changed)
        self.avoidance_reset = add_parameter_reset(body, self.avoidance, "suggest", "异常处理方式")
        body.addWidget(text("避让只改变测量支持，不修补图像，也不改变输出裁切。", True))
        layout.addWidget(self.meter_tools)
        self.meter_note = text("先核对导入，随后可绘制源坐标选区。", True)
        layout.addWidget(self.meter_note)
        self.meter_apply = button("刷新测量预览", self.apply_metering, True)
        layout.addWidget(self.meter_apply)

    def spin(self, layout, name, low, high, step, value, callback, *, control_type=ScrubberControl):
        control = control_type(name, low, high, step, value)
        control.valueChanged.connect(callback)
        layout.addWidget(control)
        return control

    def build_stage_3(self, layout):
        from negpy.features.exposure.logic import TEMP_MAX_KELVIN, TEMP_MIN_KELVIN, TEMP_REF_KELVIN
        from .film_ui import NativeFilmSelector
        from .motion_sliders import JellySliderControl
        from .workflow_parameter_reset import add_parameter_reset

        self.film_label = text("C-41 胶片配置 · 负片密度域")
        layout.addWidget(self.film_label)
        film_choice = QComboBox()
        layout.addWidget(film_choice)
        self.native_film = NativeFilmSelector(choice=film_choice)
        self.paper = QComboBox()
        self.paper.setAccessibleName("印相相纸")
        self.engine_choice.bind_paper(self.paper)
        self.paper.currentIndexChanged.connect(self.paper_changed)
        self.paper_label = text("印相相纸")
        layout.addWidget(self.paper_label)
        self.paper_reset = add_parameter_reset(layout, self.paper, "neutral", "印相相纸")
        self.native_film.setObjectName("nativeFilmSelector")
        self.native_film.changed.connect(self.profile_changed)
        layout.addWidget(self.native_film)
        self.film_note = text("", True)
        layout.addWidget(self.film_note)
        self.print_kelvin = self.spin(
            layout, "印相色温（K）", TEMP_MIN_KELVIN, TEMP_MAX_KELVIN, 50, TEMP_REF_KELVIN,
            self.print_kelvin_changed,
        )
        self.print_kelvin.setToolTip("NegPy 原生负片印相滤色，沿原生色温轴调节品红与黄色")
        spec = TEMPERATURE_SPEC
        self.temperature = self.spin(
            layout, "正像色温（K）", spec.low, spec.high, spec.step, spec.default,
            lambda value: self.color_slider_changed(TEMPERATURE_SPEC, value),
        )
        self.temperature.setToolTip("NegPy 正像色温；5500 K 为中性")
        spec = HUE_SPEC
        self.hue = self.spin(
            layout, spec.title, spec.low, spec.high, spec.step, spec.default,
            lambda value: self.color_slider_changed(HUE_SPEC, value),
        )
        self.hue.setToolTip("旋转整张正像的色相；0° 为原色")
        print_ev = PRINT_EXPOSURE_SPEC
        self.print_exposure = self.spin(
            layout, print_ev.title, print_ev.low, print_ev.high, print_ev.step, print_ev.default,
            lambda value: self.native_print_control_changed(print_ev, value),
        )
        print_exposure_help = (
            "根据三张 RAW 的印相前密度计算亮度，输出编码前等比例调整 RGB，保留原有色彩。"
            "负值压暗正像并展开 RAW 仍有数据的亮部，正值提亮。"
        )
        self.print_exposure.setToolTip(print_exposure_help)
        self.print_exposure.label.setToolTip(print_exposure_help)
        self.print_exposure.slider.setToolTip(print_exposure_help)
        self.print_exposure.slider.setAccessibleDescription(print_exposure_help)
        self.exposure = self.spin(
            layout, "正像曝光（EV）", -4, 4, 0.1, 0, self.tone_changed
        )
        exposure_help = (
            "调整转换后正像的整体亮度。NegPy 的相纸曲线前曝光请用「印相曝光（EV）」。"
        )
        self.exposure.setToolTip(exposure_help)
        self.exposure.label.setToolTip(exposure_help)
        self.exposure.slider.setToolTip(exposure_help)
        self.exposure.slider.setAccessibleDescription(exposure_help)
        self.tonal_toggle = DisclosureButton("按明度调整", expanded=True)
        layout.addWidget(self.tonal_toggle)
        self.tonal_body = QWidget()
        tonal_layout = QVBoxLayout(self.tonal_body)
        tonal_layout.setContentsMargins(0, 0, 0, 0)
        self.tonal_controls = {}
        for key, name, example in (
            ("shadow_ev", "暗部", "调节深色毛发或阴影里的物体。"),
            ("midtone_ev", "中间调", "调节中等亮度的肤色、墙面或织物。"),
            ("highlight_ev", "亮部", "调节明亮布料或天空的亮度。"),
        ):
            control = self.spin(
                tonal_layout, name + "（EV）", -2, 2, 0.05, 0,
                lambda value, field=key: self.tonal_exposure_changed(field, value),
            )
            help_text = example + "作用强度随像素明度平滑过渡，向右提亮，向左压暗。"
            control.setToolTip(help_text)
            control.label.setToolTip(help_text)
            control.slider.setToolTip(help_text)
            control.slider.setAccessibleDescription(help_text)
            self.tonal_controls[key] = control
        self.tonal_toggle.toggled.connect(self.tonal_body.setVisible)
        layout.addWidget(self.tonal_body)
        self.contrast = ScrubberControl("反差", 50, 180, 1, 115)
        self.contrast_label = self.contrast.label
        self.contrast.valueChanged.connect(self.tone_changed)
        layout.addWidget(self.contrast)
        self.split_grade_controls = {}
        for spec in NATIVE_SPECS:
            if spec.key not in ("exposure.shadow_grade", "exposure.highlight_grade"):
                continue
            control = self.spin(
                layout, spec.title + "（R）", spec.low, spec.high, spec.step, spec.default,
                lambda value, field=spec: self.native_print_control_changed(field, value),
            )
            control.setObjectName(spec.key)
            help_text = "在整体 ISO-R 上调节这一段的印相反差。负值更硬，正值更柔和。"
            control.setToolTip(help_text)
            control.slider.setAccessibleDescription(help_text)
            self.split_grade_controls[spec.key] = control
        self.headroom_strength = self.spin(
            layout, "全图高光保留（%）", 0, 100, 1, 0, self.headroom_strength_changed,
        )
        self.headroom_strength.reset_button.clicked.connect(self.reset_legacy_highlight)
        self.local_headroom = self.spin(
            layout, "选区追加找回（%）", 0, 100, 1, 0,
            lambda value: self.headroom_strength_changed(value, local=True),
        )
        self.local_headroom_note = text("", True)
        layout.addWidget(self.local_headroom_note)
        self.tone_highlight_actions = self.add_metered_highlight_actions(layout)
        self.color_box = QWidget()
        color_outer = QVBoxLayout(self.color_box)
        color_outer.setContentsMargins(0, 0, 0, 0)
        self.balance_toggle = DisclosureButton("RGB 通道平衡")
        color_outer.addWidget(self.balance_toggle)
        self.balance_body = QWidget()
        colors = QVBoxLayout(self.balance_body)
        colors.setContentsMargins(0, 0, 0, 0)
        self.balance = {}
        for key, name in (
            ("red_ev", "R 通道平衡（EV）"),
            ("green_ev", "G 通道平衡（EV）"),
            ("blue_ev", "B 通道平衡（EV）"),
        ):
            self.balance[key] = self.spin(
                colors, name, -2, 2, 0.01, 0, self.tone_changed
            )
        color_outer.addWidget(self.balance_body)
        self.balance_body.hide()
        self.balance_toggle.toggled.connect(self.balance_body.setVisible)
        layout.addWidget(self.color_box)
        self.nikon_box = QWidget()
        nikon = QVBoxLayout(self.nikon_box)
        nikon.setContentsMargins(0, 0, 0, 0)
        nikon.addWidget(text("CMS 已启用，fixed 默认关闭。", True))
        self.fixed = QCheckBox("官方链路 fixed 曲线复现")
        self.fixed.toggled.connect(self.tone_changed)
        self.fixed_reset = add_parameter_reset(nikon, self.fixed, False, "fixed 曲线")
        self.fixed_strength = self.spin(
            nikon, "fixed 强度（%）", 0, 100, 1, 50, self.tone_changed
        )
        layout.addWidget(self.nikon_box)
        self.high_box = QWidget()
        high = QVBoxLayout(self.high_box)
        high.setContentsMargins(0, 0, 0, 0)
        self.highlight = QCheckBox("启用高光找回 · 独立功能")
        self.highlight.toggled.connect(self.tone_changed)
        self.highlight_reset = add_parameter_reset(high, self.highlight, False, "高光找回")
        self.highlight_strength = self.spin(
            high, "高光找回强度（%）", 0, 100, 5, 50, self.tone_changed, control_type=JellySliderControl
        )
        high.addWidget(
            button("绘制高光参考区", lambda: self.begin_selection("highlight"))
        )
        self.highlight_effect_draw = button(
            "添加高光作用区", lambda: self.begin_selection("highlight_effect")
        )
        high.addWidget(self.highlight_effect_draw)
        self.highlight_effect_clear = button("恢复高光全图作用", self.clear_highlight_effect)
        high.addWidget(self.highlight_effect_clear)
        self.highlight_effect_feather = self.spin(
            high, "作用区羽化半径（源像素）", 0, 512, 1, 64,
            self.highlight_effect_feather_changed,
        )
        self.highlight_effect_feather.setToolTip(
            "边缘会自动柔化；此值在自动柔化基础上向外增加羽化，单位为源像素。"
        )
        high.addWidget(
            button(
                "绘制人物／中间调保护",
                lambda: self.begin_selection("highlight_protect"),
            )
        )
        self.highlight_note = text(
            "默认参考当前测量区域，可另选局部；保护区由人工绘制。", True
        )
        high.addWidget(self.highlight_note)
        self.highlight_effect_note = text(
            "添加作用区后按画面亮度筛选高光；保护区内减弱高光找回。", True
        )
        high.addWidget(self.highlight_effect_note)
        layout.addWidget(self.high_box)
        self.engine_note = text("", True)
        layout.addWidget(self.engine_note)
        self.advanced_button(layout, 3, "印相、曲线与高光高级参数…")
        self.save_button = button("生成完整版本（可选）", self.save_version)
        layout.addWidget(self.save_button)

    def build_stage_4(self, layout):
        from .workflow_crop_ui import install_crop_panel

        self.repair_button = button("PURE Neg 除尘与审核…", self.start_repair, True)
        from .repair_detection import DetectionSettings

        self.repair_detection = DetectionSettings()
        self.repair_detection.selection_changed.connect(self._sync_detection_button)
        layout.addWidget(self.repair_detection)
        layout.addWidget(self.repair_button)
        layout.addWidget(button("恢复已有除尘审核", self.resume_repair))
        self.repair_status_note = text("", True)
        layout.addWidget(self.repair_status_note)
        layout.addWidget(
            text("调整参数自动保存；打开除尘时自动准备当前完整版本，确认后回到工作台。", True)
        )
        layout.addWidget(button("整卷预检…", self.open_roll_preflight))
        install_crop_panel(self, layout, 4)
        self.advanced_button(layout, 4, "细节、暗角与几何高级参数…")
        self.retouch_save = button("生成完整版本（可选）", self.save_version)
        layout.addWidget(self.retouch_save)

    def build_stage_5(self, layout):
        layout.addWidget(text("TIFF · 16-bit · 嵌入实际 ICC"))
        self.export_note = text("请在照片列表选择要导出的照片", True)
        layout.addWidget(self.export_note)
        self.export_engines_button = button("按照片选择导出版本…", self.choose_export_engines)
        layout.addWidget(self.export_engines_button)
        self.export_directory = QLineEdit(
            str(self.project.workspace.root / "deliveries")
        )
        self.export_directory.setAccessibleName("导出目录")
        layout.addWidget(self.export_directory)
        layout.addWidget(button("选择导出目录…", self.choose_export_directory))
        self.export_button = button("导出所选照片", self.export_selected, True)
        layout.addWidget(self.export_button)
        self.export_old_highlight_button = button(
            "导出当前照片的已保存旧版", self.export_previous_highlight
        )
        self.export_old_highlight_button.setToolTip("导出升级前保存的成片及其已确认除尘。")
        self.export_old_highlight_button.hide()
        layout.addWidget(self.export_old_highlight_button)
        layout.addWidget(text("参数自动保存；导出时自动生成当前配方的完整 TIFF，同名文件不会覆盖。", True))

    def build_stage_6(self, layout):
        from .workflow_light_table import ProjectLightTable

        self.light_table = ProjectLightTable(self)
        self.light_table_current = button("查看当前照片", self.light_table.open_current, True)
        self.light_table_roll = button("整卷观片", self.light_table.open_roll)
        self.light_table_files = button("打开图像文件…", self.light_table.open_files)
        layout.addWidget(self.light_table_roll)
        layout.addWidget(self.light_table_files)
        self.light_table_note = text("单张可用放大镜检查细节。整卷可挑选要导出的照片。", True)
        layout.addWidget(self.light_table_note)

    def current_photo(self):
        return self.project.photo() if self.project.data["current"] else None

    @property
    def advanced_panel(self):
        return self.advanced_panels.get(getattr(self, "step", 3))

    def advanced_button(self, layout, stage, title):
        panel = AdvancedPanel(default_expanded=stage == 2, live_tone=stage in (2, 3))
        panel.expand_all_button.setAccessibleName(title)
        self.advanced_buttons[stage] = panel.expand_all_button
        panel.recipe_changed.connect(
            lambda recipe, stage=stage: self.advanced_recipe_changed(recipe, stage)
        )
        self.advanced_panels[stage] = panel
        layout.addWidget(panel)

    def open_advanced(self, stage):
        photo = self.current_photo()
        if not photo or not photo["initial_job"] or self.tasks.busy:
            return
        if self.step != stage:
            self.navigate_stage(stage)
        if self.step != stage:
            return
        self.sync_controls()
        panel = self.advanced_panels[stage]
        panel.expand_all()
        self.pages.widget(stage).ensureWidgetVisible(panel)

    def flush_advanced(self):
        panel = self.advanced_panel
        return panel.apply_changes() if panel else True

    def close_advanced(self):
        if not self.flush_advanced():
            self.status_message("请先修正左侧参数组合。")
            return
        if self.advanced_panel:
            self.advanced_panel.collapse_all()

    def advanced_recipe_changed(self, recipe, stage):
        photo = self.current_photo()
        if not photo or self.advanced_contexts.get(stage) != (
            photo["id"],
            photo["engine"],
            self.step,
        ):
            return
        self.advanced_applying = True
        try:
            self.apply_advanced_recipe(recipe, stage)
        finally:
            self.advanced_applying = False

    def apply_advanced_recipe(self, recipe, stage):
        """Publish a validated sidebar edit, invalidating any old preview."""
        try:
            if recipe == self.project.recipe():
                return
            if stage in (2, 3):
                self.project.set_recipe(recipe)
                self.sync_tone_controls()
                self.schedule_tone_preview()
                return
            self.preview_timer.stop()
            self.token += 1
            self.live.invalidate(self.token)
            self.project.set_recipe(recipe)
            self.sync_controls()
            self.mark_preview_pending()
            self.request_preview()
        except Exception as error:
            self.error(error)
            self.sync_controls()

    def status_message(self, message):
        if not self.closing:
            message = str(message)
            self.status.setText(message)
            self.status.setToolTip(message)

    def set_preview_updating(self, updating):
        if not hasattr(self, "preview_overlay"):
            return
        if not updating:
            self.preview_overlay.hide()
            return
        self.preview_overlay.fit_to_width(max(150, self.canvas_stack.width() - 32))
        self.preview_overlay.move(
            max(0, (self.canvas_stack.width() - self.preview_overlay.width()) // 2), 12
        )
        self.preview_overlay.show()
        self.preview_overlay.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "preview_overlay") and self.preview_overlay.isVisible():
            self.set_preview_updating(True)
        if hasattr(self, "preview_notice") and self.preview_notice.isVisible():
            self.show_preview_notice(self.preview_notice.text())

    def error(self, message):
        self.last_error = str(message)
        self.status_message("未完成：" + str(message))

    def sync_drawing_hint(self):
        message = ""
        if self.geometry_role is not None and self._measurement_hint_timer.isActive():
            self._measurement_hint_timer.stop()
            self._measurement_hint_photo = None
            self._measurement_hint_text = ""
        if getattr(self, "step", None) == 2 and not self.selection.points:
            if self.geometry_role == "import_roi":
                message = "未能自动识别有效画面\n请框选有效画幅，松开后测量中心约 80%。完成测量后才能进入下一步。"
            elif self.geometry_role == "frame_meter":
                message = "请框选有效画幅\n松开后测量画幅中心约 80%。"
            elif self.geometry_role == "include":
                message = "请绘制密度检测区域\n从画面内按住鼠标拖动，松开后开始测量。"
            elif (self.geometry_role is None and self.current_photo()
                  and self._measurement_hint_timer.isActive()
                  and self.current_photo()["id"] == self._measurement_hint_photo
                  and not self.tasks.busy):
                message = self._measurement_hint_text
        self.canvas_stack.set_drawing_hint(message)

    def clear_measurement_hint(self):
        self._measurement_hint_timer.stop()
        self._measurement_hint_photo = None
        self._measurement_hint_text = ""
        if not self.closing:
            self.sync_drawing_hint()

    def stage_toggled(self, index, checked):
        """Apply a selected stage once for mouse, keyboard and accessibility."""
        if not checked or not hasattr(self, "step"):
            return
        target = canonical_stage(index)
        if target == self.step:
            # The historical hidden stage 1 aliases the visible stage 2.
            if target != index:
                self.stage_buttons[target].setChecked(True)
            return
        self.navigate_stage(target)

    def navigate_stage(self, index, *, start_crop=False):
        index = canonical_stage(index)
        photo = self.current_photo()
        if index == self.step and (self.geometry_role or self._straighten_panel is not None):
            return
        if index != LIGHT_TABLE_STAGE and index > 2 and photo and not photo["initial_job"] and not self.tasks.busy:
            # An undetected first frame must be explicitly located before
            # its density can be measured. Reopen the same source-bound
            # locator if the user exited it and then tries to continue.
            pending = getattr(self, "_import_roi_retry", None)
            locating = self.geometry_role == "import_roi"
            if not locating and pending:
                from .workflow_import_roi import offer_import_roi

                try:
                    locating = offer_import_roi(self, pending, "No reliable picture rectangle")
                except (OSError, TypeError, ValueError):
                    # The temporary locator may have been removed. A normal
                    # import retry can create a fresh, source-bound locator.
                    self.__dict__.pop("_import_roi_retry", None)
            if locating:
                self.stage_buttons[2].setChecked(True)
                self.region_done.remind()
                self.sync_drawing_hint()
                self.status_message("请在有效画面内拖出矩形密度检测区域，完成测量后才能进入下一步")
                return
        if stage_presentation(index)[0] > stage_presentation(self.step)[0] and self.remind_pending_drawing():
            self.stage_buttons[self.step].setChecked(True)
            return
        if index not in (0, LIGHT_TABLE_STAGE) and photo and not photo["initial_job"]:
            if self.tasks.busy:
                self.stage_buttons[self.step].setChecked(True)
                self.status_message("请等待当前任务完成。")
            else:
                self.set_stage(0)
                self.auto_import.enqueue([photo["id"]])
                self.schedule_import_preview()
                self.status_message(photo.get("import_error") or "照片正在自动准备，完成后即可进入下一步。")
            return
        self.set_stage(index, start_crop=start_crop, navigation=True)

    def remind_pending_drawing(self):
        if self.geometry_role not in (None, "inspect", "meter_grid"):
            self.region_done.remind()
            self.status_message("请先完成或退出当前绘制，再进入下一步。")
            return True
        if self._straighten_panel is not None:
            self._straighten_panel.draw_straighten.remind()
            self.status_message("请先画完参照线或退出画线拉直。")
            return True
        return False

    def set_stage(self, index, *, start_crop=False, navigation=False):
        self.end_history_gesture()
        try:
            index = canonical_stage(index)
        except ValueError:
            return
        if index != 2 and self._measurement_hint_timer.isActive():
            self.clear_measurement_hint()
        if not self.flush_advanced():
            if hasattr(self, "step"):
                self.stage_buttons[self.step].setChecked(True)
            return
        for panel in self.advanced_panels.values():
            panel.cancel_pending()
        previous_stage = getattr(self, "step", None)
        had_stage = previous_stage is not None
        if had_stage and previous_stage == 0 and index != 0:
            timer = getattr(self, "_flatfield_commit_timer", None)
            if timer is not None and timer.isActive():
                timer.stop()
                self._commit_flatfield_live(trigger_render=False)
        if had_stage and previous_stage != index:
            self.canvas.set_interactive_image(None)
            self.tone_visible_context = None
        try:
            route_changed = self.project.enter_stage(index)
        except OSError as error:
            if had_stage:
                self.stage_buttons[previous_stage].setChecked(True)
            self.error(error)
            return
        if route_changed:
            self.invalidate_engine_preview()
        from .workflow_materials import stable_material_layout

        # Route validation and persistence have succeeded. Submit the lens before
        # Qt starts laying out the incoming page so the compositor can move it.
        self.stage_navigation.select(index, animate=had_stage, refresh_actions=False)
        stage_only = (navigation and had_stage and not route_changed and not self._tone_sync_pending
                      and self.geometry_role is None and self._straighten_panel is None)
        with stable_material_layout(self, defer_sync=had_stage):
            self.step = index
            self.primary_stack.show()
            self.pages.setCurrentIndex(index)
            self.primary_stack.setCurrentIndex(index)
            self.stage_buttons[index].setChecked(True)
            number, title = stage_presentation(index)
            self.stage_title.setText(f"{number:02d}  {title}")
            if self.geometry_role == "crop" and not route_changed and not start_crop:
                # Backward stage navigation can confirm an active crop just
                # like the Done button, including its already sampled RGB16.
                self.leave_selection()
            else:
                self.finish_selection()
            if stage_only:
                self.sync_stage_controls(self.current_photo())
            else:
                self.sync_controls()
            if route_changed:
                self.refresh_photos()
        if had_stage and previous_stage != index:
            self.stage_navigation.refresh_stage_actions()
            self.header_beam.pulse()
            if index in (2, 3) and not route_changed and not start_crop:
                self.capture_feedback.schedule_displayed_base()
        photo = self.current_photo()
        needs_source_rebuild = bool(
            previous_stage == 0
            and index != 0
            and photo
            and photo.get("initial_job")
            and self.project.source_job(photo) is None
            and not self.tasks.busy
        )
        if start_crop:
            self.begin_selection("crop")
        elif needs_source_rebuild:
            self.preview_timer.stop()
            self.save_version()
        elif route_changed and had_stage and photo and photo["initial_job"]:
            self.preview_timer.stop()
            self.request_engine_preview()
        if index == 0:
            self.schedule_import_preview()
        elif index == 3 and previous_stage != index and not needs_source_rebuild:
            self.queue_idle_previews()

    def add_metered_highlight_actions(self, layout):
        row = QHBoxLayout()
        apply = button("将识别高光用于找回", lambda: self.change_metered_highlight_scope(clear=False))
        clear = button("取消限定", lambda: self.change_metered_highlight_scope(clear=True))
        clear.setAccessibleName("取消识别高光的找回范围")
        clear.setToolTip("取消选区追加找回，沿用全图高光保留。全图为零时可恢复先前启用的手动参考。")
        row.addWidget(apply, 1)
        row.addWidget(clear)
        layout.addLayout(row)
        apply.hide()
        clear.hide()
        return apply, clear

    def change_metered_highlight_scope(self, *, clear):
        if self.tasks.busy or not self.flush_advanced():
            return
        try:
            if clear:
                self.project.clear_metered_highlights()
            else:
                self.project.apply_metered_highlights()
            self.sync_controls()
            self.refresh_selection_preview()
            self.request_preview()
            self.status_message("已取消识别高光的找回范围。" if clear else
                                "已将识别区域用于高光找回，可在「转换调色」调整强度。")
        except (ValueError, OSError) as error:
            self.error(error)

    def sync_metered_highlights(self, photo, method, receipt):
        visible = bool(photo and photo["engine"] == "native" and photo["source_mode"] == "rgb"
                       and method in ("smart_zonal", "zonal"))
        evidence = receipt.get("highlight_evidence") or {}
        state = self.project.metered_highlight_state(receipt) if visible else "unavailable"
        sampled = evidence.get("sample_count", 0)
        found = evidence.get("highlight_count", 0)
        summary = "在「画幅与测量」刷新测量预览，可查看当前选区的正片高光。"
        if sampled:
            summary = "当前选区未检出连续的正片高光。"
            if found:
                summary = (f"正片高光占有效采样的 {found / sampled:.1%}。"
                           "紫色实线标示负片厚端的位置，黄色虚线标示异常候选。")
                outlined = evidence.get("outlined_count", evidence["mapped_count"])
                if outlined < found:
                    summary += f" 紫线示意其中 {outlined:,} / {found:,} 个采样点。"
                beyond = evidence["outside_dense_count"]
                if beyond:
                    summary += f" 有 {beyond:,} 个高光采样点在至少两路超出测量厚端。"
        if state == "outdated":
            summary += " 请核对当前测量后更新高光范围。"
        self.meter_highlight_summary.setText(summary)
        self.meter_highlight_summary.setToolTip(
            "在负片薄端与厚端之间，至少两路接近厚端且空间连续的区域会被标出。"
            "紫线用于定位。实际找回强度随负片密度和有效选区边缘平滑过渡。"
            "越过厚端表示超出本次测量的密度范围。RAW 是否剪切需查看原始采集。"
        )
        self.meter_highlight_summary.setVisible(visible)
        editable = visible and photo["initial_job"] and not self.tasks.busy
        for apply, clear in (self.meter_highlight_actions, self.tone_highlight_actions):
            apply.setVisible(visible)
            apply.setText({"applied": "已将识别高光用于找回",
                           "outdated": "更新高光找回范围"}.get(state, "将识别高光用于找回"))
            apply.setEnabled(bool(editable and (state == "available" or
                                                 state == "outdated" and evidence.get("regions"))))
            apply.setToolTip(summary if not apply.isEnabled() else
                             "将识别范围用于印相高光找回，可在「转换调色」调整强度。未记录在 RAW 中的细节无法恢复。")
            clear.setVisible(visible and state in ("applied", "outdated"))
            clear.setEnabled(bool(editable))

    def refresh_metering_status(self):
        photo = self.current_photo()
        if not photo:
            return
        recipe = self.project.recipe()
        native = photo["engine"] == "native"
        spatial = meter_space(recipe)
        receipt = self.project.metering_receipt() if native else {}
        automatic = receipt.get("report", {})
        boxes = automatic.get("candidate_exclusions", [])
        matches = bool(receipt and recipe.get("roi") == receipt.get("roi")
                       and spatial.get("metering") == receipt.get("metering")
                       and spatial.get("automatic_avoidance") == receipt.get("automatic"))
        self.sync_metered_highlights(photo, recipe.get("measurement_method"), receipt if matches else {})
        smart = recipe.get("measurement_method") == "smart_zonal"
        experimental = recipe.get("measurement_method") == "zonal"
        note = ("实验分区测量：分区与排除支持供各色彩引擎共用。调整后自动更新正像。"
                if experimental else
                "NegPy 原生测量：使用原生端点、色彩与辅助测光规则。修改矩形测量区后自动更新正像。")
        if smart:
            note = "智能分区测量 · 等待当前设置的测量结果。"
            if matches and receipt.get("provider") == "negpy-original":
                note = "智能分区测量 · 完整测量框，已使用 NegPy 原生端点。"
            elif matches and receipt.get("provider") == "smart-masked-native-v1":
                note = "智能分区测量 · 已在保留像素上测量。"
                if receipt.get("retained_fraction") is not None:
                    note += f" 量区有效面积 {receipt['retained_fraction']:.1%}。"
                if receipt.get("endpoint_impact_max"):
                    dense, thin = receipt["endpoint_impact_max"]
                    note += f" 相比完整测量框，厚端最多改变 {dense:.3f} D，薄端最多改变 {thin:.3f} D。"
        if automatic and (experimental or smart):
            summary = ("当前测量" if matches else "上次测量") + f"：{len(boxes)} 个候选片段"
            if smart and automatic.get("fallback") == "diagnostic-unavailable":
                summary = "异常提示未完成，本次密度测量仍然有效。"
            elif smart and automatic.get("fallback"):
                summary += "。候选超出策略范围，请逐处核对并手工圈选。"
            elif automatic.get("application_action") == "suggest":
                summary += "，仅建议，未自动排除。"
            elif automatic.get("fallback"):
                summary += "，避让未应用，已保留原支持。"
            else:
                summary += f"，已自动排除 {len(automatic.get('automatic_exclusions', []))} 个。"
            if not matches:
                summary += " 当前设置等待更新。"
            note += "\n" + summary
        self.meter_note.setText(note)
        self.meter_note.setToolTip("源坐标测量区域：" + str(recipe.get("roi")))
        can_confirm = experimental and 0 < len(boxes) <= 64
        if smart:
            manual = spatial.get("metering", {}).get("excluded_rois", [])
            remaining = {tuple(box) for box in boxes} - {tuple(box) for box in manual}
            can_confirm = bool(remaining and len(remaining) + len(manual) <= 64
                               and automatic.get("application_action") == "suggest" and not automatic.get("fallback"))
        self.confirm_candidates_button.setEnabled(
            bool(photo["initial_job"]) and native and can_confirm and not self.tasks.busy and matches
        )
        self.confirm_candidates_button.set_attention(self.confirm_candidates_button.isEnabled())

    def sync_stage_controls(self, photo):
        """Only these controls depend on the page when the accepted route is unchanged."""
        color = bool(photo and photo["source_mode"] == "rgb" and self.step == 3)
        self.engine_box.setVisible(color)
        self.engine_choice.setEnabled(bool(color and photo["initial_job"] and not self.tasks.busy))
        if photo:
            mode = self.input_choice.currentData()
            bw = photo["source_mode"] == "bw"
            self.context.setText(
                ("黑白 · 单张 RAW" if bw else "单色 RGB · 三张 RAW" if mode == "mono_rgb" else "拜耳 RGB · 三张 RAW")
                + "   |   "
                + ("NegPy · 黑白原生" if bw else "NegPy · 密度测量参考" if self.step == 2 else ENGINES[photo["engine"]])
            )
        self.sync_loupe_button()

    def sync_controls(self):
        self.engine_choice.cancel()
        self.tone_control_sync_timer.stop()
        self._tone_sync_pending = False
        self.loading = True
        photo = self.current_photo()
        busy = self.tasks.busy
        try:
            self.light_table.sync_buttons()
            self.input_choice.setEnabled(not busy)
            self.pages.widget(3).setEnabled(
                bool(photo and photo["initial_job"]) and not busy
            )
            self.pages.widget(4).setEnabled(
                bool(photo and photo["initial_job"]) and not busy
            )
            self.cancel_button.setEnabled(
                (busy and self.tasks.request.get("action") != "repair_confirm")
                or (not busy and self.preview_activity.active)
            )
            failed = getattr(self, "failed_request", {})
            locating_import = self.geometry_role == "import_roi"
            self.retry_button.setEnabled(
                not busy and not locating_import and not self.preview_activity.active
                and (_retryable_task(failed)
                     or getattr(self, "_failed_preview", False))
            )
            self.import_button.setEnabled(bool(photo) and not busy and not locating_import)
            ready = bool(photo and photo["initial_job"])
            grid_available = ready and not busy and photo["engine"] == "native"
            self.frame_meter_button.setEnabled(grid_available)
            uncertain = False
            if ready:
                if "frame_detection_uncertain" not in photo:
                    try:
                        manifest_file = (self.project.workspace.root / "runs" /
                                         photo["initial_job"] / "manifest.json")
                        region = json.loads(manifest_file.read_text()).get("picture_region") or {}
                        photo["frame_detection_uncertain"] = bool(region.get("measurement_only_fallback"))
                    except (OSError, ValueError, TypeError):
                        pass
                roi = photo["measurement"].get("roi")
                uncertain = bool(photo.get("frame_detection_uncertain")) and (
                    roi is None or list(roi) == list(photo["analysis_roi"] or ())
                )
            self.frame_meter_note.setText(
                "未能识别有效画幅，当前使用整张源图的临时测量区。请框选有效画幅。"
                if uncertain else ""
            )
            self.meter_grid_button.setEnabled(grid_available)
            self.meter_grid_reset.setEnabled(grid_available)
            self.import_button.set_attention(False)
            paused = bool(self.project.data.get("auto_import_paused") and photo and not ready)
            self.import_button.setVisible(bool(photo and not ready and (photo.get("import_error") or paused)))
            self.import_button.setText("继续批量处理" if paused else "重新处理此照片")
            self.actual_button.setEnabled(ready)
            self.lens_correction_button.setEnabled(
                bool(photo and ((self.import_lens_context
                     and self.import_lens_context[0] == self.import_preview_context()
                     and self.import_lens_context[1]) or self.project.recipe().get("lens_profile")) and not busy
                     and photo["base"].get("raw_import") != "standard-mono-v1")
            )
            optical_supported = bool(photo and photo["base"].get("raw_import") in
                                     ("standard-crop-v1", "standard-cfa-dng-v1"))
            for control in (self.chromatic_button, self.lcp_auto, self.lcp_choose):
                control.setEnabled(optical_supported and not busy)
            self.lcp_clear.setEnabled(optical_supported and not busy and
                                      bool(self.project.recipe().get("lens_profile")))
            self.native_film.setEnabled(ready and not busy)
            self.native_film.choice.setEnabled(ready and not busy)
            for control in self.orientation_buttons.values():
                control.setEnabled(ready and not busy)
            for control in (
                self.meter_apply,
                self.save_button,
                self.retouch_save,
                self.frame_next,
                self.repair_detection,
                self.repair_button,
            ):
                control.setEnabled(ready and not busy)
            self.sync_photo_selection()
            if not photo:
                self.sync_stage_controls(None)
                self.sync_metered_highlights(None, None, {})
                self.print_exposure.hide()
                self.tonal_toggle.hide()
                self.tonal_body.hide()
                for control in self.split_grade_controls.values():
                    control.hide()
                self.headroom_strength.hide()
                self.local_headroom.hide()
                self.local_headroom_note.hide()
                self.equipment_note.setText("选择 RAW 后读取器材与内嵌矫正参数。")
                self.lens_correction_button.setChecked(False)
                self.chromatic_button.setChecked(False)
                self.meter_tools.setEnabled(False)
                for control in self.advanced_buttons.values():
                    control.setEnabled(False)
                return
            engine = photo["engine"]
            recipe = self.project.recipe()
            self.lens_correction_button.setChecked(bool(recipe.get("lens_correction")))
            self.chromatic_button.setChecked(bool(recipe.get("chromatic_aberration")))
            profile = recipe.get("lens_profile")
            self.lcp_note.setText("镜头配置：" + Path(profile["path"]).name if profile else
                                  "镜头配置：内嵌数据优先；未找到时分析画面边缘。可选用本机 Adobe LCP。")
            if profile and not busy:
                self.lens_correction_button.setEnabled(True)
            orientation = recipe.get("output_orientation", {})
            direction = [f"顺时针 {orientation.get('quarter_turns', 0) * 90}°"]
            if orientation.get("flip_horizontal"):
                direction.append("水平翻转")
            if orientation.get("flip_vertical"):
                direction.append("垂直翻转")
            self.orientation_note.setText(
                "当前照片输出方向：" + " · ".join(direction)
                + "\n方向在各色彩引擎间保持一致；密度选区跟随显示方向。"
            )
            native = engine == "native"
            bw = photo["source_mode"] == "bw"
            self.film_label.setVisible(native and not bw)
            self.native_film.choice.setVisible(native and not bw)
            self.native_film.setVisible(native and not bw)
            self.film_note.setVisible(native and not bw)
            self.native_film.set_document(recipe.get("native_film") if native and not bw else None,
                                          default_context=photo["id"])
            self.film_note.setText(
                "保留当前选区与避让支持；先在胶片校正密度域重新测量，再完成原生印相。"
                if recipe.get("native_spatial_controls")
                else "胶片密度配置独立于印相相纸；数据表配置均标为近似，矩阵随照片配方保存。"
            )
            self.engine_choice.sync(photo)
            for stage, panel in self.advanced_panels.items():
                context = (photo["id"], engine, stage)
                if context != self.advanced_contexts.get(stage):
                    self.advanced_contexts[stage] = context
                    panel.configure(recipe, engine, bw, stage)
                elif (
                    not self.advanced_applying
                    and not panel.timer.isActive()
                    and not panel.error.text()
                    and panel.original != recipe
                ):
                    panel.rebase(recipe)
                panel.setEnabled(ready and not busy)
                panel.setVisible(bool(panel.groups))
            input_mode = ("mono_rgb" if recipe.get("raw_import") == "standard-mono-v1"
                          else photo["source_mode"])
            self.input_choice.setCurrentIndex(self.input_choice.findData(input_mode))
            self.sync_stage_controls(photo)
            raw = photo["base"]["raw"]
            self.source_note.setText("\n".join(Path(p).name for p in raw))
            self.role_host.setVisible(not bw)
            for index, choice in enumerate(self.roles):
                choice.syncItems((Path(path).name, path) for path in raw)
                choice.setCurrentIndex(index if not bw else 0)
                choice.setEnabled(not busy)
            shape = photo["source_shape"]
            self.source_info.setText(
                (
                    f"完整源：{shape[1]} × {shape[0]} 像素\n"
                    if shape
                    else "尚未生成完整源定位图\n"
                )
                + (
                    "黑白单张不需要 RGB 配准。"
                    if bw
                    else "已使用原导入／配准链；请查看边缘确认。"
                )
            )
            self.meter_tools.setVisible(native)
            self.meter_tools.setEnabled(ready and not busy)
            self.meter_apply.setEnabled(ready and native and not busy)
            spatial = meter_space(recipe)
            method = recipe.get("measurement_method", "negpy")
            self.measurement_method.setCurrentIndex(self.measurement_method.findData(method))
            self.measurement_method.setEnabled(ready and native and not busy)
            smart = method == "smart_zonal"
            experimental = method in ("zonal", "smart_zonal")
            self.measurement_method.model().item(self.measurement_method.findData("smart_zonal")).setEnabled(not bw)
            self.avoidance.model().item(self.avoidance.findData("exclude")).setEnabled(not smart)
            self.meter_grid_reset.setToolTip("恢复 8 × 12 显示分区，并保留手工选区。"
                                            if smart else "恢复 8 × 12 分区、每区 2 × 2 子块，保留测量范围与排除设置。")
            self.shape_choice.setEnabled(ready and experimental and not busy)
            if not experimental:
                self.shape_choice.setCurrentIndex(self.shape_choice.findData("rectangle"))
            for control in (self.exclude_meter_button, self.protect_meter_button,
                            self.clear_meter_button, self.confirm_candidates_button,
                            self.meter_grid_button, self.meter_grid_reset, self.avoidance,
                            self.avoidance_reset):
                control.setEnabled(ready and experimental and not busy)
            self.measurement_method_note.setText(
                "NegPy 原生测量：按矩形测量区使用原生端点、色彩与辅助测光规则。实验选区设置已保留，可切换后恢复。"
                if not experimental else
                "实验分区测量：以区域中位数替代原生统计；网格、排除和异常建议会影响测量结果。"
            )
            if smart:
                self.measurement_method_note.setText(
                    "彩色三路共享智能测量。完整矩形沿用 NegPy 原生端点；手工减区后在保留区域测量。异常候选仅供核对。"
                )
                if photo.get("measurement", {}).get("spatial_controls", {}).get("local_masks"):
                    self.measurement_method_note.setText(self.measurement_method_note.text() +
                        " 原实验分区的局部调色蒙版已暂存，切回原模式可恢复。")
            if not experimental and photo.get("measurement", {}).get("spatial_controls", {}).get("local_masks"):
                self.measurement_method_note.setText(
                    "NegPy 原生测量：按矩形区域使用完整原生测光。已有实验局部调色蒙版暂不作用，切回分区实验模式可恢复。"
                )
            for stage, control in self.advanced_buttons.items():
                groups = advanced_groups(recipe, engine, bw, stage)
                control.setEnabled(ready and not busy and bool(groups))
                control.setToolTip(
                    f"{len(groups)} 组、{sum(len(group.specs) for group in groups)} 项参数"
                    if groups
                    else "先绘制密度选区并启用分区测量。"
                )
            zones = spatial.get("metering", {}).get("zones", [8, 12])
            self.zones_note.setText(
                (f"分区密度 · {zones[0]} × {zones[1]}；"
                 + ("黑白实验测量。" if bw else "RGB 三通道共用支持区域。"))
                if experimental else
                "NegPy 原生密度测量 · " + ("黑白矩形测量区。" if bw else "RGB 共用矩形测量区。")
            )
            action = (
                spatial.get("automatic_avoidance", {}).get("action", "suggest")
                if spatial
                else "suggest"
            )
            if spatial and "automatic_avoidance" not in spatial:
                action = "off"
            self.avoidance.setCurrentIndex(self.avoidance.findData(action))
            self.protect_meter_button.setEnabled(ready and experimental and not busy and (not smart or action != "off"))
            self.protect_meter_button.setToolTip("异常建议跳过保护区。手工绘制的排除区仍按你的选择执行。" if smart
                                                else "保护正常区域免于自动避让。")
            self.refresh_metering_status()
            color_values = recipe.get("post_controls", {}).get(RESULT_MODES[engine], {}).get("values", {})
            self.print_kelvin.setVisible(native and not bw)
            self.print_kelvin.setEnabled(ready and not busy and native and not bw)
            if native and not bw:
                from negpy.features.exposure.logic import wb_to_kelvin

                self.print_kelvin.setValue(wb_to_kelvin(*self._print_kelvin_pair(recipe)))
            for control, spec in ((self.temperature, TEMPERATURE_SPEC), (self.hue, HUE_SPEC)):
                control.setVisible(not bw)
                control.setEnabled(ready and not busy)
                control.setValue(color_values.get(spec.key, spec.default))
            print_ev = PRINT_EXPOSURE_SPEC
            self.print_exposure.setVisible(native and not bw)
            if native and not bw:
                values = recipe.get("native_controls", {}).get("values", {})
                self.print_exposure.setValue(values.get(print_ev.key, print_ev.default))
            self.exposure.setValue(recipe["exposure_ev"])
            self.tonal_toggle.setVisible(not bw)
            self.tonal_body.setVisible(not bw and self.tonal_toggle.isChecked())
            self.tonal_body.setEnabled(ready and not busy)
            source_tones = native and native_tonal_supported(recipe)
            self.tonal_toggle.setText("按明度调整 · " + ("负片密度" if source_tones else "正像"))
            self.tonal_toggle.setToolTip(
                "在相纸映射前读取三色 RAW 的负片密度。降低亮部可展开原始素材仍有密度差的区域。"
                if source_tones else "以当前色彩引擎输出的正像亮度区分暗部、中间调和亮部。"
            )
            common = recipe.get("common_positive_controls") or {}
            for key, control in self.tonal_controls.items():
                control.setValue(common.get(key, 0.0))
            self.contrast_label.setText(
                "ISO-R 反差（低值更硬）" if native else "正像反差（18% 锚点）"
            )
            self.contrast.setRange(50 if native else 0.25, 180 if native else 2)
            self.contrast.setDefaultValue(115 if native else 1)
            self.contrast.setSingleStep(1 if native else 0.01)
            output = (
                recipe.get("output_controls", {})
                .get(RESULT_MODES[engine], {})
                .get("values", {})
            )
            self.contrast.setValue(
                recipe.get("native_controls", {})
                .get("values", {})
                .get("exposure.grade", 115)
                if native
                else output.get("contrast", 1)
            )
            print_values = recipe.get("native_controls", {}).get("values", {})
            for key, control in self.split_grade_controls.items():
                control.setVisible(native)
                control.setEnabled(native and ready and not busy)
                if native:
                    control.setValue(print_values.get(key, 0))
            if native:
                from .bw_recipe import bw_papers
                from .professional_controls import native_papers

                self.paper.syncItems((name, key) for key, name in (bw_papers() if bw else native_papers()))
                self.paper.setCurrentIndex(max(0, self.paper.findData(recipe["paper"])))
            self.paper.setVisible(native)
            self.paper_reset.setVisible(native)
            self.paper_label.setVisible(native)
            area = recipe.get("metered_highlight_area")
            metered_scope = bool(area)
            zonal_print = recipe.get("measurement_method") == "zonal" and bool(recipe.get("native_spatial_controls"))
            headroom_route = native and not bw and (metered_scope or uses_native_endpoints(recipe)
                                                     or zonal_print or bool(recipe.get("zonal_global_headroom")))
            offered_recipe = {**recipe, "zonal_global_headroom": True} if zonal_print else recipe
            headroom_supported = headroom_route and native_headroom_supported(offered_recipe)
            legacy_highlight = headroom_supported and bool(recipe.get("highlight_controls")) and not headroom_selected(recipe)
            self.headroom_strength.setVisible(headroom_route)
            self.headroom_strength.setEnabled(ready and not busy and headroom_supported)
            strength = native_headroom_strength(recipe)
            base = area.get("base_strength", 0.) if metered_scope else strength
            self.headroom_strength.setValue(base * 100)
            scoped = headroom_route and metered_scope
            self.local_headroom.setVisible(scoped)
            self.local_headroom_note.setVisible(scoped)
            if scoped:
                from .metered_highlights import metering_binding

                current = area["binding"] == metering_binding(recipe)
                self.local_headroom.setValue(strength * 100)
                self.local_headroom.setEnabled(ready and not busy and headroom_supported and current and base < 1)
                if not headroom_supported:
                    note = "关闭扩散和反差遮罩后可使用负片高光映射。"
                elif not current:
                    note = "测量已变化，当前只用全图保留。重新识别并更新范围后可追加找回。"
                elif base == 1:
                    note = "全图高光保留已达 100%。降低全图强度后可在选区内追加找回。"
                else:
                    note = f"选区内最高找回 {base + (1 - base) * strength:.1%}，轮廓边缘平滑过渡。"
                self.local_headroom_note.setText(note)
                local_help = "用剩余的亮部映射幅度进一步展开选区层次。0% 只使用全图高光保留。"
                self.local_headroom.setToolTip(local_help)
                self.local_headroom.slider.setToolTip(local_help)
                self.local_headroom.slider.setAccessibleDescription(local_help + note)
            if legacy_highlight:
                self.headroom_strength.reset_button.setEnabled(True)
            headroom_help = (
                "用相纸曲线前的负片密度展开全图亮部，沿用当前印相颜色。RAW 采集时已丢失的细节无法恢复。"
                if headroom_supported else
                "分区、扩散或反差遮罩启用时暂不可用。"
            )
            if legacy_highlight:
                headroom_help += "此照片沿用旧版高光处理。拖动滑杆切换到新映射，点击复位关闭旧处理。"
            self.headroom_strength.setToolTip(headroom_help)
            self.headroom_strength.label.setToolTip(headroom_help)
            self.headroom_strength.slider.setToolTip(headroom_help)
            self.headroom_strength.slider.setAccessibleDescription(headroom_help)
            self.color_box.setVisible(not bw)
            for key, control in self.balance.items():
                control.setValue(output.get(key, 0))
            self.nikon_box.setVisible(engine == "nikon")
            fixed = recipe.get("nikon_research_controls", {}).get("fixed_strength", 0)
            self.fixed.setChecked(fixed > 0)
            self.fixed_strength.setValue((fixed or photo["fixed_last_strength"] or 0.5) * 100)
            self.fixed_strength.setEnabled(fixed > 0)
            manual_available = native and (not headroom_route or
                (zonal_print and not metered_scope and not recipe.get("zonal_global_headroom")))
            self.high_box.setVisible(manual_available)
            self.high_box.setEnabled(manual_available)
            high = recipe.get("highlight_controls")
            self.highlight.setChecked(bool(high))
            self.highlight_strength.setValue(
                high["controls"]["strength"] * 100 if high else 50
            )
            self.highlight_strength.setEnabled(bool(high))
            effect_area = (high or {}).get("effect_area")
            self.highlight_effect_feather.setValue(
                effect_area.get("feather_pixels", 64) if effect_area else 64
            )
            self.highlight_effect_feather.setEnabled(bool(effect_area) and ready and not busy)
            self.highlight_effect_clear.setEnabled(bool(effect_area) and ready and not busy)
            self.highlight_effect_draw.setEnabled(ready and not busy)
            self.highlight_effect_note.setText(
                f"已添加 {len(effect_area['include'])} 个作用区，区内按亮度筛选高光。橙色为作用区，青色为参考区，绿色为保护区。"
                if effect_area else
                "高光找回作用于全图。添加作用区后按亮度筛选高光；保护区内减弱找回。"
            )
            self.highlight_note.setText(
                ("正在使用手动高光参考。青色框为参考，绿色框为保护。"
                 if photo.get("highlight_reference_origin") == "manual" else
                 "正在使用自动高光参考。可在源画面内另选局部。")
                if high
                else "默认关闭；启用后建立独立参考，人物保护由人工绘制。"
            )
            if high and photo.get("highlight_reference_aligned"):
                self.highlight_note.setText(
                    self.highlight_note.text()
                    + "\n手工框已按原生分析网格收边。"
                )
            flex_note = (
                "本机资源配方 · 采用已核对的 FlexColor 研究配置。"
                if recipe.get("flex_research_controls")
                else "中性曲线 · 使用公开算法演算，胶片原曲线面板需要本机资源配方。"
            )
            self.engine_note.setText(flex_note if engine == "flex" else "")
            updates = self.project.native_render_updates(photo) if ready else ()
            update_label = "、".join(_NATIVE_RENDER_UPDATE_LABELS[key] for key in updates)
            dirty = self.project.dirty(photo)
            self.canvas_title.setText(
                Path(raw[0]).stem
                + (" · 等待自动处理" if not ready else
                   f" · {update_label}算法已更新，需重新生成完整版本" if updates else
                   " · 调整已自动保存" if dirty else " · 完整版本已就绪")
            )
            self.canvas_title.setToolTip(self.canvas_title.text())
            self._sync_detection_button()
            repair_status = self.project.repair_status(photo)
            self.repair_status_note.setText(repair_status["message"])
            if repair_status["state"] == "incompatible":
                self.canvas_title.setText(self.canvas_title.text() + " · 除尘需重新审核")
                self.canvas_title.setToolTip(repair_status["message"])
            self.repair_button.setText(
                "保存并打开 PURE Neg…" if dirty else "PURE Neg 除尘与审核…")
            self.repair_button.setToolTip(
                f"{update_label}算法已更新。生成新版时保留同来源、同画幅的已确认除尘选区；原版本与审核保留。"
                if updates else
                "保存当前完整分辨率版本后自动打开除尘审核。" if dirty
                else "使用当前保存版本进入 PURE Neg 检测、画笔修整及审核。")
            self.export_old_highlight_button.setVisible(bool(updates))
            self.export_old_highlight_button.setEnabled(bool(updates) and not busy)
        finally:
            self.loading = False
            self.sync_history_actions()
            self.sync_crop_controls()
            self.sync_flatfield_controls()
            self.sync_drawing_hint()

    def refresh_photos(self):
        self.photo_list.blockSignals(True)
        # Keep surviving thumbnail items and their accessibility identity.
        # A saved edit or route change only updates their visible contents.
        identifiers = {photo["id"] for photo in self.project.photos}
        for index in range(self.photo_list.count() - 1, -1, -1):
            item = self.photo_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) not in identifiers:
                self.photo_list.takeItem(index)
        existing = {self.photo_list.item(index).data(Qt.ItemDataRole.UserRole):
                    self.photo_list.item(index) for index in range(self.photo_list.count())}
        current = self.project.data["current"]
        checked = set(self.project.data["checked"])
        saved_jobs = {}
        ready_thumbnails = set()
        for index, photo in enumerate(self.project.photos):
            job = self.project.saved_job(photo)
            if job:
                saved_jobs[photo["id"]] = job
            updates = self.project.native_render_updates(photo, saved=job) if job else ()
            update_label = "、".join(_NATIVE_RENDER_UPDATE_LABELS[key] for key in updates)
            state = (f"{update_label}需重新生成" if updates
                     else "完整版本" if job and not self.project.dirty(photo, saved=job)
                     else "调整已保存" if photo["initial_job"] else self.auto_import.state(photo))
            item = existing.get(photo["id"])
            if item is None:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, photo["id"])
                item.setSizeHint(QSize(180, 54))
                self.photo_list.insertItem(index, item)
            elif self.photo_list.row(item) != index:
                self.photo_list.takeItem(self.photo_list.row(item))
                self.photo_list.insertItem(index, item)
            title = (
                Path(photo["base"]["raw"][0]).stem
                + "\n"
                + ("黑白 · 单张" if photo["source_mode"] == "bw" else "R · G · B")
                + " · " + state
            )
            if item.text() != title:
                item.setText(title)
            thumbnail_job = job or (self.project.workspace.job(photo["initial_job"])
                                    if photo["initial_job"] else None)
            if thumbnail_job:
                path = (
                    self.project.workspace.root
                    / "runs"
                    / thumbnail_job["id"]
                    / ((RESULT_MODES[photo["engine"]] if job else "native") + "-preview.png")
                )
                if path.exists():
                    item.setIcon(QIcon(str(path)))
                    ready_thumbnails.add(photo["id"])
            item.setSelected(photo["id"] in checked)
            if photo["id"] == current:
                self.photo_list.setCurrentItem(item, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.photo_heading.setText(f"照片 · {len(self.project.photos)}")
        self.photo_list.blockSignals(False)
        self.sync_photo_selection()
        self.photo_thumbnails.sync(ready_thumbnails)
        self.queue_idle_previews(saved_jobs)

    def sync_loupe_button(self):
        photo = self.current_photo()
        available = bool(photo and photo["initial_job"] and self.canvas_stack.currentWidget() is self.canvas
                         and self._straighten_panel is None)
        self.loupe_button.setEnabled(available)
        if not available:
            self.loupe_button.setChecked(False)

    def begin_straighten_draw(self, panel):
        """进入画布画线拉直模式；激活时按钮保持高亮，再次点击退出。"""
        if self.tasks.busy:
            return
        if self._straighten_panel is not None:
            self._exit_straighten_draw()
            return
        if not self.current_photo() or self.canvas.current is None:
            self.status_message("请先完成一次预览，再使用画线拉直。")
            return
        if self.geometry_role is not None:
            self.finish_selection()
        self._straighten_panel = panel
        self.sync_loupe_button()
        self._straighten_anchor = None
        panel.draw_straighten.setChecked(True)
        panel.draw_straighten.setText("退出画线拉直")
        panel.draw_straighten.set_attention(True)
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        self.status_message(
            "画线拉直已激活：在画面上沿需要拉平的线拖动，松开即填入拉直角度；"
            "再次点击“画线拉直”可退出。"
        )

    def _exit_straighten_draw(self, message="已退出画线拉直。"):
        panel, self._straighten_panel = self._straighten_panel, None
        self.sync_loupe_button()
        self._straighten_anchor = None
        if self._straighten_line is not None:
            self._straighten_line.clear_line()
            self._straighten_line.hide()
        if panel is not None:
            panel.draw_straighten.setChecked(False)
            panel.draw_straighten.setText(panel.straighten_draw_label)
            panel.draw_straighten.set_attention(False)
        self.canvas.unsetCursor()
        if message:
            self.status_message(message)

    def straighten_draw_event(self, event):
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress and (
            event.button() == Qt.MouseButton.LeftButton
        ):
            self._straighten_anchor = QPointF(event.position())
            if self._straighten_line is None:
                self._straighten_line = StraightenLineOverlay(self.canvas)
            self._straighten_line.setGeometry(self.canvas.rect())
            self._straighten_line.set_line(
                self._straighten_anchor, self._straighten_anchor
            )
            self._straighten_line.show()
            self._straighten_line.raise_()
            return True
        if kind == QEvent.Type.MouseMove and self._straighten_anchor is not None:
            self._straighten_line.set_line(
                self._straighten_anchor, QPointF(event.position())
            )
            return True
        if kind == QEvent.Type.MouseButtonRelease and (
            self._straighten_anchor is not None
        ):
            start, end = self._straighten_anchor, QPointF(event.position())
            panel = self._straighten_panel
            self._exit_straighten_draw(message=None)
            delta = end - start
            if delta.manhattanLength() < 12:
                self.status_message("拖动太短，已取消画线拉直。")
                return True
            # fine_rotation 正值为逆时针：水平线右端下沉的拖动（dy>0）
            # 需要逆时针转正，故直接取屏幕角的 atan2(dy, dx)。
            import math

            angle = math.degrees(math.atan2(delta.y(), delta.x()))
            if abs(angle) > 45:
                # 竖直参照线换算成让画面竖线立正所需的角度。
                angle -= math.copysign(90, angle)
            angle = round(min(45.0, max(-45.0, angle)) / 0.05) * 0.05
            panel.straighten.setValue(angle)
            self.status_message(f"已按拖动方向填入拉直 {angle:g}°；可继续用滑杆微调。")
            return True
        return False

    def photo_list_menu(self, point):
        item = self.photo_list.itemAt(point)
        if item is None or self.tasks.busy:
            return
        photo_id = item.data(Qt.ItemDataRole.UserRole)
        photo = next((p for p in self.project.photos if p["id"] == photo_id), None)
        if photo is None:
            return
        menu = GlassMenu(self.photo_list)
        copy = menu.addAction("复制调整")
        copy.setEnabled(bool(photo["initial_job"]))
        paste = menu.addAction("粘贴调整…")
        paste.setEnabled(bool(photo["initial_job"] and self.adjustment_clipboard
                              and self.adjustment_clipboard["photo_id"] != photo_id))
        reset = menu.addAction("还原所有设置…")
        reset.setEnabled(bool(photo["initial_job"]))
        menu.addSeparator()
        unload_count = len(self.photo_unload_ids(photo_id))
        remove = menu.addAction(
            f"卸载所选 {unload_count} 张照片" if unload_count > 1 else "从列表移除（卸载）"
        )
        try:
            action = menu.exec(self.photo_list.viewport().mapToGlobal(point))
        finally:
            menu.deleteLater()
        if action is copy:
            self.copy_photo_adjustments(photo_id)
        elif action is paste:
            self.paste_photo_adjustments(photo_id)
        elif action is reset:
            self.reset_photo_adjustments(photo_id)
        elif action is remove:
            self.remove_photo_from_list(photo_id)

    def copy_photo_adjustments(self, photo_id):
        from .workflow_adjustment_clipboard import copy_adjustments

        self.end_history_gesture()
        if not self.flush_advanced():
            return
        photo = self.project.photo(photo_id)
        if photo["initial_job"]:
            self.adjustment_clipboard = copy_adjustments(self.project, photo)
            self.status_message("已复制 " + self.adjustment_clipboard["name"] + " 的调整")

    def paste_photo_adjustments(self, photo_id):
        from .workflow_adjustment_clipboard import PasteAdjustmentsDialog, available_groups

        source = self.adjustment_clipboard
        if not source or source["photo_id"] == photo_id or self.tasks.busy:
            return
        self.end_history_gesture()
        if not self.flush_advanced():
            return
        target = self.project.photo(photo_id)
        if not target["initial_job"]:
            return

        def entry(photo):
            engine = self.project.color_engine(photo)
            return (photo["id"], Path(photo["base"]["raw"][0]).stem,
                    available_groups(source, photo, engine))

        checked = set(self.project.data.get("checked") or ())
        others = [entry(photo) for photo in self.project.photos
                  if photo["id"] in checked and photo["initial_job"]
                  and photo["id"] not in (photo_id, source["photo_id"])]
        dialog = PasteAdjustmentsDialog(self, source, entry(target), others)
        try:
            if dialog.exec() != dialog.DialogCode.Accepted:
                return
            groups = dialog.groups()
            updated = self.project.paste_adjustments(source, dialog.targets(), groups)
        except (OSError, ValueError) as error:
            self.error(error)
            return
        finally:
            dialog.deleteLater()

        if updated:
            self.refresh_photos()
            if self.project.data["current"] in updated:
                self.finish_selection()
                self.sync_controls()
                if groups & {"crop", "orientation", "geometry"}:
                    self.canvas.fit()
                self.schedule_preview()
        self.status_message(f"已粘贴调整到 {len(updated)} 张照片" if updated else "所选调整已一致")

    def reset_photo_adjustments(self, photo_id):
        if self.tasks.busy:
            return
        photo = self.project.photo(photo_id)
        if not photo["initial_job"]:
            return
        name = Path(photo["base"]["raw"][0]).stem
        if GlassMessageBox.question(
            self, "还原所有设置",
            f"将 {name} 还原到首次导入状态？这会还原各引擎的调整、裁切和测量选区，"
            "并从当前照片移除已应用的除尘。可撤回，已保存版本保留。",
            default=QMessageBox.StandardButton.No,
            button_labels={
                QMessageBox.StandardButton.Yes: "确认还原",
                QMessageBox.StandardButton.No: "取消",
            },
        ) != QMessageBox.StandardButton.Yes:
            return
        self.end_history_gesture()
        if not self.flush_advanced():
            return
        try:
            changed = self.project.reset_photo_adjustments(photo)
        except (OSError, ValueError) as error:
            self.error(error)
            return
        pending = self.flatfield_pending.pop(photo_id, None)
        self.flatfield_messages.pop(photo_id, None)
        if self.project.data["current"] == photo_id:
            if getattr(self, "flatfield_preview", None) is not None:
                self.flatfield_preview.cancel()
            self._flatfield_strength_photo = None
            self.sync_controls()
            if changed:
                self.finish_selection()
                self.crop_locator_cache = None
                self.snapshot_store.clear()
                self.canvas.fit()
                self.schedule_preview()
        if changed:
            self.refresh_photos()
        self.status_message(f"{name} 已还原到首次导入状态" if changed or pending
                            else f"{name} 已是首次导入状态")

    def photo_unload_ids(self, photo_id):
        selected = self.project.selected_photo_ids()
        if photo_id in selected:
            return selected
        return [photo_id] if any(p["id"] == photo_id for p in self.project.photos) else []

    def remove_photo_from_list(self, photo_id, *, confirm=True):
        if self.tasks.busy:
            return
        identifiers = self.photo_unload_ids(photo_id)
        if not identifiers:
            return
        photo = self.project.photo(photo_id)
        name = Path(photo["base"]["raw"][0]).stem
        target = f"所选 {len(identifiers)} 张照片" if len(identifiers) > 1 else name
        if confirm and GlassMessageBox.question(
            self,
            "移除照片",
            f"从列表移除 {target}？原始 RAW 不受影响，已保存的版本仍在工作区，"
            "重新导入相同 RAW 可恢复其全部设置与版本。",
        ) != QMessageBox.StandardButton.Yes:
            return
        if self.tasks.busy:
            return
        self.end_history_gesture()
        if not self.flush_advanced():
            return
        was_current = self.project.data["current"] in identifiers
        self.project.remove_photos(identifiers)
        removed = set(identifiers)
        self.auto_import.pending[:] = [key for key in self.auto_import.pending if key not in removed]
        for key in removed:
            self.flatfield_pending.pop(key, None)
            self.flatfield_messages.pop(key, None)
        self.refresh_photos()
        if self.project.data["current"]:
            # refresh_photos 在信号屏蔽区内重设当前项，需显式完成切换同步。
            if was_current:
                self.select_photo(self.project.data["current"])
            self.status_message(f"已从列表移除 {target}；重新导入相同 RAW 可恢复。")
        else:
            self.select_photo(None)
            self.set_stage(0)
            self.status_message("已移除全部照片；请导入新的 RAW 三色通道。")

    def photo_selected(self, item, previous=None):
        if item:
            self.select_photo(item.data(Qt.ItemDataRole.UserRole))

    def select_photo(self, identifier):
        self.end_history_gesture()
        if not self.flush_advanced():
            self.refresh_photos()
            return
        self.preview_timer.stop()
        self.tone_preview_timer.stop()
        self.tone_settle_timer.stop()
        self._tone_settle_generation = self._tone_release_token = None
        self._discard_pending_tone_frame()
        self.display_serial += 1
        self.base_display_pending = None
        self.import_preview_timer.stop()
        self.import_lens_context = None
        self.preview_reusable = False
        self.preview_timer.setInterval(220)
        self.preview_scopes.cancel()
        if getattr(self, "flatfield_preview", None) is not None:
            self.flatfield_preview.cancel()
        if getattr(self, "_flatfield_commit_timer", None) is not None:
            self._flatfield_commit_timer.stop()
        self.preview_activity.reset()
        self.token += 1
        self.live.invalidate(self.token)
        self.snapshot_store.clear()
        self.shown_context = None
        self.tone_visible_context = None
        self.canvas.set_interactive_image(None)
        self.__dict__.pop("last_display_records", None)
        self.show_preview_notice()
        self.project.data["current"] = identifier
        photo = self.current_photo()
        if photo and not photo["initial_job"] and not self.tasks.busy and self.step not in (0, LIGHT_TABLE_STAGE):
            self.set_stage(0)
        self.project.enter_stage(self.step)
        self.finish_selection()
        self.preview_timer.stop()
        self.current_record = None
        self.pending_actual = False
        self.canvas.current = self.canvas.reference = None
        self.canvas.empty_message = "选择 RAW 文件或素材文件夹开始"
        self.scope_panel.set_scope_data(None)
        self.canvas.clear_detail()
        self.canvas.set_output_size(None, None)
        self.canvas.update()
        if photo is None:
            self.canvas_title.setText("未载入照片")
            self.canvas_title.setToolTip("")
            self.set_preview_updating(False)
        self.sync_controls()
        if photo and photo["initial_job"] and not self.restore_retained_fit():
            job = self.project.saved_job()
            dirty = self.project.dirty(photo, saved=job)
            if job:
                sample = self.project.workspace.sample(job)
                saved = (*self.saved_images(sample), photo["engine"])
            else:
                saved = self._fallback_saved_images(photo)
            if saved is not None:
                cur, ref, engine = saved
                if dirty:
                    # A saved version may show while this photo's current edits
                    # render, but must never supply that render's source.
                    context = dict(photo=identifier, engine=engine, recipe_sha256=None,
                                   placeholder_for=photo["engine"])
                    self.load_records(cur, cur, reset=True, context=context)
                else:
                    self.load_records(cur, ref, reset=True)
            has_source = self.project.source_job(photo) is not None
            if not has_source:
                if saved is None and hasattr(self, "_schedule_flatfield_hd_preview"):
                    self._schedule_flatfield_hd_preview()
            elif dirty:
                self.preview_timer.start()
        self.schedule_import_preview()

    def restore_retained_fit(self, *, preserve_view=False):
        from .workflow_retained_fit import fit_key

        if not self.retained_fits.root.is_dir():
            return False
        try:
            recipe = self.project.prepare_highlight_reference() if preserve_view else self.project.recipe()
            repair = self.project.repair_context(recipe=recipe)
            context = self.preview_context(recipe=recipe, repair_plan=repair)
            review = (self.step == 2 and context["engine"] == "native"
                      and recipe.get("measurement_method") in ("zonal", "smart_zonal"))
            key = fit_key(self.project.preview_base(), context, repair, self.native_fit_edge, review=review)
        except (ValueError, OSError):
            return False
        frame = self.retained_fits.latest(key, review=review)
        if frame is None and review:
            edit_key = fit_key(self.project.preview_base(), context, repair, self.native_fit_edge)
            frame = self.retained_fits.latest(edit_key, require_review_evidence=True)
        if frame is None:
            return False
        if (self.step == 2 and context["engine"] == "native"
                and context["recipe"].get("measurement_method") in ("zonal", "smart_zonal")
                and not frame["context"].get("review_zonal_highlights")):
            return False
        context.update(frame["context"], retained_fit=frame["key"], retained_metering=frame.get("metering"))
        self.load_records(*frame["records"], context=context, reset=not preserve_view, sample_step=frame["step"])
        return True

    def import_preview_context(self):
        photo = self.current_photo()
        if self.closing or self.step != 0 or not photo or self.geometry_role:
            return None
        paths = (tuple(box.currentData() for box in self.roles)
                 if photo["source_mode"] == "rgb" else tuple(photo["base"]["raw"]))
        return self.token, self.display_revision, photo["id"], paths

    def schedule_import_preview(self):
        context = self.import_preview_context()
        if self.loading or context is None:
            return
        if not self.current_photo()["initial_job"]:
            self.canvas.empty_message = "正在生成导入预览…"
            self.canvas.update()
        if not self.import_lens_context or self.import_lens_context[0] != context:
            self.equipment_note.setText("正在核对机身与镜头参数…")
            self.lens_correction_button.setEnabled(False)
        self.import_preview_timer.start()

    def source_roles_changed(self):
        if self.loading:
            return
        self.schedule_import_preview()
        photo = self.current_photo()
        changed = bool(photo and photo["source_mode"] == "rgb"
                       and [box.currentData() for box in self.roles] != photo["base"]["raw"])
        self.import_button.setVisible(changed)
        self.import_button.setText("应用通道更改")
        self.import_button.set_attention(False)

    def request_import_preview(self):
        context = self.import_preview_context()
        if context is None:
            return
        self._import_preview_request = getattr(self, "_import_preview_request", 0) + 1
        request_id = self._import_preview_request
        from .workflow_import_preview import import_preview
        from .raw_import import is_standard_import
        from .raw_lens_correction import camera_lens_info

        paths = context[-1]
        if not all(paths) or len(set(paths)) != len(paths):
            self.import_preview_failed(context, "请为 R/G/B 分别选择不同的 RAW。")
            return
        icc = self.display_icc
        needs_image = not self.current_photo()["initial_job"]
        policy = self.current_photo()["base"].get("raw_import")
        supported = is_standard_import(policy) and policy != "standard-mono-v1"

        def prepare():
            equipment = camera_lens_info(paths, supported)
            if policy == "standard-mono-v1":
                equipment = (equipment[0], False, "单色 RGB 暂不支持 RAW 内嵌镜头矫正。")
            try:
                image = import_preview(paths, icc) if needs_image else None
            except Exception:
                image = None
            return image, equipment

        work = Work(context, prepare)
        work.signals.done.connect(self.show_import_preview)
        work.signals.failed.connect(self.import_preview_failed)
        def start():
            if (request_id == self._import_preview_request
                    and context == self.import_preview_context()):
                self.pool.start(work)

        gate = getattr(self, "prewarm_gate", None)
        if gate is None or not gate.defer(start, lambda error: self.import_preview_failed(context, str(error))):
            start()

    def show_import_preview(self, context, result):
        if context != self.import_preview_context():
            return
        image, (description, available, detail) = result
        self.import_lens_context = context, available
        self.equipment_note.setText(description + "\n" + detail)
        self.lens_correction_button.setEnabled((available or bool(self.project.recipe().get("lens_profile")))
                                               and not self.tasks.busy)
        if self.current_photo()["initial_job"]:
            return
        if image is None or image.isNull():
            self.import_preview_failed(context, "RAW 缩略图无法读取。")
            return
        self.canvas.sample_scale = 1
        self.canvas.split = False
        self.canvas.set_images(image, None, "导入预览 · 未校色", reset=True)

    def import_preview_failed(self, context, message):
        if context != self.import_preview_context():
            return
        if self.current_photo()["initial_job"]:
            self.equipment_note.setText("无法读取当前 RAW 的机身与镜头参数。")
            return
        self.canvas.current = self.canvas.reference = None
        self.canvas.empty_message = "缩略图暂不可用，照片仍会自动处理"
        self.canvas.update()
        self.status_message(message)

    def change_lens_correction(self, enabled):
        photo = self.current_photo()
        if not photo or self.tasks.busy:
            return
        try:
            self.project.set_lens_correction(enabled)
            if photo["initial_job"]:
                self.save_version()
            else:
                self.status_message("镜头矫正设置已保存，将在自动处理中应用。")
        except Exception as error:
            self.lens_correction_button.setChecked(bool(self.project.recipe().get("lens_correction")))
            self.error(error)

    def _apply_chromatic_correction(self, enabled, *, profile=None, replace_profile=False):
        self._lens_match_serial = getattr(self, "_lens_match_serial", 0) + 1
        photo = self.current_photo()
        if not photo or self.tasks.busy:
            return
        try:
            self.project.set_chromatic_correction(enabled, profile=profile, replace_profile=replace_profile)
            self.sync_controls()
            if photo["initial_job"]:
                self.save_version()
            else:
                self.status_message("镜头色差设置已保存，将在自动处理中应用。")
        except Exception as error:
            self.sync_controls()
            self.error(error)

    def change_chromatic_correction(self, enabled):
        if self.loading or not self.current_photo() or self.tasks.busy:
            return
        if enabled and not self.project.recipe().get("lens_profile"):
            self.match_lens_profile(auto_enable=True)
        else:
            self._apply_chromatic_correction(enabled)

    def match_lens_profile(self, *, auto_enable=False):
        photo = self.current_photo()
        if not photo or self.tasks.busy:
            return
        from .adobe_lens_profiles import find_matching_lcp

        identifier, paths = photo["id"], list(self.project.recipe()["raw"])
        self._lens_match_serial = getattr(self, "_lens_match_serial", 0) + 1
        serial = self._lens_match_serial
        self.status_message("正在匹配本机 Adobe 镜头配置…")
        work = Work((identifier, tuple(paths)), lambda: find_matching_lcp(paths))
        def completed(context, binding):
            current = self.current_photo()
            if (self.closing or not current or current["id"] != context[0] or self.tasks.busy
                    or serial != self._lens_match_serial
                    or tuple(self.project.recipe()["raw"]) != context[1]):
                return
            if binding is not None or auto_enable:
                self._apply_chromatic_correction(True, profile=binding, replace_profile=True)
            if binding is None:
                self.status_message("未找到唯一匹配的镜头配置；可手动选择 LCP。已启用时将保守分析画面色差。")
        work.signals.done.connect(completed)
        def failed(context, message):
            current = self.current_photo()
            if (self.closing or not current or current["id"] != context[0]
                    or serial != self._lens_match_serial
                    or tuple(self.project.recipe()["raw"]) != context[1]):
                return
            self.sync_controls()
            self.status_message("暂时无法匹配镜头配置：" + message)
        work.signals.failed.connect(failed)
        self._lens_match_work = work
        self.pool.start(work)

    def choose_lens_profile(self):
        if not self.current_photo() or self.tasks.busy:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "选择镜头配置", "/Library/Application Support/Adobe/CameraRaw/LensProfiles/1.0",
            "Adobe 镜头配置 (*.lcp *.LCP)",
        )
        if path:
            from .adobe_lens_profiles import profile_binding

            try:
                self._apply_chromatic_correction(True, profile=profile_binding(path), replace_profile=True)
            except Exception as error:
                self.error(error)

    def clear_lens_profile(self):
        if self.current_photo():
            self._apply_chromatic_correction(bool(self.project.recipe().get("chromatic_aberration")),
                                             replace_profile=True)

    def photo_selection_changed(self):
        self.project.select_photos(
            item.data(Qt.ItemDataRole.UserRole) for item in self.photo_list.selectedItems()
        )
        self.sync_photo_selection()

    def sync_photo_selection(self):
        selected = [self.project.photo(key) for key in self.project.selected_photo_ids()]
        count = len(selected)
        total = len(self.project.photos)
        self.batch_note.setText(f"已选 {count} / {total} 张")
        self.photo_select_all.setEnabled(bool(total))
        self.photo_select_none.setEnabled(bool(count))
        self.export_button.setText(f"导出所选 {count} 张" if count else "导出所选照片")
        self.export_engines_button.setEnabled(bool(count) and not self.tasks.busy)
        versions = sum(len(self.project.export_engines(photo)) for photo in selected)
        pending = sum(not photo["initial_job"] for photo in selected)
        self.export_button.setEnabled(bool(count) and not pending and not self.tasks.busy)
        self.export_note.setText(
            "请先在右侧照片列表选择要导出的照片。" if not count else
            f"已选 {count} 张，其中 {pending} 张尚未处理完成。" if pending else
            f"已选 {count} 张照片，将按各引擎的配方导出 {versions} 份完整 TIFF。"
        )

    def input_extensions(self):
        if self.input_choice.currentData() != "mono_rgb":
            return {".rw2", ".dng"}
        from negpy.infrastructure.loaders.constants import (
            SUPPORTED_JPEG_EXTENSIONS, SUPPORTED_JXL_EXTENSIONS,
            SUPPORTED_RAW_EXTENSIONS, SUPPORTED_TIFF_EXTENSIONS,
        )

        return (SUPPORTED_RAW_EXTENSIONS - SUPPORTED_JPEG_EXTENSIONS
                - SUPPORTED_JXL_EXTENSIONS - SUPPORTED_TIFF_EXTENSIONS)

    def open_image_library(self):
        from .workflow_image_library import ImageLibraryDialog

        dialog = getattr(self, "image_library_dialog", None)
        if dialog is None or dialog.cancelled.is_set():
            dialog = ImageLibraryDialog(
                ROOT / "outputs/workflow-ui-state/image-library.sqlite3", self,
                source_mode=self.input_choice.currentData(),
            )
            dialog.import_requested.connect(self.import_library_paths)
            self.image_library_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def import_library_paths(self, paths, source_mode):
        if self.tasks.busy:
            self.image_library_dialog.status.setText("当前任务完成后可继续导入所选照片。")
            return
        self.input_choice.setCurrentIndex(self.input_choice.findData(source_mode))
        self.image_library_dialog.hide()
        self.import_paths(paths, source_mode, explicit_files=True)

    def open_roll_preflight(self):
        from .workflow_roll_preflight import RollPreflightDialog

        if not self.project.photos:
            self.status_message("先导入照片，再查看整卷预检。")
            return
        dialog = RollPreflightDialog(self)
        if dialog.exec() and dialog.selected_photo_id is not None:
            for index in range(self.photo_list.count()):
                item = self.photo_list.item(index)
                if item.data(Qt.ItemDataRole.UserRole) == dialog.selected_photo_id:
                    self.photo_list.setCurrentItem(item)
                    break
        dialog.deleteLater()

    def open_rgb_balance(self):
        if not RGB_LIGHT_BALANCE_ENABLED:
            return
        from .workflow_rgb_balance import show_rgb_balance_dialog

        photo = self.current_photo()
        if photo:
            recipe = self.project.recipe()
            path, strength = recipe.get("flatfield"), recipe.get("flatfield_strength", 1.0)
            color_strength = recipe.get("flatfield_color_strength")
            edge_boost = float(recipe.get("flatfield_edge_boost", 0.0))
            edge_h = float(recipe.get("flatfield_edge_h", 0.0))
            edge_v = float(recipe.get("flatfield_edge_v", 0.0))
        else:
            setting = self.project.flatfield_default() or {}
            path = setting.get("path") if setting.get("enabled", True) else None
            strength = setting.get("strength", 1.0)
            color_strength = setting.get("color_strength")
            edge_boost = float(setting.get("edge_boost", 0.0))
            edge_h = float(setting.get("edge_h", 0.0))
            edge_v = float(setting.get("edge_v", 0.0))
        flatfield = (
            dict(
                path=str(path),
                strength=float(strength),
                **({"color_strength": float(color_strength)} if color_strength is not None else {}),
                **({"edge_boost": edge_boost} if edge_boost > 0.0 else {}),
                **({"edge_h": edge_h} if edge_h > 0.0 else {}),
                **({"edge_v": edge_v} if edge_v > 0.0 else {}),
                enabled=True,
                name=self.project.flatfield_name(path),
            )
            if path
            else None
        )
        library = self.project.data.get("flatfield_library") or []
        dialog = getattr(self, "rgb_balance_dialog", None)
        if dialog is None:
            self.rgb_balance_dialog = show_rgb_balance_dialog(
                self, flatfield=flatfield, flatfield_library=library,
            )
        else:
            dialog.set_project_flatfield(flatfield, library)
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()

    def import_files(self):
        extensions = sorted(self.input_extensions())
        patterns = " ".join(f"*{suffix} *{suffix.upper()}" for suffix in extensions)
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择原始 RAW",
            str(Path.home() / "Pictures"),
            f"RAW ({patterns});;所有文件 (*)",
        )
        if paths:
            self.import_paths(paths, self.input_choice.currentData(), explicit_files=True)

    def import_folder(self):
        path = QFileDialog.getExistingDirectory(
            self, "选择素材文件夹", str(Path.home() / "Pictures")
        )
        if not path:
            return
        self.status_message("正在扫描素材文件夹…")
        QApplication.processEvents()
        extensions = self.input_extensions()
        paths = sorted(
            p
            for p in Path(path).rglob("*")
            if p.is_file() and p.suffix.lower() in extensions
        )
        self.import_paths(paths, self.input_choice.currentData())

    def import_paths(self, paths, source_mode, *, explicit_files=False):
        if self.tasks.busy:
            self.error("请先完成或取消当前任务")
            return
        try:
            self._import_added = []
            groups = {}
            ordered_paths = sorted(str(Path(p).resolve()) for p in paths)
            if source_mode == "mono_rgb" and explicit_files and len(ordered_paths) == 3:
                groups[None] = ordered_paths
            else:
                for path in ordered_paths:
                    groups.setdefault(
                        (str(Path(path).parent), Path(path).suffix.lower()), []
                    ).append(path)
            if not groups:
                raise ValueError("未找到支持的 RAW 文件")
            if source_mode == "bw":
                for values in groups.values():
                    for path in values:
                        self.register_import_photo([path], "bw")
                self.refresh_photos()
                self.set_stage(0)
                self.select_photo(self._import_added[0])
                self.auto_import.enqueue(self._import_added)
                return
            pending = []
            skipped = {}
            for values in groups.values():
                usable = len(values) - len(values) % 3
                pending.extend(values[i : i + 3] for i in range(0, usable, 3))
                if usable != len(values):
                    directory = str(Path(values[0]).parent)
                    skipped[directory] = skipped.get(directory, 0) + len(values) - usable
            if skipped:
                summary = "、".join(
                    f"{Path(directory).name or directory} 剩 {count} 张"
                    for directory, count in skipped.items()
                )
                if pending:
                    GlassMessageBox.warning(
                        self,
                        "批量导入跳过未配组文件",
                        f"已跳过 {sum(skipped.values())} 张无法按三色配组的 RAW"
                        f"（{summary}），开始导入其余 {len(pending)} 组。",
                    )
                else:
                    GlassMessageBox.warning(
                        self,
                        "批量导入未找到三色组",
                        f"没有目录能凑出完整三色组：{summary}。"
                        "请让每个目录的 RAW 数量为 3 的倍数，或用「选择 RAW 文件」逐组选择。",
                    )
                    return
            if source_mode == "mono_rgb":
                for raw in pending:
                    self.register_import_photo(raw, source_mode)
                self.refresh_photos()
                self.set_stage(0)
                self.select_photo(self._import_added[0])
                self.auto_import.enqueue(self._import_added)
                self.status_message("单色 RGB 已按文件名分配 R/G/B，正在自动处理全部照片。")
            else:
                self.pending_probe = pending
                self.probe_next()
        except Exception as error:
            self.error(error)

    def register_import_photo(self, raw, source_mode):
        previous = self.project.data["current"]
        selected = list(self.project.data["checked"])
        photo = self.project.add_photo(raw, source_mode)
        if previous:
            self.project.data["current"] = previous
            self.project.data["checked"] = selected
            self.project.save()
        added = getattr(self, "_import_added", [])
        if photo["id"] not in added:
            added.append(photo["id"])
        self._import_added = added
        return photo

    def probe_next(self):
        if self.pending_probe:
            raw = self.pending_probe.pop(0)
            policy = (
                "standard-cfa-dng-v1"
                if Path(raw[0]).suffix.lower() == ".dng"
                else "standard-crop-v1"
            )
            self.tasks.start(dict(action="probe", raw=raw, raw_import=policy))
            self.status_message("核对三色通道…")
        else:
            self.refresh_photos()
            self.set_stage(0)
            added = getattr(self, "_import_added", [])
            if added:
                self.select_photo(added[0])
                self.auto_import.enqueue(added)
            self.status_message("素材已归组，全部照片将依次自动处理，无需逐张确认。")
        self.sync_controls()

    def confirm_import(self):
        photo = self.current_photo()
        if not photo:
            return
        if self.project.data.get("auto_import_paused") and not photo["initial_job"]:
            self.auto_import.enqueue([entry["id"] for entry in self.project.photos])
            self.sync_controls()
            return
        photo.pop("import_error", None)
        if photo["source_mode"] == "rgb":
            raw = [box.currentData() for box in self.roles]
            if len(set(raw)) != 3:
                self.error("通道角色重复，请保证 R/G/B 各一张")
                return
            if raw != photo["base"]["raw"]:
                recipe = self.project.recipe()
                flatfield = recipe.get("flatfield")
                source_mode = ("mono_rgb" if photo["base"].get("raw_import") == "standard-mono-v1"
                               else "rgb")
                photo = self.project.add_photo(raw, source_mode)
                if flatfield:
                    self.project.set_flatfield(flatfield, strength=recipe.get("flatfield_strength", 1.0))
                if recipe.get("lens_correction"):
                    self.project.set_lens_correction(True)
        if photo["initial_job"] and self.project.source_job(photo) is not None:
            self.set_stage(1)
            self.status_message("当前源文件与平场已准备完成；调整参数自动保存，可继续测量与调色。")
            return
        self.save_version(import_stage=self.step)

    def engine_changed(self):
        if self.loading or not self.current_photo():
            return
        if self.step != 3 or self.tasks.busy:
            self.sync_controls()
            return
        if self.remind_pending_drawing():
            self.sync_controls()
            return
        desired = self.engine_choice.currentData()
        self.end_history_gesture()
        if not self.flush_advanced():
            self.sync_controls()
            return
        try:
            if desired == "nikon":
                from .nikon_research_workflow import checked_nikon_resources

                checked_nikon_resources()
            self.project.select_engine(desired)
            self.invalidate_engine_preview()
            self.sync_controls()
            self.refresh_photos()
            if self.current_photo()["initial_job"]:
                if self.project.source_job() is None:
                    self.save_version()
                else:
                    self.request_engine_preview()
        except Exception as error:
            self.error(error)
            self.sync_controls()

    def profile_changed(self):
        if self.loading or not self.current_photo() or self.tasks.busy:
            return
        photo = self.current_photo()
        if photo["engine"] != "native" or photo["source_mode"] == "bw":
            self.sync_controls()
            return
        document = self.native_film.value()
        if not self.flush_advanced():
            self.sync_controls()
            return
        try:
            recipe = self.project.recipe()
            if document is None:
                recipe.pop("native_film", None)
            else:
                recipe["native_film"] = document
            self.project.set_recipe(recipe)
            self.sync_controls()
            self.schedule_preview()
            self.status_message("胶片密度配置已更新，正在重新测量并生成预览…")
        except Exception as error:
            self.error(error)
            self.sync_controls()

    def color_slider_changed(self, spec, value):
        photo = self.current_photo()
        if self.loading or self.tasks.busy or not photo or not photo["initial_job"] or photo["source_mode"] != "rgb":
            return
        if not self.flush_advanced():
            self.sync_controls()
            return
        recipe = self.project.recipe()
        mode = RESULT_MODES[photo["engine"]]
        current = recipe.setdefault("post_controls", {}).setdefault(mode, {"version": 1, "values": {}})
        if value == spec.default:
            current["values"].pop(spec.key, None)
        else:
            current["values"][spec.key] = value
        self.project.set_recipe(recipe, label="调整" + spec.title.split("（")[0])
        self.sync_tone_controls()
        self.schedule_tone_preview()

    @staticmethod
    def _print_kelvin_pair(recipe):
        values = recipe.get("native_controls", {}).get("values", {})
        return values.get("exposure.wb_magenta", 0), values.get("exposure.wb_yellow", 0)

    def print_kelvin_changed(self, value):
        photo = self.current_photo()
        if (self.loading or self.tasks.busy or not photo or not photo["initial_job"]
                or photo["engine"] != "native" or photo["source_mode"] == "bw"):
            return
        if not self.flush_advanced():
            self.sync_controls()
            return
        from negpy.features.exposure.logic import kelvin_to_wb

        recipe = self.project.recipe()
        anchor = self._print_kelvin_anchor or self._print_kelvin_pair(recipe)
        magenta, yellow = kelvin_to_wb(value, *anchor)
        values = recipe.setdefault("native_controls", dict(version=1, values={}))[
            "values"
        ]
        values.update({"exposure.wb_magenta": magenta, "exposure.wb_yellow": yellow})
        self.project.set_recipe(recipe, label="调整印相色温")
        self.sync_tone_controls()
        self.schedule_tone_preview()

    def tonal_exposure_changed(self, key, value):
        photo = self.current_photo()
        if self.loading or self.tasks.busy or not photo or not photo["initial_job"] or photo["source_mode"] == "bw":
            return
        if not self.flush_advanced():
            self.sync_controls()
            return
        recipe = self.project.recipe()
        document = recipe.setdefault("common_positive_controls", {"version": 1, "enabled": True})
        if value:
            document[key] = value
        else:
            document.pop(key, None)
            if not any(document.get(k) for k in (*self.tonal_controls, "highlight", "shadow", "tone")):
                recipe.pop("common_positive_controls")
        self.project.set_recipe(recipe, label="调整" + self.tonal_controls[key].label.text())
        self.sync_tone_controls()
        self.schedule_tone_preview()

    def native_print_control_changed(self, spec, value):
        photo = self.current_photo()
        if (self.loading or self.tasks.busy or not photo or not photo["initial_job"]
                or photo["engine"] != "native"
                or (spec == PRINT_EXPOSURE_SPEC and photo["source_mode"] != "rgb")):
            return
        if not self.flush_advanced():
            self.sync_controls()
            return
        recipe = self.project.recipe()
        fields = recipe.setdefault("native_controls", dict(version=1, values={}))["values"]
        fields[spec.key] = value
        self.project.set_recipe(recipe, label="调整" + spec.title.split("（")[0])
        self.sync_tone_controls()
        self.schedule_tone_preview()

    def headroom_strength_changed(self, value, *, local=False):
        photo = self.current_photo()
        if (self.loading or self.tasks.busy or not photo or not photo["initial_job"]
                or photo["engine"] != "native" or photo["source_mode"] != "rgb"):
            return
        if not self.flush_advanced():
            self.sync_controls()
            return
        recipe = self.project.recipe()
        if (not local and not recipe.get("metered_highlight_area")
                and recipe.get("measurement_method") == "zonal" and recipe.get("native_spatial_controls")):
            recipe["zonal_global_headroom"] = True
        if not native_headroom_supported(recipe):
            self.sync_controls()
            return
        area = recipe.get("metered_highlight_area")
        if local and (not area or not self.local_headroom.isEnabled()):
            return
        if area and not local:
            area["base_strength"] = value / 100
        else:
            values = recipe.setdefault("native_controls", dict(version=1, values={}))["values"]
            values.pop(HEADROOM_CONTROL, None)
            values[HEADROOM_STRENGTH] = value / 100
        try:
            self.project.set_recipe(recipe, label="调整选区追加找回" if local else "调整全图高光保留")
        except (ValueError, OSError) as error:
            self.error(error)
            self.sync_controls()
            return
        self.sync_tone_controls()
        self.schedule_tone_preview()

    def reset_legacy_highlight(self):
        if self.current_photo() and self.headroom_strength.value() == 0:
            recipe = self.project.recipe()
            if recipe.get("highlight_controls") and not headroom_selected(recipe):
                self.headroom_strength_changed(0)

    def paper_changed(self, *_):
        photo = self.current_photo()
        if self.loading or not photo:
            return
        if photo["source_mode"] == "bw":
            self.tone_changed()
            return
        paper = self.paper.currentData()
        if (self.tasks.busy or self.step != 3 or photo["engine"] != "native"
                or self.remind_pending_drawing() or not self.flush_advanced()):
            self.sync_controls()
            return
        recipe = self.project.recipe()
        if not paper or paper == recipe["paper"]:
            return
        self.end_history_gesture()
        try:
            commit_color(self.project, {**recipe, "paper": paper}, "切换印相模式")
            self.invalidate_engine_preview()
            self.sync_controls()
            self.request_engine_preview(print_edit=True)
        except Exception as error:
            self.error(error)
            self.sync_controls()

    def tone_changed(self, *args):
        if self.loading or not self.current_photo() or self.tasks.busy:
            return
        desired = dict(
            exposure=self.exposure.value(),
            contrast=self.contrast.value(),
            paper=self.paper.currentData(),
            highlight=self.highlight.isChecked(),
            highlight_strength=self.highlight_strength.value(),
            balance={key: widget.value() for key, widget in self.balance.items()},
            fixed=self.fixed.isChecked(),
            fixed_strength=self.fixed_strength.value(),
        )
        if not self.flush_advanced():
            self.sync_controls()
            self.status_message("请先修正左侧高级参数组合。")
            return
        photo = self.project.photo()
        highlight_keys = (
            "suspended_highlight_controls", "highlight_reference_origin",
            "highlight_reference_drawn_roi", "highlight_reference_aligned",
        )
        previous_highlight_state = {
            key: deepcopy(photo[key]) for key in highlight_keys if key in photo
        }
        committed = False
        try:
            recipe = self.project.recipe()
            engine, bw = photo["engine"], photo["source_mode"] == "bw"
            recipe["exposure_ev"] = desired["exposure"]
            if engine == "native":
                if desired["paper"]:
                    recipe["paper"] = desired["paper"]
                values = recipe.setdefault(
                    "native_controls", dict(version=1, values={})
                )["values"]
                if desired["contrast"] != 115 or "exposure.grade" in values:
                    values["exposure.grade"] = desired["contrast"]
                edit_highlight = not native_headroom_active(recipe)
                if edit_highlight and desired["highlight"]:
                    roi = recipe.get("roi") or photo["analysis_roi"]
                    if roi is None:
                        raise ValueError("请先完成源准备，再启用高光找回")
                    high = recipe.get("highlight_controls")
                    enabling = high is None
                    created = False
                    if high is None:
                        high = photo.pop("suspended_highlight_controls", None)
                        if high is None:
                            created = True
                            high = dict(version=1, reference_roi=list(roi), controls={})
                            photo["highlight_reference_origin"] = "automatic"
                            photo.pop("highlight_reference_drawn_roi", None)
                            photo.pop("highlight_reference_aligned", None)
                        else:
                            high = deepcopy(high)
                            desired["highlight_strength"] = high["controls"]["strength"] * 100
                        recipe["highlight_controls"] = high
                    elif desired["highlight_strength"] == 0:
                        # A zero-strength recipe canonicalizes to disabled; keep
                        # the last active settings and source-coordinate masks.
                        photo["suspended_highlight_controls"] = deepcopy(high)
                    strength = desired["highlight_strength"] / 100
                    if (not bw and uses_native_endpoints(recipe)
                            and (created or (not enabling and strength > 0
                                              and strength != high["controls"].get("strength")))):
                        high.setdefault("reference_density_offset", 0.45)
                    high["controls"]["strength"] = strength
                elif edit_highlight:
                    high = recipe.pop("highlight_controls", None)
                    if high is not None:
                        photo["suspended_highlight_controls"] = deepcopy(high)
            if not bw:
                mode = RESULT_MODES[engine]
                values = deepcopy(
                    recipe.get("output_controls", {}).get(mode, {}).get("values", {})
                )
                values.update(desired["balance"])
                if engine != "native":
                    values["contrast"] = desired["contrast"]
                recipe.setdefault("output_controls", {})[mode] = dict(
                    version=1, values=values
                )
            if engine == "nikon":
                strength = desired["fixed_strength"] / 100
                if strength > 0:
                    photo["fixed_last_strength"] = strength
                recipe["nikon_research_controls"] = nikon_controls(
                    strength if desired["fixed"] else 0
                )
            self.project.set_recipe(recipe)
            committed = True
            self.sync_tone_controls()
            self.schedule_tone_preview()
        except Exception as error:
            if not committed:
                for key in highlight_keys:
                    photo.pop(key, None)
                photo.update(previous_highlight_state)
            self.error(error)
            self.sync_controls()

    def highlight_effect_feather_changed(self, value):
        if self.loading or self.tasks.busy or not self.current_photo():
            return
        if not self.flush_advanced():
            self.sync_controls()
            return
        try:
            recipe = self.project.recipe()
            effect_area = recipe.get("highlight_controls", {}).get("effect_area")
            if effect_area is None:
                return
            effect_area["feather_pixels"] = value
            self.project.set_recipe(recipe, label="调整高光作用区羽化")
            self.sync_tone_controls()
            self.schedule_tone_preview()
        except Exception as error:
            self.error(error)
            self.sync_controls()

    def clear_highlight_effect(self):
        if self.loading or self.tasks.busy or not self.current_photo():
            return
        if not self.flush_advanced():
            self.sync_controls()
            return
        try:
            recipe = self.project.recipe()
            high = recipe.get("highlight_controls")
            if not high or not high.get("effect_area"):
                return
            high.pop("effect_area")
            self.project.set_recipe(recipe, label="恢复高光全图作用")
            self.sync_controls()
            self.refresh_selection_preview()
            self.schedule_preview()
            self.status_message("高光找回已恢复全图作用。")
        except Exception as error:
            self.error(error)
            self.sync_controls()

    def measurement_method_changed(self):
        if self.loading or not self.current_photo():
            return
        desired = self.measurement_method.currentData()
        photo = self.project.photo()
        if self.tasks.busy or not photo.get("initial_job"):
            self.sync_controls()
            return
        if desired == self.project.recipe().get("measurement_method", "negpy"):
            return
        if self.remind_pending_drawing() or not self.flush_advanced():
            self.sync_controls()
            return
        try:
            recipe = self.project.recipe()
            if desired == "zonal":
                from .native_metering_controls import process_controls_active
                values = recipe.get("native_controls", {}).get("values", {})
                if process_controls_active(values):
                    raise ValueError("分区实验模式暂不支持原生白点／黑点及范围截断，请先在密度测量高级参数中复位。")
                if any(values.get("exposure." + key, 0)
                       for key in ("contrast_mask_strength", "diffusion")):
                    raise ValueError("启用分区前，请将高级印相参数中的反差遮罩与扩散复位。")
                if values.get("lab.sharpen_auto_masking", False):
                    raise ValueError("启用分区前，请关闭高级细节参数中的自动颗粒蒙版。")
            measurement = deepcopy(photo["measurement"])
            measurement["method"] = desired
            if desired == "smart_zonal":
                if photo["source_mode"] == "bw":
                    raise ValueError("智能分区测量适用于彩色三色 RAW。")
                if not measurement.get("smart_metering"):
                    old = (measurement.get("density_metering") or {}) if recipe.get("measurement_method") == "zonal" else {}
                    meter = old.get("metering") or metering_document()
                    measurement["smart_metering"] = smart_meter_document(
                        meter, "suggest", photo.get("protected_rois", []), old)
            if desired == "zonal" and not measurement.get("density_metering"):
                spatial = spatial_document(metering_document(),
                    "off" if photo["source_mode"] == "bw" else "suggest",
                    photo.get("protected_rois", []))
                measurement["spatial_controls"] = spatial
                measurement["density_metering"] = dict(version=1,
                    metering=deepcopy(spatial["metering"]))
                if spatial.get("automatic_avoidance"):
                    measurement["density_metering"]["automatic_avoidance"] = deepcopy(spatial["automatic_avoidance"])
            recipe = self.project._with_measurement(recipe, photo["engine"], measurement)
            self.project.set_recipe(recipe, label="切换密度测量算法")
            self.finish_selection()
            self.preview_timer.stop()
            self.preview_reusable = False
            self.token += 1
            self.live.invalidate(self.token)
            self.mark_preview_pending()
            self.sync_controls()
            self.refresh_photos()
            self.refresh_selection_preview()
            self.schedule_preview()
            self.status_message(f"已切换为{self.measurement_method.currentText()}，正在更新预览。")
        except Exception as error:
            self.error(error)
            self.sync_controls()

    def meter_recipe(self):
        recipe = self.project.recipe()
        photo = self.project.photo()
        if photo["engine"] != "native" or not photo["initial_job"]:
            raise ValueError("请在第3步完成 NegPy 密度测量")
        if recipe["roi"] is None:
            recipe["roi"] = list(photo["analysis_roi"])
        if self.measurement_method.currentData() == "negpy":
            from .measurement_method import native_recipe

            return native_recipe(recipe)
        if self.measurement_method.currentData() == "smart_zonal":
            document = meter_space(recipe)
            set_meter_space(recipe, document["metering"], self.avoidance.currentData(), photo["protected_rois"])
            return recipe
        recipe["measurement_method"] = "zonal"
        previous = recipe.get("native_spatial_controls")
        if previous is None:
            previous = deepcopy(photo.get("measurement", {}).get("spatial_controls"))
            if previous:
                recipe["native_spatial_controls"] = previous
        values = recipe.get("native_controls", {}).get("values", {})
        if any(
            values.get("exposure." + field, 0)
            for field in ("contrast_mask_strength", "diffusion")
        ):
            raise ValueError("启用分区前，请在高级印相参数中将反差遮罩与扩散复位。")
        if values.get("lab.sharpen_auto_masking", False):
            raise ValueError("启用分区前，请在高级细节参数中关闭自动颗粒蒙版。")
        meter = deepcopy(previous["metering"]) if previous else metering_document()
        recipe["native_spatial_controls"] = spatial_document(
            meter, self.avoidance.currentData(), photo["protected_rois"], previous
        )
        # Existing non-spatial detail edits must follow the spatial render route.
        from .native_spatial_v30 import LAB_FIELDS

        values = recipe.get("native_controls", {}).get("values", {})
        for key in list(values):
            if key.startswith("lab.") and key[4:] in LAB_FIELDS:
                recipe["native_spatial_controls"]["lab"][key[4:]] = values.pop(key)
        return recipe

    def avoidance_changed(self):
        if (
            self.loading
            or not self.current_photo()
            or not self.current_photo()["initial_job"]
        ):
            return
        desired_action = self.avoidance.currentData()
        if not self.flush_advanced():
            self.sync_controls()
            self.status_message("请先修正左侧高级参数组合。")
            return
        self.loading = True
        self.avoidance.setCurrentIndex(self.avoidance.findData(desired_action))
        self.loading = False
        try:
            self.project.set_recipe(self.meter_recipe())
            self.sync_controls()
            if (desired_action != "off" and not self.meter_grid_hidden
                    and self.geometry_role in (None, "inspect", "meter_grid")):
                self.geometry_role = "meter_grid"
            self.refresh_selection_preview()
            self.schedule_preview()
            self.status_message("异常策略已更新，正在准备测量预览…")
        except Exception as error:
            self.error(error)

    def apply_metering(self):
        if not self.flush_advanced():
            self.status_message("请先修正左侧高级参数组合。")
            return
        try:
            self.project.set_recipe(self.meter_recipe())
            self.sync_controls()
            if (self.measurement_method.currentData() in ("zonal", "smart_zonal") and not self.meter_grid_hidden
                    and self.geometry_role in (None, "inspect", "meter_grid")):
                self.begin_selection("meter_grid")
            else:
                self.refresh_selection_preview()
            self.request_preview()
        except Exception as error:
            self.error(error)

    def show_meter_grid(self):
        if self.measurement_method.currentData() not in ("zonal", "smart_zonal"):
            self.status_message("请先选择智能分区测量或实验分区测量以查看网格。")
            return
        if self.geometry_role == "meter_grid":
            self.leave_selection()
            return
        self.meter_grid_hidden = False
        if not meter_space(self.project.recipe()):
            self.apply_metering()
            return
        self.begin_selection("meter_grid")

    def reset_meter_grid(self):
        if self.tasks.busy or not self.flush_advanced():
            return
        try:
            recipe = self.meter_recipe()
            meter = meter_space(recipe)["metering"]
            defaults = metering_document()
            meter["zones"] = defaults["zones"]
            if not recipe.get("smart_metering"):
                meter["blocks_per_zone"] = defaults["blocks_per_zone"]
            self.selection.selected_zone = None
            self.project.set_recipe(recipe, label="复位分区网格")
            self.sync_controls()
            self.refresh_selection_preview()
            self.request_preview()
        except Exception as error:
            self.error(error)

    def meter_zone_state(self):
        from .metering_hover_v45 import grid_hover

        selected = self.selection.selected_zone
        grid = self.selection.hover_model.get("grid")
        if self.geometry_role != "meter_grid" or not selected or not grid:
            return None
        a, b, c, d = selected["bounds"]
        zone = grid_hover(grid, ((a + c) / 2, (b + d) / 2))
        if not zone or zone.get("bounds") != selected["bounds"]:
            return None
        recipe = self.project.recipe()
        spatial = meter_space(recipe)
        meter = spatial["metering"]
        shape = dict(type="rectangle", bounds=zone["bounds"])
        manual = shape in meter["exclude"]
        receipt = self.project.metering_receipt()
        padding = meter["padding"]
        automatic = grid["fresh"] and any(
            a < right + padding and left - padding < c
            and b < bottom + padding and top - padding < d
            for left, top, right, bottom in receipt.get("report", {}).get("automatic_exclusions", [])
        )
        return zone, shape, manual, automatic

    def open_meter_zone_menu(self, _zone, position):
        self.select_meter_zone()
        self.zone_menu.popup(position)

    def select_meter_zone(self):
        state = self.meter_zone_state()
        available = bool(state) and not self.tasks.busy
        if not state:
            self.selection.selected_zone = None
            self.zone_note.setText("点击网格选择分区")
            self.zone_note.setToolTip("")
            self.zone_exclude_action.setEnabled(False)
            self.zone_restore_action.setEnabled(False)
            self.zone_exclude_action.setChecked(False)
            self.zone_restore_action.setChecked(False)
            return
        zone, _, manual, automatic = state
        status = "已排除" if manual else "部分或全部自动排除" if automatic else zone["status"]
        self.zone_note.setText(f"第 {zone['row']} 行 · 第 {zone['column']} 列 · {status}")
        self.zone_note.setToolTip("\n".join(zone["details"]))
        has_support = zone.get("supported_pixels", 1) > 0
        self.zone_exclude_action.setEnabled(available and not manual and has_support)
        self.zone_restore_action.setEnabled(available and (manual or automatic))
        self.zone_exclude_action.setChecked(manual or (automatic and not has_support))
        self.zone_restore_action.setChecked(has_support and not manual and not automatic)

    def change_meter_zone(self, *, exclude):
        self.zone_menu.close()
        if self.tasks.busy or not self.flush_advanced():
            return
        state = self.meter_zone_state()
        if not state:
            return
        zone, shape, manual, automatic = state
        recipe = self.project.recipe()
        spatial = meter_space(recipe)
        meter = spatial["metering"]
        protections = deepcopy(self.project.photo()["protected_rois"])
        action = spatial.get("automatic_avoidance", {}).get("action", "off")
        if exclude and not manual:
            meter["exclude"].append(shape)
        elif not exclude and (manual or automatic):
            if manual:
                meter["exclude"].remove(shape)
            if action == "exclude" and zone["bounds"] not in protections:
                protections.append(zone["bounds"])
        else:
            return
        photo = self.project.photo()
        previous_protections = photo["protected_rois"]
        try:
            set_meter_space(recipe, meter, action, protections)
            photo["protected_rois"] = protections
            try:
                self.project.set_recipe(recipe, label="排除密度分区" if exclude else "恢复密度分区")
            except Exception:
                photo["protected_rois"] = previous_protections
                raise
            self.last_error = None
            self.refresh_selection_preview()
            self.request_preview()
        except Exception as error:
            self.error(error)

    def selection_shape_changed(self):
        if self.loading or not self.geometry_role:
            return
        if self.geometry_role in ("include", "exclude", "highlight_protect"):
            self.selection.shape_kind = self.shape_choice.currentData()
            self.selection.points = []
            if self.selection.temporary is not None:
                self.selection.scene().removeItem(self.selection.temporary)
                self.selection.temporary = None
            self.selection.temporary_shape = None
            self.refresh_selection_preview()

    def selection_overlays(self):
        photo, recipe, role = self.project.photo(), self.project.recipe(), self.geometry_role
        overlays, grid = [], None
        if role in ("include", "exclude", "protect", "inspect", "meter_grid"):
            spatial = meter_space(recipe)
            meter = spatial.get("metering", {})
            for key, color in (("include", "#62ccdf"), ("exclude", "#ed9b80")):
                overlays.extend((shape, color) for shape in meter.get(key, []))
            if not meter.get("include"):
                overlays.append((dict(type="rectangle", bounds=recipe.get("roi") or photo["analysis_roi"]), "#62ccdf"))
            overlays.extend((dict(type="rectangle", bounds=roi), "#a3d7b9") for roi in photo["protected_rois"])
            receipt = self.project.metering_receipt()
            matches = bool(receipt and receipt.get("roi") == recipe.get("roi")
                           and receipt.get("metering") == spatial.get("metering")
                           and receipt.get("automatic") == spatial.get("automatic_avoidance"))
            automatic = receipt.get("report", {}) if matches else {}
            applied = automatic.get("automatic_exclusions", [])
            color = "#ed9b80" if applied else "#e7c06e"
            overlays.extend((dict(type="rectangle", bounds=roi), color) for roi in automatic.get("candidate_exclusions", []))
            if role != "inspect" and recipe.get("measurement_method") in ("zonal", "smart_zonal"):
                grid = (recipe.get("roi") or photo["analysis_roi"], meter, applied)
            from .metering_hover_v45 import METERED_HIGHLIGHT_COLOR, build_metering_hover

            shown = self.shown_context or {}
            hover = build_metering_hover(
                recipe, receipt,
                shown.get("recipe") if shown.get("photo") == photo["id"] else None,
                recipe.get("roi") or photo["analysis_roi"], photo["protected_rois"],
                show_grid=role != "inspect" and recipe.get("measurement_method") in ("zonal", "smart_zonal"),
                review_grid=role == "meter_grid" and recipe.get("measurement_method") in ("zonal", "smart_zonal"),
            )
            self.selection.set_hover_model(hover)
            highlights = [(region["shape"], METERED_HIGHLIGHT_COLOR) for region in hover["regions"]
                          if region["kind"] == "metered_highlight"]
            overlays = highlights + overlays
            if role == "meter_grid":
                self.select_meter_zone()
        elif role == "crop" and recipe.get("output_roi"):
            overlays.append((dict(type="rectangle", bounds=recipe["output_roi"]), "#f0a055"))
        elif role in ("highlight", "highlight_effect", "highlight_protect"):
            high = recipe.get("highlight_controls", {})
            reference_roi = high.get("reference_roi")
            if high.get("automatic_reference"):
                reference_roi = self.project.metering_receipt().get("highlight_reference_roi")
            if reference_roi:
                overlays.append((dict(type="rectangle", bounds=reference_roi), "#62ccdf"))
            overlays.extend((shape, "#f0a055") for shape in (high.get("effect_area") or {}).get("include", []))
            overlays.extend((shape, "#a3d7b9") for shape in (high.get("protection") or {}).get("include", []))
        if role not in ("include", "exclude", "protect", "inspect", "meter_grid"):
            self.selection.set_hover_model(None)
        return overlays, grid

    def refresh_selection_preview(self):
        """Keep source-coordinate masks on the currently displayed positive frame."""
        photo, context = self.current_photo(), self.shown_context
        if self.geometry_role in (None, "import_roi") or not photo or not photo.get("source_shape"):
            return False
        if (self.geometry_role == "crop" or
                (self.geometry_role in ("highlight", "highlight_effect", "highlight_protect")
                 and getattr(self, "highlight_full_source", False))):
            # Keep the complete source locator while the rendered canvas is
            # cropped/straightened; otherwise the next preview would hide
            # everything outside the existing crop and prevent expanding it.
            from .workflow_crop_preview import refresh_crop_frame

            return refresh_crop_frame(self)
        if self.selection.crop_handles.bounds is not None:
            self.selection.crop_handles.configure(None, 0)
        if (self.geometry_role == "meter_grid"
                and self.selection.source_photo_id == photo["id"]
                and self.selection.geometry_info
                and not self.selection.geometry_info.get("preview_kind")):
            overlays, grid = self.selection_overlays()
            return self.selection.refresh_source_overlays(overlays, grid)
        image = self.canvas.current
        if image is None or image.isNull() or not context or context.get("photo") != photo["id"]:
            return False
        from .workspace import output_rectangle

        shown_recipe = context["recipe"]
        mode = RESULT_MODES[context["engine"]]
        values = shown_recipe.get("post_controls", {}).get(mode, {}).get("values", {})
        if any(key.startswith("geometry.") for key in values):
            # SelectionMapping only inverts the source crop and shared orientation.
            # Use the full-source locator for finishing geometry such as straightening.
            return False
        shown_rectangle = output_rectangle(shown_recipe, photo["analysis_roi"], photo["source_shape"])
        if self.geometry_role == "meter_grid":
            a, b, c, d = self.project.recipe()["roi"] or photo["analysis_roi"]
            desired_rectangle = output_rectangle(
                self.project.recipe(), photo["analysis_roi"], photo["source_shape"]
            )
            if not all(x0 <= a < c <= x1 and y0 <= b < d <= y1
                       for x0, y0, x1, y1 in (shown_rectangle, desired_rectangle)):
                return False
        overlays, grid = self.selection_overlays()
        self.selection.set_preview(
            image, photo["source_shape"],
            output_roi=shown_rectangle,
            output_orientation=shown_recipe.get("output_orientation"),
            overlays=overlays, grid=grid, preserve_view=True,
        )
        self.selection.source_photo_id = photo["id"]
        self.selection.drawing_enabled = self.geometry_role not in ("inspect", "meter_grid")
        self.selection.shape_kind = (self.shape_choice.currentData()
                                     if self.geometry_role in ("include", "exclude", "highlight_protect") else "rectangle")
        if self.geometry_role == "meter_grid":
            self.canvas_stack.setCurrentWidget(self.selection)
            self.show_region_exit()
        return True

    def begin_selection(self, role):
        if not self.flush_advanced():
            self.status_message("请先修正左侧高级参数组合。")
            return
        try:
            photo = self.project.photo()
            if (role in ("highlight", "highlight_effect", "highlight_protect")
                    and native_headroom_active(self.project.recipe())):
                self.status_message("当前 NegPy 高光找回根据整张负片的密度映射。")
                return
            if role == "meter_grid" and self.project.recipe().get("measurement_method") not in ("zonal", "smart_zonal"):
                role = "inspect"
            if not photo["initial_job"] or self.tasks.busy:
                raise ValueError("请先完成源准备，并等待当前处理结束")
            if role != self.geometry_role:
                self.selection.cancel_drawing()
                if (self.geometry_role in ("highlight", "highlight_effect", "highlight_protect")
                        and getattr(self, "highlight_full_source", False)):
                    self.cancel_highlight_locator()
            if role == "crop":
                from .workflow_crop_preview import begin_crop_selection

                try:
                    begin_crop_selection(self)
                except Exception as error:
                    self.preview_failed(self.token, str(error))
                return
            if role in ("highlight", "highlight_effect", "highlight_protect"):
                self.highlight_full_source = False
            previous_role, self.geometry_role = self.geometry_role, role
            if self.refresh_selection_preview():
                self.canvas_stack.setCurrentWidget(self.selection)
                self.show_region_exit()
                self.status_message("格内显示原始合成透射的抽样密度。悬停可查看三路读数、范围和抽样点数。"
                                    if role == "meter_grid" and self.project.recipe().get("smart_metering") else
                                    "格内为 RGB 平均光密度；悬停查看 RGB 分量、范围及有效样本。"
                                    if role == "meter_grid" else
                                    "框选需要找回高光的区域。橙色为作用区，青色为参考区，绿色为保护区。"
                                    if role == "highlight_effect" else
                                    "在画面上绘制高光参考。青色为参考区，绿色为保护区。"
                                    if role == "highlight" else
                                    "在当前正像上绘制；选区和异常策略自动更新预览，可连续绘制。")
                return
            if role in ("highlight", "highlight_effect", "highlight_protect"):
                self.highlight_full_source = True
                self.canvas_stack.setCurrentWidget(self.canvas)
                self.show_region_exit()
                from .workflow_crop_preview import request_crop_frame

                try:
                    request_crop_frame(self)
                except Exception as error:
                    self.preview_failed(self.token, str(error))
                return
            self.geometry_role = previous_role
            source_job = self.project.source_job()
            if source_job is None:
                raise ValueError("当前平场／源配置尚未重新处理完成。")
            path = (
                self.project.workspace.root
                / "runs"
                / source_job["id"]
                / "geometry.json"
            )
            geometry = photo.get("geometry") or (json.loads(path.read_text()) if path.exists() else {})
            if not geometry.get("positive_preview") or not Path(geometry["positive_preview"]).is_file():
                manifest = path.with_name("manifest.json")
                self.pending_geometry = dict(
                    photo=photo["id"], role=role, stage=self.step
                )
                if self.live.process is not None:
                    self.cancel_preview()
                self.tasks.start(
                    dict(
                        action="geometry_prepare",
                        manifest=str(manifest),
                        manifest_sha256=sha256(manifest),
                        directory=str(
                            self.project.workspace.root
                            / "geometry-cache"
                            / uuid.uuid4().hex
                        ),
                    )
                )
                self.status_message("正在准备完整源画幅的正像定位图，当前画面保留…")
                self.sync_controls()
                return
            self.geometry_role = role
            overlays, grid = self.selection_overlays()
            self.selection.set_geometry(geometry, overlays, grid=grid, source_id=photo["id"], positive=True)
            self.selection.drawing_enabled = role not in ("inspect", "meter_grid")
            self.selection.shape_kind = (
                self.shape_choice.currentData()
                if role in ("include", "exclude", "highlight_protect")
                else "rectangle"
            )
            self.canvas_stack.setCurrentWidget(self.selection)
            self.show_region_exit()
            self.status_message(
                "完整源分区网格；点击选择分区，悬停查看 RGB 光密度。"
                if role == "meter_grid" else
                "在完整源画面框选需要找回高光的区域。橙色为作用区，青色为参考区，绿色为保护区。"
                if role == "highlight_effect" else
                "在完整源画面绘制高光参考。青色为参考区，绿色为保护区。"
                if role == "highlight" else
                "使用完整源画幅正像定位；选区仍自动生效。"
            )
        except Exception as error:
            self.error(error)

    def toggle_highlight_frame(self):
        if self.geometry_role not in ("highlight", "highlight_effect", "highlight_protect"):
            return
        self.selection.cancel_drawing()
        if not getattr(self, "highlight_full_source", False):
            self.highlight_full_source = True
            self.canvas_stack.setCurrentWidget(self.canvas)
            self.show_region_exit()
            from .workflow_crop_preview import request_crop_frame

            try:
                request_crop_frame(self)
            except Exception as error:
                self.preview_failed(self.token, str(error))
            return
        self.highlight_full_source = False
        if not self.refresh_selection_preview():
            self.highlight_full_source = True
            self.show_region_exit()
            self.status_message("当前画面的几何变换不能精确映射选区，请使用完整源画面。")
            return
        self.cancel_highlight_locator()
        self.canvas_stack.setCurrentWidget(self.selection)
        self.show_region_exit()
        shown, desired = self.shown_context or {}, self.preview_context() or {}
        if any(shown.get(key) != desired.get(key) for key in ("photo", "engine", "recipe_sha256", "repair_plan_sha256")):
            self.preview_timer.start()

    def cancel_highlight_locator(self):
        pending = getattr(self, "crop_locator_pending", None)
        self.crop_locator_pending = None
        if pending and pending.get("token") == self.token:
            self._invalidate_edited_frame()
            if self.preview_activity.active and self.preview_activity.token == pending["token"]:
                self.preview_activity.finish(pending["token"], message="已取消完整画面预览")
            self.set_preview_updating(False)

    def show_region_exit(self):
        self.sync_drawing_hint()
        self.region_done.setText({
            "crop": "完成裁切",
            "meter_grid": "关闭分区网格",
            "import_roi": "退出导入画面定位",
        }.get(self.geometry_role, "退出绘制"))
        self.region_done.show()
        highlight_role = self.geometry_role in ("highlight", "highlight_effect", "highlight_protect")
        self.highlight_frame_toggle.setVisible(highlight_role)
        self.highlight_frame_toggle.setText(
            "返回当前画面" if getattr(self, "highlight_full_source", False) else "显示完整源画面"
        )
        self.region_done.set_attention(True)
        self.zone_note.setVisible(self.geometry_role == "meter_grid")
        self.meter_grid_button.setText(
            "关闭分区网格与数值" if self.geometry_role == "meter_grid" else "显示分区网格与数值"
        )
        if self.geometry_role != "meter_grid":
            self.zone_menu.close()
        if hasattr(self, "crop_button"):
            self.crop_button.setChecked(self.geometry_role == "crop")

    def leave_selection(self):
        was_crop = self.geometry_role == "crop"
        was_import = self.geometry_role == "import_roi"
        fast_crop = None
        if was_crop:
            from .workflow_crop_preview import confirmed_crop_preview, submit_crop_fit_preview

            fast_crop = confirmed_crop_preview(self)
        if self.geometry_role == "meter_grid":
            self.meter_grid_hidden = True
        self.finish_selection()
        if was_crop and self.preview_timer.isActive():
            self.preview_timer.stop()
            if fast_crop is not None:
                self.preview_scopes.cancel()
                self.scope_panel.set_scope_data(None)
                self.scope_panel.caption.setText("裁切后的 RGB · 正在取样")
                self.canvas.set_interactive_image(fast_crop, "裁切 · 快速预览")
            if not submit_crop_fit_preview(self):
                self.request_edited_preview()
        elif was_import:
            self.set_stage(0)
            self.schedule_import_preview()

    def finish_selection(self):
        was_crop = self.geometry_role == "crop"
        was_full_highlight = (self.geometry_role in ("highlight", "highlight_effect", "highlight_protect")
                              and getattr(self, "highlight_full_source", False))
        if was_crop or was_full_highlight:
            self.cancel_highlight_locator()
        self.highlight_full_source = False
        self.__dict__.pop("_import_roi_context", None)
        self.geometry_role = None
        if hasattr(self, "canvas_stack"):
            self.selection.cancel_drawing()
            self.selection.crop_handles.configure(None, 0)
            if self._straighten_panel is not None:
                self._exit_straighten_draw(message=None)
            self.canvas_stack.setCurrentWidget(self.canvas)
            self.sync_drawing_hint()
            self.region_done.set_attention(False)
            self.region_done.setText("退出绘制")
            self.meter_grid_button.setText("显示分区网格与数值")
            self.region_done.hide()
            self.highlight_frame_toggle.hide()
            self.zone_note.hide()
            self.zone_menu.close()
            self.selection.selected_zone = None
        if hasattr(self, "crop_button"):
            self.crop_button.setChecked(False)
        if was_crop or was_full_highlight:
            self.crop_locator_pending = None
            waiting = self.__dict__.pop("_crop_waiting_for_base", None)
            if was_crop:
                from .workflow_crop_preview import restore_crop_scopes

                restore_crop_scopes(self)
            photo = self.current_photo()
            shown, desired = self.shown_context or {}, self.preview_context() or {}
            if (not self.closing and photo and photo.get("initial_job")
                    and not (waiting == self.token and self.preview_activity.active
                             and self._preview_recipe_matches(self.preview_contexts[waiting]))
                    and any(shown.get(key) != desired.get(key)
                            for key in ("photo", "engine", "recipe_sha256", "repair_plan_sha256"))):
                self.preview_timer.start()
            elif was_crop:
                self.show_preview_notice()

    def shape_selected(self, shape):
        if self.tasks.busy or not self.geometry_role or self.geometry_role == "inspect":
            return
        if not self.flush_advanced():
            self.status_message("请先修正左侧高级参数组合。")
            return
        photo = None
        photo_fields, previous_state = (), {}
        committed = False
        try:
            role = self.geometry_role
            bounds = shape_bounds(shape)
            if role == "import_roi":
                from .workflow_import_roi import accept_import_roi

                accept_import_roi(self, bounds)
                return
            photo = self.project.photo()
            photo_fields = {
                "include": ("frame_detection_uncertain",),
                "frame_meter": ("frame_detection_uncertain",),
                "protect": ("protected_rois",),
            }.get(role, ())
            if role in ("highlight", "highlight_effect", "highlight_protect"):
                photo_fields = ("suspended_highlight_controls", "highlight_reference_origin",
                                "highlight_reference_drawn_roi", "highlight_reference_aligned")
            previous_state = {key: deepcopy(photo[key]) for key in photo_fields if key in photo}
            if role in ("include", "exclude", "protect", "frame_meter"):
                if role == "frame_meter":
                    from .picture import metering_region_from_frame

                    bounds = metering_region_from_frame(bounds, photo["source_shape"])
                    shape = dict(type="rectangle", bounds=bounds)
                recipe = self.meter_recipe()
                if recipe.get("measurement_method") == "negpy":
                    if role not in ("include", "frame_meter") or shape["type"] != "rectangle":
                        raise ValueError("NegPy 原生测量支持矩形区域；非矩形与排除工具请选实验分区模式。")
                    recipe["roi"] = bounds
                else:
                    meter = meter_space(recipe)["metering"]
                    if role in ("include", "frame_meter"):
                        recipe["roi"] = bounds
                        meter["include"] = [shape]
                    elif role == "exclude":
                        meter["exclude"].append(shape)
                    else:
                        photo["protected_rois"].append(bounds)
                    set_meter_space(recipe, meter, self.avoidance.currentData(), photo["protected_rois"])
            else:
                recipe = self.project.recipe()
                if role == "crop":
                    recipe.update(crop=True, output_roi=bounds)
                else:
                    high = recipe.get("highlight_controls")
                    if high is None:
                        high = photo.pop("suspended_highlight_controls", None)
                        if high is None:
                            high = dict(
                                version=1,
                                reference_roi=recipe.get("roi") or photo["analysis_roi"],
                                controls=dict(strength=self.highlight_strength.value() / 100),
                            )
                            photo["highlight_reference_origin"] = "automatic"
                            photo.pop("highlight_reference_drawn_roi", None)
                            photo.pop("highlight_reference_aligned", None)
                        else:
                            high = deepcopy(high)
                        recipe["highlight_controls"] = high
                    if role == "highlight":
                        aligned = fit_manual_highlight_reference(
                            recipe, photo["source_shape"], bounds, self.project.metering_receipt()
                        )
                        high.pop("automatic_reference", None)
                        high["reference_roi"] = aligned
                        photo["highlight_reference_origin"] = "manual"
                        photo["highlight_reference_drawn_roi"] = bounds
                        photo["highlight_reference_aligned"] = aligned != bounds
                    elif role == "highlight_effect":
                        if high.get("effect_area") is None:
                            high["effect_area"] = dict(include=[], feather_pixels=64)
                        high["effect_area"]["include"].append(shape)
                    else:
                        if high.get("protection") is None:
                            high["protection"] = dict(include=[], feather_pixels=0)
                        high["protection"]["include"].append(shape)
            self.project.set_recipe(recipe, label={
                "crop": "调整裁切范围", "include": "调整密度选区", "frame_meter": "根据有效画幅调整密度选区", "exclude": "添加测量避让",
                "protect": "添加保护区", "highlight": "调整高光参考区",
                "highlight_effect": "添加高光作用区", "highlight_protect": "添加高光保护区",
            }[role], confirmed_frame=role in ("include", "frame_meter"))
            committed = True
            self.sync_controls()
            if (
                role == "highlight"
                and aligned != bounds
                and self.selection.temporary is not None
            ):
                self.selection.temporary.setPath(
                    self.selection.path(dict(type="rectangle", bounds=aligned))
                )
            # The committed source mask now owns this outline. A background
            # positive refresh should preserve only a stroke still being drawn.
            if self.selection.temporary is not None:
                self.selection.scene().removeItem(self.selection.temporary)
                self.selection.temporary = None
            self.selection.temporary_shape = None
            if role in ("include", "frame_meter"):
                self.meter_grid_hidden = False
                self.finish_selection()
                if recipe.get("measurement_method") in ("zonal", "smart_zonal"):
                    self.begin_selection("meter_grid")
                self.schedule_preview()
                return
            self.refresh_selection_preview()
            self.schedule_preview()
            self.region_done.remind()
            self.status_message(
                "裁切范围已记录，可继续拖动调整。" if role == "crop" else
                "高光参考已按分析网格收边，正在更新预览。"
                if role == "highlight" and aligned != bounds else
                "选区已生效，正在更新正像；可继续绘制，无需确认。"
            )
        except Exception as error:
            if photo_fields and not committed:
                for key in photo_fields:
                    photo.pop(key, None)
                photo.update(previous_state)
                self.selection.cancel_drawing()
            self.error(error)

    def clear_exclusions(self):
        if not self.flush_advanced():
            self.status_message("请先修正左侧高级参数组合。")
            return
        try:
            recipe = self.meter_recipe()
            meter = meter_space(recipe)["metering"]
            meter.update(exclude=[], excluded_rois=[])
            self.project.photo()["protected_rois"] = []
            set_meter_space(recipe, meter, self.avoidance.currentData(), [])
            self.project.set_recipe(recipe)
            self.sync_controls()
            self.refresh_selection_preview()
            self.schedule_preview()
        except Exception as error:
            self.error(error)

    def confirm_candidates(self):
        if self.tasks.busy or not self.current_photo():
            return
        if not self.flush_advanced():
            self.status_message("请先修正左侧高级参数组合。")
            return
        try:
            self.project.confirm_candidates()
            self.sync_controls()
            self.refresh_selection_preview()
            self.schedule_preview()
            self.status_message("已确认候选并加入手工排除，正在更新预览。")
        except Exception as error:
            self.error(error)

    def sync_crop_controls(self):
        photo = self.current_photo()
        ready = bool(photo and photo["initial_job"] and not self.tasks.busy)
        for panel in getattr(self, "crop_panels", {}).values():
            panel.setEnabled(ready)
            if photo:
                panel.set_recipe(self.project.recipe(), photo["engine"])

    def crop_post_changed(self, angle, crop_to_valid=None):
        if self.loading or self.tasks.busy or not self.current_photo():
            return
        if not self.flush_advanced():
            self.status_message("请先修正左侧高级参数组合。")
            return
        from .workflow_crop_ui import straighten_recipe

        try:
            current = self.project.recipe()
            engine = self.current_photo()["engine"]
            if crop_to_valid is None:
                values = current.get("post_controls", {}).get(RESULT_MODES[engine], {}).get("values", {})
                crop_to_valid = values.get("geometry.crop_to_valid", False)
            recipe = straighten_recipe(current, engine, angle, crop_to_valid)
            if recipe == current:
                return
            if self.geometry_role == "crop":
                self.project.set_recipe(recipe, label="拉直")
                self.sync_controls()
                self.refresh_selection_preview()
                return
            self.finish_selection()
            self.project.set_recipe(recipe, label="拉直")
            from .workflow_crop_preview import show_straighten_feedback, submit_crop_fit_preview

            show_straighten_feedback(self, self.project.recipe())
            self.sync_controls()

            if submit_crop_fit_preview(self):
                return
            self.canvas.fit()
            self.schedule_preview()
        except Exception as error:
            self.error(error)
            self.sync_crop_controls()
            self.refresh_selection_preview()

    def clear_crop(self):
        if not self.flush_advanced():
            self.status_message("请先修正左侧高级参数组合。")
            return
        if self.current_photo():
            recipe = self.project.recipe()
            recipe["crop"] = False
            recipe.pop("output_roi", None)
            self.project.set_recipe(recipe, label="取消输出裁切")
            self.sync_controls()
            if self.geometry_role == "crop":
                self.selection.points = []
                self.selection.temporary_shape = None
            self.refresh_selection_preview()
            self.schedule_preview()

    def save_version(self, *, import_stage=None):
        if self.tasks.busy or not self.current_photo():
            return
        if not self.flush_advanced():
            self.status_message("请先修正左侧参数组合，再保存版本。")
            return
        anchor_offer = None
        if getattr(self, "repair_preparing", None) is not None:
            from .repair_render_anchor import borrow_offer
            self._dust_anchor_lease, anchor_offer = borrow_offer(self.live, self.project.workspace.root)
        try:
            self.cancel_preview()
            job = self.project.enqueue()
            self.project.workspace.set_state(job["id"], "running")
            request = dict(
                **job,
                action="render",
                only_mode=RESULT_MODES[self.project.photo()["engine"]],
                directory=str(self.project.workspace.root / "runs" / job["id"]),
                # Prior completed decode lets the renderer reuse the
                # decoded-RAW cache instead of re-decoding the triplet.
                decode_anchor=self.project.decode_anchor(recipe=job["recipe"]),
                repair_plan=self.project.repair_context(recipe=job["recipe"]),
            )
            if anchor_offer:
                request["repair_render_anchor"] = anchor_offer
            if import_stage is not None:
                request["import_stage"] = import_stage
            self.tasks.start(request)
            self.last_error = None
            self.status_message(
                "正在核对并导入，完成后进入画幅与测量。" if import_stage is not None
                else "正在按当前配方生成完整分辨率版本；已有成片保留。"
            )
            self.sync_controls()
        except Exception as error:
            WorkflowWindow._release_dust_anchor(self)
            self.error(error)

    def _release_dust_anchor(self):
        lease = getattr(self, "_dust_anchor_lease", None)
        if lease is not None:
            lease.cleanup()
            self._dust_anchor_lease = None

    def task_started(self):
        self.progress.setRange(0, 0)
        self.progress.show()
        self.status_message("正在准备任务…")
        if (getattr(self.tasks, "request", None) or {}).get("action") == "export_batch":
            from .workflow_sweep import begin_export_sweep

            begin_export_sweep(self)

    def task_progress(self, event):
        fraction = event.get("fraction")
        self.progress.setRange(0, 0 if fraction is None else 1000)
        if fraction is not None:
            self.progress.setValue(round(float(fraction) * 1000))
        message = event.get("message", "处理中…")
        self.status_message(message)
        if getattr(self, "_metal_sweep_container", None) is not None:
            from .workflow_sweep import update_export_sweep

            update_export_sweep(self, fraction, message)
        preparing = getattr(self, "repair_preparing", None)
        if preparing is not None:
            preparing.update_progress(event)

    def task_done(self, request, result):
        WorkflowWindow._release_dust_anchor(self)
        self.progress.hide()
        action = request["action"]
        try:
            if action == "probe":
                self.register_import_photo(result["raw"], "rgb")
                self.refresh_photos()
                self.probe_next()
                return
            if action == "render":
                binding = self.project.data["jobs"][request["id"]]
                first_import = self.project.photo(binding["photo"])["initial_job"] is None
                sample, manifest = self.project.completed(request["id"])
                self.project.photo(binding["photo"]).pop("import_error", None)
                self.project.save()
                self.flatfield_rendered(request, manifest)
                if request.get("import_stage") is not None:
                    failed_id = getattr(self, "failed_request", {}).get("id")
                    failed_binding = self.project.data["jobs"].get(failed_id, {})
                    if failed_binding.get("photo") == binding["photo"]:
                        self.failed_request = {}
                if binding["photo"] == self.project.data["current"]:
                    if (binding["engine"] == self.project.photo()["engine"]
                            and request.get("import_stage") == self.step
                            and source_recipe_identity(request["recipe"])
                            == source_recipe_identity(self.project.recipe())):
                        self.set_stage(2)
                    if binding["engine"] == self.project.photo()["engine"]:
                        self.load_records(*self.saved_images(sample))
                    else:
                        self.request_engine_preview()
                self.refresh_photos()
                self.status_message(
                    "完整分辨率版本已保存，RGB16／ICC 已通过现有输出核对。"
                )
                if (first_import and request.get("import_stage") is not None and self.step == 2
                        and binding["photo"] == self.project.data["current"]
                        and manifest.get("density_window")):
                    from .picture import AUTO_PICTURE_INSET

                    region = manifest.get("picture_region") or {}
                    inset = region.get("inset_per_side") if isinstance(region, dict) else None
                    automatic_80 = (request["recipe"].get("roi") is None
                                    and type(inset) in (int, float)
                                    and abs(inset - AUTO_PICTURE_INSET) < 1e-12)
                    prefix = ("已自动测量中心约 80% 画面。" if automatic_80
                              else "密度测量已完成。")
                    self._measurement_hint_photo = binding["photo"]
                    self._measurement_hint_text = prefix + "可直接进入转换调色，也可手动重选区域。"
                    self._measurement_hint_timer.start(5000)
                    self.sync_drawing_hint()
                self.job_saved.emit(request["id"])
            elif action == "export_batch":
                report = result["report"]
                message = f"已导出 {len(report['saved'])} 份 TIFF，失败 {len(report['errors'])} 份。"
                if report["errors"]:
                    from .workflow_exports import remaining_export_items

                    remaining = remaining_export_items(request, report)
                    if remaining:
                        self.failed_request = {**request, "items": remaining, "retry_partial_export": True}
                        self._failed_preview = False
                        message += "可重试失败项。"
                    self.last_error = str(report["errors"])
                elif getattr(self, "failed_request", {}).get("action") == "export_batch":
                    self.failed_request = {}
                    self.last_error = None
                self.status_message(message)
                if getattr(self, "_metal_sweep_container", None) is not None:
                    from .workflow_sweep import complete_export_sweep

                    complete_export_sweep(
                        self,
                        success=bool(report.get("saved") and not report.get("errors")),
                        summary=f"已导出 {len(report['saved'])} 份 TIFF",
                    )
            elif action == "repair_prepare":
                receipt = Path(request["directory"]) / "receipt.json"
                self.project.workspace.data.setdefault("repairs", []).append(
                    str(receipt)
                )
                self.project.workspace.save()
                self._close_repair_preparing()
                from .repair_ui import RepairDialog

                dialog = RepairDialog(
                    receipt, self.project.workspace.root / "requests", self
                )
                dialog.finished.connect(lambda: self.repair_finished(receipt))
                dialog.showMaximized()
                self.repair_dialog = dialog
            elif action == "geometry_prepare":
                pending = getattr(self, "pending_geometry", None)
                self.pending_geometry = None
                if pending:
                    photo = self.project.photo(pending["photo"])
                    photo["geometry"] = result["geometry"]
                    self.project.save()
                    if (
                        self.project.data["current"] == photo["id"]
                        and self.step == pending["stage"]
                    ):
                        self.begin_selection(pending["role"])
                        if pending["role"] == "meter_grid":
                            self.request_preview()
            elif action == "flatfield_import":
                self.flatfield_imported(request, result)
            pending_repair = getattr(self, "pending_repair_save", None)
            if action == "render" and pending_repair == request["id"]:
                QTimer.singleShot(0, lambda: self._resume_repair_save(pending_repair))
        except Exception as error:
            if request.get("auto_import"):
                self.auto_import.failed(request, str(error), False)
            self.error(error)
            # 任务完成回调里的异常曾只写状态行，用户几乎不可见；
            # 弹窗直陈原因。仅真实桌面会话弹模态，避免阻塞测试。
            from PyQt6.QtGui import QGuiApplication

            if QGuiApplication.platformName() != "offscreen":
                GlassMessageBox.warning(self, "任务未完成", str(error))
        if request.get("auto_import") and self.project.workspace.job(request["id"])["state"] == "complete":
            self.auto_import.completed(request)
        self.sync_controls()

    def task_failed(self, request, message, cancelled):
        WorkflowWindow._release_dust_anchor(self)
        self.progress.hide()
        if getattr(self, "_metal_sweep_container", None) is not None:
            from .workflow_sweep import complete_export_sweep

            complete_export_sweep(self, success=False)
        if request.get("auto_import"):
            self.project.workspace.set_state(request["id"], "cancelled" if cancelled else "failed", error=message)
            self.auto_import.failed(request, message, cancelled)
            self.status_message("批量处理已暂停。" if cancelled else "此照片处理失败；其余照片会自动继续。" + str(message))
            return
        if getattr(self, "pending_repair_save", None) == request.get("id"):
            self.pending_repair_save = None
        preparing = getattr(self, "repair_preparing", None)
        if preparing is not None and not preparing.failed:
            preparing.show_failure(message, cancelled)
        if request["action"] == "flatfield_import":
            self.flatfield_failed(request, message, cancelled)
        if request["action"] == "render":
            self.project.workspace.set_state(
                request["id"], "cancelled" if cancelled else "failed", error=message
            )
        self.error("任务已取消，旧版本保留" if cancelled else message)
        self.failed_request = deepcopy(request)
        if request["action"] == "probe":
            if not cancelled and self.pending_probe:
                self.probe_next()
                return
            if not cancelled and getattr(self, "_import_added", []):
                self.probe_next()
                return
            self.pending_probe = []
        self.sync_controls()
        if request["action"] == "render" and not cancelled:
            from .workflow_import_roi import offer_import_roi

            try:
                offer_import_roi(self, request, message)
            except Exception as error:
                self.error(error)

    def cancel_task(self):
        if self.tasks.busy:
            request = self.tasks.request
            if request.get("action") == "probe":
                self.pending_probe = []
                self.auto_import.cancel()
            elif request.get("auto_import"):
                self.auto_import.cancel()
            self.tasks.cancel()
        elif self.preview_activity.active:
            token = self.preview_activity.token
            self.preview_timer.stop()
            self.token += 1
            self.live.invalidate(self.token)
            self.preview_activity.finish(token, state="cancelled", message="已取消更新，保留当前画面")
            self.show_preview_notice("已取消更新，当前画面保留")

    def retry_last(self):
        if getattr(self, "_failed_preview", False) and not self.tasks.busy:
            self.request_preview()
            return
        request = getattr(self, "failed_request", None)
        if not request or self.tasks.busy or self.geometry_role == "import_roi":
            return
        if request["action"] == "render":
            binding = self.project.data["jobs"][request["id"]]
            if request.get("import_stage") is not None:
                self.set_stage(0)
                if self.step == 0:
                    self.select_photo(binding["photo"])
                    self.confirm_import()
                return
            self.set_stage(3)
            if self.step != 3:
                return
            self.select_photo(binding["photo"])
            if self.project.data["current"] != binding["photo"]:
                return
            self.project.select_engine(binding["engine"])
            self.sync_controls()
            self.save_version()
        elif request["action"] == "probe":
            self._import_added = []
            self.pending_probe = [request["raw"]]
            self.probe_next()
        elif request["action"] == "geometry_prepare":
            retry = {
                **request,
                "directory": str(
                    self.project.workspace.root / "geometry-cache" / uuid.uuid4().hex
                ),
            }
            self.last_error = None
            self.tasks.start(retry)
            self.sync_controls()
        elif request["action"] == "flatfield_import":
            retry = {**request, "directory": str(self.project.workspace.root / "calibrations" / uuid.uuid4().hex)}
            self.last_error = None
            self.tasks.start(retry)
            self.sync_controls()
        elif request["action"] == "export_batch" and request.get("retry_partial_export") is True:
            from .workflow_exports import retry_export_request

            try:
                retry = retry_export_request(request)
                self.cancel_preview()
                self.tasks.start(retry)
                self.last_error = None
                self.sync_controls()
            except Exception as error:
                self.error(error)

    def fit_visible_preview(self):
        if self.canvas_stack.currentWidget() is self.selection:
            self.selection._fit_mode = True
            self.selection.fitInView(self.selection.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            return
        self._cancel_pending_zoom()
        self.canvas.fit()

    def _cancel_pending_zoom(self):
        # fit() clears the viewport's request id. A late tile cannot complete
        # the corresponding progress indicator, so retire only that request.
        full = self.pending_actual and self._shown_frame_matches() and any(
            job and job.get("token") == self.token and job.get("full_resolution")
            for job in (self.live.active, self.live.pending)
        )
        self.pending_actual = False
        if ((full or self.token in self.detail_contexts)
                and self.preview_activity.active and self.preview_activity.token == self.token):
            self.preview_activity.finish(self.token, state="cancelled", message="已返回适应画面")
            self._invalidate_edited_frame()

    def request_actual(self):
        self.pending_actual = True
        self.request_preview(full=True)

    def _detail_context_matches(self, context, token):
        if self.closing or token != self.token or context["display_revision"] != self.display_revision:
            return False
        return WorkflowWindow._preview_recipe_matches(self, context)

    def _preview_recipe_matches(self, context):
        current = self.preview_context()
        return bool(current and current["photo"] == context["photo"]
                    and current["engine"] == context["engine"]
                    and current["recipe_sha256"] == context["recipe_sha256"]
                    and current.get("repair_plan_sha256") == context.get("repair_plan_sha256"))

    def present_cached_detail(self):
        if self.detail_contexts.get(self.token):
            self.preview_activity.finish(self.token, message="高清预览已更新")
            self._invalidate_edited_frame()
        self.set_preview_updating(False)
        self.status_message("当前可见区域的清晰预览已更新")

    def request_detail_preview(self, view, *, refine=False):
        request_id = view["request_id"]
        if refine and not self.canvas.detail_pending(request_id):
            return
        if self._tone_drag is not None:
            self.canvas.detail_failed(request_id)
            return
        current, shown = self.preview_context(), self.shown_context
        base_in_flight = _base_frame_in_flight(self.live, self.token)
        display_pending = getattr(self, "base_display_pending", None)
        if (self.closing or self.tasks.busy or not current or not shown
                or base_in_flight
                or (display_pending is not None and display_pending[1] == self.token)
                or self.canvas_stack.currentWidget() is not self.canvas
                or any(shown.get(key) != current.get(key)
                       for key in ("photo", "engine", "recipe_sha256", "repair_plan_sha256"))):
            # A changed recipe needs its matching base frame first. set_images
            # schedules the viewport again while preserving the current view.
            self.canvas.detail_failed(request_id)
            return
        try:
            x0, y0, x1, y1 = view["roi"]
            viewport = dict(x=x0, y=y0, width=x1 - x0, height=y1 - y0,
                            output_size=list(view["source_size"]),
                            sample_step=view["sample_step"])
            recipe = self.project.recipe()
            manifest = self.project.preview_base()
            self.token += 1
            context = {**current, "request_id": request_id,
                       "display_revision": self.display_revision,
                       "center_only": view.get("center_only", False)}
            if (not refine and current["engine"] == "native" and recipe.get("measurement_method") == "negpy"
                    and viewport["sample_step"] > 1 and (x1 - x0) * (y1 - y0) > 16 * 1024**2):
                context["proxy_view"] = view
            self.detail_contexts[self.token] = context
            self.detail_contexts = {key: value for key, value in self.detail_contexts.items()
                                    if key >= self.token - 16}
            self.live.submit(dict(
                token=self.token, manifest=str(manifest), manifest_sha256=sha256(manifest),
                mode=RESULT_MODES[current["engine"]], draft_recipe=recipe,
                controls={key: value for key, value in recipe.items()
                          if key in (*EDITING_DOCUMENT_KEYS, "exposure_ev", "cool_tone")},
                full_resolution=False, viewport=viewport, detail_id=request_id,
                **({"viewport_proxy": True} if "proxy_view" in context else {}),
                repair_plan=self.project.repair_context(recipe=recipe),
                defer_reference=True,
            ))
            self.begin_preview_activity(self.token, "正在加载当前区域的清晰预览…", stage="detail")
            self.status_message("正在加载当前区域的清晰预览…")
        except Exception as error:
            self.canvas.detail_failed(request_id)
            if not self.preview_activity.active or self.preview_activity.token != self.token:
                self.preview_activity.start(self.token)
            self.preview_activity.finish(self.token, state="failed", message="高清预览失败：" + str(error))
            self.status_message("高清预览未更新：" + str(error))

    def _start_display_work(self, work, current, abandon, failed):
        """Wait for decode prewarm without losing ownership of display inputs."""
        pending = getattr(self, "_deferred_display_work", None)
        if pending is None:
            pending = self._deferred_display_work = {}
        marker = object()

        def cancel():
            if pending.pop(marker, None) is not None:
                try:
                    abandon()
                except OSError as error:
                    from .diagnostics import failure

                    failure("deferred_display_cleanup_failed", error)

        def start(check_current=True):
            if marker not in pending:
                return
            if check_current and (self.closing or not current()):
                cancel()
                return
            self.pool.start(work)
            pending.pop(marker, None)

        def on_error(error):
            cancel()
            failed(str(error))

        pending[marker] = cancel
        try:
            gate = getattr(self, "prewarm_gate", None)
            if gate is None or not gate.defer(start, on_error):
                start(check_current=False)
        except Exception:
            cancel()
            raise

    def load_detail_records(self, event):
        token = event["token"]
        context = self.detail_contexts.get(token)
        if (context is None or event.get("detail_id") != context["request_id"]
                or not self._detail_context_matches(context, token)):
            self.live.discard(event)
            return
        target, proof = self.display_target, self.proof_space
        if target is None:
            from .workflow_display import DisplayTarget, named_reference_profile, profile_description

            icc = self.display_icc or named_reference_profile("srgb")
            target = DisplayTarget(
                icc=icc, description="高清显示回退", profile_name=profile_description(icc),
                monitor_icc=None, monitor_description="未确认屏幕ICC", screen_name="显示回退",
                screen_id=None, source="explicit-display-fallback", assumed=True,
            )
        viewport = event["viewport"]

        def read():
            try:
                if self.closing or token != self.token or context["display_revision"] != self.display_revision:
                    return None
                image = self.display_cache.get_image(event["records"][0], target, proof=proof)
                if self.closing or token != self.token or context["display_revision"] != self.display_revision:
                    return None
                return image, None
            finally:
                self.live.discard(event)

        def presented(result_token, images):
            if images is None or not self._detail_context_matches(context, result_token):
                return
            x, y = viewport["x"], viewport["y"]
            provisional = bool(context.get("proxy_view") and (event.get("preview_quality") or {}).get("viewport_proxy"))
            accepted = self.canvas.set_detail_images(
                images[0], images[1], [x, y, x + viewport["width"], y + viewport["height"]],
                viewport["sample_step"], context["request_id"], provisional=provisional,
            )
            if accepted and provisional:
                self.request_detail_preview(context["proxy_view"], refine=True)
            elif accepted:
                self.set_preview_updating(False)
                self.show_preview_notice()
                self.preview_activity.finish(result_token, message="高清预览已更新")
                self.status_message("中心区域已更新为原像素预览" if context["center_only"]
                                    else "当前可见区域的清晰预览已更新")

        work = Work(token, read)
        work.signals.done.connect(presented)
        def failed(result_token, message):
            if self._detail_context_matches(context, result_token):
                if context.get("proxy_view"):
                    self.request_detail_preview(context["proxy_view"], refine=True)
                    return
                self.canvas.detail_failed(context["request_id"])
                self.preview_activity.finish(result_token, state="failed", message="高清预览失败：" + str(message))
                self.status_message("高清预览未更新：" + str(message))
        work.signals.failed.connect(failed)
        WorkflowWindow._start_display_work(
            self,
            work,
            lambda: self._detail_context_matches(context, token),
            lambda: self.live.discard(event),
            lambda message: failed(token, message),
        )

    def request_engine_preview(self, *, print_edit=False):
        from .workflow_engine_preview import restore_visible_engine_preview

        if self.project.source_job() is None:
            if not self.tasks.busy and self.current_photo() and self.current_photo().get("initial_job"):
                self.save_version()
            return
        # A rapid return to Native metering can keep the verified visible
        # positive. A zonal review still requires its highlight evidence.
        visible = self.shown_context or {}
        can_restore = self.step == 3 or (self.step == 2 and (
            visible.get("review_zonal_highlights")
            or (visible.get("recipe") or {}).get("measurement_method") not in ("zonal", "smart_zonal")
        ))
        if can_restore and restore_visible_engine_preview(self):
            return
        if self.step in (2, 3) and self.restore_retained_fit(preserve_view=True):
            return
        job = self.project.saved_job()
        if job and not self.project.dirty(saved=job):
            sample = self.project.workspace.sample(job)
            self.load_records(*self.saved_images(sample))
        elif not self.tasks.busy:
            if (self.step == 3 and self.canvas.fit_mode
                    and self._can_show_tone_frame()):
                refine_tone = print_edit or (
                    self.project.photo()["engine"] == "native"
                    and auto_sharpen_enabled(self.project.recipe())
                )
                if self.engine_choice.reuse_trial():
                    self.request_preview(tone_edit=refine_tone)
                    return
                self.request_preview(
                    tone_edit=True,
                    interactive_edge=704,
                    engine_proxy=True,
                    refine_tone=refine_tone,
                )
            else:
                self.request_preview()

    def request_edited_preview(self):
        if (self.shown_context or {}).get("repair_plan_sha256"):
            self.request_preview(edited=True)
        else:
            self.request_preview()

    def request_preview(self, full=False, *, tone_edit=False, interactive_edge=None, settled_drag=False,
                        engine_proxy=False, released_proxy=False, refine_tone=False, edited=False):
        self.preview_timer.stop()
        self.tone_preview_timer.stop()
        self.tone_settle_timer.stop()
        if (self.geometry_role == "crop"
                or (self.geometry_role in ("highlight", "highlight_effect", "highlight_protect")
                    and getattr(self, "highlight_full_source", False))):
            from .workflow_crop_preview import request_crop_frame

            try:
                request_crop_frame(self)
            except Exception as error:
                self.preview_failed(self.token, str(error))
            return
        if interactive_edge is None:
            self.set_preview_updating(False)
            if not full:
                self.canvas.clear_detail()
        if (
            self.tasks.busy
            or not self.current_photo()
            or not self.current_photo()["initial_job"]
        ):
            return
        try:
            recipe = self.project.prepare_highlight_reference()
            manifest = self.project.preview_base()
            repair = self.project.repair_context(recipe=recipe)
            photo = self.project.photo()
            repaired_native_fit = repair is not None and photo["engine"] == "native" and self.canvas.fit_mode
            # The normal refinement callback never sets edited. A changed
            # geometry can therefore get one small, mask-mapped frame first.
            shown = self.shown_context or {}
            geometry_proxy = (edited and repaired_native_fit and not full and not tone_edit
                    and self._can_show_fit_proxy()
                    and photo["source_mode"] == "rgb" and photo["id"] == shown.get("photo")
                    and repair["receipt_sha256"] == shown.get("repair_plan_sha256")
                    and recipe.get("measurement_method") in ("negpy", "smart_zonal")
                    and any(recipe.get(k) != (shown.get("recipe") or {}).get(k)
                            for k in ("output_roi", "crop", "output_orientation", "roi")))
            if geometry_proxy:
                tone_edit = engine_proxy = True
                interactive_edge = 512
            defer_repair = (repair is not None and (self._tone_drag is not None or released_proxy)
                            and not full and tone_edit and interactive_edge is not None
                            and not settled_drag and not engine_proxy
                            and self._can_show_tone_frame())
            if defer_repair:
                interactive_edge = min(interactive_edge, 704)
            elif repair is not None and not geometry_proxy and not (engine_proxy and photo["engine"] in ("nikon", "flex")):
                interactive_edge = None
                engine_proxy = False
            fit_edge = (self.native_fit_edge if tone_edit and not engine_proxy and not full and repair is None
                        and photo["engine"] == "native" and self.canvas.fit_mode else None)
            screen_auto_sharpen = (
                tone_edit and self.step == 3 and not full and interactive_edge is None and not engine_proxy
                and photo["engine"] == "native" and repair is None and self.canvas.fit_mode
                and self._can_show_tone_frame() and auto_sharpen_enabled(recipe)
            )
            self.last_error = None
            self._failed_preview = False
            fit_context = self.preview_context(recipe=recipe, repair_plan=repair)
            cached = None
            if not full and interactive_edge is None and not engine_proxy and hasattr(self, "retained_fits"):
                from .workflow_retained_fit import fit_key

                review = (self.step == 2 and photo["engine"] == "native" and not tone_edit
                          and recipe.get("measurement_method") in ("zonal", "smart_zonal"))
                base_key = fit_key(manifest, fit_context, repair, self.native_fit_edge, review=review)
                key = self.retained_fits.variant(base_key, tone_edit)
                fit_context["fit_cache_key"] = key
                if key and self.canvas.fit_mode:
                    pending = self.preview_contexts.get(self.token, {})
                    if (pending.get("fit_cache_key") == key
                            and pending.get("recipe_sha256") == fit_context["recipe_sha256"]
                            and _base_frame_in_flight(self.live, self.token)):
                        return
                    if (self.base_display_pending and self.base_display_pending[1] == self.token
                            and self._displaying_fit == (key, fit_context["recipe_sha256"])):
                        return
                    # Slider release and direct tool edits
                    # bypass schedule_preview. Reuse only this exact grid.
                    if self.geometry_role is None and self._tone_drag is None:
                        cached = self.retained_fits.load(key)
            if cached:
                self._invalidate_edited_frame()
            else:
                self.token += 1
            fit_context["generation"] = self.token
            self.preview_contexts[self.token] = fit_context
            self.preview_contexts = {k: v for k, v in self.preview_contexts.items() if k >= self.token - 16}
            if cached:
                fit_context.update(cached["context"], retained_fit=key, retained_metering=cached.get("metering"))
                self.load_records(*cached["records"], context=fit_context, sample_step=cached["step"])
                return
            warm_tone = (tone_edit and self.canvas.current is not None
                         and (self.preview_reusable or interactive_edge is not None or settled_drag))
            self.begin_preview_activity(self.token, quiet_for=0.18 if warm_tone else 0)
            controls = {
                key: value
                for key, value in recipe.items()
                if key in (*EDITING_DOCUMENT_KEYS, "exposure_ev", "cool_tone")
            }
            if not warm_tone:
                self.mark_preview_pending(clear_detail=not full)
            if engine_proxy:
                self.preview_contexts[self.token]["engine_proxy"] = True
                if refine_tone:
                    self.preview_contexts[self.token]["refine_tone"] = True
            elif tone_edit:
                self.preview_contexts[self.token]["tone_edit"] = True
            if settled_drag:
                self.preview_contexts[self.token]["settled_drag"] = True
            if interactive_edge is not None and not engine_proxy:
                self._tone_needs_settle = True
                self.preview_contexts[self.token]["tone_stroke"] = self._tone_stroke
                normal_edge = fit_edge if photo["engine"] == "native" else 1400
                self.preview_contexts[self.token]["matched_fit_grid"] = interactive_edge == normal_edge
            request = dict(
                token=self.token,
                manifest=str(manifest),
                manifest_sha256=sha256(manifest),
                mode=RESULT_MODES[photo["engine"]],
                controls=controls,
                draft_recipe=recipe,
                full_resolution=bool(full),
                **({"tone_edit": True} if tone_edit else {}),
                **({"engine_proxy": True} if engine_proxy else {}),
                **({"release_priority": True} if settled_drag else {}),
                **({"screen_auto_sharpen": True} if screen_auto_sharpen else {}),
                **({"interactive_edge": interactive_edge} if interactive_edge is not None else {}),
                **({"defer_repair": True} if defer_repair else {}),
                defer_reference=True,
                **({"review_zonal_highlights": True} if self.step == 2 and photo["engine"] == "native"
                   and interactive_edge is None and not full and not tone_edit
                   and recipe.get("measurement_method") in ("zonal", "smart_zonal") else {}),
                **({"metering_edit": True} if interactive_edge is not None and not engine_proxy and self.step == 2
                   and photo["engine"] == "native" else {}),
                **({"fit_edge": fit_edge} if fit_edge is not None else {}),
                repair_plan=repair,
            )
            if request.get("review_zonal_highlights"):
                self.preview_contexts[self.token]["review_zonal_highlights"] = True
            if self.capture_feedback.submit(request):
                # A local frame still supersedes older worker output. Let the
                # same source finish warming for the exact frame on release.
                active = self.live.active or {}
                same = (active.get("manifest") == request["manifest"]
                        and active.get("manifest_sha256") == request["manifest_sha256"])
                self.live.invalidate(self.token, warm_recipe=recipe if same else None)
            else:
                self.live.submit(request)
        except Exception as error:
            self.set_preview_updating(False)
            self.preview_activity.finish(self.token, state="failed", message="预览失败：" + str(error))
            self.error(error)

    def _dispatch_queued_tone_preview(self, token, context):
        # A drag can return to the in-flight value. Release still owes the exact frame.
        if (self._tone_drag is not None and token == self.token
                and self._is_final_tone_context(context) and self._preview_recipe_matches(context)):
            self.tone_preview_timer.stop()
        else:
            self.dispatch_tone_preview()

    def live_ready(self, event):
        if self.engine_choice.receive(event):
            return
        if binding := event.get("capture_binding"):
            self.capture_feedback.prime(binding)
        if event.get("viewport") is not None:
            self.load_detail_records(event)
            return
        context = deepcopy(self.preview_contexts.get(event.get("token")))
        if event.get("interactive_frame") is True:
            if context and context.get("engine_proxy"):
                from .workflow_engine_preview import receive_engine_preview

                receive_engine_preview(self, event, context)
                return
            if context:
                context["preview_quality"] = event.get("preview_quality") or {}
            if self.tone_preview_timer.isActive():
                self._dispatch_queued_tone_preview(event["token"], context)
            self.receive_tone_frame(event, context)
            return
        if context and event.get("token") in (self._tone_release_token, self._tone_settle_generation):
            # The renderer declined the transient route and already returned
            # the ordinary fit result for the final slider value.
            self._tone_release_token = self._tone_settle_generation = None
            self.tone_settle_timer.stop()
            context["settled_drag"] = True
        if context is not None and context.get("crop_locator"):
            from .workflow_crop_preview import receive_crop_frame

            receive_crop_frame(self, event, context)
            return
        if context is not None:
            context["output_size"] = event.get("output_size")
            if event.get("visible_engine_binding") is not None:
                context["visible_engine_binding"] = event["visible_engine_binding"]
        seconds = event.get("seconds")
        self.preview_reusable = bool(event.get("preview_reusable")) and (
            ((event.get("preview_quality") or {}).get("mode") in {"nikon-screen", "flex-screen"})
            or (isinstance(seconds, (int, float)) and seconds <= 1.5)
        )
        if context is not None and event.get("preview_quality"):
            context["preview_quality"] = deepcopy(event["preview_quality"])
        if context is not None and event.get("native_print"):
            context["native_print"] = deepcopy(event["native_print"])
        if context is not None and event.get("metering_receipt") is not None:
            try:
                self.project.remember_preview_metering(context["recipe"], event["metering_receipt"])
                self.refresh_metering_status()
            except Exception as error:
                self.live.discard(event)
                self.preview_failed(event["token"], str(error))
                return
        self.load_records(
            event["records"][0],
            event["records"][1],
            sample_step=event.get("sample_step", 1),
            temporary=event,
            context=context,
        )

    def _accept_tone_frame(self, event, context):
        photo = self.current_photo()
        release = self._tone_release_token == event.get("token") == self.token
        return (not self.closing and (self._tone_drag is not None or release) and context and photo
                and photo["id"] == context["photo"] and photo["engine"] == context.get("engine")
                and context.get("tone_stroke") == self._tone_stroke and self._can_show_tone_frame()
                and (not release or self._is_final_tone_context(context)))

    def receive_tone_frame(self, event, context):
        if not self._accept_tone_frame(event, context):
            self.live.discard(event)
            self._finish_pending_tone_release(event.get("token"))
            return
        self._discard_pending_tone_frame()
        self._tone_display_pending = (event, context, self.display_revision, self.live.discard)
        self._start_tone_display_work()

    def _discard_pending_tone_frame(self):
        if self._tone_display_pending is not None:
            event, _, _, discard = self._tone_display_pending
            self._tone_display_pending = None
            discard(event)

    def _present_tone_image(self, token, context, image):
        if (image is None or image.isNull() or token < self._last_tone_paint_token
                or not self._accept_tone_frame({"token": token}, context)):
            return
        self._last_tone_paint_token = token
        released = self._tone_release_token == token
        self.tone_visible_context = {**context, "released_fit": True} if released else context
        label = None
        if context.get("preview_quality", {}).get("repair_deferred") is True:
            label = _TONE_REPAIR_SETTLING if released else _TONE_REPAIR_PENDING
        elif context.get("preview_quality", {}).get("auto_sharpen_deferred"):
            label = "快速预览 · 自动锐化待更新"
        self.canvas.set_interactive_image(image, label, keep_view=True)
        self.image_presented.emit()
        if released:
            self._finish_pending_tone_release(token)

    def _start_tone_display_work(self):
        if self._tone_display_work is not None or self._tone_display_pending is None:
            return
        event, context, revision, discard = self._tone_display_pending
        self._tone_display_pending = None
        token = event["token"]
        if revision != self.display_revision or not self._accept_tone_frame(event, context):
            discard(event)
            self._finish_pending_tone_release(token)
            return
        self._tone_display_work = event
        target, proof = self.display_target, self.proof_space

        def read():
            try:
                if self.closing or revision != self.display_revision or context.get("tone_stroke") != self._tone_stroke:
                    return None
                return self.display_cache.get_interactive_image(
                    event["records"][0], target, proof=proof,
                    reuse_for_settle=context.get("matched_fit_grid", False),
                )
            finally:
                discard(event)

        def complete(_, image):
            self._tone_display_work = None
            if revision == self.display_revision:
                self._present_tone_image(token, context, image)
                if image is None:
                    self._finish_pending_tone_release(token)
            self._start_tone_display_work()

        def failed(result_token, message):
            diagnostic_event("interactive_frame_dropped", token=result_token, message=str(message))
            complete(result_token, None)

        work = Work(token, read)
        work.signals.done.connect(complete)
        work.signals.failed.connect(failed)
        self.tone_display_pool.start(work)

    def _fallback_saved_images(self, photo):
        """Return any completed saved image for photo when its active engine has no saved job yet."""
        if not photo:
            return None
        candidates = []
        source_job = self.project.source_job(photo)
        if source_job:
            candidates.append(source_job)
        saved = photo.get("saved") or {}
        for key in ("native", *saved.keys()):
            jid = saved.get(key)
            if jid and all(c.get("id") != jid for c in candidates):
                try:
                    candidates.append(self.project.workspace.job(jid))
                except StopIteration:
                    pass
        init_id = photo.get("initial_job")
        if init_id and all(c.get("id") != init_id for c in candidates):
            try:
                candidates.append(self.project.workspace.job(init_id))
            except StopIteration:
                pass
        mode_to_engine = {mode: eng for eng, mode in RESULT_MODES.items()}
        for job in candidates:
            if not job or job.get("state") != "complete":
                continue
            try:
                sample = self.project.workspace.sample(job)
            except Exception:
                continue
            for mode in ("native", "cool-shared-rgb", "flex-endpoint"):
                if f"baseline__{mode}" in sample.results:
                    record = sample.record(mode, "baseline")
                    return record, record, mode_to_engine.get(mode, "native")
        return None

    def saved_images(self, sample):
        source = sample.record(RESULT_MODES[self.project.photo()["engine"]], "baseline")
        current = (
            self.project.confirmed_record(source)
            if not self.project.dirty()
            else source
        )
        # Keep the two-record transport compatible with existing snapshots.
        return current, current

    def load_records(
        self, current, reference, reset=False, sample_step=1, temporary=None,
        context=None, display_only=False, lease=None,
    ):
        token = self.token
        self.display_serial += 1
        display_serial, display_revision = self.display_serial, self.display_revision
        self.base_display_pending = (display_serial, token)
        activity = getattr(self, "preview_activity", None)
        context = deepcopy(context or self.preview_context())
        placeholder_for = (context or {}).get("placeholder_for")
        if context is not None and temporary and temporary.get("reference_deferred") is True:
            context["reference_deferred"] = True
        reference_deferred = (context or {}).get("reference_deferred") is True
        retained = (context or {}).get("retained_fit")
        self._displaying_fit = None if display_only or not context else (
            retained or context.get("fit_cache_key"), context.get("recipe_sha256"),
        )
        output_size = (context or {}).get("output_size")
        if (not temporary and not display_only and getattr(self, "step", None) == 3 and context
                and context.get("engine") == "native" and getattr(self, "capture_feedback", None) is not None
                and self.capture_feedback.key is None
                and self.performance["idle_previews"] and not self.tasks.busy):
            # A saved TIFF or retained Fit can appear before a worker has ever
            # started. Import it during display; the first edit still supplies
            # and authenticates its own source and capture proxy as usual.
            self.live.prepare_runtime()
        if not temporary and not retained and not display_only and current.get("shape"):
            output_size = [current["shape"][1], current["shape"][0]]
            context["output_size"] = output_size
        if not placeholder_for and not temporary and not retained and not display_only and self.current_photo():
            initial = self.current_photo()["initial_job"]
            job = self.project.saved_job() or (self.project.workspace.job(initial) if initial else None)
            if job:
                import hashlib

                recipe = deepcopy(job["recipe"])
                if recipe.get("roi") is None:
                    recipe["roi"] = self.current_photo()["analysis_roi"]
                context["recipe"] = recipe
                context["recipe_sha256"] = hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest()

        def context_key(value):
            return tuple((value or {}).get(key) for key in (
                "photo", "engine", "recipe_sha256", "repair_plan_sha256", "generation",
            ))

        desired_context = context_key(self.preview_context())
        matching_generation = bool(context and context_key(context) == desired_context
                                   and context.get("generation") == token)
        # A proof/ICC refresh may be reading an older shown frame while a new
        # recipe is still rendering. Its pixels remain useful, but its token
        # at submission time does not make it the new render's display stage.
        display_photo = self.current_photo()
        idle_display = bool(
            context and display_photo and context.get("photo") == display_photo["id"]
            and not (activity is not None and activity.active)
            and not (self.live.active or self.live.pending)
        )
        activity_claim = not placeholder_for and (matching_generation or idle_display)
        activity_started = None
        if activity is not None and activity_claim:
            if not activity.active or activity.token != token:
                activity.start(token, "正在更新显示色彩…", stage="display", quiet_for=0.18 if retained else 0)
            activity_started = activity.started
            activity.progress(dict(token=token, stage="display", message="正在处理显示色彩…", fraction=0.97))

        def owns_activity():
            photo = self.current_photo()
            return bool(
                activity_claim and token == self.token and context and photo
                and context.get("photo") == photo["id"]
                and desired_context == context_key(self.preview_context())
                and (activity is None or (
                    activity.active and activity.token == token
                    and activity.started == activity_started
                ))
            )

        current = deepcopy(current)
        source_step = current.get("display_source_step", 1)
        if not display_only and (temporary or self.pending_actual):
            # Worker packets already carry their sampling scale; a requested
            # full result must also replace any prior fit-only record hints.
            source_step = 1
            current.pop("display_source_step", None)
        if (not temporary and not retained and not display_only and sample_step == 1
                and not self.pending_actual):
            fit_step = saved_display_source_step(current)
            if fit_step is not None:
                source_step = fit_step
                current["display_source_step"] = source_step
        effective_step = sample_step * source_step
        icc = self.display_icc
        target, proof = self.display_target, self.proof_space
        want_scopes = hasattr(self, "scope_panel")
        defer_scopes = bool(want_scopes and (retained or (temporary and ((context or {}).get("tone_edit") or reference_deferred))))
        worker_directory = getattr(self.live, "directory", None) if temporary else None
        repaint_settled_fit = bool(temporary and (context or {}).get("settled_drag")
                                   and not display_only and self.canvas.fit_mode and not self.canvas.split)
        if target is None and (source_step > 1 or want_scopes or current.get("transport")):
            # Explicit sRGB test mode and initial ICC discovery must also avoid
            # full-frame float64 conversion of a 96MP saved image.
            from .workflow_display import DisplayTarget, named_reference_profile, profile_description

            fallback_icc = icc or named_reference_profile("srgb")
            target = DisplayTarget(
                icc=fallback_icc, description="显式显示回退",
                profile_name=profile_description(fallback_icc), monitor_icc=None,
                monitor_description="未确认屏幕ICC", screen_name="显示回退",
                screen_id=None, source="explicit-display-fallback", assumed=True,
            )

        def displayed(record, include_scopes=False):
            if target is not None:
                return self.display_cache.get_image(
                    record, target, proof=proof, sample_step=sample_step,
                    source_step=record.get("display_source_step", 1),
                    include_scopes=include_scopes,
                )
            return display_image(record, icc)

        def generation_valid():
            # Also checked on the serial pool before doing any I/O. Only
            # inspect generation counters here, never Qt controls.
            if self.closing:
                return False
            if display_only or placeholder_for:
                return display_serial == self.display_serial and display_revision == self.display_revision
            # A new proof profile still needs the source of the newest render.
            return token == self.token

        def read():
            from .preview_requests_v44 import read_preview_metering

            prepared = lease
            try:
                if not generation_valid():
                    if prepared is not None:
                        prepared.release()
                    return None
                if placeholder_for:
                    return displayed(current)
                metering = read_preview_metering(temporary) if temporary else None
                if retained and not display_only and context.get("retained_metering"):
                    metering = self.retained_fits.metering(retained, context["retained_metering"])
                if prepared is None:
                    prepared = self.snapshot_store.prepare(
                        current, current, context, sample_step,
                        own_files=bool(temporary), worker_directory=worker_directory,
                        **({"pin_files": True} if retained else {}),
                    )
                eager_scopes = want_scopes and not defer_scopes
                current_result = displayed(prepared.current, include_scopes=eager_scopes)
                if not generation_valid():
                    prepared.release()
                    return None
                image, scopes = current_result if eager_scopes else (current_result, None)
                return image, None, prepared, scopes, metering
            except BaseException:
                if prepared is not None:
                    prepared.release()
                raise
            finally:
                if temporary:
                    self.live.discard(temporary)

        work = Work(token, read)

        def shown(result_token, images):
            if self.base_display_pending == (display_serial, result_token):
                self.base_display_pending = None
            if images is None:
                return
            photo = self.current_photo()
            if placeholder_for:
                if current_display() and self.canvas.current is None:
                    self.canvas.sample_scale = effective_step
                    self.canvas.split = False
                    self.canvas.set_images(images, None, ENGINES[context["engine"]] + " · 已保存版本 · 临时预览",
                                           reset=True)
                    self.canvas.set_output_size(*(output_size or (None, None)))
                    self.image_presented.emit()
                    if self.project.source_job(photo) is None:
                        self._schedule_flatfield_hd_preview()
                return
            prepared = images[2] if len(images) > 2 else None
            if (self.closing or not photo or context.get("photo") != photo["id"]
                    or context.get("engine") != photo["engine"]
                    or (not display_only and result_token != self.token)):
                if prepared:
                    prepared.release()
                return
            if len(images) > 4 and images[4] is not None:
                try:
                    self.project.remember_preview_metering(context["recipe"], images[4])
                except (ValueError, OSError) as error:
                    if prepared:
                        prepared.release()
                    self.preview_failed(result_token, str(error))
                    return
            published = self.snapshot_store.publish(prepared) if prepared and not display_only else False
            if display_serial != self.display_serial or display_revision != self.display_revision:
                if prepared:
                    prepared.release()
                if published:
                    self.refresh_display_snapshot()
                return
            if self.canvas.current is not None and not self.canvas.fit_mode:
                self.canvas.zoom *= effective_step / self.canvas.sample_scale
            self.canvas.sample_scale = effective_step
            from .native_print_metrics import print_caption
            native_caption = (print_caption(context.get("native_print"))
                              if context.get("engine") == "native" else "")
            preview_quality = context.get("preview_quality", {})
            self.canvas.set_images(
                images[0],
                images[1],
                ENGINES[(context or {}).get("engine", self.project.photo()["engine"])]
                + native_caption
                + (" · RAW 离线" if preview_quality.get("offline_raw") else "")
                + (" · 方向预览" if preview_quality.get("orientation_proxy") else
                   " · 裁切预览" if preview_quality.get("crop_proxy") else
                   " · 屏幕锐化预览" if preview_quality.get("screen_auto_sharpen") else
                   " · 交互预览" if preview_quality.get("approximate") else "")
                + (" · 已确认除尘" if "outside_mask_changed_pixels" in current else ""),
                reset=reset,
            )
            self.canvas.set_output_size(*(output_size or (None, None)))
            if self.pending_actual and effective_step == 1:
                self.pending_actual = False
                self.canvas.actual()
            if not display_only:
                self.current_record = current if not (temporary or retained) else None
                if not (temporary or retained):
                    self.last_display_records = (current, current, sample_step)
            self.shown_context = context
            self.shown_display = (display_revision, proof)
            self.shown_scopes = images[3] if len(images) > 3 else None
            self.tone_visible_context = None
            if repaint_settled_fit:
                self.canvas.repaint()
                if self._tone_sync_pending and self._tone_drag is None:
                    self.tone_control_sync_timer.start(0)
            if len(images) > 4 and images[4] is not None:
                self.refresh_metering_status()
            if want_scopes:
                if defer_scopes and published:
                    scope_lease = self.snapshot_store.acquire()
                    if scope_lease is not None:
                        self.scope_panel.caption.setText("输出 RGB · 预览取样更新中")

                        def present_scopes(scopes):
                            if display_serial == self.display_serial and not self.closing:
                                self.shown_scopes = scopes
                                self.scope_panel.set_scope_data(scopes)
                                self.scope_panel.caption.setText("输出 RGB · 预览取样")

                        self.preview_scopes.submit(
                            lambda: displayed(scope_lease.current, include_scopes=True)[1],
                            present_scopes,
                            scope_lease.release,
                        )
                else:
                    self.preview_scopes.cancel()
                    self.scope_panel.set_scope_data(images[3] if len(images) > 3 else None)
                    self.scope_panel.caption.setText("输出 RGB · 预览取样")
            if hasattr(self, "refresh_selection_preview"):
                self.refresh_selection_preview()
            if prepared:
                prepared.release()
            desired = self.preview_context()
            matches = bool(context and desired and context["photo"] == desired["photo"]
                           and context["engine"] == desired["engine"]
                           and context["recipe_sha256"] == desired["recipe_sha256"])
            if matches:
                self.show_preview_notice()
                quality = context.get("preview_quality", {})
                label = quality.get("label") or "预览已更新"
                if quality.get("offline_raw"):
                    label += " · RAW 离线，生成新的完整成片前请接回原文件"
                if activity is None or owns_activity():
                    status = (" · 调整已自动保存" if quality.get("offline_raw")
                              else " · 调整已自动保存，除尘或导出时生成完整成片。")
                    self.status_message(label + status)
                if activity is not None and owns_activity():
                    activity.finish(result_token, message=label)
            else:
                self.mark_preview_pending()
                if activity is not None and owns_activity():
                    activity.finish(result_token, message="显示色彩已更新")
            self.last_activity = time.monotonic()
            if (not (activity is not None and activity.active)
                    and (matches or not (self.live.active or self.live.pending))):
                self.set_preview_updating(False)
            self.image_presented.emit()
            if (getattr(self, "step", None) == 0
                    and hasattr(self, "_has_pending_flatfield_preview")
                    and self._has_pending_flatfield_preview()):
                self._schedule_flatfield_live_preview()
            elif (
                (cur_photo := self.current_photo()) is not None
                and cur_photo.get("initial_job")
                and self.project.source_job(cur_photo) is None
                and hasattr(self, "_schedule_flatfield_hd_preview")
            ):
                self._schedule_flatfield_hd_preview()
            if matches and retained and not display_only:
                diagnostic_event("retained_fit_presented", photo=context["photo"], engine=context["engine"],
                                 sample_step=sample_step, packet_sha256=current["sha256"])
            if matches and temporary and published and context.get("fit_cache_key"):
                archive_lease = self.snapshot_store.acquire()
                if archive_lease is not None and archive_lease.entry is not prepared.entry:
                    archive_lease.release()
                    archive_lease = None
                if archive_lease is not None:
                    meter_to_keep = images[4] if len(images) > 4 and images[4] is not None else temporary.get("metering_receipt")

                    def archive_fit():
                        try:
                            self.retained_fits.save(context["fit_cache_key"], archive_lease, meter_to_keep)
                        finally:
                            archive_lease.release()

                    self.idle_pool.start(Work(result_token, archive_fit))
            if (matches and not display_only and getattr(self, "capture_feedback", None) is not None
                    and (not temporary or temporary.get("capture_binding"))):
                self.capture_feedback.warm_displayed_base((temporary or {}).get("capture_binding"), context)
            self.queue_idle_previews()
            if (self.geometry_role == "crop" and result_token == self.token
                    and getattr(self, "_crop_waiting_for_base", None) == result_token):
                self._crop_waiting_for_base = None
                self.request_preview()

        work.signals.done.connect(shown)
        def failed(result_token, message):
            if self.base_display_pending == (display_serial, result_token):
                self.base_display_pending = None
            if placeholder_for:
                if current_display() and self.project.source_job() is None:
                    self._schedule_flatfield_hd_preview()
                return
            if (display_serial == self.display_serial and display_revision == self.display_revision
                    and owns_activity()):
                if retained and not display_only:
                    self.retained_fits.discard(retained)
                    self.request_preview()
                else:
                    self.base_display_failed(result_token, message)
        work.signals.failed.connect(failed)
        def abandon():
            if self.base_display_pending == (display_serial, token):
                self.base_display_pending = None
            try:
                if lease is not None:
                    lease.release()
            finally:
                if temporary:
                    self.live.discard(temporary)

        def current_display():
            photo = self.current_photo()
            return bool(photo and context and context.get("photo") == photo["id"]
                        and (not placeholder_for or placeholder_for == photo["engine"])
                        and generation_valid())

        WorkflowWindow._start_display_work(
            self, work, current_display, abandon, lambda message: failed(token, message),
        )

    def base_display_failed(self, token, message):
        if token == self.token:
            if (getattr(self, "tone_visible_context", None) or {}).get("preview_quality", {}).get("repair_deferred") is True:
                self.canvas.set_interactive_image(None)
                self.tone_visible_context = None
            pending = getattr(self, "crop_locator_pending", None)
            if pending and pending.get("token") == token:
                self.crop_locator_pending = None
            activity = getattr(self, "preview_activity", None)
            diagnostic_event("preview_failed", token=token, message=str(message))
            self.session_events.append(dict(event="preview_failed", token=token, status="failed"))
            if activity is not None:
                activity.finish(token, state="failed", message="预览失败：" + str(message))
            self._failed_preview = True
            self.set_preview_updating(False)
            self.show_preview_notice("预览未更新：" + str(message))
            self.error(message)
            if hasattr(self, "retry_button"):
                self.retry_button.setEnabled(True)

    def preview_failed(self, token, message):
        trial = self.engine_choice.active
        if trial and trial.get("submitted") and trial["token"] == token:
            self.engine_choice.cancel()
            return
        ctx = self.preview_contexts.get(token, {})
        if token == self.token and not self.closing and ctx.get("engine_proxy"):
            self.request_preview(tone_edit=bool(ctx.get("refine_tone")))
            return
        if self._tone_release_token == token == self.token:
            self._finish_pending_tone_release(token)
            return
        detail = self.detail_contexts.pop(token, None)
        if detail is not None:
            if self._detail_context_matches(detail, token):
                if detail.get("proxy_view"):
                    self.request_detail_preview(detail["proxy_view"], refine=True)
                    return
                self.canvas.detail_failed(detail["request_id"])
                self.preview_activity.finish(token, state="failed", message="高清预览失败：" + str(message))
                self.status_message("高清预览未更新：" + str(message))
            return
        self.base_display_failed(token, message)

    def _shown_frame_matches(self):
        shown = self.shown_context
        return bool(shown and getattr(self, "shown_display", None) == (self.display_revision, self.proof_space)
                    and WorkflowWindow._preview_recipe_matches(self, shown))

    def choose_export_engines(self):
        from .workflow_export_dialog import ExportEnginesDialog

        photos = [self.project.photo(key) for key in self.project.selected_photo_ids()]
        if not photos or self.tasks.busy:
            return
        dialog = ExportEnginesDialog(photos, self)
        if dialog.exec():
            try:
                self.project.set_export_engines(dialog.choices())
                self.sync_photo_selection()
            except (OSError, ValueError) as error:
                self.error(error)

    def choose_export_directory(self):
        path = QFileDialog.getExistingDirectory(
            self, "选择导出目录", self.export_directory.text()
        )
        if path:
            self.export_directory.setText(path)

    def export_selected(self):
        if self.tasks.busy or not self.current_photo():
            return
        self.end_history_gesture()
        if not self.flush_advanced():
            return
        try:
            destination = Path(self.export_directory.text()).expanduser().resolve()
            request = self.project.export_request(destination)
            destination.mkdir(parents=True, exist_ok=True)
            self.cancel_preview()
            self.tasks.start(request)
            self.sync_controls()
        except Exception as error:
            self.error(error)

    def export_previous_highlight(self):
        if self.tasks.busy or not self.current_photo():
            return
        try:
            destination = Path(self.export_directory.text()).expanduser().resolve()
            request = self.project.export_previous_highlight_request(destination)
            destination.mkdir(parents=True, exist_ok=True)
            self.cancel_preview()
            self.tasks.start(request)
            self.sync_controls()
        except Exception as error:
            self.error(error)

    def _ensure_repair_preparing(self):
        """Show the preparing sheet immediately, reusing it across save+detect."""
        dialog = getattr(self, "repair_preparing", None)
        if dialog is None:
            from .repair_ui import RepairPreparingDialog

            dialog = RepairPreparingDialog(self)
            dialog.cancel_requested.connect(self._cancel_repair_prepare)
            dialog.finished.connect(self._repair_preparing_finished)
            self.repair_preparing = dialog
            dialog.show()
        return dialog

    def _close_repair_preparing(self):
        dialog = getattr(self, "repair_preparing", None)
        if dialog is not None:
            self.repair_preparing = None
            dialog.accept()
            dialog.deleteLater()

    def _repair_preparing_finished(self):
        # The failure sheet is dismissed by the user; the subprocess lifecycle
        # stays owned by Tasks regardless of the sheet's visibility.
        self.repair_preparing = None

    def _cancel_repair_prepare(self):
        self.pending_repair_save = None
        if self.tasks.busy:
            self.tasks.cancel()
        else:
            self._close_repair_preparing()

    def _sync_detection_button(self):
        self.repair_button.setEnabled(
            self.repair_detection.isEnabled() and bool(self.repair_detection.options()["detect"])
        )

    def _resume_repair_save(self, job_id):
        if getattr(self, "pending_repair_save", None) != job_id:
            return
        self.pending_repair_save = None
        preparing = self.repair_preparing
        if preparing is None or preparing.failed:
            return
        binding = self.project.data["jobs"][job_id]
        if (self.tasks.busy or binding["photo"] != self.project.data["current"]
                or not self.current_photo() or binding["engine"] != self.project.photo()["engine"]
                or self.project.photo()["saved"].get(binding["engine"]) != job_id
                or self.project.dirty()):
            self._close_repair_preparing()
            self.status_message("当前照片或配方已变更，请重新开始除尘。")
            return
        self.start_repair(options=preparing.detection_options)

    def start_repair(self, *, options=None):
        if self.tasks.busy or not self.current_photo():
            return
        photo = self.project.photo()
        reason = experimental_repair_block_reason(self.project.recipe(photo), photo["engine"])
        if reason is not None:
            GlassMessageBox.warning(self, "暂不能进入 PURE Neg 除尘", reason)
            return
        if options is None:
            options = self.repair_detection.options()
        if not options["detect"]:
            self.status_message("请至少勾选一项检测项目。")
            return
        preparing = self._ensure_repair_preparing()
        try:
            if self.project.dirty():
                preparing.detection_options = options
                preparing.update_progress(
                    {"message": "正在保存当前完整版本；完成后自动开始尘点检测…"}
                )
                self.save_version()
                if self.tasks.busy and self.tasks.request.get("action") == "render":
                    self.pending_repair_save = self.tasks.request["id"]
                    self.status_message("正在保存当前完整版本；完成后自动打开 PURE Neg 除尘审核。")
                else:
                    # save_version refused to enqueue a render (e.g. invalid
                    # advanced edits); do not leave an orphan preparing sheet.
                    self._close_repair_preparing()
                return
            job = self.project.saved_job()
            record = self.project.workspace.sample(job).record(
                RESULT_MODES[self.project.photo()["engine"]], "baseline"
            )
            from .repair_bridge import DEFAULT_BACKEND

            self.cancel_preview()
            preparing.update_progress(
                {"message": "正在按所选项目检测…"}
            )
            self.tasks.start(
                dict(
                    action="repair_prepare",
                    source=record,
                    revision=record["sha256"],
                    backend=str(DEFAULT_BACKEND),
                    directory=str(
                        self.project.workspace.root / "repairs" / uuid.uuid4().hex
                    ),
                    **options,
                )
            )
            self.sync_controls()
        except Exception as error:
            self._close_repair_preparing()
            self.error(error)

    def repair_finished(self, receipt_path):
        if not self.current_photo() or self.project.dirty():
            return
        try:
            receipt = json.loads(Path(receipt_path).read_text())
            job = self.project.saved_job()
            source = self.project.workspace.sample(job).record(
                RESULT_MODES[self.project.photo()["engine"]], "baseline"
            )
            if (
                receipt.get("source", {}).get("sha256") == source["sha256"]
                and receipt.get("state") == "confirmed"
            ):
                self._show_confirmed_repair(source)
        except Exception as error:
            self.error(error)

    def _show_confirmed_repair(self, source):
        """Invalidate every older frame, including the same recipe before review."""
        current = self.project.confirmed_record(source)
        self.cancel_preview()
        self.detail_contexts.clear()
        self.preview_contexts.clear()
        self.canvas.clear_detail()
        self.crop_locator_cache = None
        self.display_cache.clear()
        self.snapshot_store.clear()
        self.load_records(current, source)
        self.sync_controls()
        self.status_message("已确认除尘；导出将使用此版本的已核验修复结果。")

    def resume_repair(self):
        if self.tasks.busy or not self.current_photo() or self.project.dirty():
            self.status_message("请等待当前任务完成；使用 PURE Neg 入口可自动准备当前调整对应的完整版本。")
            return
        photo = self.project.photo()
        reason = experimental_repair_block_reason(self.project.recipe(photo), photo["engine"])
        if reason is not None:
            GlassMessageBox.warning(self, "暂不能恢复 PURE Neg 除尘", reason)
            return
        try:
            job = self.project.saved_job()
            source = self.project.workspace.sample(job).record(
                RESULT_MODES[self.project.photo()["engine"]], "baseline"
            )
            confirmed = self.project.confirmed_record(source)
            if confirmed["sha256"] != source["sha256"]:
                self._show_confirmed_repair(source)
                return
            for path in reversed(self.project.repair_paths(photo)):
                receipt = json.loads(Path(path).read_text())
                if receipt.get("source", {}).get("sha256") != source["sha256"]:
                    continue
                if receipt.get("state") == "confirmed":
                    self.repair_finished(path)
                    return
                from .repair_ui import RepairDialog

                dialog = RepairDialog(
                    path, self.project.workspace.root / "requests", self
                )
                dialog.finished.connect(lambda: self.repair_finished(path))
                dialog.showMaximized()
                self.repair_dialog = dialog
                return
            self.status_message("当前保存版本没有可恢复的除尘审核。")
        except Exception as error:
            self.error(error)

    def closeEvent(self, event):
        if not self.closing and (not self.flush_advanced() or not self.flush_recipe_autosave()):
            event.ignore()
            return
        self.application_menu_titles.dispose()
        from .workflow_shutdown import shutdown_window

        shutdown_window(self)
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--srgb", action="store_true")
    parser.add_argument("--ready-report", type=Path)
    parser.add_argument("--stage", type=int, choices=range(len(STAGES)))
    parser.add_argument("--settings", choices=("general", "display", "performance", "maintenance"))
    args = parser.parse_args()
    from .workflow_application import prepare_application_identity

    prepare_application_identity()
    prepare_plugins()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("PURE RGB")
    app.setApplicationDisplayName("PURE RGB 正式版")
    from .workflow_system_theme import body_font

    app.setFont(body_font())
    app.setWindowIcon(application_icon())
    set_obsidian_enabled(_saved_appearance(ROOT / APPEARANCE_PATH) == "obsidian")
    # Frost every dialog, alert, menu and combo popup with native vibrancy.
    install_glass_surfaces(app)
    from .workflow_startup import ask_restore, plan_startup_workspace

    splash = create_splash()
    splash.show()
    app.processEvents()
    plan = plan_startup_workspace(
        ROOT, explicit_workspace=args.workspace, ready_report=args.ready_report
    )
    preferences = ROOT / "outputs/workflow-ui-state/preferences.json"
    import_settings = (
        ROOT / "outputs/workflow-ui-state/import-flatfield.json"
        if plan.preferences is not None else None
    )
    project = plan.initial_project
    active = {"window": WorkflowWindow(project, srgb=args.srgb, import_settings_path=import_settings)}
    window = active["window"]
    if args.stage is not None:
        window.set_stage(args.stage)
    show_release_notes = False
    if plan.preferences is not None:
        if version_description() == APP_VERSION:
            show_release_notes = (preferences.is_file()
                                  and plan.preferences.get("release_notes_version") != APP_VERSION)
            plan.preferences["release_notes_version"] = APP_VERSION
        if plan.restore_candidate is None:
            write_json(preferences, plan.preferences)
    window.showMaximized()
    if show_release_notes and plan.restore_candidate is None:
        window.update_notice.show_installed_release()
    if plan.restore_candidate is None:
        QTimer.singleShot(0, window.auto_import.resume)
        window.update_notice.hide()
    if args.settings:
        window.open_settings()
        window.settings_panel.tabs.setCurrentIndex(
            ("general", "display", "performance", "maintenance").index(args.settings)
        )

    def _prompt_restore_after_launch():
        candidate = plan.restore_candidate
        if candidate is None or window.closing:
            return
        decision = ask_restore(candidate, parent=window)
        if decision is None:
            # User chose "取消启动": close cleanly and remove provisional blank folder.
            from .workflow_shutdown import shutdown_window
            import shutil

            shutdown_window(window)
            window.close()
            if plan.is_provisional_blank:
                shutil.rmtree(plan.initial_project, ignore_errors=True)
            app.quit()
            return
        if decision is True:
            # User chose "是，载入上次任务": open the saved workspace cleanly.
            from .workflow_shutdown import shutdown_window
            import shutil

            restored = WorkflowWindow(
                candidate.path, srgb=args.srgb, import_settings_path=import_settings
            )
            if args.stage is not None:
                restored.set_stage(args.stage)
            if plan.preferences is not None:
                plan.preferences["workspace"] = str(candidate.path)
                write_json(preferences, plan.preferences)
            active["window"] = restored
            restored.showMaximized()
            shutdown_window(window)
            window.close()
            if plan.is_provisional_blank:
                shutil.rmtree(plan.initial_project, ignore_errors=True)
            if show_release_notes:
                restored.update_notice.show_installed_release()
            QTimer.singleShot(0, restored.auto_import.resume)
            restored.update_notice.hide()
        else:
            # User chose "否，新建空白项目": keep the already-open blank workspace.
            if plan.preferences is not None:
                plan.preferences["workspace"] = str(plan.initial_project)
                write_json(preferences, plan.preferences)
            if show_release_notes:
                window.update_notice.show_installed_release()
            window.update_notice.hide()

    def _finish_splash():
        splash.close()
        if plan.restore_candidate is not None:
            QTimer.singleShot(40, _prompt_restore_after_launch)

    QTimer.singleShot(600, _finish_splash)
    if args.ready_report:
        QTimer.singleShot(
            1000,
            lambda: write_json(
                args.ready_report,
                dict(
                    pid=os.getpid(),
                    workspace=str(project),
                    glass=active["window"].glass_report,
                    stages=VISIBLE_STAGE_LABELS,
                    actual_desktop=True,
                    display=(
                        dict(description=active["window"].display_description,
                             assumed=active["window"].display_target.assumed,
                             screen_name=active["window"].display_target.screen_name,
                             profile_name=active["window"].display_target.profile_name)
                        if active["window"].display_target else dict(description=active["window"].display_description)
                    ),
                    performance=resolve_performance(active["window"].performance),
                ),
            ),
        )
    from .workflow_shutdown import dispose_application, shutdown_window

    app.aboutToQuit.connect(lambda: shutdown_window(active["window"]))
    try:
        return app.exec()
    finally:
        dispose_application(app, active["window"])


if __name__ == "__main__":
    raise SystemExit(main())
