"""A travelling selection lens over the guarded workflow stage buttons."""

from time import monotonic

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, QTimer, Qt, pyqtSlot
from PyQt6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QLayout, QPushButton, QVBoxLayout, QWidget

from .motion_spring import Spring, SpringFrame, _frame_interval
from .stage_label_optics import StageLabelOptics
from .stage_lens_animation import (
    animate_stage_lens, cancel_stage_lens, lens_height_limit, travel_rect, TRAVEL_DURATION,
)
from .workflow_glass import obsidian_enabled, observe_appearance, system_dark, system_reduce_motion, system_solid_material


def _static_lens():
    return system_reduce_motion() or system_solid_material()


def _clamp(value, low, high):
    return max(low, min(high, value))


class StageNavigation(QObject):
    def __init__(self, bar, buttons, *, stage_actions=True):
        super().__init__(bar)
        self.bar, self.buttons = bar, buttons
        self.stage_actions = stage_actions
        self.current_index = None
        self.native_tabs = None
        self._native_attempted = False
        self.disposed = self.expanded = self._snap_pending = False
        self._drag = None
        self._press_current = None
        self._suppress_card = self._cancelled_press = False
        self._base = QRect()
        self._card_height = 0
        self._card_actions = []
        self.card = None
        self.indicator = QWidget(bar)
        self.indicator.setObjectName("stageHighlight" if stage_actions else "scopeHighlight")
        self.indicator.setProperty("glassControl", True)
        self.indicator.setProperty("stageHighlight", True)
        self.indicator.setProperty("glassCornerRadius", 32.0)
        self.indicator.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.indicator.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.indicator.lower()
        self.indicator.hide()
        self.optics = StageLabelOptics(bar, buttons, self.indicator)
        self._flight = None
        self.motion_timer = QTimer(self)
        self.motion_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.motion_timer.timeout.connect(self._frame)
        self.hold_timer = QTimer(self)
        self.hold_timer.setSingleShot(True)
        self.hold_timer.setInterval(100)
        self.hold_timer.timeout.connect(self._open_press)
        card_frame = SpringFrame(self, self._render_card)
        self.card_width = Spring(self, 0, self._render_card, stiffness=520, damping=48, frame=card_frame)
        self.card_height = Spring(self, 0, self._render_card, stiffness=610, damping=52, frame=card_frame)
        self.layout_timer = QTimer(self)
        self.layout_timer.setSingleShot(True)
        self.layout_timer.timeout.connect(self.snap_to_layout)
        self.status_timer = QTimer(self)
        self.status_timer.setInterval(500)
        self.status_timer.timeout.connect(self.refresh_card)
        # Ordinary navigation observes its own controls only. The application
        # filter exists only while the card needs outside-click dismissal.
        self.application = QApplication.instance()
        self._filter_installed = False
        bar.installEventFilter(self)
        for index, button in buttons.items():
            button.installEventFilter(self)
            button.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            if stage_actions:
                button.setAccessibleDescription("切换到此步骤；再次按下可展开步骤操作与实时任务状态。")
            button.pressed.connect(lambda index=index: self._pressed(index))
            button.clicked.connect(lambda _checked=False, index=index: self._clicked(index))
        bar.destroyed.connect(self.dispose)

    @property
    def springs(self):
        return self.card_width, self.card_height

    def _target(self):
        button = self.buttons.get(self.current_index)
        return None if button is None or button.isHidden() else QRect(button.geometry())

    def _set_optical(self, opened):
        if bool(self.indicator.property("stageLensOpen")) == opened:
            return
        self.indicator.setProperty("stageLensOpen", opened)
        style = self.indicator.style()
        style.unpolish(self.indicator)
        style.polish(self.indicator)
        self.indicator.update()

    def _place(self, rect, *, optical, depth=1.):
        self.indicator.setGeometry(rect)
        if optical:
            self.optics.paint_lens(rect, depth)
        else:
            self.optics.clear()

    def _stop_motion(self):
        self.motion_timer.stop()
        self._flight = None

    def _jump(self, target):
        self._stop_motion()
        cancel_stage_lens(self.indicator)
        self._set_optical(False)
        self._place(target, optical=False)
        self._base = QRect(target)
        self._snap_pending = False

    def _travel(self, target, *, hold=False, duration=TRAVEL_DURATION):
        was_travelling = self._flight is not None and self._flight[-1]
        flying = not hold and (was_travelling or not self.indicator.property("stageLensOpen"))
        self._stop_motion()
        if _static_lens():
            self._jump(target)
            return
        start = self.indicator.geometry()
        if not hold:
            self._set_optical(False)
            # Adjacent segments can differ by one layout rounding pixel.
            ordinary = abs(start.width() - target.width()) <= 1 and abs(start.height() - target.height()) <= 1
            if flying and ordinary and animate_stage_lens(self.indicator, lambda: self._place(target, optical=False)):
                return
        self._set_optical(hold or start != target)
        if start == target:
            self._place(target, optical=hold)
            return
        self._flight = (start, QRect(target), monotonic(), duration, hold, flying)
        self.motion_timer.start(_frame_interval(self.bar))

    def _frame(self):
        if not self._flight:
            return
        start, end, began, duration, hold, flying = self._flight
        t = min(1., (monotonic() - began) / duration)
        if flying:
            rect = travel_rect(start, end, t, lens_height_limit(self.bar, end)).toRect()
        else:
            progress = 1 - (1 - t) ** 3
            rect = QRect(*(round(a + (b - a) * progress) for a, b in zip(start.getRect(), end.getRect())))
        if (rect == end and (not flying or t >= .75)) or t == 1:
            self._stop_motion()
            self._set_optical(hold)
            self._place(end, optical=hold)
        elif rect != self.indicator.geometry():
            depth = 1. if hold else _clamp((rect.width() / max(1, self._base.width()) - 1) / .08, 0., 1.)
            self._place(rect, optical=True, depth=depth)

    def select(self, index, *, animate=True, refresh_actions=True):
        if self.disposed or index not in self.buttons:
            return
        if self.bar.layout() is not None:
            self.bar.layout().activate()
        previous, self.current_index = self.current_index, index
        if previous != index:
            if previous in self.buttons:
                self.buttons[previous].setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            self.buttons[index].setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        target = self._target()
        if target is None or target.isEmpty():
            return
        if self.native_tabs is not None:
            self._base = QRect(target)
            self.native_tabs.select(index)
            if refresh_actions and previous != index:
                self.refresh_stage_actions()
            return
        visible = self.indicator.isVisibleTo(self.bar)
        self.indicator.show()
        self.indicator.lower()
        if (not animate or _static_lens() or self._snap_pending or not visible
                or not self.bar.isVisible()):
            self._jump(target)
        elif previous != index:
            self._base = QRect(target)
            self._travel(target)
        if refresh_actions and previous != index:
            self.refresh_stage_actions()

    def refresh_stage_actions(self):
        if self.expanded:
            self._populate_card()
            self.card_height.tune(610, 52)
            self.card_height.to(self._card_height)

    def snap_to_layout(self):
        if self.disposed:
            return
        if self.bar.layout() is not None:
            self.bar.layout().activate()
        target = self._target()
        if target is None or target.isEmpty():
            return
        if (not self._native_attempted and self.stage_actions and self.bar.isVisible()
                and not self.bar.isWindow() and self.bar.objectName() == "workflowStages"):
            from .stage_native_tabs import NativeStageTabs

            self._native_attempted = True
            self.native_tabs = NativeStageTabs.attach(self)
            if self.native_tabs is not None:
                self._stop_motion()
                cancel_stage_lens(self.indicator)
                self.optics.hide()
                self.optics._detach()
                self.indicator.hide()
                surfaces = [self.bar, self.indicator]
                header = self.bar.parentWidget()
                if header is not None and header.objectName() == "workflowHeader":
                    surfaces.append(header)
                for widget in surfaces:
                    widget.setProperty("nativeStageTabs", True)
                    widget.style().unpolish(widget)
                    widget.style().polish(widget)
                    widget.update()
        if self.native_tabs is not None:
            self.native_tabs.sync()
            self._snap_pending = False
            self._base = QRect(target)
        elif self._snap_pending or self._base != target:
            self._jump(target)
        self._render_card()

    def _pressed(self, _index):
        self._press_current = self.current_index

    def _clicked(self, index):
        # idToggled already traversed the real stage guard. A new selection must
        # neither navigate twice nor expand immediately after its first click.
        if (self.stage_actions and not self.disposed and not self._suppress_card
                and index == self.current_index == self._press_current):
            self.set_expanded(not self.expanded)

    def _activate(self, index):
        button = self.buttons.get(index)
        if button is None or not button.isEnabled() or button.isHidden():
            return
        self._suppress_card = True
        try:
            button.click()
        finally:
            self._suppress_card = False

    def _press_rect(self, center):
        rect = QRect(self._base)
        rect.setWidth(round(rect.width() * 1.065))
        rect.setHeight(min(self.bar.height() - 2, round(rect.height() * 1.10)))
        low, high = rect.width() // 2 + 1, self.bar.width() - (rect.width() + 1) // 2 - 1
        rect.moveCenter(QPoint(_clamp(center, low, max(low, high)), self._base.center().y()))
        return rect

    def _open_press(self):
        drag = self._drag
        if not drag or drag["opened"] or _static_lens():
            return
        drag["opened"] = True
        self._stop_motion()
        cancel_stage_lens(self.indicator, at_visible_position=True)
        selected = self.buttons[self.current_index]
        center = self._base.center().x() if drag["button"] is selected else drag["x0"]
        rect = self._press_rect(center)
        if drag["button"] is not selected:
            seed = QRect(0, 0, rect.height(), rect.height())
            seed.moveCenter(QPoint(drag["x0"], rect.center().y()))
            self._place(seed, optical=True)
        elif self.indicator.geometry() == self._base:
            # Give the press a visible first frame even when page work delays a timer tick.
            seed = self._base.adjusted(-1, -1, 1, 1).intersected(self.bar.rect())
            self._place(seed, optical=True, depth=.20)
        self._travel(rect, hold=True, duration=.14)

    def _pointer(self, watched, event):
        kind = event.type()
        point = watched.mapTo(self.bar, event.position().toPoint())
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            if watched not in self.buttons.values() or not watched.isEnabled() or self.current_index is None:
                return False
            if self._drag is not None:
                return False
            self._set_keyboard_focus(watched, False)
            self._cancelled_press = False
            self._drag = dict(x0=point.x(), live=False, opened=False, button=watched)
            if not _static_lens():
                if watched is self.buttons[self.current_index]:
                    self._open_press()
                else:
                    self.hold_timer.start()
        elif kind == QEvent.Type.MouseMove and self._drag:
            drag = self._drag
            if not drag["live"] and abs(point.x() - drag["x0"]) >= min(4, QApplication.startDragDistance()):
                drag["live"] = True
                self.hold_timer.stop()
                cancel_stage_lens(self.indicator, at_visible_position=True)
                drag["button"].setDown(False)
            if drag["live"]:
                if not _static_lens():
                    self._stop_motion()
                    self._set_optical(True)
                    self._place(self._press_rect(point.x()), optical=True)
                return True
        elif kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            self.hold_timer.stop()
            drag, self._drag = self._drag, None
            if self._cancelled_press:
                self._cancelled_press = False
                return True
            if drag and drag["live"]:
                visible = {i:b for i,b in self.buttons.items() if b.isEnabled() and not b.isHidden()}
                previous = self.current_index
                if visible and self.bar.rect().contains(point):
                    self._activate(min(visible, key=lambda i: abs(visible[i].geometry().center().x() - point.x())))
                if previous == self.current_index:
                    self._travel(self._target())
                return True
            if drag and drag["opened"]:
                # The regular clicked signal also runs the active-stage card action.
                # Let a rejected transition or an outside release settle back too.
                QTimer.singleShot(0, self._settle_press)
        return False

    def _settle_press(self):
        if not self.disposed and not self._drag and self.indicator.property("stageLensOpen"):
            self._travel(self._target())

    def _set_keyboard_focus(self, button, enabled):
        if self.native_tabs is not None:
            self.native_tabs.set_focus(enabled)
        if bool(button.property("stageKeyboardFocus")) != enabled:
            button.setProperty("stageKeyboardFocus", enabled)
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    def _make_card(self):
        self.card = QFrame(self.bar.window())
        self.card.setObjectName("rubberDockCard")
        if QApplication.platformName() == "cocoa":
            # This card floats over the photograph. Give its Qt controls
            # a native sibling above the canvas for the backdrop to sample.
            self.card.setAttribute(Qt.WidgetAttribute.WA_DontCreateNativeAncestors)
            self.card.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
            self.card.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.card.setProperty("glassControl", True)
        self.card.setProperty("glassCornerRadius", 24.0)
        self.card.setAccessibleName("当前步骤导航与状态")
        self.card.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._apply_card_palette()
        observe_appearance(self.card, self._apply_card_palette)
        layout = QVBoxLayout(self.card)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.setContentsMargins(18, 15, 18, 17)
        layout.setSpacing(10)
        header = QHBoxLayout()
        self.card_title = QLabel()
        self.card_title.setStyleSheet("font-weight:600;font-size:15px;")
        header.addWidget(self.card_title, 1)
        close = QPushButton("×")
        close.setAccessibleName("收起步骤导航")
        close.setFixedWidth(34)
        close.clicked.connect(lambda: self.set_expanded(False))
        header.addWidget(close)
        layout.addLayout(header)
        from .workflow_notices import NoticeLabel

        self.card_status = NoticeLabel()
        self.card_status.setObjectName("dockStatus")
        self.card_status.setWordWrap(True)
        self.card_status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.card_status)
        self.card_action_layout = QVBoxLayout()
        self.card_action_layout.setSpacing(7)
        layout.addLayout(self.card_action_layout)
        self.card.hide()

    def _apply_card_palette(self):
        surface, text, muted = ("rgba(38,38,38,245)", "#f4f1ec", "#b4b1ab") if system_dark() else (
            "rgba(250,249,247,248)", "#201f1d", "#6e6b65")
        if obsidian_enabled():
            surface, text, muted = "#141517", "#f0f0ef", "#b1b4bb"
        self.card.setStyleSheet(
            f"QFrame#rubberDockCard{{background:{surface};border:0;border-radius:24px;}}"
            'QFrame#rubberDockCard[nativeMaterial="true"]{background:transparent;}'
            f"QFrame#rubberDockCard QLabel{{background:transparent;color:{text};border:0;}}"
            f"QLabel#dockStatus{{color:{muted};font-size:12px;}}"
            "QFrame#rubberDockCard QPushButton{border:0;border-radius:12px;padding:9px 12px;"
            "background:rgba(127,127,127,28);}"
            'QFrame#rubberDockCard QPushButton[nativeMaterial="true"]{background:transparent;}'
        )

    def _action_sources(self):
        owner = self.bar.window()
        names = {0: ("import_button",), 2: ("frame_inspect",), 3: ("save_button",),
                 4: ("repair_button",), 5: ("export_button",), 6: ("light_table_current", "light_table_roll", "light_table_files")}
        sources = [getattr(owner, name, None) for name in names.get(self.current_index, ())]
        # Proxy existing controls so their source/parameter guards stay intact.
        labels = {0: ("选择 RAW 文件…", "选择素材文件夹…"),
                  2: ("绘制密度测量区",), 3: ("绘制高光参考区",)}.get(self.current_index, ())
        if labels:
            sources.extend(button for button in owner.findChildren(QPushButton)
                           if button.text() in labels and (self.card is None or not self.card.isAncestorOf(button)))
        return [button for button in sources if isinstance(button, QPushButton) and not button.isHidden()]

    def _populate_card(self):
        if self.card is None:
            self._make_card()
        while self.card_action_layout.count():
            widget = self.card_action_layout.takeAt(0).widget()
            if widget:
                widget.deleteLater()
        self._card_actions = []
        self.card_title.setText(self.buttons[self.current_index].text())
        for source in self._action_sources():
            proxy = QPushButton(source.text(), self.card)
            proxy.setAccessibleName(source.accessibleName() or source.text())
            proxy.setToolTip(source.toolTip())
            proxy.clicked.connect(lambda _checked=False, source=source: self._invoke_action(source))
            self.card_action_layout.addWidget(proxy)
            self._card_actions.append((proxy, source))
        self.card.setFixedWidth(max(260, min(340, self.bar.window().width() - 24)))
        self.refresh_card()
        self.card.layout().activate()

    def refresh_card(self):
        if self.card is None or sip.isdeleted(self.card):
            return
        status = getattr(self.bar.window(), "status", None)
        self.card_status.setText(status.text() if isinstance(status, QLabel) else "使用顶部步骤切换工作流程。")
        for proxy, source in self._card_actions:
            if not sip.isdeleted(source):
                proxy.setEnabled(source.isEnabled())
                proxy.setText(source.text())
        layout = self.card.layout()
        width = min(340, self.bar.window().width() - 24)
        height = layout.totalHeightForWidth(width) if layout.hasHeightForWidth() else layout.sizeHint().height()
        height = max(112, height)
        if height != self._card_height:
            self._card_height = height
            if self.expanded:
                self.card_height.to(height)

    def _invoke_action(self, source):
        self.set_expanded(False)
        if not sip.isdeleted(source) and source.isEnabled():
            source.click()

    def set_expanded(self, expanded):
        if self.disposed or self.current_index is None or bool(expanded) == self.expanded:
            return
        self.expanded = bool(expanded)
        if self.expanded:
            self._populate_card()
            if not self._filter_installed:
                self.application.installEventFilter(self)
                self._filter_installed = True
            self.card.setEnabled(True)
            self.card.show()
            self.card.raise_()
            self.card_width.tune(520, 48)
            self.card_height.tune(610, 52)
            if self.card_height.value == 0:
                self.card_width.jump(min(self._base.width(), 340, self.bar.window().width() - 24))
            self.status_timer.start()
            width, height = min(340, self.bar.window().width() - 24), self._card_height
        else:
            self.status_timer.stop()
            if self._filter_installed:
                self.application.removeEventFilter(self)
                self._filter_installed = False
            self.card.setEnabled(False)
            self.card_width.tune(700, 55)
            self.card_height.tune(780, 58)
            width, height = self._base.width(), 0
        if system_reduce_motion():
            self.card_width.jump(width)
            self.card_height.jump(height)
        else:
            self.card_width.to(width)
            self.card_height.to(height)
        self._render_card()

    def _render_card(self, _value=0):
        if self.disposed or self.card is None or sip.isdeleted(self.card):
            return
        if not self.expanded and self.card_height.value < .5:
            self.card.hide()
            return
        owner = self.bar.window()
        height = max(1, round(self.card_height.value))
        width = round(_clamp(self.card_width.value, 120, max(120, owner.width() - 24)))
        target = self._target()
        if target is None:
            return
        center = self.bar.mapTo(owner, target.center())
        top = self.bar.mapTo(owner, QPoint(0, self.bar.height())).y() + 8
        left = round(_clamp(center.x() - width / 2, 12, max(12, owner.width() - width - 12)))
        self.card.setMinimumWidth(0)
        self.card.setMaximumWidth(16777215)
        bounds = QRect(left, top, width, min(height, max(1, owner.height() - top - 12)))
        if self.card.geometry() != bounds:
            self.card.setGeometry(bounds)
            binder = getattr(owner, "_workflow_material_binder", None)
            if binder is not None:
                binder.update_floating_card(self.card)

    def _cancel_drag(self):
        if self._drag:
            source = self._drag["button"]
            if isinstance(source, QPushButton):
                source.setDown(False)
            self.hold_timer.stop()
            self._drag = None
            self._cancelled_press = True
            target = self._target()
            if target is not None:
                self._travel(target)

    def eventFilter(self, watched, event):
        if getattr(self, "disposed", True) or sip.isdeleted(self.bar):
            return False
        kind = event.type()
        relevant = watched is self.bar or watched in self.buttons.values()
        if watched in self.buttons.values() and kind in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            self._set_keyboard_focus(watched, kind == QEvent.Type.FocusIn and event.reason() in (
                Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason, Qt.FocusReason.ShortcutFocusReason))
        if kind == QEvent.Type.MouseButtonPress and self.expanded and isinstance(watched, QWidget):
            inside = (watched is self.bar or self.bar.isAncestorOf(watched)
                      or watched is self.card or self.card.isAncestorOf(watched))
            if not inside:
                self.set_expanded(False)
        if self.native_tabs is not None and relevant and kind in (
            QEvent.Type.EnabledChange, QEvent.Type.LanguageChange, QEvent.Type.Hide,
        ):
            self.layout_timer.start(0)
        if relevant and self._drag and kind in (QEvent.Type.UngrabMouse, QEvent.Type.WindowDeactivate):
            self._cancel_drag()
        if relevant and kind in {QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease}:
            if self._pointer(watched, event):
                return True
        if kind == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Escape and (self.expanded or self._drag):
                self.set_expanded(False)
                self._cancel_drag()
                return True
            if self.stage_actions and relevant and event.key() in {Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End}:
                keys = [index for index, button in self.buttons.items() if button.isEnabled() and not button.isHidden()]
                if keys and self.current_index in keys:
                    position = keys.index(self.current_index)
                    if event.key() == Qt.Key.Key_Home:
                        position = 0
                    elif event.key() == Qt.Key.Key_End:
                        position = len(keys) - 1
                    else:
                        position = _clamp(position + (1 if event.key() == Qt.Key.Key_Right else -1), 0, len(keys) - 1)
                    self._activate(keys[position])
                    self.buttons[self.current_index].setFocus(Qt.FocusReason.ShortcutFocusReason)
                    return True
        if watched is self.bar and kind == QEvent.Type.Hide:
            self._cancel_drag()
            self._stop_motion()
            self.hold_timer.stop()
            cancel_stage_lens(self.indicator)
            self.expanded = False
            self.status_timer.stop()
            for spring in self.springs:
                spring.stop()
            if self.card is not None and not sip.isdeleted(self.card):
                self.card.hide()
            self.application.removeEventFilter(self)
            self._filter_installed = False
        elif relevant and kind in {QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show, QEvent.Type.LayoutRequest}:
            if kind in {QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show}:
                self._snap_pending = True
            self.layout_timer.start(0)
        return False

    @pyqtSlot()
    def dispose(self):
        if not getattr(self, "disposed", True):
            self.disposed = True
            if self.native_tabs is not None:
                self.native_tabs.dispose()
                self.native_tabs = None
            self._stop_motion()
            self.hold_timer.stop()
            if not sip.isdeleted(self.indicator):
                cancel_stage_lens(self.indicator)
                self.optics.dispose()
            self.layout_timer.stop()
            self.status_timer.stop()
            for spring in self.springs:
                spring.stop()
            if self.application is not None and not sip.isdeleted(self.application):
                self.application.removeEventFilter(self)
            if not sip.isdeleted(self.bar):
                self.bar.removeEventFilter(self)
            for button in self.buttons.values():
                if not sip.isdeleted(button):
                    button.removeEventFilter(self)
            if self.card is not None and not sip.isdeleted(self.card):
                self.card.hide()
