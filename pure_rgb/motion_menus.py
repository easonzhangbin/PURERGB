"""Anchored glass picker using native Qt input and one unfolding menu surface."""

from time import monotonic

from PyQt6.QtCore import QAbstractAnimation, QEasingCurve, QPoint, QPointF, QRectF, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen, QRadialGradient, QRegion
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

from .motion_spring import Spring, SpringFrame
from .workflow_combo import WorkflowComboBox
from .workflow_glass import obsidian_enabled, sync_popup_materials, system_reduce_motion


def _clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _screen_position(widget, point, size):
    screen = widget.screen()
    if screen is None:
        return point
    available = screen.availableGeometry()
    return QPoint(int(_clamp(point.x(), available.left(), max(available.left(), available.right() - size.width() + 1))),
                  int(_clamp(point.y(), available.top(), max(available.top(), available.bottom() - size.height() + 1))))


class _SpringRow(QPushButton):
    def __init__(self, popup, index):
        super().__init__(popup.combo.itemText(index), popup)
        self.popup, self.index = popup, index
        combo = popup.combo
        self.setAccessibleName(combo.itemData(index, Qt.ItemDataRole.AccessibleTextRole) or self.text())
        self.setAccessibleDescription(combo.itemData(index, Qt.ItemDataRole.AccessibleDescriptionRole) or "")
        self.setToolTip(combo.itemData(index, Qt.ItemDataRole.ToolTipRole) or self.text())
        self.setStatusTip(combo.itemData(index, Qt.ItemDataRole.StatusTipRole) or "")
        self.setWhatsThis(combo.itemData(index, Qt.ItemDataRole.WhatsThisRole) or "")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        model = popup.combo.model()
        item = model.index(index, popup.combo.modelColumn(), popup.combo.rootModelIndex())
        self.setEnabled(bool(model.flags(item) & Qt.ItemFlag.ItemIsEnabled))
        self.clicked.connect(lambda: popup.choose(index))
        self.setMouseTracking(True)

    def enterEvent(self, event):
        self.popup.hover(self.index)
        super().enterEvent(event)

    def focusInEvent(self, event):
        self.popup.hover(self.index)
        super().focusInEvent(event)

    def keyPressEvent(self, event):
        self.popup.keyPressEvent(event)

    def mouseReleaseEvent(self, event):
        menu = self.popup.glass_regions()[1][0]
        self.popup.press_fraction = _clamp((self.x() + event.position().x() - menu.x()) / max(1., menu.width()))
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Staggered option arrival (--glass-i): rows nearest the trigger arrive
        # first and subsequent rows follow one by one; closing plays backwards.
        count = max(1, len(self.popup.rows))
        order = (count - 1 - self.index) if self.popup.above else self.index
        stagger = min(0.08, 0.36 / count)
        start = 0.14 + order * stagger
        row_t = _clamp((self.popup.reveal - start) / max(0.22, 1.0 - start))
        if row_t <= 0.001:
            return
        slide = (1.0 - row_t) * (6.0 if self.popup.above else -6.0)
        painter.setOpacity(row_t)
        painter.translate(0.0, slide)
        color = self.palette().color(QPalette.ColorRole.ButtonText)
        painter.setPen(color)
        painter.setFont(self.font())
        caption = self.rect().adjusted(12, 0, -34, 0)
        label = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, max(0, caption.width()))
        highlight = self.popup.hover_rect().translated(-self.x(), -self.y())
        glass = QPainterPath()
        glass.addRoundedRect(highlight, 12, 12)
        whole = QPainterPath()
        whole.addRect(QRectF(self.rect()))
        painter.save()
        painter.setClipPath(whole.subtracted(glass))
        painter.drawText(caption, Qt.AlignmentFlag.AlignVCenter, label)
        painter.restore()
        painter.save()
        painter.setClipPath(glass)
        # Through the passing edge only the covered letters refract. The field
        # settles on unscaled type as the selected option comes to rest.
        speed = abs(self.popup.highlight_top.velocity) + abs(self.popup.highlight_bottom.velocity)
        depth = min(1., speed / 1400)
        center = caption.center()
        painter.translate(center)
        painter.scale(1 + .045 * depth, 1 + .03 * depth)
        painter.translate(-center)
        painter.drawText(caption, Qt.AlignmentFlag.AlignVCenter, label)
        painter.restore()
        if self.index == self.popup.combo.currentIndex():
            points = [QPointF(self.width() - 24, 22), QPointF(self.width() - 20, 26), QPointF(self.width() - 12, 17)]
            path = QPainterPath(points[0])
            path.lineTo(points[1])
            path.lineTo(points[2])
            painter.setPen(QPen(painter.pen().color(), 2.2, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawPath(path)


class _SpringPopup(QWidget):
    ROW, PAD, GAP = 44, 6, 12

    def __init__(self, combo):
        super().__init__(combo, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint | Qt.WindowType.NoDropShadowWindowHint)
        self.combo, self.expanded, self.hovered = combo, False, -1
        self.setObjectName("springDropdownPopup")
        self.setProperty("glassPopup", True)
        self.setStyleSheet("QWidget#springDropdownPopup {background:transparent;border:0;} "
                           "QWidget#springDropdownPopup QPushButton {background:transparent;border:0;padding:0;}")
        self.setAccessibleName(combo.accessibleName() + "选项")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.rows = []
        motion_frame = SpringFrame(self, self._frame)
        # One reversible playhead controls the silhouette, rows, and chevron.
        # Position along the path survives a second click during either leg.
        self.unfold = QVariantAnimation(self)
        self.unfold.setStartValue(0.)
        self.unfold.setEndValue(1.)
        self.unfold.setDuration(250)
        self.unfold.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.unfold.valueChanged.connect(self._frame)
        self.unfold.finished.connect(self._finish_unfold)
        self.highlight_top = Spring(self, 6, self._frame, stiffness=540, damping=36, frame=motion_frame)
        self.highlight_bottom = Spring(self, 50, self._frame, stiffness=480, damping=33, frame=motion_frame)
        # Snap-free jolt spring fired when the stretching glass neck lets go.
        self.recoil = Spring(self, 0.0, self._frame, stiffness=340, damping=18, frame=motion_frame)
        self._neck_snapped = False
        self.base_y = 0
        self._last_menu = None
        self.press_fraction = .5
        self.chosen_row = None

    @property
    def reveal(self):
        return float(self.unfold.currentValue())

    def invalidate_rows(self, *_):
        self.hide()
        for row in self.rows:
            row.hide()
            row.deleteLater()
        self.rows.clear()

    def prepare_native(self):
        """Allocate the hidden frameless window before the first click."""
        if self.windowHandle() is None:
            height = self.PAD * 2 + self.ROW * self.combo.count()
            self.setFixedSize(self.combo.width() + 16, self.combo.height() + height + self.GAP + 16)
            self.ensurePolished()
            self.winId()

    def open(self, above):
        if not self.rows:
            self.rows = [_SpringRow(self, index) for index in range(self.combo.count())]
        self.full_height = self.PAD * 2 + self.ROW * len(self.rows)
        self.above = above
        self.setFixedSize(self.combo.width() + 16, self.combo.height() + self.full_height + self.GAP + 16)
        anchor = self.combo.mapToGlobal(QPoint(0, 0))
        preferred = anchor - QPoint(8, self.full_height + self.GAP + 8 if above else 8)
        desired_origin = _screen_position(self.combo, preferred, self.size())
        if self.windowHandle() is None and QApplication.platformName() == "cocoa":
            # Give Qt a native frameless window before positioning it. The
            # first move then uses popup margins, not the parent title bar.
            self.prepare_native()
        self.move(desired_origin)
        self.base_x, self.base_y = anchor.x() - self.x(), anchor.y() - self.y()
        self._search, self._search_time = "", 0.
        self.press_fraction, self.chosen_row = self.combo._press_fraction, None
        self.expanded, self.hovered = True, -1
        self._last_menu = None
        self._neck_snapped = False
        self.recoil.jump(0.0, notify=False)
        self.unfold.stop()
        self.unfold.setDuration(250)
        self.unfold.setDirection(QAbstractAnimation.Direction.Forward)
        self.unfold.setCurrentTime(0)
        self.show()
        # Cocoa can move a transient by the parent's title-bar height when
        # first shown. Align the actual window as well as its painted contents
        # or the final option extends beyond the WindowServer surface.
        offset = desired_origin - self.mapToGlobal(QPoint())
        if not offset.isNull():
            self.move(self.pos() + offset)
        origin = self.mapFromGlobal(self.combo.mapToGlobal(QPoint(0, 0)))
        self.base_x, self.base_y = origin.x(), origin.y()
        self.setFocus(Qt.FocusReason.PopupFocusReason)
        selected = self.combo.currentIndex()
        if not (0 <= selected < len(self.rows) and self.rows[selected].isEnabled()):
            selected = next((row.index for row in self.rows if row.isEnabled()), -1)
        self.hover(selected, snap=True)
        self._play(True)
        self._frame()

    def _play(self, opening):
        direction = QAbstractAnimation.Direction
        self.unfold.setDuration(250 if opening else 200)
        self.unfold.setDirection(direction.Forward if opening else direction.Backward)
        if system_reduce_motion():
            self.unfold.stop()
            self.recoil.jump(0.0, notify=False)
            self.unfold.setCurrentTime(self.unfold.duration() if opening else 0)
            self._finish_unfold()
        elif self.unfold.state() != QAbstractAnimation.State.Running:
            self.unfold.start()

    def _finish_unfold(self):
        if not self.expanded and self.reveal == 0:
            self.hide()

    def reopen(self, fraction=None):
        if self.isVisible() and not self.expanded:
            self.press_fraction = self.combo._press_fraction if fraction is None else fraction
            self.chosen_row = None
            self.expanded = True
            self._play(True)

    def hover(self, index, snap=False):
        if not self.expanded or not 0 <= index < len(self.rows) or index == self.hovered or not self.rows[index].isEnabled():
            return
        top = self.PAD + index * self.ROW
        if snap or self.hovered < 0:
            self.highlight_top.jump(top)
            self.highlight_bottom.jump(top + self.ROW)
        else:
            down = index > self.hovered
            lead = self.highlight_bottom if down else self.highlight_top
            trail = self.highlight_top if down else self.highlight_bottom
            lead.tune(540, 36)
            trail.tune(340, 29)
            self.highlight_top.to(top)
            self.highlight_bottom.to(top + self.ROW)
        self.hovered = index
        self.combo.highlighted.emit(index)
        self.combo.textHighlighted.emit(self.combo.itemText(index))

    def choose(self, index):
        if not self.expanded or not self.combo.isEnabled() or not 0 <= index < self.combo.count():
            return
        item = self.combo.model().index(index, self.combo.modelColumn(), self.combo.rootModelIndex())
        if not self.combo.model().flags(item) & Qt.ItemFlag.ItemIsEnabled:
            return
        self.chosen_row = index
        self.close_animated()
        text = self.combo.itemText(index)
        self.combo.setCurrentIndex(index)
        self.combo.activated.emit(index)
        self.combo.textActivated.emit(text)

    def close_animated(self):
        if not self.isVisible() or not self.expanded:
            return
        self.expanded = False
        if self.reveal == 0:
            self.hide()
        else:
            self._play(False)

    def _frame(self, value=None):
        if not self.isVisible() or not hasattr(self, "full_height"):
            return
        if self.expanded and not self._neck_snapped and self.reveal >= 0.62 and not system_reduce_motion():
            self._neck_snapped = True
            self.recoil.velocity = 115.0
            self.recoil.to(0.0)
        elif not self.expanded and self._neck_snapped and self.reveal < 0.50:
            self._neck_snapped = False
        menu = self.glass_regions()[1][0]
        if self._last_menu != menu:
            self._last_menu = menu
            # Keep captions at their final size. For an upward-opening list
            # reveal the bottom rows first, starting nearest the real button.
            first_y = menu.bottom() - self.full_height if self.above else menu.top()
            for index, row in enumerate(self.rows):
                top = round(first_y) + self.PAD + index * self.ROW
                row.setGeometry(round(menu.x()) + self.PAD, top, max(1, round(menu.width()) - 2 * self.PAD), self.ROW)
                y0 = int(_clamp(menu.top() - top, 0, self.ROW))
                y1 = int(_clamp(menu.bottom() - top, 0, self.ROW))
                if y0 > 0 or y1 < self.ROW:
                    if y1 > y0:
                        row.setMask(QRegion(0, y0, row.width(), y1 - y0))
                elif not row.mask().isEmpty():
                    row.clearMask()
                row.setVisible(y1 > y0)
            self.combo.update()
            sync_popup_materials(self)
        for row in self.rows:
            if row.isVisible():
                row.update()
        self.update()

    def glass_regions(self, reveal=None):
        explicit = reveal is not None
        reveal = self.reveal if reveal is None else reveal
        trigger = QRectF(self.base_x, self.base_y, self.combo.width(), self.combo.height())
        height = reveal * self.full_height
        jolt = 0.0 if explicit else _clamp(self.recoil.value, -2.0, 5.5)
        # Early in opening the list swells right out of the button edge, then
        # stretches free across the neck with a subtle snap-free jolt.
        gap = (-3.0 * (1.0 - reveal) + reveal * self.GAP) + jolt
        inset = (1 - reveal) ** 2 * min(34, self.combo.width() * .16)
        top = trigger.top() - gap - height if self.above else trigger.bottom() + gap
        menu = QRectF(trigger.x() + inset, top, trigger.width() - 2 * inset, height)
        return ((trigger, 16, 1.0), (menu, 18, reveal))

    def _neck(self, trigger, menu):
        # The two surfaces share a stretching glass meniscus until reveal ~0.68,
        # narrowing to a waist and snapping cleanly when the card comes free.
        remaining = _clamp(1 - self.reveal / .68)
        path = QPainterPath()
        if remaining <= 0 or self.reveal <= 0.02:
            return path
        cy = trigger.top() if self.above else trigger.bottom()
        end = menu.bottom() if self.above else menu.top()
        if (self.above and end >= cy) or (not self.above and end <= cy):
            return path
        middle = (cy + end) * .5
        cx = trigger.center().x()
        half = min(trigger.width(), menu.width()) * .40 * remaining
        waist = half * remaining * .65
        path.moveTo(cx - half, cy)
        path.cubicTo(cx - waist, cy, cx - waist, middle, cx - waist, middle)
        path.cubicTo(cx - waist, end, cx - half, end, cx - half, end)
        path.lineTo(cx + half, end)
        path.cubicTo(cx + waist, end, cx + waist, middle, cx + waist, middle)
        path.cubicTo(cx + waist, cy, cx + half, cy, cx + half, cy)
        path.closeSubpath()
        return path

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        (trigger, _, _), (menu, _, reveal) = self.glass_regions()
        painter.setPen(Qt.PenStyle.NoPen)
        light_text = self.combo.palette().buttonText().color().lightnessF() > 0.5
        native_card = bool(getattr(self, "_popup_glass", None) and self._popup_glass.get("host"))
        alpha = 54 if self.property("nativeMaterial") else 250
        obsidian = obsidian_enabled()
        menu_color = QColor(49, 47, 46, alpha) if light_text else QColor(247, 248, 250, alpha)
        painter.setOpacity(reveal)
        neck = self._neck(trigger, menu)
        if not neck.isEmpty() and not obsidian:
            neck_fill = (
                QColor(215, 222, 232, 68 if native_card else 170)
                if light_text
                else QColor(242, 245, 250, 120 if native_card else 200)
            )
            painter.setBrush(neck_fill)
            painter.setPen(QPen(QColor(255, 255, 255, 65 if light_text else 110), 1))
            painter.drawPath(neck)
        card = QPainterPath()
        card.addRoundedRect(menu, 18, 18)
        if not native_card:
            painter.setBrush(QColor("#1a1c20") if obsidian else menu_color)
            painter.setPen(QPen(QColor(255, 255, 255, 53) if light_text else QColor(37, 42, 50, 45), 1))
            painter.drawPath(card)
        else:
            # Thin specular rim around the native Regular Liquid Glass card.
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255, 42) if light_text else QColor(37, 42, 50, 32), 1))
            painter.drawPath(card)
        painter.setClipPath(card)
        if not native_card and 0 < reveal < 1 and (self.expanded or self.chosen_row is not None):
            # The opening press catches the near edge of the frosted card;
            # selection catches only the chosen row on its way back.
            cy = menu.bottom() if self.above else menu.top()
            radius = min(170., menu.width() * (.22 + .4 * reveal))
            if self.chosen_row is not None:
                cy = self.rows[self.chosen_row].geometry().center().y()
                radius = self.ROW * 1.1
            gleam = QRadialGradient(QPointF(menu.x() + menu.width() * self.press_fraction, cy), radius)
            gleam.setColorAt(0, QColor(255, 255, 255, round(58 * (1 - reveal))))
            gleam.setColorAt(1, QColor(255, 255, 255, 0))
            painter.fillRect(menu, gleam)
        if self.hovered < 0:
            return
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 27) if light_text else QColor(32, 38, 48, 24))
        painter.drawRoundedRect(self.hover_rect(), 12, 12)

    def hover_rect(self):
        if self.hovered < 0:
            return QRectF()
        menu = self.glass_regions()[1][0]
        top = _clamp(min(self.highlight_top.value, self.highlight_bottom.value - 16),
                     self.PAD, self.full_height - self.PAD - 16)
        bottom = _clamp(self.highlight_bottom.value, top + 16, self.full_height - self.PAD)
        first_y = menu.bottom() - self.full_height if self.above else menu.top()
        return QRectF(menu.x() + self.PAD, first_y + top, menu.width() - 2*self.PAD, bottom-top)

    def keyPressEvent(self, event):
        key = event.key()
        if not self.expanded:
            if key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.isAutoRepeat():
                self.reopen()
            event.accept()
            return
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            direction = -1 if key in (Qt.Key.Key_Up, Qt.Key.Key_Backtab) else 1
            enabled = [row.index for row in self.rows if row.isEnabled()]
            if self.hovered in enabled:
                self.hover(enabled[(enabled.index(self.hovered) + direction) % len(enabled)])
                self.rows[self.hovered].setFocus()
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.press_fraction = .5
            self.choose(self.hovered)
        elif key in (Qt.Key.Key_Home, Qt.Key.Key_End):
            enabled = [row.index for row in self.rows if row.isEnabled()]
            if enabled:
                self.hover(enabled[0 if key == Qt.Key.Key_Home else -1])
                self.rows[self.hovered].setFocus()
        elif key == Qt.Key.Key_Escape:
            self.close_animated()
        elif event.text() and event.text().isprintable() and not (
                event.modifiers() & (Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.ControlModifier)):
            now = monotonic()
            if now - self._search_time > QApplication.keyboardInputInterval() / 1000:
                self._search = ""
            self._search_time = now
            self._search += event.text().casefold()
            prefix = self._search[0] if len(set(self._search)) == 1 else self._search
            for index in range(len(self.rows)):
                candidate = (self.hovered + index + 1) % len(self.rows)
                row = self.rows[candidate]
                if row.isEnabled() and row.text().casefold().startswith(prefix):
                    self.hover(candidate)
                    row.setFocus()
                    break
        else:
            return super().keyPressEvent(event)
        event.accept()

    def mousePressEvent(self, event):
        (trigger, _, _), (menu, _, _) = self.glass_regions()
        if trigger.contains(event.position()) and event.button() == Qt.MouseButton.LeftButton:
            if self.expanded:
                self.close_animated()
            else:
                self.reopen(_clamp((event.position().x() - trigger.x()) / max(1., trigger.width())))
            event.accept()
            return
        if not menu.contains(event.position()):
            self.close_animated()
        super().mousePressEvent(event)

    def hideEvent(self, event):
        self.unfold.stop()
        for spring in self.findChildren(Spring):
            spring.stop()
        self.expanded = False
        self.combo._hide_native_popup()
        self.combo.update()
        super().hideEvent(event)


class SpringComboBox(WorkflowComboBox):
    """The engine picker also opens its options with a closed-list arrow key."""

    _open_on_arrow = True
