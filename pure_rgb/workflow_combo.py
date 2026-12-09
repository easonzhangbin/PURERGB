"""Consistent content insets inside the workflow's native glass capsules."""

import weakref

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRect, QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QPainter, QPainterPath, QPalette, QPen, QStandardItemModel
from PyQt6.QtWidgets import QApplication, QAbstractItemView, QComboBox, QStyle, QStyleOptionComboBox, QStylePainter


from .motion_spring import Spring


class _PickerWarmup(QTimer):
    """Prepare one actually painted Cocoa picker between interactions."""

    def __init__(self, app):
        super().__init__(app)
        self.pending = {}
        self.setInterval(110)
        self.timeout.connect(self.prepare_one)

    def enqueue(self, combo):
        self.pending[id(combo)] = weakref.ref(combo)
        if not self.isActive():
            self.start()

    def prepare_one(self):
        busy = QApplication.mouseButtons() or QApplication.activePopupWidget() is not None
        while self.pending:
            key = next(iter(self.pending))
            combo = self.pending.pop(key)()
            if combo is None or sip.isdeleted(combo):
                continue
            combo._warmup_queued = False
            if (busy or combo._motion_popup is not None or not combo.isVisible() or not combo.isEnabled()
                    or combo.visibleRegion().isEmpty() or not combo._plain_items()):
                continue
            combo._prepare_popup().prepare_native()
            break
        if not self.pending:
            self.stop()


class WorkflowComboBox(QComboBox):
    """Keep Qt selection/accessibility while sizing text and chevron explicitly."""

    def syncItems(self, entries):
        """Update catalog rows without resetting the accessible item model."""
        entries = list(entries)
        with QSignalBlocker(self):
            for index, (title, data) in enumerate(entries):
                if index >= self.count():
                    self.addItem(title, data)
                else:
                    if self.itemText(index) != title:
                        self.setItemText(index, title)
                    if self.itemData(index) != data:
                        self.setItemData(index, data)
            if entries and self.currentIndex() >= len(entries):
                self.setCurrentIndex(0)
            for index in range(self.count() - 1, len(entries) - 1, -1):
                self.removeItem(index)

    def contentRect(self):
        return self.rect().adjusted(14, 0, -34, 0)

    def arrowRect(self):
        return QRect(self.width() - 24, (self.height() - 5) // 2, 9, 5)

    def _hide_native_popup(self):
        view = self.findChild(QAbstractItemView)
        popup = view.parentWidget() if view is not None else None
        if popup is not None and popup.isVisible() and popup.property("nativeMaterial"):
            # Skip Qt's timed menu flash for the AppKit-backed popup. A
            # selection can immediately rebuild the workflow behind it.
            selection = view.selectionModel()
            if selection is not None:
                with QSignalBlocker(selection):
                    selection.clearSelection()
        super().hidePopup()

    def paintEvent(self, event):
        if self.isEditable() or self._custom_popup or not self.itemIcon(self.currentIndex()).isNull():
            return super().paintEvent(event)
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        option.currentText = ""
        option.subControls = QStyle.SubControl.SC_ComboBoxFrame
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        popup = self._motion_popup
        if popup is not None and popup.isVisible():
            self._paint_caption(painter, self.rect().toRectF(), popup.reveal)
            return
        color = option.palette.color(
            QPalette.ColorGroup.Active if self.isEnabled() else QPalette.ColorGroup.Disabled,
            QPalette.ColorRole.ButtonText,
        )
        painter.setPen(color)
        rectangle = self.contentRect()
        caption = self.fontMetrics().elidedText(
            self.currentText(), Qt.TextElideMode.ElideRight, rectangle.width()
        )
        painter.drawText(rectangle, Qt.AlignmentFlag.AlignVCenter, caption)
        arrow = self.arrowRect()
        path = QPainterPath(QPointF(arrow.left(), arrow.top()))
        path.lineTo(arrow.center().x(), arrow.bottom())
        path.lineTo(arrow.right(), arrow.top())
        painter.setPen(
            QPen(color, 1.5, Qt.PenStyle.SolidLine,
                 Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        painter.drawPath(path)

        # Only widgets actually painted in the viewport enter the queue.
        app = QApplication.instance()
        if (app.platformName() == "cocoa" and self._motion_popup is None and self._prepared_popup is None
                and not self._warmup_queued and self.isEnabled() and 0 < self.count() <= 8):
            queue = getattr(app, "_pure_rgb_picker_warmup", None)
            if queue is None:
                queue = app._pure_rgb_picker_warmup = _PickerWarmup(app)
            self._warmup_queued = True
            queue.enqueue(self)
    _open_on_arrow = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self._motion_popup = self._caption_motion = None
        self._prepared_popup = None
        self._warmup_queued = False
        self._press_fraction = .5
        self._custom_popup = False
        self._previous_caption = self._last_caption = ""
        self.currentTextChanged.connect(self._selected)

    def mousePressEvent(self, event):
        self._press_fraction = max(0., min(1., event.position().x() / max(1, self.width())))
        try:
            super().mousePressEvent(event)
        finally:
            self._press_fraction = .5

    def _caption_frame(self, value):
        self.update()
        popup = getattr(self, "_motion_popup", None)
        if popup is not None and popup.isVisible():
            popup.update()

    def _selected(self, index):
        self._previous_caption, self._last_caption = self._last_caption, self.currentText()
        popup = getattr(self, "_motion_popup", None)
        motion = getattr(self, "_caption_motion", None)
        if popup is not None and popup.isVisible():
            if motion is not None:
                motion.jump(0)
                motion.to(1)
            popup.update()
        elif motion is not None:
            motion.jump(1)
        self.update()

    def setItemDelegate(self, delegate):
        self._custom_popup = True
        popup = getattr(self, "_motion_popup", None)
        if popup is not None:
            popup.hide()
        super().setItemDelegate(delegate)

    def setView(self, view):
        self._custom_popup = True
        popup = getattr(self, "_motion_popup", None)
        if popup is not None:
            popup.hide()
        super().setView(view)

    def setModel(self, model):
        self._custom_popup = True
        if getattr(self, "_motion_popup", None) is not None:
            self._motion_popup.hide()
        super().setModel(model)

    def _plain_items(self):
        model = self.model()
        if (self._custom_popup or self.isEditable() or self.count() > min(8, self.maxVisibleItems())
                or type(model) is not QStandardItemModel or self.rootModelIndex().isValid()
                or self.modelColumn() != 0 or model.columnCount() != 1):
            return False
        # A caller can configure the view directly without using setItemDelegate.
        # Do not construct Qt's native popup just to check for that case.
        view = self.findChild(QAbstractItemView)
        if view is not None:
            if (view.metaObject().className() != "QComboBoxListView"
                    or view.itemDelegate().metaObject().className() not in ("QComboMenuDelegate", "QComboBoxDelegate")
                    or view.itemDelegateForColumn(0) is not None
                    or any(view.itemDelegateForRow(i) is not None or view.isRowHidden(i) for i in range(self.count()))):
                return False
        supported = {role.value for role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole,
                     Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.StatusTipRole, Qt.ItemDataRole.WhatsThisRole,
                     Qt.ItemDataRole.AccessibleTextRole, Qt.ItemDataRole.AccessibleDescriptionRole)}
        for index in range(self.count()):
            row = model.index(index, 0)
            if (model.hasChildren(row) or "\n" in self.itemText(index)
                    or self.itemData(index, Qt.ItemDataRole.AccessibleDescriptionRole) == "separator"
                    or not model.flags(row) & Qt.ItemFlag.ItemIsSelectable
                    or any(role < Qt.ItemDataRole.UserRole.value and role not in supported
                           for role in model.itemData(row))):
                return False
        return True

    def _prepare_popup(self):
        if self._prepared_popup is None:
            from .motion_menus import _SpringPopup

            self._prepared_popup = _SpringPopup(self)
        return self._prepared_popup

    def _motion_popup_above(self):
        """Return the custom popup direction, or None for Qt's native list."""
        if not self.count() or not self._plain_items():
            return None
        from .motion_menus import _SpringPopup

        anchor = self.mapToGlobal(QPoint(0, 0))
        screen = self.screen()
        if screen is None:
            return None
        bounds = screen.availableGeometry()
        required = 2 * _SpringPopup.PAD + self.count() * _SpringPopup.ROW + _SpringPopup.GAP + 8
        below = bounds.bottom() + 1 - anchor.y() - self.height()
        above = anchor.y() - bounds.top()
        if max(below, above) < required:
            return None
        return below < required

    def showPopup(self):
        if not self.isEnabled() or not self.count():
            return
        above = self._motion_popup_above()
        if above is None:
            return super().showPopup()
        if self._motion_popup is None:
            self._caption_motion = Spring(self, 1, self._caption_frame, stiffness=340, damping=38)
            self._motion_popup = self._prepare_popup()
            self._prepared_popup = None
            model = self.model()
            for signal in (model.modelReset, model.rowsInserted, model.rowsRemoved, model.rowsMoved,
                           model.dataChanged, model.layoutChanged):
                signal.connect(self._motion_popup.invalidate_rows)
        if not self._motion_popup.isVisible():
            self._last_caption = self.currentText()
            self._motion_popup.open(above=above)
            self.update()
        elif not self._motion_popup.expanded:
            self._motion_popup.reopen()
            self.update()

    def hidePopup(self):
        popup = getattr(self, "_motion_popup", None)
        if popup is not None:
            popup.close_animated()
        self._hide_native_popup()

    def _paint_caption(self, painter, rectangle, chevron=0):
        painter.save()
        painter.setFont(self.font())
        painter.setPen(self.palette().color(QPalette.ColorRole.ButtonText))
        text = rectangle.adjusted(14, 0, -34, 0)
        amount = self._caption_motion.value if self._caption_motion is not None else 1.
        painter.setClipRect(text)
        painter.setOpacity(max(0., min(1., 1 - amount)))
        painter.drawText(text.translated(0, -amount * 20), Qt.AlignmentFlag.AlignVCenter,
                         self.fontMetrics().elidedText(self._previous_caption, Qt.TextElideMode.ElideRight, int(text.width())))
        painter.setOpacity(max(0., min(1., amount)))
        painter.drawText(text.translated(0, (1 - amount) * 20), Qt.AlignmentFlag.AlignVCenter,
                         self.fontMetrics().elidedText(self.currentText(), Qt.TextElideMode.ElideRight, int(text.width())))
        painter.restore()
        painter.save()
        center = QPointF(rectangle.right() - 20, rectangle.center().y())
        painter.translate(center)
        painter.rotate(180 * chevron)
        path = QPainterPath(QPointF(-4.5, -2))
        path.lineTo(0, 2.5)
        path.lineTo(4.5, -2)
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.ButtonText), 1.5, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(path)
        painter.restore()

    def keyPressEvent(self, event):
        opens = event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if self._open_on_arrow or event.modifiers() & Qt.KeyboardModifier.AltModifier:
            opens |= event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up)
        if opens and not self.isEditable():
            if (self._motion_popup is not None and self._motion_popup.isVisible()
                    and self._motion_popup.expanded):
                self._motion_popup.keyPressEvent(event)
            else:
                self.showPopup()
            event.accept()
        elif event.key() == Qt.Key.Key_Escape and self._motion_popup is not None:
            self.hidePopup()
        else:
            super().keyPressEvent(event)

    def changeEvent(self, event):
        if (event.type() == QEvent.Type.EnabledChange and not self.isEnabled()
                and getattr(self, "_motion_popup", None) is not None):
            self._motion_popup.hide()
        super().changeEvent(event)
