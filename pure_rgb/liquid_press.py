"""A finite, input-transparent press highlight for ordinary Qt controls."""

import math

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QEasingCurve, QObject, QPoint, QPointF, QRectF, Qt, QTimer, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient, QRegion
from PyQt6.QtWidgets import QAbstractButton, QApplication, QColorDialog, QComboBox, QFileDialog, QWidget

from .workflow_glass import system_reduce_motion, system_solid_material


_INPUT_EVENTS = frozenset((QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                           QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.Hide,
                           QEvent.Type.WindowDeactivate, QEvent.Type.EnabledChange))



def _button_hit(button, point):
    # Designer/system-created QPushButtons do not expose their protected Qt
    # virtuals through SIP. Their standard hit area is the widget rectangle.
    return button.hitButton(point) if sip.ispycreated(button) else button.rect().contains(point)


class _PressLens(QWidget):
    def __init__(self, button, position, *, keyboard=False):
        super().__init__()
        self.setProperty("pressOverlay", True)
        self.setParent(button)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setGeometry(button.rect())
        self.position = QPointF(position)
        self.level = 0.0
        self.releasing = False
        self.keyboard = keyboard
        self.solid = system_solid_material()
        self.motion = not self.solid and not system_reduce_motion()
        self.ink = None
        self.capturing = False
        if self.motion:
            self._capture_ink()
        button.installEventFilter(self)
        self.animation = QVariantAnimation(self)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.animation.valueChanged.connect(self._set_level)
        self.animation.finished.connect(self._settled)
        self._set_level(0.35 if self.motion else 1.0)
        self.show()
        if self.motion:
            self._animate(1.0, 105)
        if isinstance(button, QComboBox):
            # The native popup may take the release from the originating control.
            QTimer.singleShot(105, self.release)

    def _capture_ink(self):
        if sip.isdeleted(self):
            return
        button = self.parentWidget()
        # The select paints a live caption/arrow while its popup opens.
        if (not self.motion or button is None or isinstance(button, QComboBox)
                or not button.isVisible() or button.size().isEmpty()):
            return
        dpr = button.devicePixelRatioF()
        picture = QPixmap(button.size() * dpr)
        picture.setDevicePixelRatio(dpr)
        picture.fill(Qt.GlobalColor.transparent)
        self.capturing = True
        try:
            # Capture this control only. Child overlays and the RAW canvas are
            # excluded. Its AppKit material continues compositing underneath.
            button.render(picture, QPoint(), QRegion(), QWidget.RenderFlag(0))
        finally:
            self.capturing = False
        self.ink = picture
        button.update()

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Type.Paint and self.ink is not None and not self.capturing and self.isVisible():
            return True
        if kind in (QEvent.Type.Resize, QEvent.Type.UngrabMouse) or (kind == QEvent.Type.FocusOut and self.keyboard):
            self.dismiss()
        elif (kind == QEvent.Type.MouseMove and not self.keyboard and not self.releasing
              and isinstance(watched, QAbstractButton)):
            if not event.buttons() & Qt.MouseButton.LeftButton:
                self.dismiss()
            else:
                point = event.position()
                if _button_hit(watched, point.toPoint()):
                    self.position = point
                    if not self.isVisible():
                        self._capture_ink()
                        self.show()
                        self._set_level(.35 if self.motion else 1.)
                        if self.motion:
                            self._animate(1., 105)
                    self.update()
                elif self.isVisible():
                    self.animation.stop()
                    self.hide()
                    watched.update()
        return False

    def _set_level(self, value):
        self.level = float(value)
        self.update()

    def _animate(self, end, duration):
        self.animation.stop()
        self.animation.setDuration(duration)
        self.animation.setStartValue(self.level)
        self.animation.setEndValue(end)
        self.animation.start()

    def _settled(self):
        if self.releasing:
            self.dismiss()

    def dismiss(self):
        self.animation.stop()
        owner = self.parentWidget()
        if owner is not None:
            owner.removeEventFilter(self)
            owner.update()
        self.hide()
        self.deleteLater()

    def release(self):
        if sip.isdeleted(self) or self.releasing:
            return
        if not self.isVisible():
            self.dismiss()
        else:
            self.releasing = True
            if self.motion:
                # clicked/toggled may change the icon, caption or selected state
                # after this release filter returns.
                QTimer.singleShot(0, self._capture_ink)
                self._animate(0.0, 170)
            else:
                self.dismiss()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        radius = min(13.0, bounds.height() / 2, bounds.width() / 2)
        rim = QPainterPath()
        rim.addRoundedRect(bounds, radius, radius)
        if self.ink is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            # Volume-preserving asymmetric liquid press/rebound (slightly wider on
            # release overshoot, matching liquid-droplet elasticity).
            scale_x = 1 - .038 * self.level
            scale_y = 1 - .052 * self.level
            if self.releasing:
                rebound = math.sin(math.pi * self.level)
                scale_x += .048 * rebound
                scale_y += .034 * rebound
            center = bounds.center()
            contact = (self.position * .75) + (center * .25)
            lens = QPainterPath()
            lens.addEllipse(contact, min(42., bounds.width() * .37), bounds.height() * .48)
            surface = QPainterPath()
            surface.addRect(QRectF(self.rect()))
            for inside, clip in ((False, surface.subtracted(lens)), (True, lens)):
                painter.save()
                painter.setClipPath(clip)
                painter.translate(center)
                painter.scale(scale_x, scale_y)
                painter.translate(-center)
                if inside:
                    painter.translate(contact)
                    zoom = 1 + .085 * self.level
                    painter.scale(zoom, zoom)
                    painter.translate(-contact)
                painter.drawPixmap(QPointF(), self.ink)
                painter.restore()
        painter.setOpacity(self.level)
        painter.setClipPath(rim)
        if not self.solid:
            light = QRadialGradient(self.position, max(18.0, self.width() * .66))
            light.setColorAt(0, QColor(255, 255, 255, 52))
            light.setColorAt(.52, QColor(235, 246, 255, 18))
            light.setColorAt(1, QColor(255, 255, 255, 0))
            painter.fillPath(rim, light)
            # Pointer-tracked specular rim highlight along the curved capsule bevel.
            rim_light = QRadialGradient(self.position, max(26.0, self.width() * .72))
            rim_light.setColorAt(0, QColor(255, 255, 255, 165))
            rim_light.setColorAt(.55, QColor(240, 248, 255, 72))
            rim_light.setColorAt(1, QColor(240, 248, 255, 18))
            painter.setPen(QPen(rim_light, 1.5))
        else:
            painter.setPen(QPen(self.parentWidget().palette().buttonText().color(), 1.5))
        painter.drawPath(rim)


class _PressFeedback(QObject):
    def __init__(self, app):
        super().__init__(app)
        self.active = None
        app.installEventFilter(self)

    def eventFilter(self, widget, event):
        kind = event.type()
        if kind not in _INPUT_EVENTS:
            return False
        lens = self.active
        if lens is not None and sip.isdeleted(lens):
            self.active = lens = None
        if lens is not None:
            owner = lens.parentWidget()
            if ((widget is owner and kind in (QEvent.Type.Hide, QEvent.Type.EnabledChange))
                    or (kind == QEvent.Type.WindowDeactivate and widget is owner.window())):
                self.active = None
                lens.dismiss()
                return False
        if (lens is not None and not lens.keyboard and kind == QEvent.Type.MouseButtonRelease
                and event.button() == Qt.MouseButton.LeftButton and widget is not lens.parentWidget()):
            lens.dismiss()
        if not isinstance(widget, (QAbstractButton, QComboBox)):
            return False
        if kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            if event.isAutoRepeat() or event.key() != Qt.Key.Key_Space:
                return False
        elif kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            if event.button() != Qt.MouseButton.LeftButton:
                return False
        else:
            return False
        if kind in (QEvent.Type.MouseButtonRelease, QEvent.Type.KeyRelease):
            if lens is not None and lens.parentWidget() is widget:
                if (kind == QEvent.Type.MouseButtonRelease and isinstance(widget, QAbstractButton)
                        and not _button_hit(widget, event.position().toPoint())):
                    lens.dismiss()
                else:
                    lens.release()
        elif widget.isEnabled() and widget.isVisible():
            parent = widget.parentWidget()
            window = widget.window()
            if (isinstance(window, (QFileDialog, QColorDialog)) or window.property("glassPopup")
                    or widget.property("stageOpticalLabel") or (parent and parent.objectName() == "workflowStages")):
                return False
            if lens is not None:
                lens.dismiss()
            if widget.property("nativeGlassButton"):
                self.active = None
                return False
            if isinstance(widget, QComboBox):
                from .workflow_combo import WorkflowComboBox

                # A short menu paints its press response on the anchor already.
                # Showing another child lens forces a synchronous Cocoa redraw.
                if isinstance(widget, WorkflowComboBox) and widget._motion_popup_above() is not None:
                    self.active = None
                    return False
            point = event.position() if kind == QEvent.Type.MouseButtonPress else widget.rect().center()
            if (kind == QEvent.Type.MouseButtonPress and isinstance(widget, QAbstractButton)
                    and not _button_hit(widget, point.toPoint())):
                return False
            self.active = _PressLens(widget, point, keyboard=kind == QEvent.Type.KeyPress)
        return False


def install_press_feedback():
    app = QApplication.instance()
    if app is not None and not hasattr(app, "_pure_press_feedback"):
        app._pure_press_feedback = _PressFeedback(app)
