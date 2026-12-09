"""Qt grading controls with a pressed lens over the local slider track.

The QSlider owns the parameter. Springs own only presentation coordinates, so
settling, hovering and elastic overdrag never generate extra recipe edits.
"""

import math
from time import monotonic

from PyQt6.QtCore import QEvent, QEasingCurve, QPointF, QRect, QRectF, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen, QPalette
from PyQt6.QtWidgets import QAbstractSlider

from .motion_spring import Spring, SpringFrame
from .workflow_slider import ParameterSlider, SliderControl


# Asymmetric dual-axis droplet springs (omega=17/zeta=0.42 on X, omega=12/zeta=0.34 on Y)
# so width and height overshoot slightly out of phase like a liquid lens.
_LIQUID_SWELL_X = (289.0, 14.28)
_LIQUID_SWELL_Y = (144.0, 8.16)
_LIQUID_STRETCH = (324.0, 18.0)


def _clamp(value, low=0.0, high=1.0):
    return min(high, max(low, value))


def _alpha(color, opacity):
    result = QColor(color)
    result.setAlphaF(_clamp(opacity))
    return result


def scrubber_spring(duration=0.25, bounce=0.1):
    """Resolve SmoothUI's time/bounce spring with Motion's decay envelope.

    https://github.com/motiondivision/motion/blob/main/packages/motion-dom/src/animation/generators/spring.ts
    For this underdamped case the envelope root has a direct logarithmic form.
    """
    ratio = 1 - bounce
    frequency = math.log(ratio / (0.001 * math.sqrt(1 - ratio * ratio))) / (ratio * duration)
    return frequency * frequency, 2 * ratio * frequency


class _PaintedSlider(ParameterSlider):
    """Keep Qt keyboard, range, focus and accessibility behavior intact."""

    pointer_inset = 0.

    def __init__(self, control=None):
        super().__init__(Qt.Orientation.Horizontal, control)
        self.control = control
        self.setProperty("motionPaintedSlider", True)
        self.dragging = self.hovering = self.keyboard_focus = False
        self._grab_offset = 0.
        self._springs, self._goals = {}, {}
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        if control is not None:
            self.setAccessibleName(control.accessibleName())
        self.setMinimumWidth(50)

    def _spring(self, name, initial, stiffness, damping, update=None):
        def changed(value):
            if update is not None:
                update(value)
            self.update()
        self._goals[name] = initial
        self._springs[name] = Spring(self, initial, changed, stiffness=stiffness, damping=damping)

    def _to(self, name, value, *, immediate=False):
        self._goals[name] = value
        spring = self._springs[name]
        (spring.jump if immediate else spring.to)(value)

    def _ratio(self):
        return (self.value() - self.minimum()) / max(1, self.maximum() - self.minimum())

    def _span(self):
        return max(1.0, self.width() - 2 * self.pointer_inset)

    def _pointer_ratio(self, point):
        if point.x() <= 0:
            return 0.
        if point.x() >= self.width():
            return 1.
        return (point.x() - self._grab_offset - self.pointer_inset) / self._span()

    def _logical_pointer(self, point):
        ratio = _clamp(self._pointer_ratio(point))
        step = max(1, self.singleStep())
        steps = round(ratio * (self.maximum() - self.minimum()) / step)
        self.setValue(self.maximum() if ratio == 1 else self.minimum() + steps * step)

    def _foreground(self):
        color = self.palette().color(QPalette.ColorRole.WindowText)
        return color if self.isEnabled() else _alpha(color, 0.35)

    def sync_visual(self, *, immediate=False):
        self.setAccessibleDescription(f"{self.accessibleName()} 当前值 {self.value_text()}")

    def value_text(self):
        return self.control.readout.text()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or not self.isEnabled():
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.keyboard_focus = False
        self.dragging = True
        self.setSliderDown(True)
        self._drag_point = event.position()
        x = event.position().x()
        center, width = self._thumb_geometry()
        if abs(x - center) <= width / 2:
            # Grab the visible thumb at the contact point. A stationary press
            # must not change the recipe or start a render.
            self._grab_offset = x - (self.pointer_inset + self._ratio() * self._span())
            self.sync_visual(immediate=True)
        else:
            self._grab_offset = 0.
            self._logical_pointer(event.position())
            self._pointer_visual(event.position())
        self._interaction()
        event.accept()

    def _cancel_drag(self):
        self.dragging = False
        self.setSliderDown(False)
        self.sync_visual(immediate=True)
        self._interaction()

    def event(self, event):
        if (event.type() in (QEvent.Type.UngrabMouse, QEvent.Type.WindowDeactivate)
                and getattr(self, "dragging", False)):
            self._cancel_drag()
        return super().event(event)

    def mouseMoveEvent(self, event):
        if self.dragging and not event.buttons() & Qt.MouseButton.LeftButton:
            self._cancel_drag()
        if self.dragging:
            self._drag_point = event.position()
            self._logical_pointer(event.position())
            self._pointer_visual(event.position())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.dragging and event.button() == Qt.MouseButton.LeftButton:
            # An edit or recipe sync may update this value during the gesture.
            # Only apply a release coordinate if the pointer actually moved.
            if event.position() != self._drag_point:
                self._logical_pointer(event.position())
            self.dragging = False
            self.setSliderDown(False)
            self.sync_visual()
            self._interaction()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _pointer_visual(self, point):
        self._paint_position(_clamp(self._pointer_ratio(point)))

    def enterEvent(self, event):
        self.hovering = True
        self._interaction()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.hovering = False
        self._interaction()
        super().leaveEvent(event)

    def focusInEvent(self, event):
        self.keyboard_focus = event.reason() != Qt.FocusReason.MouseFocusReason
        self._interaction()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self.keyboard_focus = False
        self._interaction()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        self.keyboard_focus = True
        super().keyPressEvent(event)
        self._interaction()

    def hideEvent(self, event):
        self.dragging = self.hovering = self.keyboard_focus = False
        self.setSliderDown(False)
        self._interaction()
        for name, spring in self._springs.items():
            spring.jump(self._goals[name])
        super().hideEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled() and hasattr(self, "_springs"):
            self.dragging = self.hovering = self.keyboard_focus = False
            self.setSliderDown(False)
            self._interaction()
            if hasattr(self, "_position_motion"):
                self._position_motion.stop()
            for name, spring in self._springs.items():
                spring.jump(self._goals[name])
        super().changeEvent(event)

    def _interaction(self):
        self.update()


class ScrubberSlider(_PaintedSlider):
    """A compact label and value over a track that opens into a lens on press."""

    def __init__(self, parent=None, *, caption=None, readout=None, show_labels=True):
        super().__init__(parent)
        self._caption = caption or self.accessibleName
        self._readout = readout or (lambda: str(self.value()))
        self._show_labels = show_labels
        self._solid = False
        self._display_text = None
        self._last_drag_x = None
        self._last_drag_t = 0.0
        self.setFixedHeight(36)
        self._spring_frame = SpringFrame(self, self.update)
        for name, (stiffness, damping) in (
            ("active", scrubber_spring()),
            ("swell_x", _LIQUID_SWELL_X),
            ("swell_y", _LIQUID_SWELL_Y),
            ("stretch", _LIQUID_STRETCH),
        ):
            self._goals[name] = 0.0
            self._springs[name] = Spring(
                self, 0.0, lambda _v: None,
                stiffness=stiffness, damping=damping, frame=self._spring_frame,
            )
        self._position = 0.0
        self._position_motion = QVariantAnimation(self)
        self._position_motion.setDuration(150)
        curve = QEasingCurve(QEasingCurve.Type.BezierSpline)
        curve.addCubicBezierSegment(QPointF(0.23, 1), QPointF(0.32, 1), QPointF(1, 1))
        self._position_motion.setEasingCurve(curve)
        self._position_motion.valueChanged.connect(self._paint_position)

    def value_text(self):
        return self._readout()

    def sliderChange(self, change):
        super().sliderChange(change)
        if (hasattr(self, "_position_motion") and change in
                (QAbstractSlider.SliderChange.SliderValueChange, QAbstractSlider.SliderChange.SliderRangeChange)):
            self.sync_visual()

    def sync_visual(self, *, immediate=False):
        from .workflow_glass import system_reduce_motion

        text = (self._caption(), self.value_text())
        if self._display_text != text:
            self._display_text = text
            self.setAccessibleName(text[0])
            self.setAccessibleDescription(f"{text[0]} 当前值 {text[1]}")
            self.update()
        target = self._ratio()
        animation = self._position_motion
        if self._position == target and animation.state() == animation.State.Stopped:
            return
        if immediate or self.dragging or not self.isVisible() or system_reduce_motion():
            animation.stop()
            self._paint_position(target)
        elif animation.state() == animation.State.Running and animation.endValue() == target:
            return
        else:
            animation.stop()
            animation.setStartValue(self._position)
            animation.setEndValue(target)
            animation.start()

    def _paint_position(self, position):
        self._position = float(position)
        self.update()

    def _interaction(self):
        if self._springs:
            target = 1.0 if self.dragging else 0.30 if self.hovering or self.keyboard_focus else 0.0
            if target != self._goals["active"]:
                # Motion's duration-defined springs ignore inherited velocity.
                self._springs["active"].velocity = 0.0
            self._to("active", target)
            self._to("swell_x", target)
            self._to("swell_y", target)
            if not self.dragging:
                self._last_drag_x = None
                self._to("stretch", 0.0)

    def _pointer_visual(self, point):
        super()._pointer_visual(point)
        if not self.dragging or not self._springs:
            return
        now = monotonic()
        x = float(point.x())
        if self._last_drag_x is not None:
            dt = max(0.004, min(0.08, now - self._last_drag_t))
            speed = abs(x - self._last_drag_x) / dt
            # Map fast pointer sweeps (~900 px/s) to a volume-preserving stretch impulse.
            impulse = _clamp(speed / 900.0, 0.0, 1.0)
            stretch = self._springs["stretch"]
            if impulse > 0.08:
                stretch.velocity = max(stretch.velocity, impulse * 9.0)
                self._to("stretch", 0.0)
        self._last_drag_x = x
        self._last_drag_t = now

    def showEvent(self, event):
        from .workflow_glass import system_solid_material

        self._solid = system_solid_material()
        super().showEvent(event)

    def changeEvent(self, event):
        if event.type() in (QEvent.Type.StyleChange, QEvent.Type.PaletteChange):
            from .workflow_glass import system_solid_material

            self._solid = system_solid_material()
        super().changeEvent(event)

    def mousePressEvent(self, event):
        from .workflow_glass import system_solid_material

        self._solid = system_solid_material()
        super().mousePressEvent(event)

    def hideEvent(self, event):
        self._position_motion.stop()
        self._position = self._ratio()
        super().hideEvent(event)

    def _caption_metrics(self, width):
        font = self.font()
        font.setPointSize(10)
        font.setWeight(QFont.Weight.Medium)
        number_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        number_font.setPointSize(10)
        value_width = QFontMetrics(number_font).horizontalAdvance(self.value_text()) + 2
        if isinstance(self.control, SliderControl):
            # Reserve the entire parameter range so a longer number cannot rewrap
            # the label and move the track in the middle of a drag.
            value_width = max(value_width, self.control.readout.minimumWidth())
        label_width = max(1, width - value_width - 22)
        return font, number_font, label_width, value_width

    def track_height(self, width):
        if not self._show_labels:
            return 36
        font, _, label_width, _ = self._caption_metrics(width)
        bounds = QFontMetrics(font).boundingRect(QRect(0, 0, label_width, 1_000_000),
                                                int(Qt.TextFlag.TextWordWrap), self._caption())
        return max(36, bounds.height() + 19)

    def _thumb_geometry(self):
        swell_x = _clamp(self._springs["swell_x"].value, -0.08, 1.25)
        stretch = _clamp(self._springs["stretch"].value, 0.0, 1.2)
        width = max(12.0, 14.0 + 17.0 * swell_x + 4.5 * stretch)
        x = _clamp(self.pointer_inset + self._position * self._span(), 9., self.width() - 9.)
        return _clamp(x, width / 2 + 1, self.width() - width / 2 - 1), width

    def _track_center(self):
        return self.height() - 9 if self._show_labels else self.height() / 2

    def _glass_thumb_rect(self):
        center, width = self._thumb_geometry()
        swell_y = _clamp(self._springs["swell_y"].value, -0.08, 1.25)
        stretch = _clamp(self._springs["stretch"].value, 0.0, 1.2)
        height = max(8.5, 10.0 + 5.2 * swell_y - 1.2 * stretch)
        return QRectF(center - width / 2, self._track_center() - height / 2, width, height)

    def _glass_rest_frost(self):
        """1.0 = crisp white pill at rest; 0.0 = pure clear refracting glass lens while held."""
        if not self._springs:
            return 1.0
        return round(_clamp(1.0 - self._springs["active"].value * 1.15), 3)

    def _paint_track(self, painter):
        from .workflow_glass import WORKFLOW_ACCENT, obsidian_enabled

        ink = self._foreground()
        center_y = self._track_center()
        accent = QColor("#ff946f" if obsidian_enabled() else WORKFLOW_ACCENT)
        if not self.isEnabled():
            accent = ink
        left, right = 9., self.width() - 9.
        rail = QRectF(left, center_y - 2, right - left, 4)
        x = _clamp(self.pointer_inset + self._position * self._span(), left, right)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_alpha(ink, .26 if self.isEnabled() else .12))
        painter.drawRoundedRect(rail, 2, 2)
        painter.setBrush(accent)
        if x > left:
            painter.drawRoundedRect(QRectF(left, rail.top(), x - left, rail.height()), 2, 2)

        lens = self._glass_thumb_rect()
        if not self.property("nativeMaterial"):
            self._paint_fallback_thumb(painter, lens, ink, accent, x)
        if self.keyboard_focus and self.isEnabled():
            focus = lens.adjusted(-2, -2, 2, 2).intersected(QRectF(self.rect()).adjusted(1, 1, -1, -1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ink, 1.5))
            painter.drawRoundedRect(focus, focus.height() / 2, focus.height() / 2)

    def _paint_fallback_thumb(self, painter, lens, ink, accent, x):
        dark = ink.lightnessF() > .5
        active = _clamp(self._springs["active"].value)
        height = lens.height()
        cx, center_y = lens.center().x(), lens.center().y()
        rim = QColor("#eef2f4" if dark else "#434d58")
        if self._solid or not self.isEnabled():
            painter.setBrush(QColor("#d4d8dd" if dark else "#414954"))
        else:
            coat = QLinearGradient(lens.topLeft(), lens.bottomLeft())
            coat.setColorAt(0, QColor(255, 255, 255, round(239 - 100 * active)))
            coat.setColorAt(.46, QColor(230, 237, 242, round(229 - 170 * active)))
            coat.setColorAt(1, QColor(170, 183, 195, round(239 - 74 * active)))
            painter.setBrush(coat)
        painter.setPen(QPen(_alpha(rim, .82 if self.isEnabled() else .32), 1))
        painter.drawRoundedRect(lens, height / 2, height / 2)
        if active > .01 and not self._solid and self.isEnabled():
            interior = QPainterPath()
            interior.addRoundedRect(lens.adjusted(1, 1, -1, -1), height / 2 - 1, height / 2 - 1)
            painter.save()
            painter.setClipPath(interior)
            band = QRectF(lens.left(), center_y - 1 - active, lens.width(), 2 + 2 * active)
            painter.fillRect(band, _alpha(ink, .25 * active))
            # Magnify the fill boundary about the optical centre, including at the ends.
            edge = _clamp(cx + (x - cx) * 1.5, lens.left(), lens.right())
            painter.fillRect(QRectF(band.left(), band.top(), edge - band.left(), band.height()),
                             _alpha(accent, .85 * active))
            painter.restore()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        height = self.height()
        self._paint_track(painter)
        if not self._show_labels:
            return
        painter.setPen(self._foreground())
        font, number_font, label_width, value_width = self._caption_metrics(self.width())
        painter.setFont(font)
        painter.drawText(QRectF(7, 0, label_width, height - 18),
                         Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap, self._caption())
        painter.setFont(number_font)
        painter.drawText(QRectF(self.width() - 7 - value_width, 0, value_width, height - 18),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, self.value_text())


class JellySlider(ScrubberSlider):
    """The highlight control adds a graduated scale below the same lens."""

    pointer_inset = 12.

    def __init__(self, control):
        super().__init__(control, readout=lambda: control.readout.text(), show_labels=False)
        self.setFixedHeight(44)

    def _track_center(self):
        return 10

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_track(painter)
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        ink = self._foreground()
        for index in range(21):
            at = 9 + (self.width() - 18) * index / 20
            major = index % 5 == 0
            painter.setPen(QPen(_alpha(ink, .72 if major else .3), 1))
            painter.drawLine(QPointF(at, 20), QPointF(at, 25 if major else 23))
            if major:
                value = self.control.minimum() + index / 20 * (self.control.maximum() - self.control.minimum())
                label_x = _clamp(at - 16, 0, self.width() - 32)
                painter.setPen(ink)
                painter.drawText(QRectF(label_x, 26, 32, 16), Qt.AlignmentFlag.AlignCenter, f"{value:g}")


class _MotionControl(SliderControl):
    slider_type = JellySlider

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setProperty("motionComponent", self.slider_type.__name__)

    def _create_slider(self):
        return self.slider_type(self)

    def _sync(self):
        super()._sync()
        self.slider.sync_visual(immediate=not self.slider.isVisible())


class JellySliderControl(_MotionControl):
    pass


class ScrubberControl(_MotionControl):
    slider_type = ScrubberSlider

    def _create_slider(self):
        return ScrubberSlider(self, caption=self.label.text, readout=lambda: self.readout.text())

    def _layout_controls(self):
        self.label.hide()
        self.readout.hide()
        self._header.setSpacing(8)
        self._header.addWidget(self.slider, 1)
        self._header.addWidget(self.reset_button)
        self._column.addLayout(self._header)

    def heightForWidth(self, width):
        margins = self._column.contentsMargins()
        track_width = max(50, width - margins.left() - margins.right() - 8 - self.reset_button.width())
        return margins.top() + self.slider.track_height(track_width) + margins.bottom()

    def _update_text_height(self):
        if not hasattr(self, "reset_button"):
            return
        height = self.heightForWidth(self.width())
        margins = self._column.contentsMargins()
        track_height = height - margins.top() - margins.bottom()
        if self.slider.height() != track_height:
            self.slider.setFixedHeight(track_height)
        if self.minimumHeight() != height:
            self.setMinimumHeight(height)
            self.updateGeometry()

