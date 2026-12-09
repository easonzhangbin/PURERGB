"""Draw the six stage labels through the travelling lens, independently of the photo."""

import math

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPoint, QRect, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath
from PyQt6.QtWidgets import QWidget

from .workflow_glass import obsidian_enabled, system_dark


def _refraction(label_x, lens, depth):
    # The glass displaces lettering away from its optical axis. Bound the
    # displacement so a title is still legible as the capsule grazes its edge.
    scale = 1. + .10 * depth
    shift = max(-4., min(4., .10 * (label_x - lens.center().x()))) * depth
    return scale, shift


class StageLabelOptics(QWidget):
    """One passive text plane. Buttons keep their native names, focus and actions."""

    def __init__(self, bar, buttons, indicator):
        super().__init__(bar)
        self.bar, self.buttons, self.indicator = bar, buttons, indicator
        self.setObjectName("stageLabelOptics")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._lens = None
        self._depth = 0.0
        self._native = None
        self._native_state = None
        self._image_key = None
        self._end = QTimer(self)
        self._end.setSingleShot(True)
        self._end.setTimerType(Qt.TimerType.PreciseTimer)
        self._end.timeout.connect(self.clear)
        for button in buttons.values():
            button.setProperty("stageOpticalLabel", True)
            button.toggled.connect(self.update)
        bar._stage_lens_optics = self
        bar.installEventFilter(self)
        self.setGeometry(bar.rect())
        self.show()
        self.raise_()
        self.destroyed.connect(self._end.stop)

    def eventFilter(self, watched, event):
        if watched is getattr(self, "bar", None):
            if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
                self.cancel()
                self.setGeometry(self.bar.rect())
                self.raise_()
            elif event.type() == QEvent.Type.Hide:
                self._detach()
            elif event.type() == QEvent.Type.Move:
                self.update()
        return False

    def _draw_labels(self, painter, *, inside=False, depth=0.0, lens=None):
        dark = obsidian_enabled() or system_dark()
        painter.setPen(QColor(("#fff8f3" if dark else "#371f19") if inside else
                              ("#e0e3e6" if dark else "#29333c")))
        for button in self.buttons.values():
            if button.isHidden():
                continue
            rect = QRectF(button.geometry())
            painter.save()
            painter.setFont(button.font())
            if not button.isEnabled():
                painter.setOpacity(.5)
            if depth and lens is not None:
                center = rect.center()
                scale, shift = _refraction(center.x(), lens, depth)
                painter.translate(shift, 0.)
                painter.translate(center)
                painter.scale(scale, scale)
                painter.translate(-center)
            label = painter.fontMetrics().elidedText(button.text(), Qt.TextElideMode.ElideRight,
                                                     max(0, int(rect.width()) - 8))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            painter.restore()

    def paint_lens(self, rect, depth=1.0):
        if self._end.isActive():
            self.cancel()
        self._lens = QRectF(rect)
        self._depth = min(1., max(0., depth))
        self.update()

    def clear(self):
        self.cancel()
        self._lens = None
        self._depth = 0.0
        self.update()

    def cancel(self):
        self._end.stop()
        if self._native is not None and self._native_state is not None:
            for layer in self._native[1]:
                layer.mask().removeAnimationForKey_("stageLabelRefraction")
            for title in self._native[2]:
                title.removeAnimationForKey_("stageTypeScale")
                title.removeAnimationForKey_("stageTypeShift")
            self._native_state = None

    def _detach(self):
        self.cancel()
        if self._native is not None:
            self._native[0].removeFromSuperview()
            self._native = None

    def sync_native_geometry(self, binder=None):
        """Keep the foreground AppKit label host aligned with its Qt bar on window resize."""
        if self._native is None or sip.isdeleted(self) or sip.isdeleted(self.bar):
            return
        if binder is None:
            binder = getattr(self.bar.window(), "_workflow_material_binder", None)
        if binder is None or binder.disposed or binder.container is None:
            return
        host = self._native[0]
        visible = self.bar.isVisibleTo(self.bar.window()) and self.bar.width() > 0 and self.bar.height() > 0
        if not visible:
            if not host.isHidden():
                host.setHidden_(True)
            return
        if host.isHidden():
            host.setHidden_(False)
        window_rect = QRect(self.bar.mapTo(self.bar.window(), QPoint()), self.bar.size())
        frame = binder._to_native(window_rect, binder.container)
        if host.frame() != frame:
            host.setFrame_(frame)
            self._native_state = None

    def paintEvent(self, event):
        rect = self._lens if self._lens is not None else QRectF(self.indicator.geometry())
        binder = getattr(self.bar.window(), "_workflow_material_binder", None)
        if binder is not None and not binder.disposed and binder.report.get("attached"):
            if not self._end.isActive():
                self._show_native(binder, rect, depth=self._depth)
            return
        self._detach()
        lens = QPainterPath()
        lens.addRoundedRect(rect, rect.height()/2, rect.height()/2)
        whole = QPainterPath()
        whole.addRect(QRectF(self.rect()))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipPath(whole.subtracted(lens))
        self._draw_labels(painter)
        painter.setClipPath(lens)
        self._draw_labels(painter, inside=True, depth=self._depth, lens=rect)

    def _images(self):
        # Only six titles are rasterized. Cache the two small HiDPI alpha strips
        # across clicks until layout, labels, effective font, theme or DPR changes.
        import Quartz as Q
        dpr = self.devicePixelRatioF()
        key = (self.size(), dpr, obsidian_enabled() or system_dark(), tuple(
            (b.geometry(), b.text(), b.font().toString(), b.isEnabled(), b.isHidden())
            for b in self.buttons.values()))
        if self._image_key != key:
            images = []
            for inside in (False, True):
                img = QImage(math.ceil(self.width()*dpr), math.ceil(self.height()*dpr),
                             QImage.Format.Format_RGBA8888_Premultiplied)
                img.setDevicePixelRatio(dpr)
                img.fill(Qt.GlobalColor.transparent)
                painter = QPainter(img)
                self._draw_labels(painter, inside=inside)
                painter.end()
                provider = Q.CGDataProviderCreateWithCFData(img.constBits().asstring(img.sizeInBytes()))
                cg = Q.CGImageCreate(img.width(), img.height(), 8, 32, img.bytesPerLine(),
                                     Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB),
                                     Q.kCGImageAlphaPremultipliedLast, provider, None, True,
                                     Q.kCGRenderingIntentDefault)
                images.append(cg)
            self._image_key, self._strips = key, images
        return self._strips

    def travel(self, frames, duration):
        """Animate both complementary text masks in the same CA commit as the glass."""
        binder = getattr(self.bar.window(), "_workflow_material_binder", None)
        if binder is None or binder.disposed or self.width() <= 0:
            return
        self.cancel()
        self._show_native(binder, frames[-1], depth=0., frames=frames, duration=duration)
        self._end.start(max(1, math.ceil(duration * 1000)))

    def _show_native(self, binder, rect, *, depth, frames=None, duration=0):
        import Quartz as Q

        window_rect = QRect(self.bar.mapTo(self.bar.window(), QPoint()), self.bar.size())
        native_frame = binder._to_native(window_rect, binder.container)
        strips = self._images()
        state = (window_rect, native_frame, self._image_key, rect, depth)
        if frames is None and state == self._native_state:
            return
        Q.CATransaction.begin()
        Q.CATransaction.setDisableActions_(True)
        try:
            if self._native is None:
                # Keep one passive foreground host at rest and in flight. A busy
                # Qt backing store can never leave a second set of letters below it.
                host = binder.clip_class.alloc().initWithFrame_(native_frame)
                host.setWantsLayer_(True)
                host.setAccessibilityElement_(False)
                layers = []
                for _ in range(2):
                    layer = Q.CALayer.layer()
                    mask = Q.CAShapeLayer.layer()
                    mask.setFillRule_(Q.kCAFillRuleEvenOdd)
                    layer.setMask_(mask)
                    host.layer().addSublayer_(layer)
                    layers.append(layer)
                binder.container.addSubview_positioned_relativeTo_(host, binder.api.NSWindowAbove, binder.view)
                titles = []
                for _ in self.buttons:
                    title = Q.CALayer.layer()
                    layers[1].addSublayer_(title)
                    titles.append(title)
                self._native = host, layers, titles
            host, layers, titles = self._native
            host.setHidden_(False)
            host.setFrame_(native_frame)
            bounds = host.bounds()

            def mask_path(lens, outside):
                path = Q.CGPathCreateMutable()
                if outside:
                    Q.CGPathAddRect(path, None, bounds)
                if not lens.isEmpty():
                    y = lens.y() if host.layer().isGeometryFlipped() else self.height() - lens.bottom()
                    box = ((lens.x(), y), (lens.width(), lens.height()))
                    radius = min(lens.width(), lens.height()) / 2
                    Q.CGPathAddRoundedRect(path, None, box, radius, radius)
                return path

            def animate(layer, key, name, values):
                from .stage_lens_animation import TRAVEL_PHASES
                animation = Q.CAKeyframeAnimation.animationWithKeyPath_(key)
                animation.setValues_(values)
                animation.setKeyTimes_(TRAVEL_PHASES)
                animation.setDuration_(duration)
                layer.addAnimation_forKey_(animation, name)

            for i, layer in enumerate(layers):
                layer.setFrame_(bounds)
                if i == 0:
                    layer.setContents_(strips[0])
                layer.setContentsScale_(self.devicePixelRatioF())
                mask = layer.mask()
                mask.setFrame_(bounds)
                target = mask_path(rect, i == 0)
                mask.setPath_(target)
                if frames is not None:
                    animate(mask, "path", "stageLabelRefraction", [mask_path(f, i == 0) for f in frames])
            if frames is not None:
                depths = [min(1., max(0., (f.width() / rect.width() - 1) / .08)) for f in frames]
            for title, button in zip(titles, self.buttons.values()):
                title.setHidden_(button.isHidden())
                x, w = button.x(), button.width()
                center = x + w / 2
                scale, shift = _refraction(center, rect, depth)
                title.setValue_forKeyPath_(1., "transform.scale")
                title.setFrame_(((x, 0), (w, self.height())))
                title.setContents_(strips[1])
                title.setContentsScale_(self.devicePixelRatioF())
                title.setContentsRect_(((x / self.width(), 0), (w / self.width(), 1)))
                title.setPosition_((center + shift, title.position().y))
                title.setValue_forKeyPath_(scale, "transform.scale")
                if frames is not None:
                    optics = [_refraction(center, f, d) for f, d in zip(frames, depths)]
                    animate(title, "transform.scale", "stageTypeScale", [s for s, _ in optics])
                    animate(title, "position.x", "stageTypeShift", [center + dx for _, dx in optics])
            self._native_state = state
        finally:
            Q.CATransaction.commit()

    def dispose(self):
        if not sip.isdeleted(self):
            if not sip.isdeleted(self.bar):
                self.bar.removeEventFilter(self)
            self._end.stop()
            self._detach()
