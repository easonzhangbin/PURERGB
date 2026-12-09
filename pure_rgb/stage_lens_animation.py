"""Travel and deform the installed AppKit surface, independently of Qt's page work."""

from math import ceil
from weakref import ref

from PyQt6 import sip
from PyQt6.QtCore import QRectF, QTimer, Qt

TRAVEL_DURATION = 0.23
TRAVEL_PHASES = tuple(i / 32 for i in range(33))
_MOVE = "pureStageTravel"
_CLEAR = "pureStageTransparency"


def lens_height_limit(bar, target):
    y = QRectF(target).center().y()
    return max(target.height(), 2 * min(y, bar.height() - y) - 2)


def travel_rect(start, target, t, height_limit):
    """A single optical swell, with one-way deceleration of its center."""
    start, target = QRectF(start), QRectF(target)
    t = max(0., min(1., t))
    dx = start.center().x() - target.center().x()
    dy = start.center().y() - target.center().y()
    strength = min(1., abs(dx) / max(1., target.width()))
    peak_w = max(start.width(), target.width() * (1. + .08 * strength))
    peak_h = max(start.height(), min(height_limit, target.height() * (1. + .14 * strength)))
    if t < .375:
        phase = t / .375
        w0, h0, w1, h1 = start.width(), start.height(), peak_w, peak_h
    else:
        phase = min(1., (t - .375) / .375)
        w0, h0, w1, h1 = peak_w, peak_h, target.width(), target.height()
    smooth = phase * phase * (3. - 2. * phase)
    width, height = w0 + (w1 - w0) * smooth, h0 + (h1 - h0) * smooth
    remaining = (1. - t) ** 3
    return QRectF(target.center().x() + dx * remaining - width / 2,
                  target.center().y() + dy * remaining - height / 2, width, height)


def _flight_state(entry, now, model):
    # presentationLayer can be stale for the entire duration of a busy Qt handler.
    flight = entry.get("stage_flight")
    if flight is None:
        return QRectF(model), 1.
    started, start, target, height_limit, initial_opacity = flight
    elapsed = min(1., max(0., (now - started) / TRAVEL_DURATION))
    if elapsed < .18:
        opacity = initial_opacity + (.45 - initial_opacity) * elapsed / .18
    elif elapsed < .65:
        opacity = .45
    else:
        opacity = .45 + .55 * (elapsed - .65) / .35
    return travel_rect(start, target, elapsed, height_limit), opacity


def _material(indicator):
    binder = getattr(indicator.window(), "_workflow_material_binder", None)
    if binder is None or binder.disposed:
        return None, None
    return binder, binder.entries.get(id(indicator))


def _commit_target(binder, entry):
    if entry.pop("stage_lens_anchor", None) is None:
        return
    from Quartz import CATransaction

    CATransaction.begin()
    CATransaction.setDisableActions_(True)
    try:
        entry.pop("stage_flight", None)
        # The render server holds the last transform until the authoritative
        # NSView reaches the exact same destination in this transaction.
        binder._update(entry)
        layer = entry["wrapper"].layer()
        layer.removeAnimationForKey_(_MOVE)
        layer.removeAnimationForKey_(_CLEAR)
    finally:
        CATransaction.commit()


def _finish_on_idle(widget_ref, flight):
    widget = widget_ref()
    if widget is None or sip.isdeleted(widget):
        return
    binder, entry = _material(widget)
    if entry is not None and entry.get("stage_flight") is flight:
        _commit_target(binder, entry)


def cancel_stage_lens(indicator, *, at_visible_position=False):
    """Commit an interrupted flight before resize, pointer or appearance takes over."""
    binder, entry = _material(indicator)
    if entry is not None:
        if at_visible_position and entry.get("stage_flight"):
            from Quartz import CACurrentMediaTime
            visible, _ = _flight_state(entry, CACurrentMediaTime(), indicator.geometry())
            indicator.setGeometry(visible.toRect())
        _commit_target(binder, entry)
    optics = getattr(indicator.parentWidget(), "_stage_lens_optics", None)
    if optics is not None:
        optics.cancel()


def animate_stage_lens(indicator, place_at_target):
    """Place Qt and AppKit at the accepted target, flying only the passive surface.

    False leaves placement to the caller's Qt fallback. The input geometry is
    authoritative throughout the transition.
    """
    binder, entry = _material(indicator)
    if (entry is None or entry.get("hidden", True) or not indicator.isVisible()
            or binder._reduce_transparency or binder._increase_contrast):
        return False

    from .workflow_glass import system_reduce_motion
    if system_reduce_motion():
        return False

    from Foundation import NSValue
    import Quartz as Q

    wrapper = entry["wrapper"]
    layer = wrapper.layer()
    if layer is None or wrapper.window() is None:
        return False
    start, opacity = _flight_state(entry, Q.CACurrentMediaTime(), indicator.geometry())

    # Leave the real NSView at the original stage for the entire flight. A
    # WindowServer frame may be sampled before explicit animations take effect.
    # Moving the NSView early would expose a single frame at the destination.
    anchor = entry.setdefault("stage_lens_anchor", QRectF(indicator.geometry()))
    Q.CATransaction.begin()
    Q.CATransaction.setDisableActions_(True)
    try:
        place_at_target()
        target = QRectF(indicator.geometry())
        if start == target or target.isEmpty() or anchor.isEmpty() or entry["hidden"]:
            _commit_target(binder, entry)
        else:
            height_limit = lens_height_limit(indicator.parentWidget(), target)
            # AppKit-backed layers can use a corner anchor. Scaling around the
            # requested center keeps the glass and the optical text aperture aligned.
            a = layer.anchorPoint()
            y_sign = 1. if wrapper.superview().isFlipped() else -1.
            frames = [travel_rect(start, target, t, height_limit) for t in TRAVEL_PHASES]
            matrices = []
            for rect in frames:
                matrix = Q.CATransform3DMakeScale(rect.width() / anchor.width(), rect.height() / anchor.height(), 1.)
                matrix.m41 = rect.center().x() - anchor.center().x() - (.5 - a.x) * (rect.width() - anchor.width())
                matrix.m42 = y_sign * (rect.center().y() - anchor.center().y()) - (.5 - a.y) * (rect.height() - anchor.height())
                matrices.append(NSValue.valueWithCATransform3D_(matrix))
            move = Q.CAKeyframeAnimation.animationWithKeyPath_("transform")
            move.setValues_(matrices)
            move.setKeyTimes_(TRAVEL_PHASES)
            move.setDuration_(TRAVEL_DURATION)
            move.setFillMode_(Q.kCAFillModeBoth)
            move.setRemovedOnCompletion_(False)
            layer.addAnimation_forKey_(move, _MOVE)

            clear = Q.CAKeyframeAnimation.animationWithKeyPath_("opacity")
            clear.setValues_([opacity, .45, .45, float(layer.opacity())])
            clear.setKeyTimes_([0., .18, .65, 1.])
            clear.setDuration_(TRAVEL_DURATION)
            layer.addAnimation_forKey_(clear, _CLEAR)

            optics = getattr(indicator.parentWidget(), "_stage_lens_optics", None)
            if optics is not None:
                optics.travel(frames, TRAVEL_DURATION)
            flight = (Q.CACurrentMediaTime(), start, target, height_limit, opacity)
            entry["stage_flight"] = flight
            widget_ref = ref(indicator)
            QTimer.singleShot(ceil(1000 * TRAVEL_DURATION) + 4, Qt.TimerType.PreciseTimer,
                              lambda: _finish_on_idle(widget_ref, flight))
    finally:
        Q.CATransaction.commit()
    Q.CATransaction.flush()
    return True
