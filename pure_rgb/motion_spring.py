"""Interruptible, display-paced springs for the workflow's Qt controls."""

from time import monotonic

from PyQt6.QtCore import QObject, QTimer, Qt
from PyQt6.QtWidgets import QWidget

from .workflow_glass import system_reduce_motion


def _frame_interval(owner):
    while owner is not None and not isinstance(owner, QWidget):
        owner = owner.parent()
    screen = owner.screen() if owner is not None else None
    rate = screen.refreshRate() if screen is not None else 60
    return int(1000 / min(120, rate if rate >= 24 else 60))


class SpringFrame(QTimer):
    """Advance all coordinates of one visual, then submit its geometry once."""

    def __init__(self, owner, render=None):
        super().__init__(owner)
        self.setTimerType(Qt.TimerType.PreciseTimer)
        self.springs = set()
        self.render = render
        self.timeout.connect(self._advance)

    def add(self, spring):
        self.springs.add(spring)
        if not self.isActive():
            self.start(_frame_interval(self.parent()))

    def remove(self, spring):
        self.springs.discard(spring)
        if not self.springs:
            self.stop()

    def _advance(self):
        now = monotonic()
        for spring in tuple(self.springs):
            spring._integrate(now)
            if self.render is None:
                spring._update(spring.value)
        if self.render is not None:
            self.render()


class Spring(QObject):
    def __init__(self, owner, initial, update, *, stiffness, damping, mass=1.0, frame=None):
        super().__init__(owner)
        self.value = self.target = float(initial)
        self.velocity = 0.0
        self.mass = mass
        self.tune(stiffness, damping)
        self._update = update
        self._timer = frame if frame is not None else SpringFrame(self)

    def tune(self, stiffness, damping):
        self.stiffness, self.damping = stiffness, damping

    def stop(self):
        self._timer.remove(self)
        self.target = self.value
        self.velocity = 0.0

    def jump(self, value, *, notify=True):
        self.stop()
        self.value = self.target = float(value)
        if notify:
            self._update(self.value)

    def to(self, target):
        self.target = float(target)
        if self in self._timer.springs or (self.target == self.value and not self.velocity):
            return
        if system_reduce_motion():
            self.jump(target)
            return
        self._last = monotonic()
        self._timer.add(self)

    def _integrate(self, now):
        dt = min(now - self._last, 1 / 30) / 4
        self._last = now
        for _ in range(4):
            force = self.stiffness * (self.target - self.value) - self.damping * self.velocity
            self.velocity += force * dt / self.mass
            self.value += self.velocity * dt
        if abs(self.target - self.value) < .002 and abs(self.velocity) < .02:
            self.jump(self.target, notify=False)
