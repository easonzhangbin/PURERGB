"""Point inspection and mixed edit history for the installed PURE Neg reviewer."""

from pathlib import Path
import struct

import numpy as np
from PyQt6.QtCore import QEvent, QObject, QPointF, QSignalBlocker, Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import QApplication, QFrame, QLabel, QPushButton, QVBoxLayout


def _runs(review):
    """Read the row-sorted, half-open spans from PURE Neg's sparse index."""
    path = review.get("runsPath")
    if not path:
        return None
    try:
        with Path(path).open("rb") as stream:
            magic, count, w, h, regions = struct.unpack("<8s4I", stream.read(24))
            if (magic != b"FDRUNS01" or count > 2_000_000 or
                    (w, h, regions) != (review["width"], review["height"], len(review["regions"]))):
                return None
            data = stream.read(16 * count + 1)
    except (OSError, ValueError, struct.error, TypeError, KeyError):
        return None
    if len(data) != count * 16:
        return None
    return np.frombuffer(data, dtype="<u4").reshape(count, 4)


class Inspection(QObject):
    def __init__(self, dialog, region_kind_text):
        self.region_kind_text = region_kind_text
        super().__init__(dialog)
        self.dialog = dialog
        self.canvas = canvas = dialog.canvas
        self.press = None
        self.space = False
        self.bubble = QFrame(canvas)
        self.bubble.setObjectName("spotInfo")
        self.bubble.setStyleSheet(
            "QFrame#spotInfo {background:#232528; border-radius:8px;}"
            "QFrame#spotInfo QLabel {color:white; background:transparent;}"
        )
        layout = QVBoxLayout(self.bubble)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)
        self.label = QLabel()
        self.action = QPushButton()
        self.action.setAutoDefault(False)
        self.action.clicked.connect(self.toggle)
        layout.addWidget(self.label)
        layout.addWidget(self.action)
        self.reset()
        canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        canvas.installEventFilter(self)
        canvas.zoom_changed.connect(self._view_changed)
        for key, factor in (("+", 1.25), ("=", 1.25), ("-", .8), ("0", 0)):
            QShortcut(QKeySequence(key), dialog, activated=lambda f=factor: self.zoom(f))

    def _view_changed(self):
        # Reloading a settled Fit preview emits zoom_changed even at the same
        # scale. Keep Restore reachable until the user actually moves away.
        if self.bubble.isVisible() and self.view != (self.canvas.zoom, self.canvas.origin):
            self.bubble.hide()

    def zoom(self, factor):
        canvas = self.canvas
        if canvas.current and not canvas.points:
            if factor:
                canvas._apply_zoom(QPointF(canvas.rect().center()), canvas.zoom * factor)
            else:
                canvas.fit()

    def reset(self):
        # A new analysis can assign the same number to an unrelated region.
        self.bubble.hide()
        self.press = self.index = None
        self.loaded = False
        self.runs = None
        self.history = list(self.dialog.edits["strokes"])
        self.dialog.redo_strokes[:] = [e for e in self.dialog.redo_strokes if isinstance(e, dict)]
        self.rows = {r["id"]: i for i, r in enumerate(self.canvas.markers)}
        self.canvas.protected_ids = set()
        self.set_protected(self.dialog.receipt.get("protected_regions", ()))

    def set_protected(self, ids):
        protected = set(ids or ())
        old = self.canvas.protected_ids
        if protected == old:
            return
        self.canvas.protected_ids = protected
        with QSignalBlocker(self.dialog.regions):
            for rid in old ^ protected:
                if rid in self.rows:
                    item = self.dialog.regions.item(self.rows[rid])
                    enabled = Qt.ItemFlag.ItemIsEnabled
                    item.setFlags(item.flags() & ~enabled if rid in protected else item.flags() | enabled)
        if self.index is not None and self.canvas.markers[self.index]["id"] in protected:
            self.bubble.hide()
        self.canvas.update()

    def pick(self, position):
        c = self.canvas
        mask = c.show_mask and c.mask_opacity > 0
        if not (c.show_edit_preview and (mask or c.show_markers) and c.point(position)):
            return None
        if c.split and position.x() <= c.width() * c.fraction + 12:
            return None
        if not self.loaded:
            self.runs = _runs(self.dialog.receipt["review"])
            self.loaded = True
        if self.runs is not None:
            # At Fit, one display pixel may cover several rows. Prefer a direct
            # hit, never an empty corner of a long fibre's bounding box.
            point = (position - c.origin) / c.zoom
            x, y = int(point.x()), int(point.y())
            radius = min(128, int(.5 / c.zoom))
            bounds = np.array([max(0, y - radius), y + radius + 1], dtype="<u4")
            lo, hi = self.runs[:, 1].searchsorted(bounds)
            nearest, distance = None, radius * radius + 1
            for rid, row, left, right in self.runs[lo:hi]:
                rid, row, left, right = int(rid), int(row), int(left), int(right)
                if rid in c.protected_ids or (rid in c.excluded_ids and not c.show_markers):
                    continue
                dx = max(left - x, x - right + 1, 0)
                delta = dx * dx + (row - y) ** 2
                if delta < distance and rid in self.rows:
                    nearest, distance = self.rows[rid], delta
                    if not distance:
                        break
            return nearest
        # Legacy reviews without a span index can only identify a visible marker.
        if not c.show_markers:
            return None
        hits = []
        for index, region in enumerate(c.markers):
            if region["id"] in c.protected_ids:
                continue
            rect = c._marker_rect(region)
            delta = position - rect.center()
            if (2 * delta.x() / rect.width()) ** 2 + (2 * delta.y() / rect.height()) ** 2 <= 1:
                hits.append((delta.manhattanLength(), index))
        return min(hits)[1] if hits else None

    def inspect(self, position):
        self.index = self.pick(position)
        if self.index is None:
            self.bubble.hide()
            return
        d = self.dialog
        d.region_index = self.index
        d.regions.setCurrentRow(self.index)
        self.canvas.selected_id = self.canvas.markers[self.index]["id"]
        d._sync_nav_buttons()
        self.canvas.update()
        self.refresh()
        self.bubble.adjustSize()
        w, h = self.bubble.width(), self.bubble.height()
        x, y = int(position.x()) + 12, int(position.y()) + 12
        if x + w > self.canvas.width():
            x -= w + 24
        if y + h > self.canvas.height():
            y -= h + 24
        self.bubble.move(max(0, x), max(0, y))
        self.view = self.canvas.zoom, QPointF(self.canvas.origin)
        self.bubble.show()

    def refresh(self):
        if self.index is None:
            return
        region = self.canvas.markers[self.index]
        excluded = region["id"] in self.canvas.excluded_ids
        name = f"第 {region['id']} 处 · {self.region_kind_text(region)}"
        self.label.setText(name + (" · 已排除" if excluded else " · 待修复"))
        self.action.setText("恢复识别" if excluded else "撤销识别")
        self.action.setEnabled(self.dialog._can_edit())

    def toggle(self):
        if self.index is None or not self.dialog._can_edit():
            return
        item = self.dialog.regions.item(self.index)
        if item.flags() & Qt.ItemFlag.ItemIsEnabled:
            state = Qt.CheckState
            item.setCheckState(state.Unchecked if item.checkState() == state.Checked else state.Checked)

    def record_region(self, item):
        rid = item.data(Qt.ItemDataRole.UserRole)["id"]
        if (item.checkState() == Qt.CheckState.Unchecked) == (rid in self.canvas.excluded_ids):
            return
        self.history.append(rid)
        self.dialog.redo_strokes.clear()
        self.apply_region(rid)

    def apply_region(self, rid):
        c, d = self.canvas, self.dialog
        c.excluded_ids.symmetric_difference_update({rid})
        d.edits["excludedRegions"] = sorted(c.excluded_ids)
        with QSignalBlocker(d.regions):
            state = Qt.CheckState.Unchecked if rid in c.excluded_ids else Qt.CheckState.Checked
            d.regions.item(self.rows[rid]).setCheckState(state)
        c.update()
        d._refresh_counts()
        d.mark_dirty()

    def replay(self, *, redo):
        d = self.dialog
        source, target = self.history, d.redo_strokes
        if redo:
            source, target = target, source
        if not d._can_edit() or self.canvas.points or not source:
            return
        edit = source.pop()
        target.append(edit)
        if isinstance(edit, int):
            self.apply_region(edit)
            return
        if redo:
            d.edits["strokes"].append(edit)
        else:
            d.edits["strokes"].pop()
        d.mark_dirty()

    def eventFilter(self, canvas, event):
        kind, types = event.type(), QEvent.Type
        if kind in (types.KeyPress, types.KeyRelease) and event.key() == Qt.Key.Key_Space:
            self.space = kind == types.KeyPress
            return True
        if kind == types.FocusOut:
            self.space = False
        elif kind == types.MouseButtonPress:
            self.press = None
            self.bubble.hide()
            if event.button() == Qt.MouseButton.LeftButton:
                canvas.setFocus()
                if self.space:
                    canvas.last = event.position()
                    return True
                if canvas.split and abs(event.position().x() - canvas.width() * canvas.fraction) <= 12:
                    canvas._split_drag = True
                    return True
                if not canvas.brush and self.dialog._can_edit():
                    self.press = event.position()
        elif kind == types.MouseMove and self.press is not None:
            if (event.position() - self.press).manhattanLength() < QApplication.startDragDistance():
                return True
            self.press = None
        elif kind == types.MouseButtonRelease and self.press is not None:
            press, self.press = self.press, None
            if (event.button() == Qt.MouseButton.LeftButton and self.dialog._can_edit()
                    and (event.position() - press).manhattanLength() < QApplication.startDragDistance()):
                self.inspect(press)
        elif kind == types.MouseButtonDblClick:
            self.press = None
            self.bubble.hide()
        return False
