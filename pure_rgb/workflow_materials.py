"""Passive native glass backgrounds beneath Qt's existing interactive widgets.

Controls and panels are siblings below the Qt content NSView. Passive HUDs
use a foreground sibling with native text, so their real glass can sample the
photo painted by Qt. No native effect receives input. A clipped wrapper keeps
each full capsule's geometry while its viewport clips the visible material.
"""

from contextlib import contextmanager
import math
import sys
import weakref

from .workflow_ultrathin import (
    make_glass_container,
    make_material,
    native_control_design,
    set_material_radius,
)
from .workflow_glass import WORKFLOW_ACCENT, system_dark

from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, QTimer, pyqtSlot
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFrame, QLabel, QPushButton, QScrollArea, QSlider, QStyle,
    QStyleOptionSlider, QToolButton, QWidget,
)


_PANEL_NAMES = {"glassPanel", "workflowHeader", "workflowFooter", "workflowStages", "previewToolbar",
                "reviewToolbar", "reviewSidebar", "panel", "toolbar"}
_HEADER_NAMES = {"workflowHeader", "workflowFooter", "workflowStages", "previewToolbar",
                 "reviewToolbar", "toolbar"}
# LayoutRequest alone says a layout was invalidated. Actual geometry and
# visibility changes below already notify each watched widget, while native
# HUD text is refreshed when that widget paints.
_EVENTS = {
    QEvent.Type.Resize,
    QEvent.Type.Move,
    QEvent.Type.Show,
    QEvent.Type.Hide,
    QEvent.Type.ParentChange,
    QEvent.Type.EnabledChange,
    QEvent.Type.Wheel,
    QEvent.Type.WindowStateChange,
    QEvent.Type.ChildAdded,
    QEvent.Type.ChildRemoved,
    QEvent.Type.ChildPolished,
    QEvent.Type.ZOrderChange,
}


def _role(widget):
    if widget.property("nativeStageTabs"):
        return None
    if widget.property("glassMenuStrip"):
        return "menu-strip"
    if widget.property("nativeScrollEdge"):
        return "scroll-edge"
    if isinstance(widget, QLabel) and widget.property("nativeHUD"):
        return "hud"
    if isinstance(widget, QFrame) and widget.objectName() in _PANEL_NAMES:
        return "panel"
    if isinstance(widget, QSlider):
        # These controls paint their moving thumb and liquid/drop geometry.
        # A second Cocoa handle would use the old QStyle handle rectangle.
        if widget.property("motionPaintedSlider"):
            return None
        return "slider-thumb"
    if widget.property("stageOpticalLabel"):
        return None
    if isinstance(widget, QPushButton):
        ancestor = widget.parentWidget()
        while ancestor is not None:
            if ancestor.objectName() == "workflowStages":
                return None
            ancestor = ancestor.parentWidget()
    if isinstance(widget, (QPushButton, QToolButton, QComboBox)) or widget.property("glassControl"):
        return "control"
    return None


def _visible_rect(widget, window, part=None, optical_margin=0):
    """Return full and ancestor-clipped geometry in window logical points."""
    if not window.isVisible() or not widget.isVisibleTo(window):
        return None
    if widget.window() is not window:
        return None
    local = QRect(QPoint(), widget.size()) if part is None else part
    full = QRect(widget.mapTo(window, local.topLeft()), local.size())
    # AppKit draws the bezel highlight and edge shadow outside the button's
    # alignment rect. Keep this spill, still clipped to the real viewport.
    clipped = full.adjusted(-optical_margin, -optical_margin, optical_margin, optical_margin)
    ancestor = widget.parentWidget()
    while ancestor is not None:
        bounds = QRect(ancestor.mapTo(window, QPoint(0, 0)), ancestor.size())
        clipped = clipped.intersected(bounds)
        if ancestor is window:
            break
        ancestor = ancestor.parentWidget()
    return (full, clipped) if not clipped.isEmpty() else None


def _finite_property(widget, name, default):
    value = widget.property(name)
    return float(value) if type(value) in (int, float) and math.isfinite(value) else default


def _native_types(AppKit):
    # AppKit registers subclass names process-wide.  Reuse them on module reload.
    import objc

    try:
        wrapper = objc.lookUpClass("PUREWorkflowPassiveMaterialClipV36")
    except objc.nosuchclass_error:

        class PUREWorkflowPassiveMaterialClipV36(AppKit.NSView):
            def hitTest_(self, point):
                return None

            def isFlipped(self):
                # Tint and text subviews use the default. Avoid a PyObjC
                # selector lookup for a missing attribute on each composition.
                return self.__dict__.get("workflow_flipped", False)

        wrapper = PUREWorkflowPassiveMaterialClipV36
    return wrapper


class MaterialBinder(QObject):
    """Track native backgrounds without changing Qt focus or event delivery."""

    def __init__(self, window, AppKit, view, container, report):
        super().__init__(window)
        self.window, self.api = window, AppKit
        self.view, self.container = view, container
        self.report = report
        self.entries = {}
        # SIP can recreate a Python wrapper for a Qt-owned child (e.g. a
        # scrollbar). Keep one wrapper per observed widget until destruction
        # so a later scan cannot register it again or reuse another widget's id.
        self.watched = {}
        self.disposed = False
        self._syncing = False
        self._dirty = True
        self._appearance_dirty = set()
        self._layout_depth = 0
        self._settling_layout = False
        self._frame_depth = 0
        self._deferred_page_size = None
        self._frame_needs_native_display = False
        self._frame_geometry_dirty = False
        self.clip_class = _native_types(AppKit)
        # Keep three explicit z-ordered native layers beneath Qt's content view:
        #   1. panel_host   (bottom): container panels (glassPanel / headers)
        #   2. glass_container (mid): NSGlassEffectContainerView merging sibling
        #                             NSGlassEffectView capsules
        #   3. button_host     (top): native NSButton(NSBezelStyleGlass) bezels
        # Keeping panels and NSButtons out of NSGlassEffectContainerView
        # prevents AppKit's container from compositing a panel glass plane over
        # NSButton bezels and blurring them.
        bounds = ((0, 0), (container.bounds().size.width, container.bounds().size.height))
        flipped = bool(container.isFlipped())
        self.panel_host = self.clip_class.alloc().initWithFrame_(bounds)
        self.panel_host.workflow_flipped = flipped
        self.panel_host.setAutoresizingMask_(18)
        self.panel_host.setAccessibilityElement_(False)
        container.addSubview_positioned_relativeTo_(self.panel_host, AppKit.NSWindowBelow, view)
        self.glass_container, self.glass_host = make_glass_container(
            AppKit,
            bounds,
            spacing=8.0,
            content_class=self.clip_class,
            flipped=flipped,
        )
        if self.glass_container is not None:
            container.addSubview_positioned_relativeTo_(self.glass_container, AppKit.NSWindowBelow, view)
        # Controls inside a QScrollArea can be partially clipped by their
        # scroll viewport. NSGlassEffectContainerView renders descendant
        # NSGlassEffectViews in its unified glass pass without obeying an
        # intermediate wrapper's clip bounds, so scrollable glass capsules sit
        # in this plain clipped layer between glass_container and button_host.
        self.scroll_glass_host = self.clip_class.alloc().initWithFrame_(bounds)
        self.scroll_glass_host.workflow_flipped = flipped
        self.scroll_glass_host.setAutoresizingMask_(18)
        self.scroll_glass_host.setAccessibilityElement_(False)
        container.addSubview_positioned_relativeTo_(self.scroll_glass_host, AppKit.NSWindowBelow, view)
        self.button_host = self.clip_class.alloc().initWithFrame_(bounds)
        self.button_host.workflow_flipped = flipped
        self.button_host.setAutoresizingMask_(18)
        self.button_host.setAccessibilityElement_(False)
        container.addSubview_positioned_relativeTo_(self.button_host, AppKit.NSWindowBelow, view)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(0)
        self.timer.timeout.connect(self.request_frame)
        # Qt's resize event may precede Cocoa's content-view resize during a
        # live window drag.  A zero-delay Qt pass alone can leave every sibling
        # material at the previous native frame until the next interaction.
        self.settle_timer = QTimer(self)
        self.settle_timer.setSingleShot(True)
        self.settle_timer.setInterval(32)
        self.settle_timer.timeout.connect(self.request_frame)
        self.native_observers = []
        self._observe_native_geometry()
        QApplication.styleHints().colorSchemeChanged.connect(self.schedule)
        window.destroyed.connect(self._dispose_native)
        self.sync()

    def schedule(self, *args):
        if self.disposed:
            return
        self._dirty = True
        if not self.timer.isActive():
            self.timer.start()

    def request_frame(self):
        if not self.disposed:
            if not self._dirty:
                self._sync_appearance()
            elif self.window.isVisible():
                self.window.update()
            else:
                self.sync()

    def _appearance_changed(self, widget):
        key = id(widget)
        if key not in self.entries:
            self.schedule()
            return
        self._appearance_dirty.add(key)
        if not self.timer.isActive():
            self.timer.start()

    def update_floating_card(self, card):
        """A native child resizes without issuing an UpdateRequest on the main window."""
        if self.disposed or self._syncing:
            return
        from Quartz import CATransaction

        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            for widget in (card, *card.findChildren(QWidget)):
                entry = self.entries.get(id(widget))
                if entry is not None:
                    self._update(entry)
        finally:
            CATransaction.commit()

    @pyqtSlot(bool)
    def _button_toggled(self, checked):
        widget = self.sender()
        if widget is not None:
            self._appearance_changed(widget)

    @pyqtSlot()
    def _button_press_changed(self):
        button = self.sender()
        entry = self.entries.get(id(button))
        if entry is not None and entry["material"] == "button":
            entry["effect"].highlight_(button.isDown())

    def _sync_appearance(self):
        """Refresh individual registered controls without rescanning the window."""
        if self.disposed or self._syncing or self._layout_depth or self._dirty:
            return
        keys, self._appearance_dirty = self._appearance_dirty, set()
        if not keys or not self.report.get("attached"):
            return
        self._frame_needs_native_display = True
        from Quartz import CATransaction

        self._syncing = True
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            for key in keys:
                entry = self.entries.get(key)
                if entry is not None:
                    self._update(entry, appearance_only=True)
        except Exception as error:
            self._disable()
            self.report.update(attached=False, reason=str(error))
        finally:
            CATransaction.commit()
            self._syncing = False

    @contextmanager
    def frame_transaction(self):
        """Submit Qt's backing store and sibling materials in one transaction."""
        if self._frame_depth:
            yield
            return
        from Quartz import CATransaction

        self._frame_depth += 1
        page_size = getattr(self, "_deferred_page_size", None)
        self._deferred_page_size = None
        # A page switch changes children, not the host surface. Qt and the
        # sibling views still submit in this transaction. Let AppKit display
        # them at the next refresh instead of drawing the entire window inline
        # in the middle of the segmented control's tracking/settle animation.
        page_frame = page_size is not None and self.window.size() == page_size
        self._frame_needs_native_display = self._dirty or bool(self._appearance_dirty)
        if page_frame:
            # Let AppKit commit its implicit transaction on the run loop. An
            # outer explicit commit itself can synchronously rasterize an
            # entire newly mounted page even without displayIfNeeded/flush.
            previous = CATransaction.disableActions()
            CATransaction.setDisableActions_(True)
            try:
                yield
            finally:
                CATransaction.setDisableActions_(previous)
                self._frame_needs_native_display = False
                self._frame_depth -= 1
            return
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            yield
            if self._frame_needs_native_display and not self.disposed and self.view is not None:
                self.view.displayIfNeeded()
                native_window = self.view.window()
                if native_window is not None:
                    native_window.displayIfNeeded()
        finally:
            try:
                CATransaction.commit()
                if self._frame_needs_native_display:
                    CATransaction.flush()
            finally:
                self._frame_needs_native_display = False
                self._frame_geometry_dirty = False
                self._frame_depth -= 1

    def eventFilter(self, watched, event):
        if self.disposed:
            return False
        kind = event.type()
        if kind in (QEvent.Type.ChildAdded, QEvent.Type.ChildRemoved, QEvent.Type.ChildPolished):
            child = event.child()
            # Timers, animations and separate popup windows have no material
            # in this window. ChildPolished also catches a QWidget whose type
            # was not yet available during its constructor's ChildAdded.
            if (not isinstance(child, QWidget) or child.isWindow() or child.property("pressOverlay")
                    or (kind == QEvent.Type.ChildPolished and id(child) in self.watched)):
                return False
        if kind in (QEvent.Type.Hide, QEvent.Type.FocusOut, QEvent.Type.UngrabMouse,
                    QEvent.Type.WindowDeactivate, QEvent.Type.EnabledChange):
            entry = self.entries.get(id(watched))
            if entry is not None and entry["material"] == "button" and entry["effect"].isHighlighted():
                entry["effect"].highlight_(False)
        if (kind == QEvent.Type.Paint and not self._syncing and not self._layout_depth):
            # Qt has settled its layouts before painting. Commit the passive
            # native geometry in this same frame, not a later zero/32ms timer.
            if self._dirty:
                self.sync()
            else:
                key = id(watched)
                if key in self.entries and (watched.property("nativeHUD") or isinstance(watched, QSlider)):
                    self._appearance_dirty.add(key)
                self._sync_appearance()
        elif (kind in (QEvent.Type.Move, QEvent.Type.Resize) and watched.property("stageHighlight")
              and id(watched) in self.entries and not self.entries[id(watched)].get("hidden", True)):
            # Only this childless lens moved within the stationary stage bar. Its
            # clipped native frame is updated alongside the next Qt backing store.
            self._appearance_changed(watched)
        elif kind == QEvent.Type.DynamicPropertyChange:
            name = bytes(event.propertyName())
            if name in (b"sliderInteraction", b"sliderHighlighted", b"glassTint", b"attentionTint", b"glassAccent",
                        b"glassCornerRadius", b"stageLensOpen"):
                self._appearance_changed(watched)
            elif name in (b"glassMenuStrip", b"nativeScrollEdge", b"nativeHUD", b"motionPaintedSlider",
                          b"stageOpticalLabel", b"glassControl", b"stageHighlight", b"sliderPanel",
                          b"pressOverlay", b"nativeStageTabs"):
                self.schedule()
            # Qt changes private stylesheet/font cache properties as it paints
            # a popup. They do not invalidate the main window's materials.
        elif kind == QEvent.Type.EnabledChange and isinstance(watched, QSlider) and hasattr(watched, "_glass_thumb_rect"):
            self.schedule()
        elif kind == QEvent.Type.EnabledChange and id(watched) in self.entries:
            self._appearance_changed(watched)
        elif kind in _EVENTS:
            self.schedule()
            self.settle_timer.start()
        elif (watched.property("nativeHUD")
              and kind in {QEvent.Type.FontChange, QEvent.Type.StyleChange, QEvent.Type.PaletteChange}):
            self._appearance_changed(watched)
        return False

    def begin_layout(self):
        if self._layout_depth == 0 and not self._settling_layout:
            self._restore_updates = self.window.updatesEnabled()
            self.window.setUpdatesEnabled(False)
        self._layout_depth += 1

    def end_layout(self, *, defer_sync=False):
        self._layout_depth -= 1
        if self._layout_depth or self._settling_layout:
            return
        restore_updates = self._restore_updates
        self._settling_layout = True
        try:
            if defer_sync and restore_updates:
                # A stage change already invalidated the stacked page. Let Qt
                # deliver its new layout and bind the glass on that first paint.
                self._dirty = True
                self._deferred_page_size = self.window.size()
                return
            QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
            for widget in (self.window, *self.window.findChildren(QWidget)):
                if widget.window() is self.window and widget.isVisibleTo(self.window) and widget.layout():
                    widget.layout().activate()
            QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
            self.sync()
        finally:
            self.window.setUpdatesEnabled(restore_updates)
            if restore_updates:
                # This can run inside a child's resize/show event. Re-entering
                # the backing-store painter here invalidates QGraphicsEffect's
                # source painter on Cocoa. Let the normal UpdateRequest own
                # the next Qt/native frame transaction instead.
                self.window.update()
            self._settling_layout = False

    def _observe_native_geometry(self):
        from Foundation import NSNotificationCenter, NSOperationQueue

        center = NSNotificationCenter.defaultCenter()
        reference = weakref.ref(self)

        def changed(notification):
            binder = reference()
            if binder is not None and not getattr(binder, "disposed", False):
                binder.schedule()
                binder.settle_timer.start()

        for native in (self.view, self.container):
            native.setPostsFrameChangedNotifications_(True)
            native.setPostsBoundsChangedNotifications_(True)
            for name in (
                self.api.NSViewFrameDidChangeNotification,
                self.api.NSViewBoundsDidChangeNotification,
            ):
                self.native_observers.append(
                    center.addObserverForName_object_queue_usingBlock_(
                        name, native, None, changed
                    )
                )
        self.native_observers.append(
            center.addObserverForName_object_queue_usingBlock_(
                self.api.NSWindowDidResizeNotification,
                self.view.window(),
                None,
                changed,
            )
        )
        workspace_center = self.api.NSWorkspace.sharedWorkspace().notificationCenter()
        self.workspace_observer = (
            workspace_center,
            workspace_center.addObserverForName_object_queue_usingBlock_(
                self.api.NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification,
                None, NSOperationQueue.mainQueue(), changed,
            ),
        )

    def _dispose_native(self, *args):
        if getattr(self, "disposed", False):
            return
        self.disposed = True
        from Foundation import NSNotificationCenter

        self.timer.stop()
        self.settle_timer.stop()
        center = NSNotificationCenter.defaultCenter()
        for observer in self.native_observers:
            center.removeObserver_(observer)
        self.native_observers.clear()
        if hasattr(self, "workspace_observer"):
            workspace_center, observer = self.workspace_observer
            workspace_center.removeObserver_(observer)
            self.workspace_observer = None
        for key in tuple(self.entries):
            self._remove(key)
        for layer in (
            getattr(self, "button_host", None),
            getattr(self, "scroll_glass_host", None),
            getattr(self, "glass_container", None),
            getattr(self, "panel_host", None),
        ):
            if layer is not None:
                layer.removeFromSuperview()
        self.button_host = self.scroll_glass_host = self.glass_container = self.glass_host = self.panel_host = None
        # Detach while Qt's content NSView and widget tree still exist, rather
        # than waiting for SIP's interpreter-exit object walk.
        if hasattr(self, "window"):
            try:
                for widget in (self.window, *self.window.findChildren(QWidget)):
                    widget.removeEventFilter(self)
            except RuntimeError:
                # The destroyed signal is a fallback for callers which did
                # not explicitly close the window before deleting its wrapper.
                pass
        self.view = self.container = None
        self.watched.clear()

    def _remove(self, key, *, widget_destroyed=False):
        self._appearance_dirty.discard(key)
        entry = self.entries.pop(key, None)
        if entry is not None:
            entry["wrapper"].removeFromSuperview()
            if not widget_destroyed and not self.disposed:
                try:
                    self._mark(entry["widget"], False)
                except RuntimeError:
                    pass
        if widget_destroyed:
            self.watched.pop(key, None)

    @pyqtSlot(QObject)
    def _widget_destroyed(self, widget):
        # QObject still owns its dynamic properties while destroyed is emitted.
        # A receiver-bound slot also disconnects automatically with this binder;
        # a per-widget lambda can be GC-cleared before Qt emits the signal.
        key = widget.property("_pureRgbMaterialKey") if widget is not None else None
        if type(key) is int:
            self._remove(key, widget_destroyed=True)

    @staticmethod
    def _mark(widget, active):
        if not active and widget.property("nativeGlassButton"):
            widget.setProperty("nativeGlassButton", False)
        if widget.property("nativeMaterial") != active:
            widget.setProperty("nativeMaterial", active)
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def _disable(self):
        for entry in self.entries.values():
            entry["wrapper"].setHidden_(True)
            entry["hidden"] = True
            for state in ("geometry_state", "appearance_state", "text_state"):
                entry.pop(state, None)
            try:
                self._mark(entry["widget"], False)
            except RuntimeError:
                pass

    def _create(self, widget, role):
        A = self.api
        reference, container = self.view, self.container
        card = widget if widget.objectName() == "rubberDockCard" else widget.nativeParentWidget()
        if card is not None and card.objectName() == "rubberDockCard":
            import objc
            card_view = objc.objc_object(c_void_p=int(card.winId()))
            if card_view.superview() is not None:
                reference, container = card_view, card_view.superview()
        wrapper = self.clip_class.alloc().initWithFrame_(((0, 0), (0, 0)))
        wrapper.workflow_flipped = bool(container.isFlipped())
        # Cocoa's unflipped parent anchors children from the bottom.  Preserve
        # their top edge while Cocoa and Qt settle on the new content height.
        wrapper.setAutoresizingMask_(
            0 if container.isFlipped() else A.NSViewMinYMargin
        )
        wrapper.setWantsLayer_(True)
        if hasattr(wrapper, "setClipsToBounds_"):
            wrapper.setClipsToBounds_(True)
        wrapper.layer().setMasksToBounds_(True)
        if role == "scrubber-thumb":
            wrapper.setAccessibilityElement_(False)
        if role == "hud":
            fallback = A.NSVisualEffectMaterialHUDWindow
        elif role == "menu-strip":
            fallback = A.NSVisualEffectMaterialMenu
        elif role in {"control", "slider-thumb", "scrubber-thumb"}:
            fallback = A.NSVisualEffectMaterialPopover
        elif role == "scroll-edge" or widget.objectName() in _HEADER_NAMES:
            fallback = A.NSVisualEffectMaterialHeaderView
        else:
            fallback = A.NSVisualEffectMaterialSidebar
        if (role == "control" and isinstance(widget, (QPushButton, QToolButton))
                and hasattr(A, "NSBezelStyleGlass") and hasattr(A, "NSGlassEffectView")
                and native_control_design()):
            # A sibling glass view cannot receive the mouse events that Qt handles.
            # Use the system button bezel and drive its public highlight state
            # from the same Qt button that owns keyboard focus, tracking and AX.
            effect = A.NSButton.buttonWithTitle_target_action_("", None, None)
            effect.setBezelStyle_(A.NSBezelStyleGlass)
            if hasattr(effect, "setBorderShape_") and hasattr(A, "NSControlBorderShapeCapsule"):
                override = _finite_property(widget, "glassCornerRadius", None)
                shape = (A.NSControlBorderShapeRoundedRectangle
                         if override is not None and override < 12.0
                         else A.NSControlBorderShapeCapsule)
                effect.setBorderShape_(shape)
            effect.setRefusesFirstResponder_(True)
            effect.setFocusRingType_(A.NSFocusRingTypeNone)
            effect.setAccessibilityElement_(False)
            effect.highlight_(widget.isDown())
            material = "button"
        elif role == "scroll-edge":
            # Scroll-edge fades must be borderless blur strips. NSGlassEffectView
            # renders a bright specular rim along cornerRadius=0 edges, creating
            # a sharp horizontal white bar above the first scrolled control.
            effect = A.NSVisualEffectView.alloc().initWithFrame_(((0, 0), (0, 0)))
            effect.setMaterial_(fallback)
            effect.setBlendingMode_(A.NSVisualEffectBlendingModeWithinWindow)
            effect.setState_(A.NSVisualEffectStateFollowsWindowActiveState)
            material = "visualEffect"
        else:
            # Floating cards and menus use Regular Liquid Glass for deep
            # refraction & legibility; background panels and lenses use Clear
            # so sibling controls sit cleanly on top without fogging.
            use_regular = (
                role == "menu-strip"
                or widget.objectName() == "rubberDockCard"
            )
            effect, material, _ = make_material(A, ((0, 0), (0, 0)), fallback, regular=use_regular)
        use_glass = material in {"button", "clear", "regular"}
        effect.setWantsLayer_(True)
        if not use_glass and role != "scroll-edge":
            effect.layer().setBorderWidth_(1.0)
        if role == "scrubber-thumb":
            effect.setAccessibilityElement_(False)
        wrapper.addSubview_(effect)
        glaze = None
        if not use_glass and role in {"panel", "control", "menu-strip"}:
            from .workflow_glass import native_surface_glaze

            glaze = native_surface_glaze(effect, lens=bool(widget.property("stageHighlight")))
        scroll_mask = None
        if role == "scroll-edge":
            from Quartz import CAGradientLayer, CGColorCreateGenericRGB

            scroll_mask = CAGradientLayer.layer()
            top = widget.property("nativeScrollEdge") == "top"
            leading = float(top != bool(effect.layer().isGeometryFlipped()))
            scroll_mask.setStartPoint_((0.5, leading))
            scroll_mask.setEndPoint_((0.5, 1 - leading))
            scroll_mask.setColors_([CGColorCreateGenericRGB(0, 0, 0, alpha) for alpha in (1, 0.65, 0)])
            scroll_mask.setLocations_((0, 0.40, 1))
            effect.layer().setMask_(scroll_mask)
        tint_view = gradient = None
        if role == "control" and not use_glass:
            tint_view = self.clip_class.alloc().initWithFrame_(((0, 0), (0, 0)))
            tint_view.setWantsLayer_(True)
            from .workflow_glass import native_red_gradient, native_slider_highlight

            gradient = (native_slider_highlight(tint_view.bounds()) if widget.property("sliderPanel")
                        else native_red_gradient(tint_view.bounds()))
            tint_view.setLayer_(gradient)
            tint_view.layer().setMasksToBounds_(True)
            effect.addSubview_positioned_relativeTo_(tint_view, A.NSWindowAbove, None)
        native_text = native_text_host = None
        if role == "hud":
            native_text_host = self.clip_class.alloc().initWithFrame_(((0, 0), (0, 0)))
            native_text = A.NSTextField.labelWithString_(widget.text())
            native_text.setEditable_(False)
            native_text.setSelectable_(False)
            native_text.setBordered_(False)
            native_text.setDrawsBackground_(False)
            native_text.setAlignment_(A.NSTextAlignmentCenter)
            native_text.setTextColor_(A.NSColor.colorWithSRGBRed_green_blue_alpha_(0.98, 0.965, 0.94, 1.0))
            native_text.cell().setWraps_(widget.wordWrap())
            native_text.cell().setUsesSingleLineMode_(not widget.wordWrap())
            if hasattr(native_text, "setMaximumNumberOfLines_"):
                native_text.setMaximumNumberOfLines_(0 if widget.wordWrap() else 1)
            if hasattr(native_text, "setAccessibilityElement_"):
                native_text.setAccessibilityElement_(False)
            shadow = A.NSShadow.alloc().init()
            shadow.setShadowColor_(A.NSColor.blackColor().colorWithAlphaComponent_(0.9))
            shadow.setShadowBlurRadius_(2)
            shadow.setShadowOffset_((0, -1))
            native_text.setShadow_(shadow)
            native_text_host.addSubview_(native_text)
            if use_glass:
                effect.setContentView_(native_text_host)
            else:
                effect.addSubview_(native_text_host)
        if role in {"hud", "scroll-edge", "scrubber-thumb"} or container is not self.container:
            container.addSubview_positioned_relativeTo_(
                wrapper, A.NSWindowAbove if role in {"hud", "scroll-edge", "scrubber-thumb"} else A.NSWindowBelow, reference
            )
        elif role == "panel" and getattr(self, "panel_host", None) is not None:
            self.panel_host.addSubview_(wrapper)
        elif material == "button" and getattr(self, "button_host", None) is not None:
            self.button_host.addSubview_(wrapper)
        elif (
            getattr(self, "scroll_glass_host", None) is not None
            and self._in_scroll_area(widget)
        ):
            self.scroll_glass_host.addSubview_(wrapper)
        elif getattr(self, "glass_host", None) is not None:
            self.glass_host.addSubview_(wrapper)
        else:
            container.addSubview_positioned_relativeTo_(wrapper, A.NSWindowBelow, reference)
        # Dynamic QSS selectors need one polish after this property is installed.
        if role != "scroll-edge":
            self._mark(widget, True)
        return dict(
            widget=widget,
            role=role,
            wrapper=wrapper,
            effect=effect,
            glass=use_glass, material=material,
            tint=tint_view, glaze=glaze,
            gradient=gradient,
            native_text=native_text,
            native_text_host=native_text_host,
            scroll_mask=scroll_mask,
        )

    @staticmethod
    def _in_scroll_area(widget):
        ancestor = widget.parentWidget()
        while ancestor is not None:
            if isinstance(ancestor, QScrollArea):
                return True
            ancestor = ancestor.parentWidget()
        return False

    def _to_native(self, rectangle, container):
        bounds = self.view.bounds()
        x = float(bounds.origin.x + rectangle.x())
        y = float(rectangle.y())
        if not self.view.isFlipped():
            y = float(bounds.size.height - rectangle.y() - rectangle.height())
        y += float(bounds.origin.y)
        return self.view.convertRect_toView_(
            ((x, y), (rectangle.width(), rectangle.height())), container
        )

    def _update(self, entry, *, appearance_only=False):
        widget, wrapper, effect = entry["widget"], entry["wrapper"], entry["effect"]
        role = entry["role"]
        if role != "scroll-edge":
            self._mark(widget, True)
        native_button = entry["material"] == "button"
        if native_button and not widget.property("nativeGlassButton"):
            widget.setProperty("nativeGlassButton", True)
        if appearance_only and entry.get("hidden", True):
            return
        part = None
        if role == "scrubber-thumb":
            part = widget._glass_thumb_rect().toAlignedRect()
        elif role == "slider-thumb":
            option = QStyleOptionSlider()
            widget.initStyleOption(option)
            part = widget.style().subControlRect(
                QStyle.ComplexControl.CC_Slider, option,
                QStyle.SubControl.SC_SliderHandle, widget,
            )
        geometry = (
            None if role == "scroll-edge" and self._reduce_transparency
            else _visible_rect(widget, self.window, part, optical_margin=2 if native_button else 0)
        )
        if geometry is None:
            if entry.get("hidden") is not True:
                wrapper.setHidden_(True)
                entry["hidden"] = True
            return
        full, clip = (self._to_native(rect, wrapper.superview()) for rect in geometry)
        frame = ((full.origin.x - clip.origin.x, full.origin.y - clip.origin.y),
                 (full.size.width, full.size.height))
        radius = (
            full.size.height / 2
            if role in {"control", "slider-thumb", "scrubber-thumb"}
            else (0 if role == "scroll-edge" else 10 if role == "hud" else
                  17 if widget.objectName() == "workflowStages" else
                  12 if role == "menu-strip" or widget.objectName() in _HEADER_NAMES else 16)
        )
        if entry["role"] == "control":
            override = _finite_property(widget, "glassCornerRadius", None)
            if override is not None and override >= 0:
                radius = min(override, max(0.0, full.size.width / 2), max(0.0, full.size.height / 2))
        geometry_state = (float(clip.origin.x), float(clip.origin.y), float(clip.size.width),
                          float(clip.size.height), frame, radius)
        geometry_changed = geometry_state != entry.get("geometry_state")
        if not geometry_changed:
            # Cocoa can autoresize siblings between Qt's layout and paint.
            # A cached desired frame alone cannot establish their actual frame.
            actual_clip, actual_full = wrapper.frame(), effect.frame()
            geometry_changed = (
                actual_clip != clip
                or ((actual_full.origin.x, actual_full.origin.y),
                    (actual_full.size.width, actual_full.size.height)) != frame
            )
        # The compositor owns the travelling lens until its final displayed
        # transform is exchanged for the matching resting view geometry.
        if geometry_changed and not entry.get("stage_lens_anchor"):
            self._frame_geometry_dirty = True
            wrapper.setFrame_(clip)
            effect.setFrame_(frame)
            if native_button:
                height = full.size.height
                size = (self.api.NSControlSizeSmall if height < 23 else self.api.NSControlSizeRegular
                        if height < 33 else self.api.NSControlSizeLarge)
                effect.setControlSize_(size)
            else:
                set_material_radius(effect, entry["material"], radius)
            if entry["glaze"] is not None:
                entry["glaze"].setCornerRadius_(radius)
            if entry["tint"] is not None:
                entry["tint"].setFrame_(effect.bounds())
                entry["tint"].layer().setCornerRadius_(radius)
                entry["gradient"].setFrame_(effect.bounds())
            if entry["scroll_mask"] is not None:
                entry["scroll_mask"].setFrame_(effect.bounds())
            entry["geometry_state"] = geometry_state
        slider_panel = bool(widget.property("sliderPanel"))
        interaction = (min(1.0, max(0.0, _finite_property(widget, "sliderInteraction", 0.0)))
                       if slider_panel and widget.isEnabled() else 0.0)
        name = widget.objectName()
        selected = bool(widget.property("stageHighlight")) or (
            isinstance(widget, (QPushButton, QToolButton))
            and (name in {"primary", "reviewPrimary"} or widget.isChecked())
        )
        tint_name = widget.property("attentionTint") or widget.property("glassTint")
        custom_accent = widget.property("glassAccent")
        accent = self._clear_accent if entry["glass"] else WORKFLOW_ACCENT
        lens_open = bool(widget.property("stageLensOpen")) if widget.property("stageHighlight") else False
        if widget.property("stageHighlight"):
            accent = self._stage_accent
        solid = self._reduce_transparency or self._increase_contrast
        scrubber_frost = (
            widget._glass_rest_frost()
            if role == "scrubber-thumb" and hasattr(widget, "_glass_rest_frost") and widget.isEnabled()
            else 0.0
        )
        appearance = (slider_panel, interaction, selected, widget.isEnabled(), tint_name, custom_accent, accent,
                      solid, self._increase_contrast, lens_open, scrubber_frost)
        appearance_changed = appearance != entry.get("appearance_state")
        if appearance_changed:
            if entry["glaze"] is not None:
                entry["glaze"].setHidden_(solid or not widget.isEnabled())
            if role != "scroll-edge" and not native_button:
                backing = self.api.NSColor.clearColor()
                if solid:
                    backing = (self.api.NSColor.blackColor() if role == "hud"
                               else self.api.NSColor.windowBackgroundColor())
                elif role == "scrubber-thumb" and not entry["glass"] and scrubber_frost > 0.01:
                    backing = self.api.NSColor.whiteColor().colorWithAlphaComponent_(0.92 * scrubber_frost)
                effect.layer().setBackgroundColor_(backing.CGColor())
            tint = None
            if widget.isEnabled():
                if role == "scrubber-thumb" and not solid and scrubber_frost > 0.01:
                    tint = self.api.NSColor.whiteColor().colorWithAlphaComponent_(0.94 * scrubber_frost)
                elif tint_name or selected:
                    color = QColor(tint_name or custom_accent or accent)
                    red, green, blue, alpha = color.getRgbF()
                    if lens_open and not solid:
                        alpha *= 0.28
                    if custom_accent and not tint_name:
                        # The repair editor supplies its own translucent amber selection.
                        alpha = 0.68 if self._increase_contrast else 0.34
                    tint = self.api.NSColor.colorWithSRGBRed_green_blue_alpha_(
                        red, green, blue, alpha,
                    )
                elif slider_panel and interaction > 0:
                    tint = self.api.NSColor.whiteColor().colorWithAlphaComponent_(0.045 * interaction)
            if native_button:
                effect.setEnabled_(widget.isEnabled())
                effect.setBezelColor_(tint)
            elif entry["glass"] and entry["role"] != "hud":
                effect.setTintColor_(tint)
            elif entry["role"] == "slider-thumb":
                fill = self.api.NSColor.whiteColor().colorWithAlphaComponent_(
                    0.35 if widget.isEnabled() else 0.15
                )
                effect.layer().setBackgroundColor_(fill.CGColor())
            if not entry["glass"] and role != "scroll-edge":
                edge = self.api.NSColor.separatorColor().colorWithAlphaComponent_(
                    0.65 if self._increase_contrast else 0.28
                )
                effect.layer().setBorderColor_(edge.CGColor())
            if entry["tint"] is not None:
                entry["tint"].layer().setBackgroundColor_(
                    (tint if tint and not entry["glass"] else self.api.NSColor.clearColor()).CGColor())
                if slider_panel:
                    entry["gradient"].setOpacity_(interaction)
                    entry["tint"].setHidden_(interaction <= 0)
                else:
                    entry["tint"].setHidden_(tint is None)
            entry["appearance_state"] = appearance
        if entry["native_text"] is not None:
            text = entry["native_text"]
            font = widget.font()
            size = font.pixelSize() if font.pixelSize() > 0 else font.pointSizeF()
            text_state = (widget.text(), font.family(), max(10.0, float(size)))
            if text_state != entry.get("text_state"):
                text.setStringValue_(text_state[0])
                native_font = self.api.NSFont.fontWithName_size_(text_state[1], text_state[2])
                text.setFont_(native_font or self.api.NSFont.systemFontOfSize_(text_state[2]))
                entry["text_state"] = text_state
            bounds = effect.bounds()
            host = entry.get("native_text_host")
            if host is not None:
                host.setFrame_(bounds)
            contents = widget.contentsRect()
            width = max(0.0, float(contents.width()))
            measured = text.cell().cellSizeForBounds_(((0, 0), (width, 100000.0)))
            height = min(max(0.0, float(contents.height())), math.ceil(measured.height))
            # NSGlassEffectView owns a full-size content view. Its child text
            # gets the measured height, so AppKit cannot pin a multi-line
            # NSTextField to the top of a tall capsule during native layout.
            text.setFrame_(((float(contents.x()), (bounds.size.height - height) / 2),
                            (width, height)))
        if entry.get("hidden") is not False:
            wrapper.setHidden_(False)
            entry["hidden"] = False

    def sync(self):
        if self.disposed:
            return
        if self._syncing or self._layout_depth:
            self.schedule()
            return
        self._syncing, self._dirty = True, False
        self._frame_needs_native_display = True
        self._appearance_dirty.clear()
        transaction = animation = None
        try:
            A = self.api
            from Quartz import CATransaction

            transaction = CATransaction
            transaction.begin()
            transaction.setDisableActions_(True)
            animation = A.NSAnimationContext
            animation.beginGrouping()
            animation.currentContext().setDuration_(0.0)
            animation.currentContext().setAllowsImplicitAnimation_(False)
            workspace = A.NSWorkspace.sharedWorkspace()
            self._reduce_transparency = bool(workspace.accessibilityDisplayShouldReduceTransparency())
            self._increase_contrast = bool(workspace.accessibilityDisplayShouldIncreaseContrast())
            # Clear glass darkens its tint in Dark Aqua and brightens it in Aqua.
            # Both recipes render close to the opaque workflow accent.
            dark = system_dark()
            self._clear_accent = "#d54a3a" if dark else "#bb3326"
            self._stage_accent = "#a23e2e" if dark else "#ecc4b3"
            base = getattr(self.window, "_native_glass", None)
            if base is not None:
                # A system preference change reaches the observer even if the Qt
                # layout has not moved. Use a solid base for accessible contrast.
                backing = (A.NSColor.windowBackgroundColor() if self._reduce_transparency or self._increase_contrast
                           else A.NSColor.clearColor())
                native_window = self.view.window()
                if native_window is not None and native_window.backgroundColor() != backing:
                    native_window.setBackgroundColor_(backing)
            # The foreground lens samples the rail actually drawn by Qt. Let Qt
            # draw its accessible thumb whenever the physical glass is unavailable.
            use_scrubber_glass = (not self._reduce_transparency and not self._increase_contrast
                                  and hasattr(A, "NSGlassEffectView") and hasattr(A, "NSGlassEffectViewStyleClear"))
            if self.container is not None:
                bounds = self.container.bounds()
                for layer in (
                    getattr(self, "panel_host", None),
                    getattr(self, "glass_container", None),
                    getattr(self, "scroll_glass_host", None),
                    getattr(self, "button_host", None),
                ):
                    if layer is not None and layer.frame() != bounds:
                        layer.setFrame_(bounds)
                        self._frame_geometry_dirty = True
            widgets = [widget for widget in (self.window, *self.window.findChildren(QWidget))
                       if widget.window() is self.window and not widget.property("pressOverlay")]
            active = set()
            for widget in widgets:
                key = id(widget)
                if key not in self.watched:
                    widget.installEventFilter(self)
                    widget.setProperty("_pureRgbMaterialKey", key)
                    widget.destroyed.connect(self._widget_destroyed)
                    if isinstance(widget, (QPushButton, QToolButton)) and not widget.property("stageOpticalLabel"):
                        widget.toggled.connect(self._button_toggled)
                        widget.pressed.connect(self._button_press_changed)
                        widget.released.connect(self._button_press_changed)
                    self.watched[key] = widget
                role = _role(widget)
                if (role is None and use_scrubber_glass and isinstance(widget, QSlider)
                        and widget.isEnabled() and hasattr(widget, "_glass_thumb_rect")):
                    role = "scrubber-thumb"
                if role is None:
                    continue
                active.add(key)
                if key not in self.entries:
                    # isVisibleTo() also includes every row far below the
                    # scroll viewport. Allocate native effects only on first
                    # exposure; a scroll/move already schedules this same pass.
                    if _visible_rect(widget, self.window) is None:
                        continue
                    self.entries[key] = self._create(widget, role)
                self._update(self.entries[key])
            for key in set(self.entries) - active:
                self._remove(key)
            for widget in widgets:
                optics = getattr(widget, "_stage_lens_optics", None)
                if optics is not None and hasattr(optics, "sync_native_geometry"):
                    optics.sync_native_geometry(self)
            self.report.update(
                attached=True,
                target_count=len(self.entries),
                glass_capsules=sum(entry["glass"] for entry in self.entries.values()),
                glass_container=self.glass_container is not None,
                regular_glass_surfaces=sum(entry["material"] == "regular" for entry in self.entries.values()),
                clear_glass_surfaces=sum(entry["material"] == "clear" for entry in self.entries.values()),
                visual_effect_panels=sum(
                    not entry["glass"] for entry in self.entries.values()
                ),
                native_glass_buttons=sum(entry["material"] == "button" for entry in self.entries.values()),
                input_capture=False,
                native_resize_observers=len(self.native_observers),
                clipping="Qt ancestor and viewport intersections; full capsule geometry retained",
                foreground_native_HUDs=sum(entry["role"] == "hud" for entry in self.entries.values()),
            )
        except Exception as error:
            # A failed native association must not leave orphan materials visible.
            self._disable()
            self.report.update(attached=False, reason=str(error))
        finally:
            if animation is not None:
                animation.endGrouping()
            if transaction is not None:
                transaction.commit()
            self._syncing = False


@contextmanager
def stable_material_layout(window, *, defer_sync=False):
    """Commit a page's Qt layout and passive glass as one visible update."""
    binder = getattr(window, "_workflow_material_binder", None)
    if binder is None or binder.disposed:
        yield
        return
    # A layout callback may itself originate in an active paint/resize stack.
    # Flushing Cocoa's display here can recursively enter that same painter.
    # material_frame_event owns the real frame transaction at UpdateRequest.
    binder.begin_layout()
    try:
        yield
    finally:
        binder.end_layout(defer_sync=defer_sync)


def material_frame_event(window, event, dispatch):
    """Keep native materials aligned with the pixels flushed by Qt's update."""
    binder = getattr(window, "_workflow_material_binder", None)
    if (binder is None or binder.disposed or binder._frame_depth
            or event.type() != QEvent.Type.UpdateRequest):
        return dispatch(event)
    with binder.frame_transaction():
        return dispatch(event)


def attach_materials(window):
    """Attach native materials when Cocoa is active; every other case is a no-op."""
    if getattr(window, "closing", False):
        return dict(mode="solid", attached=False, target_count=0, reason="window-closing")
    previous = getattr(window, "_workflow_material_binder", None)
    if previous is not None:
        previous.schedule()
        return previous.report
    report = dict(mode="solid", attached=False, target_count=0)
    if sys.platform != "darwin" or QApplication.platformName() != "cocoa":
        return {**report, "reason": "non-cocoa"}
    try:
        import objc
        import AppKit

        view = objc.objc_object(c_void_p=int(window.winId()))
        container = view.superview()
        if container is None or view.window() is None:
            return {**report, "reason": "native-view-not-attached"}
        report["mode"] = "native-per-control-materials"
        binder = MaterialBinder(window, AppKit, view, container, report)
        window._workflow_material_binder = binder
        return report
    except Exception as error:
        return {**report, "reason": str(error)}
