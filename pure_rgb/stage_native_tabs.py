"""AppKit owns the workflow tabs' appearance and pointer tracking on macOS 26+."""

from weakref import ref

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

_control_class = None


def _control_type(appkit):
    global _control_class
    if _control_class is None:
        import objc

        class PUREWorkflowStageTabs(appkit.NSSegmentedControl):
            bridge = objc.ivar()

            def acceptsFirstResponder(self):
                # Qt owns the tab order, shortcuts, and accessible stage buttons.
                return False

            def mouseDown_(self, event):
                bridge = self.bridge
                if bridge is None:
                    return
                bridge.press = event.locationInWindow()
                try:
                    objc.super(PUREWorkflowStageTabs, self).mouseDown_(event)
                finally:
                    bridge.press = None

            def chooseStage_(self, sender):
                if self.bridge is not None:
                    self.bridge.activate(appkit.NSApp().currentEvent())

        _control_class = PUREWorkflowStageTabs
    return _control_class


class NativeStageTabs:
    @classmethod
    def attach(cls, navigation):
        bar = navigation.bar
        if (not navigation.stage_actions or QApplication.platformName() != "cocoa"
                or bar.objectName() != "workflowStages" or bar.isWindow()):
            return None
        try:
            import AppKit as A
            import objc
        except ImportError:
            return None
        if not hasattr(A, "NSGlassEffectView"):
            return None
        bar.setAttribute(Qt.WidgetAttribute.WA_DontCreateNativeAncestors)
        host = objc.objc_object(c_void_p=int(bar.winId()))
        return cls(navigation, A, host)

    def __init__(self, navigation, appkit, host):
        self.navigation = ref(navigation)
        self.api = appkit
        self.press = None
        self.state = self.focused = None
        self.keys = ()
        # NSSegmentedControl already supplies its own bezel and selection glass.
        # A second NSGlassEffectView around it produces two concentric rims.
        self.host = host
        self.control = _control_type(appkit).alloc().initWithFrame_(host.bounds())
        self.control.setAutoresizingMask_(appkit.NSViewWidthSizable | appkit.NSViewHeightSizable)
        self.control.bridge = self
        self.control.setTarget_(self.control)
        self.control.setAction_("chooseStage:")
        self.control.setSegmentStyle_(appkit.NSSegmentStyleAutomatic)
        self.control.setTrackingMode_(appkit.NSSegmentSwitchTrackingSelectOne)
        self.control.setSegmentDistribution_(appkit.NSSegmentDistributionFillEqually)
        self.control.setControlSize_(appkit.NSControlSizeLarge)
        self.control.setBorderShape_(appkit.NSControlBorderShapeCapsule)
        if hasattr(self.control, "setRole_"):
            self.control.setRole_(appkit.NSSegmentedControlRoleTabs)
        # Qt owns the accessible buttons. Hide only their native visual twin.
        self.control.setAccessibilityHidden_(True)
        host.addSubview_(self.control)
        self.sync()
        self.control.layoutSubtreeIfNeeded()

    def sync(self):
        nav = self.navigation()
        if nav is None or nav.disposed:
            return
        keys = tuple(i for i, b in nav.buttons.items() if not b.isHidden())
        state = tuple((i, nav.buttons[i].text(), nav.buttons[i].isEnabled()) for i in keys)
        if self.state != state:
            if self.keys != keys:
                self.control.setSegmentCount_(len(keys))
            for pos, (_, title, enabled) in enumerate(state):
                self.control.setLabel_forSegment_(title, pos)
                self.control.setEnabled_forSegment_(enabled, pos)
            self.keys, self.state = keys, state
        self.select(nav.current_index)

    def select(self, index):
        segment = self.keys.index(index) if index in self.keys else -1
        if self.control.selectedSegment() != segment:
            self.control.setSelectedSegment_(segment)

    def set_focus(self, focused):
        if self.focused != focused:
            self.focused = focused
            self.control.cell().setShowsFirstResponder_(focused)
            self.control.setNeedsDisplay_(True)

    def activate(self, event):
        nav = self.navigation()
        if nav is None or nav.disposed:
            return
        segment = self.control.selectedSegment()
        inside = True
        dragged = False
        if self.press is not None and event is not None and event.type() == self.api.NSEventTypeLeftMouseUp:
            release = event.locationInWindow()
            point = self.host.convertPoint_fromView_(release, None)
            inside = self.api.NSPointInRect(point, self.host.bounds())
            dragged = abs(release.x - self.press.x) >= min(4, QApplication.startDragDistance())
        if inside and 0 <= segment < len(self.keys):
            index = self.keys[segment]
            button = nav.buttons[index]
            if button.isEnabled() and not button.isHidden():
                button.setFocus(Qt.FocusReason.MouseFocusReason)
                if dragged:
                    nav._activate(index)
                else:
                    button.click()
        # AppKit selects before delivering target/action. The workflow may have
        # redirected the activation, or a release outside may have selected an edge.
        self.select(nav.current_index)

    def dispose(self):
        self.control.setTarget_(None)
        self.control.bridge = None
        self.control.removeFromSuperview()
