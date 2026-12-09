"""macOS NSVisualEffectView behind Qt's content, with an opaque fallback."""

from functools import partial
import sys
import weakref

from PyQt6.QtCore import QEvent, QObject, QPoint, QRectF, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QColorDialog,
    QDialog,
    QFileDialog,
    QMenu,
    QMessageBox,
    QWidget,
)

WORKSPACE_INSET = 16
WORKSPACE_GAP = 12
MENU_RADIUS = 12
WORKFLOW_ACCENT = "#d93722"

_OBSIDIAN_PROPERTY = "pureRgbObsidian"


class _AppearanceSignals(QObject):
    changed = pyqtSignal()


class _AppearanceObserver(QObject):
    def __init__(self, widget, callback):
        super().__init__(widget)
        self.callback = callback

    @pyqtSlot()
    def notify(self):
        self.callback()


def obsidian_enabled():
    app = QApplication.instance()
    return bool(app and app.property(_OBSIDIAN_PROPERTY))


def _appearance_signals(app):
    if not hasattr(app, "_pure_rgb_appearance_signals"):
        app._pure_rgb_appearance_signals = _AppearanceSignals(app)
    return app._pure_rgb_appearance_signals


def observe_appearance(widget, callback):
    """Reapply theme-specific presentation when the app's preset changes."""
    observer = _AppearanceObserver(widget, callback)
    widget._pure_rgb_appearance_observer = observer
    _appearance_signals(QApplication.instance()).changed.connect(observer.notify)


def set_obsidian_enabled(enabled):
    app = QApplication.instance()
    if enabled == obsidian_enabled():
        return
    app.setProperty(_OBSIDIAN_PROPERTY, enabled)
    if enabled:
        app._pure_rgb_system_stylesheet = app.styleSheet()
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
        app.setStyleSheet(stylesheet(obsidian=True))
    else:
        app.styleHints().setColorScheme(Qt.ColorScheme.Unknown)
        app.setStyleSheet(app._pure_rgb_system_stylesheet)
        del app._pure_rgb_system_stylesheet
    _appearance_signals(app).changed.emit()

# Attribute-guarded transparency appended to every tracked surface so the
# frosted native material shows through regardless of the active stylesheet.
_GLASS_SURFACE_QSS = """
QDialog#workflowRoot[nativeMaterial="true"], QDialog[nativeMaterial="true"], QMessageBox[nativeMaterial="true"] { background:transparent; }
QMenu[nativeMaterial="true"] { background:transparent; border-color:transparent; }
QComboBoxPrivateContainer[nativeMaterial="true"] { background:transparent; border-color:transparent; }
QComboBox QAbstractItemView[nativeMaterial="true"] { background:transparent; border-color:transparent; }
QComboBox QAbstractItemView[nativeMaterial="true"] QWidget { background:transparent; }
"""

NATIVE_SLIDER_QSS = """
QSlider[nativeMaterial="true"]::handle:horizontal,
QSlider[nativeMaterial="true"]::handle:vertical,
QSlider[nativeMaterial="true"]::handle:horizontal:disabled,
QSlider[nativeMaterial="true"]::handle:vertical:disabled {
    background:transparent; border-color:transparent;
}
"""


def native_red_gradient(frame, *, backdrop=False):
    """A passive Core Animation tint; the underlying AppKit glass stays native."""
    from Quartz import CAGradientLayer, CGColorCreateGenericRGB

    gradient = CAGradientLayer.layer()
    gradient.setFrame_(frame)
    gradient.setAutoresizingMask_(18)
    if backdrop:
        # A faint warm edge light over PURE Neg's existing black 0.26 veil.
        # The photograph canvas paints its own opaque neutral background.
        gradient.setType_("radial")
        gradient.setStartPoint_((0.08, 0.96))
        gradient.setEndPoint_((0.94, 0.12))
        colors = ((1.0, 0.36, 0.10, 0.10), (1.0, 0.16, 0.06, 0.035), (0.95, 0.10, 0.05, 0.0))
        gradient.setLocations_((0.0, 0.45, 1.0))
    else:
        gradient.setStartPoint_((0.0, 1.0))
        gradient.setEndPoint_((1.0, 0.0))
        colors = ((1.0, 0.40, 0.12, 0.20), (1.0, 0.20, 0.08, 0.12), (0.98, 0.13, 0.08, 0.18))
        gradient.setLocations_((0.0, 0.48, 1.0))
    gradient.setColors_([CGColorCreateGenericRGB(*color) for color in colors])
    return gradient


def native_slider_highlight(frame):
    """A faint passive edge light over the slider's actual AppKit glass."""
    from Quartz import CAGradientLayer, CGColorCreateGenericRGB

    gradient = CAGradientLayer.layer()
    gradient.setFrame_(frame)
    gradient.setAutoresizingMask_(18)
    gradient.setStartPoint_((0.0, 1.0))
    gradient.setEndPoint_((0.0, 0.0))
    gradient.setLocations_((0.0, 0.42, 1.0))
    gradient.setColors_([CGColorCreateGenericRGB(1.0, 1.0, 1.0, alpha)
                         for alpha in (0.12, 0.045, 0.012)])
    gradient.setBorderColor_(CGColorCreateGenericRGB(1.0, 1.0, 1.0, 0.20))
    gradient.setBorderWidth_(0.75)
    gradient.setOpacity_(0.0)
    return gradient


def native_surface_glaze(effect, *, lens=False):
    """A stationary optical rim composited over an existing material, beneath its Qt label."""
    from Quartz import CAGradientLayer, CGColorCreateGenericRGB

    glaze = CAGradientLayer.layer()
    glaze.setFrame_(effect.bounds())
    glaze.setAutoresizingMask_(18)
    glaze.setStartPoint_((0.14, 1.0))
    glaze.setEndPoint_((0.86, 0.0))
    glaze.setLocations_((0, 0.17, 0.50, 0.82, 1))
    glaze.setColors_([
        CGColorCreateGenericRGB(1, 1, 1, 0.38 if lens else 0.15),
        CGColorCreateGenericRGB(.87, .93, 1, 0.12 if lens else 0.05),
        CGColorCreateGenericRGB(1, 1, 1, 0),
        CGColorCreateGenericRGB(.08, .11, .16, 0.15 if lens else 0.06),
        CGColorCreateGenericRGB(.92, .96, 1, 0.26 if lens else 0.13),
    ])
    glaze.setBorderWidth_(0.8)
    glaze.setBorderColor_(CGColorCreateGenericRGB(1, 1, 1, 0.40 if lens else 0.19))
    effect.setWantsLayer_(True)
    effect.layer().addSublayer_(glaze)
    return glaze


def prepare_glass(window):
    from .liquid_press import install_press_feedback

    install_press_feedback()
    if sys.platform == "darwin" and QApplication.platformName() == "cocoa":
        window.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)


def attach_glass(window, *, base="under", veil=None):
    """Place the high-frost background behind the Qt window and its title bar."""
    result = dict(mode="solid", attached=False)
    if getattr(window, "closing", False):
        return {**result, "reason": "window-closing"}
    if sys.platform != "darwin" or QApplication.platformName() != "cocoa":
        return result
    try:
        import objc
        import AppKit
        from AppKit import (
            NSColor,
            NSVisualEffectMaterialHUDWindow,
            NSVisualEffectMaterialUnderWindowBackground,
            NSVisualEffectMaterialMenu,
            NSVisualEffectMaterialSidebar,
            NSView,
            NSWindowBelow,
        )

        view = objc.objc_object(c_void_p=int(window.winId()))
        ns_window = view.window()
        container = view.superview()
        if ns_window is None or container is None:
            raise RuntimeError("Qt native content view is not attached")
        materials = {
            "hud": NSVisualEffectMaterialHUDWindow,
            "under": NSVisualEffectMaterialUnderWindowBackground,
            "menu": NSVisualEffectMaterialMenu,
            "sidebar": NSVisualEffectMaterialSidebar,
        }
        from .workflow_ultrathin import make_material, set_material_radius
        effect, material, reason = make_material(
            AppKit, view.frame(), materials.get(base, NSVisualEffectMaterialUnderWindowBackground),
            behind=True, window_base=True)
        effect.setAutoresizingMask_(18)
        set_material_radius(effect, material, 0)
        brand_veil = None
        if veil:
            brand_veil = NSView.alloc().initWithFrame_(effect.bounds())
            brand_veil.setAutoresizingMask_(18)
            brand_veil.setWantsLayer_(True)
            brand_veil.setLayer_(native_red_gradient(brand_veil.bounds(), backdrop=True))
            brand_veil.layer().setBackgroundColor_(
                NSColor.blackColor().colorWithAlphaComponent_(veil).CGColor()
            )
            effect.addSubview_(brand_veil)
        # QWidget.winId() is an NSView, not an NSWindow. Keep the Qt view on top.
        container.addSubview_positioned_relativeTo_(effect, NSWindowBelow, view)
        ns_window.setOpaque_(False)
        ns_window.setBackgroundColor_(NSColor.clearColor())
        ns_window.setTitlebarAppearsTransparent_(True)
        from .workflow_window_chrome import attach_chrome

        chrome = attach_chrome(ns_window, view, container, effect)
        window.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        window._native_glass = effect
        window._native_glass_veil = brand_veil
        return dict(
            mode="native-vibrancy",
            attached=True,
            window_number=int(ns_window.windowNumber()),
            native_class=str(effect.className()),
            accent_theme="orange-red" if veil else "system",
            subtle_native_gradient=bool(veil),
            base_material=base,
            material=material,
            swiftui_material=material if material == "thickMaterial" else None,
            swiftui_reason=reason,
            veil_alpha=veil,
            chrome=chrome,
        )
    except Exception as error:
        return {**result, "reason": str(error)}


def _attach_picker_in_host(popup, ns_window, api):
    """Place regular glass above the actual Qt scene, under the popup's labels."""
    if not hasattr(api, "NSGlassEffectView") or not hasattr(api, "NSGlassEffectViewStyleRegular"):
        return None
    import objc
    from .workflow_materials import _native_types
    from .workflow_ultrathin import make_material

    host = popup.combo.window()
    offset = host.mapFromGlobal(popup.mapToGlobal(QPoint()))
    full = popup.glass_regions(1.)[1][0].translated(offset.x(), offset.y())
    if not host.isVisible() or not QRectF(host.rect()).contains(full):
        # An AppKit child view cannot sample pixels outside its own window.
        return None
    native_host = objc.objc_object(c_void_p=int(host.winId()))
    if native_host.window() is None:
        return None
    # Place the popup's glass in the window container above Qt's content view
    # AND above foreground sibling overlays (scrubber-thumb lenses, optical
    # labels) so sliders behind an open dropdown never bleed through it.
    parent_view = native_host.superview() or native_host
    frame = ((0, 0), (0, 0))
    effect, material, reason = make_material(api, frame, api.NSVisualEffectMaterialMenu, regular=True)
    if material != "regular":
        return None
    wrapper = _native_types(api).alloc().initWithFrame_(frame)
    wrapper.setAccessibilityElement_(False)
    effect.setAccessibilityElement_(False)
    wrapper.addSubview_(effect)
    # Only the labels and their native Qt input surface live in the transient
    # window. The material must sample the controls in their own compositor.
    parent_view.addSubview_positioned_relativeTo_(wrapper, api.NSWindowAbove, None)
    popup._popup_glass = dict(effect=wrapper, surface=effect, material=material,
                              host=host, native_host=native_host, parent_view=parent_view)
    try:
        ns_window.setOpaque_(False)
        ns_window.setBackgroundColor_(api.NSColor.clearColor())
        sync_popup_materials(popup)
    except Exception:
        detach_popup_glass(popup)
        raise
    return dict(mode="native-popup-glass", attached=True, material=material,
                native_class=str(effect.className()), window_number=int(ns_window.windowNumber()),
                base_material="menu", swiftui_reason=reason, content_view_swapped=False,
                corner_radius=popup.glass_regions()[1][1])


def attach_popup_glass(popup, *, base="menu"):
    """Frost a borderless Qt popup (combo container, menu) behind its content.

    Popup windows host the QNSView as the window's content view, so there is no
    sibling container below it: the effect takes over the content view and keeps
    the original QNSView on top at the same frame. detach_popup_glass restores
    the previous hierarchy while the native window still exists.
    """
    result = dict(mode="solid", attached=False)
    if getattr(popup, "closing", False):
        return {**result, "reason": "window-closing"}
    if sys.platform != "darwin" or QApplication.platformName() != "cocoa":
        return result
    try:
        import objc
        import AppKit
        from AppKit import (
            NSColor,
            NSVisualEffectMaterialMenu,
            NSVisualEffectMaterialPopover,
            NSWindowAbove,
            NSWindowBelow,
        )

        view = objc.objc_object(c_void_p=int(popup.winId()))
        ns_window = view.window()
        if ns_window is None:
            return {**result, "reason": "native-window-not-attached"}
        materials = {
            "menu": NSVisualEffectMaterialMenu,
            "popover": NSVisualEffectMaterialPopover,
        }
        workspace = AppKit.NSWorkspace.sharedWorkspace()
        solid = (workspace.accessibilityDisplayShouldReduceTransparency()
                 or workspace.accessibilityDisplayShouldIncreaseContrast())
        picker = hasattr(popup, "glass_regions")
        if picker and not solid:
            native = _attach_picker_in_host(popup, ns_window, AppKit)
            if native is not None:
                return native
        frame = view.frame()
        from .workflow_ultrathin import make_material, set_material_radius
        local_frame = ((0, 0), (frame.size.width, frame.size.height))
        # The Qt view stays a sibling of the effect. AppKit only guarantees
        # drawing order for NSGlassEffectView.contentView, not arbitrary children.
        backdrop = AppKit.NSView.alloc().initWithFrame_(local_frame)
        backdrop.setAutoresizingMask_(18)
        if picker:
            # The trigger already owns glass in the parent window. Frost only
            # the revealed list with behind-window vibrancy when it overflows
            # the host window bounds.
            effect = AppKit.NSVisualEffectView.alloc().initWithFrame_(((0, 0), (0, 0)))
            effect.setMaterial_(NSVisualEffectMaterialMenu)
            effect.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
            effect.setState_(AppKit.NSVisualEffectStateActive)
            material, reason = "visualEffect", None
        else:
            effect, material, reason = make_material(
                AppKit, local_frame, materials.get(base, NSVisualEffectMaterialMenu), behind=True, regular=True)
            effect.setAutoresizingMask_(18)
        set_material_radius(effect, material, MENU_RADIUS)
        backdrop.addSubview_(effect)
        if solid:
            effect.setWantsLayer_(True)
            effect.layer().setBackgroundColor_(NSColor.windowBackgroundColor().CGColor())
        elif not picker and material not in {"regular", "clear"}:
            native_surface_glaze(effect).setCornerRadius_(MENU_RADIUS)
        container = view.superview()
        swapped = container is None
        if swapped:
            backdrop.addSubview_positioned_relativeTo_(view, NSWindowAbove, None)
            ns_window.setContentView_(backdrop)
        else:
            container.addSubview_positioned_relativeTo_(backdrop, NSWindowBelow, view)
            backdrop.setFrame_(frame)
        ns_window.setOpaque_(False)
        ns_window.setBackgroundColor_(NSColor.clearColor())
        popup._popup_glass = dict(
            effect=backdrop, surface=effect, material=material, view=view, window=ns_window, swapped=swapped
        )
        sync_popup_materials(popup)
        return dict(
            mode="native-popup-vibrancy",
            attached=True,
            window_number=int(ns_window.windowNumber()),
            native_class=str(effect.className()),
            base_material=base,
            material=material,
            swiftui_reason=reason,
            content_view_swapped=swapped,
            corner_radius=MENU_RADIUS,
        )
    except Exception as error:
        return {**result, "reason": str(error)}


def sync_popup_materials(popup):
    """Frost only the visible list. Its real trigger stays in the main window."""
    state = getattr(popup, "_popup_glass", None)
    if not state or not hasattr(popup, "glass_regions"):
        return
    region = popup.glass_regions()[1]
    host = state.get("host")
    if host is not None:
        offset = host.mapFromGlobal(popup.mapToGlobal(QPoint()))
        rect, radius, alpha = region
        region = (rect.translated(offset.x(), offset.y()), radius, alpha)
    if state.get("menu_region") == region:
        return
    state["menu_region"] = region
    from .workflow_ultrathin import set_material_radius
    from Quartz import CATransaction
    CATransaction.begin()
    CATransaction.setDisableActions_(True)
    try:
        rect, radius, alpha = region
        effect = state["surface"]
        if host is not None:
            native_host = state["native_host"]
            parent = state.get("parent_view") or native_host
            y = rect.y() if native_host.isFlipped() else native_host.bounds().size.height - rect.bottom()
            local_frame = ((rect.x(), y), (rect.width(), rect.height()))
            frame = local_frame if parent is native_host else native_host.convertRect_toView_(local_frame, parent)
            state["effect"].setFrame_(frame)
            effect.setFrame_(state["effect"].bounds())
        else:
            y = rect.y() if state["effect"].isFlipped() else popup.height() - rect.bottom()
            effect.setFrame_(((rect.x(), y), (rect.width(), rect.height())))
        set_material_radius(effect, state["material"], min(radius, rect.height() * .5))
        effect.setAlphaValue_(alpha)
    finally:
        CATransaction.commit()


def detach_popup_glass(popup):
    """Restore a popup's original content view before its window disappears."""
    state = getattr(popup, "_popup_glass", None)
    if state is None:
        return
    popup._popup_glass = None
    try:
        if state.get("host") is not None:
            state["effect"].removeFromSuperview()
            return
        effect, view, ns_window = state["effect"], state["view"], state["window"]
        if state.get("swapped"):
            if ns_window.contentView() is effect:
                ns_window.setContentView_(view)
        else:
            effect.removeFromSuperview()
    except Exception:
        # A closed popup already released its native window and views.
        pass


def detach_glass(window):
    """Remove passive Cocoa siblings before Qt destroys its content view."""
    binder = getattr(window, "_workflow_material_binder", None)
    if binder is not None:
        binder._disable()
        binder._dispose_native()
        del window._workflow_material_binder
        binder.deleteLater()
    effect = getattr(window, "_native_glass", None)
    if effect is not None:
        effect.removeFromSuperview()
        window._native_glass = None
        window._native_glass_veil = None


def apply_solid_window_chrome(window):
    """Paint the Qt background and replace the detached native title bar."""
    # Keep window translucency available for reattaching glass. Its
    # NoSystemBackground flag would suppress the solid Qt style paint.
    window.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, False)
    if sys.platform != "darwin" or QApplication.platformName() != "cocoa":
        return dict(applied=False, reason="non-cocoa")
    try:
        import objc
        from AppKit import NSColor

        native = objc.objc_object(c_void_p=int(window.winId())).window()
        if native is None:
            return dict(applied=False, reason="native-view-not-attached")
        native.setTitlebarAppearsTransparent_(False)
        native.setBackgroundColor_(NSColor.colorWithWhite_alpha_(0.043, 1.0))
        native.setOpaque_(True)
        return dict(applied=True)
    except Exception as error:
        return dict(applied=False, reason=str(error))


def _set_native_material(widget, active):
    if widget.property("nativeMaterial") != active:
        widget.setProperty("nativeMaterial", active)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class GlassSurfaces(QObject):
    """Frost every Qt-owned surface the window shells do not manage themselves.

    ChildAdded preparation runs before the native window exists, so dialogs,
    alerts, menus and combo popups can become translucent at creation; the
    first Show attaches vibrancy and every Hide detaches it while the native
    window is still alive.  Surface keys are held strongly: sip drops unrefer
    -enced wrappers of C++-owned widgets, which would silently untrack popups.
    """

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.surfaces = {}
        app.installEventFilter(self)
        _appearance_signals(app).changed.connect(self._appearance_changed)

    def _appearance_changed(self):
        for surface in tuple(self.surfaces):
            if sip_deleted(surface):
                self._forget(surface)
                continue
            self._hidden(surface)
            self._shown(surface)

    @staticmethod
    def _classify(surface):
        if surface.property("useSystemWindowBackground"):
            return None
        if isinstance(surface, (QFileDialog, QColorDialog)):
            return None  # Native file/colour panels own their materials.
        if isinstance(surface, (QMessageBox, QDialog)):
            return "dialog"
        if isinstance(surface, QMenu) or surface.property("glassPopup"):
            return "popup"
        if surface.metaObject().className() == "QComboBoxPrivateContainer":
            return "popup"
        return None

    def eventFilter(self, watched, event):
        surfaces = getattr(self, "surfaces", None)
        if surfaces is None:
            return False
        kind = event.type()
        if kind == QEvent.Type.ChildAdded:
            surface = event.child()
            if isinstance(surface, QWidget):
                role = self._classify(surface)
                if role is not None:
                    self._track(surface, role)
                elif (
                    isinstance(watched, QWidget)
                    and watched.metaObject().className() == "QComboBoxPrivateContainer"
                ):
                    # Popup containers are Qt windows: they never arrive as a
                    # child event themselves, but each view they adopt does.
                    self._track(watched, "popup")
        elif kind == QEvent.Type.Show and isinstance(watched, QWidget) and watched.isWindow():
            if isinstance(watched, QMessageBox):
                from .workflow_notices import center_message_box

                center_message_box(watched)
            # QDialog/QMenu window-children never emit ChildAdded either; catch
            # them at Show. Translucency only frosts when their own constructor
            # called prepare_glass (GlassMessageBox/GlassMenu/our dialogs).
            role = self._classify(watched)
            if role is not None:
                if watched not in self.surfaces:
                    self._track(watched, role)
                reference = weakref.ref(watched)
                QTimer.singleShot(0, lambda: self._shown(reference()))
        elif kind == QEvent.Type.Hide and watched in self.surfaces:
            self._hidden(watched)
        return False

    def _track(self, surface, role):
        if surface in self.surfaces:
            return
        self.surfaces[surface] = dict(role=role, attached=False)
        surface.destroyed.connect(partial(self._forget, surface))
        prepare_glass(surface)
        if role == "popup" and not surface.testAttribute(Qt.WidgetAttribute.WA_WState_Created):
            surface.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        surface.setStyleSheet((surface.styleSheet() or "") + _GLASS_SURFACE_QSS)

    def _forget(self, surface, *_):
        # Qt may emit a transient QObject wrapper rather than the QWidget
        # originally used as the dictionary key.
        surfaces = getattr(self, "surfaces", None)
        state = surfaces.pop(surface, None) if surfaces is not None else None
        # A destroyed Qt wrapper no longer supports attribute lookup. The
        # host window can outlive the picker, so release its native child here.
        if state is not None and (overlay := state.get("host_overlay")) is not None:
            overlay.removeFromSuperview()

    def _shown(self, surface):
        if surface is None or sip_deleted(surface):
            return
        state = self.surfaces.get(surface)
        if (
            state is None
            or state["attached"]
            or not surface.isWindow()
            or not surface.isVisible()
        ):
            return
        if obsidian_enabled():
            if state["role"] == "dialog":
                apply_solid_window_chrome(surface)
            return
        if state["role"] == "popup":
            report = attach_popup_glass(surface)
        else:
            report = attach_glass(surface, base="under", veil=None)
            if report.get("attached"):
                from .workflow_materials import attach_materials

                report["controls"] = attach_materials(surface)
        state["attached"] = bool(report.get("attached"))
        if state["attached"]:
            state["report"] = report
            if report.get("mode") == "native-popup-glass":
                state["host_overlay"] = surface._popup_glass["effect"]
            _set_native_material(surface, True)
            if state["role"] == "popup":
                self._set_popup_content(surface, True)

    @staticmethod
    def _set_popup_content(surface, active):
        for view in surface.findChildren(QAbstractItemView):
            _set_native_material(view, active)
            viewport = view.viewport()
            # The view and viewport each cache their resolved style. Repolish
            # both so the popup's Base brush does not cover the AppKit layer.
            _set_native_material(viewport, active)

    def _hidden(self, surface):
        state = self.surfaces.get(surface)
        if state is None or not state["attached"]:
            return
        state["attached"] = False
        state.pop("host_overlay", None)
        _set_native_material(surface, False)
        if state["role"] == "popup":
            self._set_popup_content(surface, False)
            detach_popup_glass(surface)
        else:
            detach_glass(surface)

    def report(self):
        states = list(self.surfaces.values())
        return dict(
            mode="glass-surfaces",
            dialog_count=sum(state["role"] == "dialog" for state in states),
            popup_count=sum(state["role"] == "popup" for state in states),
            attached_count=sum(bool(state["attached"]) for state in states),
        )


def install_glass_surfaces(app):
    """Install the app-wide surface froster once; no-op outside Cocoa."""
    existing = getattr(app, "_glass_surfaces", None)
    if existing is not None and not sip_deleted(existing):
        return existing
    if sys.platform != "darwin" or app.platformName() != "cocoa":
        return None
    surfaces = GlassSurfaces(app)
    app._glass_surfaces = surfaces
    return surfaces


def sip_deleted(obj):
    try:
        from PyQt6 import sip

        return sip.isdeleted(obj)
    except Exception:
        return False


class GlassMenu(QMenu):
    """A QMenu that turns translucent before its popup window ever exists."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        prepare_glass(self)


class GlassMessageBox(QMessageBox):
    """A QMessageBox that turns translucent before its native window exists.

    Drop-in statics mirror QMessageBox.warning/critical/information/question/
    about so existing call sites keep their arguments and StandardButton API.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setOption(QMessageBox.Option.DontUseNativeDialog)
        prepare_glass(self)

    def showEvent(self, event):
        from .workflow_notices import center_message_box

        center_message_box(self)
        super().showEvent(event)

    @staticmethod
    def _present(icon, parent, title, text, buttons=None, default=None, button_labels=None,
                 *, use_widget_dialog=False):
        box = GlassMessageBox(parent)
        if use_widget_dialog:
            box.setOption(QMessageBox.Option.DontUseNativeDialog)
        box.setWindowTitle(title)
        box.setText(text)
        box.setIcon(icon)
        box.setStandardButtons(buttons if buttons is not None else QMessageBox.StandardButton.Ok)
        for standard, label in (button_labels or {}).items():
            box.button(standard).setText(label)
        if default is not None:
            box.setDefaultButton(default)
        from .workflow_attention import (
            ATTENTION_TEXT_FLAGS, ATTENTION_TEXT_INSET, attach_attention, attention_font,
        )

        for control in box.buttons():
            if box.buttonRole(control) in (QMessageBox.ButtonRole.AcceptRole, QMessageBox.ButtonRole.YesRole):
                control.ensurePolished()
                width = QFontMetrics(attention_font(control)).size(ATTENTION_TEXT_FLAGS, control.text()).width()
                control.setMinimumWidth(max(control.minimumWidth(), width + 2 * (ATTENTION_TEXT_INSET + 1)))
                attach_attention(control)
        box.exec()
        clicked = box.clickedButton()
        if clicked is None:
            return QMessageBox.StandardButton.NoButton
        return box.standardButton(clicked)

    @classmethod
    def warning(cls, parent, title, text, buttons=None, default=None):
        return cls._present(QMessageBox.Icon.Warning, parent, title, text,
                            buttons or QMessageBox.StandardButton.Ok, default)

    @classmethod
    def critical(cls, parent, title, text, buttons=None, default=None):
        return cls._present(QMessageBox.Icon.Critical, parent, title, text,
                            buttons or QMessageBox.StandardButton.Ok, default)

    @classmethod
    def information(cls, parent, title, text, buttons=None, default=None):
        return cls._present(QMessageBox.Icon.Information, parent, title, text,
                            buttons or QMessageBox.StandardButton.Ok, default)

    @classmethod
    def question(cls, parent, title, text, buttons=None, default=None, *, button_labels=None,
                 use_widget_dialog=False):
        return cls._present(
            QMessageBox.Icon.Question, parent, title, text,
            buttons or (QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No),
            default,
            button_labels,
            use_widget_dialog=use_widget_dialog,
        )

    @classmethod
    def about(cls, parent, title, text):
        return cls._present(QMessageBox.Icon.Information, parent, title, text)


def system_dark():
    app = QApplication.instance()
    return app is None or app.platformName() != "cocoa" or app.styleHints().colorScheme() != Qt.ColorScheme.Light


def system_reduce_motion():
    if QApplication.platformName() == "cocoa":
        from AppKit import NSWorkspace

        return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
    return False


def system_solid_material():
    """Follow macOS preferences for opaque, higher-contrast control surfaces."""
    if sys.platform == "darwin" and QApplication.platformName() == "cocoa":
        from AppKit import NSWorkspace

        workspace = NSWorkspace.sharedWorkspace()
        return bool(workspace.accessibilityDisplayShouldReduceTransparency()
                    or workspace.accessibilityDisplayShouldIncreaseContrast())
    return False


def stylesheet(glass=False, dark=None, *, obsidian=None):
    if obsidian is None:
        obsidian = obsidian_enabled()
    if obsidian:
        dark, glass = True, False
    if dark is None:
        dark = system_dark()
    text, muted = ("#f1f3f6", "#bcc2ca") if dark else ("#1c232c", "#4d5966")
    background = "transparent" if glass else ("#171a1e" if dark else "#e8ecf0")
    field = "#292e35" if dark else "#f3f6f8"
    popup = "#252a30" if dark else "#f5f7fa"
    edge = "#454c55" if dark else "#b9c3cc"
    accent = "#ffac93" if dark else "#983923"
    selected = "#4e332f" if dark else "#f4ded6"
    slider_edge = "#737d88" if dark else "#8897a3"
    slider_hover = "#313840" if dark else "#ffffff"
    panel_stops = ("#30363e", "#24292f", "#202429") if dark else ("#ffffff", "#f5f7f9", "#e9eef2")
    button_stops = ("#454c55", "#30353c", "#292e34") if dark else ("#ffffff", "#f5f7fa", "#e1e7ec")
    if obsidian:
        background, field, popup = "#0b0b0c", "#1e2024", "#1a1c20"
        text, muted, edge = "#f0f0ef", "#b1b4bb", "#393d44"
        selected, accent = "#482822", "#ffae91"
        panel_stops = ("#202327", "#181a1e", "#141517")
        button_stops = ("#34383f", "#25282e", "#1d2024")
    if glass:
        panel_stops = (("rgba(75,84,94,91)", "rgba(40,46,53,80)", "rgba(28,32,38,96)")
                       if dark else ("rgba(255,255,255,190)", "rgba(248,251,253,164)", "rgba(229,236,242,176)"))
    def finish(stops):
        upper, face, lower = stops
        return (f"qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 {upper},"
                f"stop:0.36 {face},stop:1 {lower})")

    panel = finish(panel_stops)
    button_face = finish(button_stops)
    primary = finish(("#c04c37", "#ae3828", "#973125"))
    lens_text = "#fff4ef" if dark else "#471c13"
    lens = finish(("#a3503e", "#73372e", "#622f29") if dark else ("#ffece3", "#edc4b4", "#dba995"))
    upper_edge = "#68717c" if dark else "#ffffff"
    lower_edge = "#24282e" if dark else "#a5b1bc"
    focus = "#ffbc9f" if dark else "#99401e"
    style = f"""
QWidget {{ color:{text}; font-size:13px; }}
QDialog {{ background:{popup}; }}
QMainWindow, QWidget#workflowRoot {{ background:{background}; }}
QFrame#glassPanel {{ background:{panel}; border:1px solid {edge}; border-top-color:{upper_edge}; border-bottom-color:{lower_edge}; border-radius:16px; }}
QFrame#workflowHeader, QFrame#workflowFooter {{ background:{panel}; border:1px solid {edge}; border-radius:12px; }}
QFrame#previewToolbar {{ background:{panel}; border:1px solid {edge}; border-radius:12px; }}
QTabWidget::pane {{ background:transparent; border:0; }}
QTabBar {{ background:transparent; }}
QTabBar::tab {{ background:{field}; color:{muted}; border:1px solid {edge}; border-radius:8px; padding:5px 8px; margin:1px; }}
QTabBar::tab:selected {{ background:{selected}; color:{accent}; }}
QLabel {{ background:transparent; }}
QLabel#muted {{ color:{muted}; font-size:12px; }}
QLabel[nativeHUD="true"] {{ background:#282e35; color:#f6f7fa; border:1px solid #66717c;
    border-top-color:#89949e; border-radius:10px; padding:7px 12px; }}
QLabel[nativeHUD="true"][nativeMaterial="true"] {{ background:transparent; border-color:transparent; color:transparent; }}
QLabel#section {{ color:{text}; font-weight:600; }}
QLabel#sliderLabel {{ color:{muted}; font-size:12px; }}
QLabel#sliderValue {{ color:{accent}; font-size:12px; }}
QPushButton {{ background:{button_face}; border:1px solid {edge}; border-top-color:{upper_edge}; border-bottom-color:{lower_edge}; border-radius:12px; padding:4px 8px; min-height:20px; }}
QPushButton[orientationControl="true"] {{ padding:0; min-height:28px; }}
QPushButton:hover {{ border-color:{slider_edge}; }}
QPushButton:pressed {{ background:{field}; border-color:{slider_edge}; }}
QPushButton:checked {{ background:{WORKFLOW_ACCENT}; color:#fff;
    border:1px solid {accent}; }}
QPushButton#primary {{ background:{primary}; color:#fff; font-weight:600; }}
QPushButton:disabled {{ color:{muted}; background:rgba(255,255,255,10); }}
QPushButton#primary:disabled {{ background:rgba(255,255,255,10); color:{muted}; }}
QWidget#scopeModeRow {{ background:{field}; border-radius:9px; }}
QWidget#scopeModeRow QToolButton {{ background:transparent; border:1px solid transparent; color:{muted}; font-size:11px; border-radius:7px; padding:0 3px; }}
QWidget#scopeModeRow QToolButton:checked {{ background:{primary}; color:#fff; }}
QWidget#scopeModeRow QToolButton[nativeMaterial="true"] {{ background:transparent; }}
QWidget#scopeModeRow QToolButton:focus {{ border-color:transparent; }}
QWidget#scopeModeRow QToolButton[stageKeyboardFocus="true"]:focus {{ border-color:{focus}; }}
QWidget#scopeModeRow QToolButton[stageOpticalLabel="true"],
QWidget#scopeModeRow QToolButton[stageOpticalLabel="true"]:checked {{ background:transparent; color:transparent; }}
QWidget#scopeHighlight[nativeMaterial="true"] {{ background:transparent; border:0; }}
QLabel[scopeCaption="true"] {{ color:{muted}; font-size:11px; }}
QFrame#workflowStages {{ background:{field}; border:1px solid {edge}; border-radius:17px; }}
QFrame#workflowStages QPushButton {{ border:0; background:transparent; }}
QFrame#workflowStages QPushButton:checked {{ background:transparent; color:{lens_text}; font-weight:600; }}
QWidget[glassControl="true"] {{ background:{field}; border:1px solid {edge}; border-radius:14px; }}
QWidget[sliderPanel="true"]:hover, QWidget[sliderPanel="true"][sliderHighlighted="true"] {{ background:{slider_hover}; border-color:{slider_edge}; }}
QWidget[stageHighlight="true"] {{ background:{lens}; border:1px solid {slider_edge}; border-top-color:{upper_edge}; border-radius:14px; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background:{field}; border:1px solid {edge}; border-radius:9px; padding:4px; min-height:20px; selection-background-color:{selected}; }}
QComboBoxPrivateContainer {{ background:{popup}; border:1px solid {edge}; border-radius:{MENU_RADIUS}px; padding:5px; }}
QComboBox QAbstractItemView {{ background:{popup}; color:{text}; border:0; selection-background-color:{selected}; }}
QComboBox QAbstractItemView QWidget {{ background:{popup}; }}
QCheckBox {{ spacing:6px; background:transparent; }}
QCheckBox::indicator:checked {{ background:{accent}; border:1px solid {accent}; border-radius:3px; }}
QSlider::groove:horizontal {{ height:4px; background:rgba(196,196,196,60); border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:rgba(196,196,196,60); border-radius:2px; }}
QSlider::handle:horizontal {{ background:{text}; border:1px solid {edge}; width:14px; margin:-5px 0; border-radius:7px; }}
QSlider::handle:horizontal:hover {{ border-color:{accent}; }}
QListWidget {{ background:transparent; border:0; outline:0; }}
QListWidget::item {{ padding:4px; margin:2px 0; border-radius:8px; border:1px solid transparent; font-size:12px; }}
QListWidget::item:selected {{ background:{selected}; color:{accent}; }}
QListWidget#workflowPhotos::indicator {{ width:18px; height:18px; border:0; background:transparent; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background:transparent; border:0; }}
QScrollBar:vertical {{ background:transparent; width:6px; margin:0; }}
QScrollBar::handle:vertical {{ background:rgba(196,196,196,85); min-height:24px; border-radius:3px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background:transparent; }}
QSplitter::handle {{ background:transparent; width:{WORKSPACE_GAP}px; }}
QWidget[nativeMaterial="true"], QFrame[nativeMaterial="true"],
QFrame#glassPanel[nativeMaterial="true"],
QFrame#workflowHeader[nativeMaterial="true"],
QFrame#workflowFooter[nativeMaterial="true"],
QFrame#workflowStages[nativeMaterial="true"],
QFrame#previewToolbar[nativeMaterial="true"],
QPushButton[nativeMaterial="true"], QPushButton[nativeMaterial="true"]:checked,
QPushButton[nativeMaterial="true"]:disabled, QPushButton#primary[nativeMaterial="true"],
QPushButton#primary[nativeMaterial="true"]:disabled,
QComboBox[nativeMaterial="true"], QToolButton[nativeMaterial="true"] {{
    background:transparent; border-color:transparent;
}}
QWidget[sliderPanel="true"][nativeMaterial="true"]:hover,
QWidget[sliderPanel="true"][nativeMaterial="true"][sliderHighlighted="true"] {{ background:transparent; border-color:transparent; }}
QFrame#workflowStages QPushButton[nativeMaterial="true"]:checked {{ background:transparent; border:0; color:{lens_text}; }}
QPushButton#primary[nativeMaterial="true"] {{ color:#fff; }}
QPushButton[nativeMaterial="true"]:checked {{ color:#fff; }}
QPushButton[nativeMaterial="true"]:checked:disabled, QPushButton#primary[nativeMaterial="true"]:disabled {{ color:{muted}; }}
QMenu {{ background:{popup}; border:1px solid {edge}; border-radius:{MENU_RADIUS}px; padding:6px; }}
QMenu::item {{ padding:5px 16px; border-radius:5px; }}
QMenu::item:selected {{ background:{selected}; color:{accent}; }}
QPushButton:focus, QToolButton:focus, QComboBox:focus, QLineEdit:focus {{ border:1px solid {focus}; }}
QFrame#workflowStages QPushButton:focus {{ background:transparent; border:0; }}
QFrame#workflowStages QPushButton[stageKeyboardFocus="true"]:focus {{
    border:1px solid {focus}; border-radius:14px;
}}
QFrame#workflowStages QPushButton[stageOpticalLabel="true"],
QFrame#workflowStages QPushButton[stageOpticalLabel="true"]:checked,
QFrame#workflowStages QPushButton[stageOpticalLabel="true"]:disabled {{ color:transparent; }}
QWidget#stageHighlight[stageLensOpen="true"] {{
    background:rgba(195,208,218,46); border:1px solid {slider_edge}; border-top-color:{upper_edge};
}}
QWidget#stageHighlight[nativeMaterial="true"], QWidget#stageHighlight[nativeMaterial="true"][stageLensOpen="true"] {{ background:transparent; border:0; }}
QFrame#workflowHeader[nativeStageTabs="true"], QFrame#workflowStages[nativeStageTabs="true"], QWidget#stageHighlight[nativeStageTabs="true"] {{ background:transparent; border:0; }}
QMenu::item:disabled {{ color:{muted}; }}
QMenu#meterZoneMenu {{ border-radius:12px; padding:6px; }}
QMenu#meterZoneMenu::item {{ padding:7px 14px 7px 28px; border-radius:8px; }}
QMenu::separator {{ height:1px; background:{edge}; margin:6px 8px; }}
QDialog#workflowRoot[nativeMaterial="true"], QDialog[nativeMaterial="true"], QMessageBox[nativeMaterial="true"] {{ background:transparent; }}
QMenu[nativeMaterial="true"], QMenu#meterZoneMenu[nativeMaterial="true"] {{ background:transparent; border-color:transparent; }}
QComboBoxPrivateContainer[nativeMaterial="true"] {{ background:transparent; border-color:transparent; }}
QComboBox QAbstractItemView[nativeMaterial="true"] {{ background:transparent; border-color:transparent; }}
QComboBox QAbstractItemView[nativeMaterial="true"] QWidget {{ background:transparent; }}
QToolTip {{ background:{field}; color:{text}; border:1px solid {edge}; }}
""" + NATIVE_SLIDER_QSS
    if obsidian:
        style += f"""
QDialog, QMessageBox {{ background:{background}; }}
QTextEdit, QPlainTextEdit, QTextBrowser, QListWidget#libraryFolders, QListWidget#libraryPhotos {{
    background:{panel}; color:{text}; border:1px solid {edge}; border-radius:10px;
    selection-background-color:{selected};
}}
"""
    return style
