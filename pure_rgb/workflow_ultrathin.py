"""Select one native glass surface for windows, panels, controls and popups."""

import ctypes
from functools import lru_cache
from pathlib import Path


LIBRARY_PATH = Path(__file__).resolve().parent / "libPUREUltraThinMaterial.dylib"
_library = None


@lru_cache(maxsize=1)
def native_control_design():
    """AppKit glass bezels require a process linked to the macOS 26+ SDK."""
    from Foundation import NSBundle

    info = NSBundle.mainBundle().infoDictionary() or {}
    sdk = str(info.get("DTSDKName", "")).removeprefix("macosx").split(".")[0]
    return sdk.isdigit() and int(sdk) >= 26 and not bool(info.get("UIDesignRequiresCompatibility"))


def make_swiftui_view(*, thick=False):
    """Return a passive NSView or a diagnostic reason for the AppKit fallback."""
    global _library
    if not LIBRARY_PATH.is_file():
        return None, "swiftui-material-library-unavailable"
    try:
        import objc

        if _library is None:
            _library = ctypes.CDLL(str(LIBRARY_PATH), mode=ctypes.RTLD_GLOBAL)
        bridge = objc.lookUpClass("PUREUltraThinBridge")
        view = bridge.makeThickView() if thick else bridge.makeView()
        if view is None:
            return None, "swiftui-material-view-unavailable"
        return view, None
    except Exception as error:
        return None, f"swiftui-material-error: {error}"


def make_material(api, frame, fallback, *, behind=False, window_base=False, regular=False):
    """Reserve the thicker material for window backgrounds, including title bars."""
    if not window_base and hasattr(api, "NSGlassEffectViewStyleClear") and hasattr(api, "NSGlassEffectView"):
        effect = api.NSGlassEffectView.alloc().initWithFrame_(frame)
        if regular:
            effect.setStyle_(api.NSGlassEffectViewStyleRegular)
            return effect, "regular", None
        effect.setStyle_(api.NSGlassEffectViewStyleClear)
        return effect, "clear", None
    effect, reason = make_swiftui_view(thick=window_base)
    if effect is not None:
        effect.setFrame_(frame)
        return effect, "thickMaterial" if window_base else "ultraThinMaterial", None
    effect = api.NSVisualEffectView.alloc().initWithFrame_(frame)
    effect.setMaterial_(fallback)
    effect.setBlendingMode_(api.NSVisualEffectBlendingModeBehindWindow if behind
                            else api.NSVisualEffectBlendingModeWithinWindow)
    effect.setState_(api.NSVisualEffectStateActive if behind else api.NSVisualEffectStateFollowsWindowActiveState)
    return effect, "visualEffect", reason


def make_glass_container(api, frame, *, spacing=8.0, content_class=None, flipped=False):
    """Wrap sibling glass controls in AppKit's macOS 26+ liquid-merge container."""
    if not hasattr(api, "NSGlassEffectContainerView"):
        return None, None
    container = api.NSGlassEffectContainerView.alloc().initWithFrame_(frame)
    container.setAutoresizingMask_(18)
    if hasattr(container, "setSpacing_"):
        container.setSpacing_(float(spacing))
    if hasattr(container, "setAccessibilityElement_"):
        container.setAccessibilityElement_(False)
    host_cls = content_class or api.NSView
    host = host_cls.alloc().initWithFrame_(((0, 0), (frame[1][0], frame[1][1])))
    if hasattr(host, "workflow_flipped"):
        host.workflow_flipped = bool(flipped)
    host.setAutoresizingMask_(18)
    if hasattr(host, "setAccessibilityElement_"):
        host.setAccessibilityElement_(False)
    container.setContentView_(host)
    return container, host


def set_material_radius(effect, material, radius):
    if material in {"regular", "clear"}:
        effect.setCornerRadius_(radius)
    else:
        effect.setWantsLayer_(True)
        effect.layer().setCornerRadius_(radius)
        effect.layer().setMasksToBounds_(True)
