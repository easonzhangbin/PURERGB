"""Native Apple Metal export progress & physical liquid-glass refraction wave.

Drives the GPU-accelerated MTKView + MPSImageGaussianBlur + NSGlassEffectView
overlay compiled into libPUREUltraThinMaterial.dylib.
"""

import ctypes
import sys

from PyQt6 import sip
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication

from .workflow_glass import system_dark, system_reduce_motion
from . import workflow_ultrathin


def _metal_bridge():
    if sys.platform != "darwin" or QApplication.platformName() != "cocoa":
        return None
    if not workflow_ultrathin.LIBRARY_PATH.is_file():
        return None
    try:
        import objc

        if workflow_ultrathin._library is None:
            workflow_ultrathin._library = ctypes.CDLL(
                str(workflow_ultrathin.LIBRARY_PATH), mode=ctypes.RTLD_GLOBAL
            )
        bridge = objc.lookUpClass("PUREUltraThinBridge")
        if not bridge.respondsToSelector_(b"beginMetalSweep:rgbaData:width:height:dark:"):
            return None
        return bridge
    except Exception:
        return None


def _host_container(window):
    if sys.platform != "darwin" or QApplication.platformName() != "cocoa":
        return None
    binder = getattr(window, "_workflow_material_binder", None)
    if binder is not None and not binder.disposed and binder.container is not None:
        return binder.container
    try:
        import objc

        view = objc.objc_object(c_void_p=int(window.winId()))
        return view.superview() or view
    except Exception:
        return None


def begin_export_sweep(window):
    """Attach the native Metal blurred-backdrop + NSGlassEffectView progress capsule."""
    if window is None or sip.isdeleted(window) or not window.isVisible() or system_reduce_motion():
        return False
    bridge = _metal_bridge()
    container = _host_container(window)
    if bridge is None or container is None:
        return False
    try:
        from Foundation import NSData

        image = window.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = image.width(), image.height()
        if w < 16 or h < 16:
            return False
        ptr = image.constBits()
        ptr.setsize(image.sizeInBytes())
        bpl = image.bytesPerLine()
        if bpl == w * 4:
            raw = bytes(ptr)
        else:
            raw = b"".join(bytes(ptr)[row * bpl : row * bpl + w * 4] for row in range(h))
        data = NSData.dataWithBytes_length_(raw, len(raw))
        ok = bool(bridge.beginMetalSweep_rgbaData_width_height_dark_(
            container, data, w, h, bool(system_dark()),
        ))
        if ok:
            window._metal_sweep_container = container
        return ok
    except Exception:
        return False


def update_export_sweep(window, fraction, message=None):
    container = getattr(window, "_metal_sweep_container", None)
    if container is None:
        return
    bridge = _metal_bridge()
    if bridge is None:
        return
    try:
        frac = -1.0 if fraction is None else float(fraction)
        bridge.updateMetalSweep_fraction_message_(container, frac, str(message or ""))
    except Exception:
        pass


def complete_export_sweep(window, *, success=True, summary=None):
    container = getattr(window, "_metal_sweep_container", None)
    window._metal_sweep_container = None
    if container is None:
        return
    bridge = _metal_bridge()
    if bridge is None:
        return
    try:
        bridge.completeMetalSweep_success_summary_(container, bool(success), str(summary or ""))
    except Exception:
        pass


def play_startup_sweep(window):
    """Play a crisp center-out elastic rebound & liquid-glass wave as the splash finishes."""
    if window is None or sip.isdeleted(window) or not window.isVisible() or system_reduce_motion():
        return False
    bridge = _metal_bridge()
    container = _host_container(window)
    if bridge is None or container is None:
        return False
    if not bridge.respondsToSelector_(b"playMetalBurst:rgbaData:width:height:dark:"):
        return False
    try:
        from Foundation import NSData

        image = window.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = image.width(), image.height()
        if w < 16 or h < 16:
            return False
        ptr = image.constBits()
        ptr.setsize(image.sizeInBytes())
        bpl = image.bytesPerLine()
        if bpl == w * 4:
            raw = bytes(ptr)
        else:
            raw = b"".join(bytes(ptr)[row * bpl : row * bpl + w * 4] for row in range(h))
        data = NSData.dataWithBytes_length_(raw, len(raw))
        return bool(bridge.playMetalBurst_rgbaData_width_height_dark_(
            container, data, w, h, bool(system_dark()),
        ))
    except Exception:
        return False
