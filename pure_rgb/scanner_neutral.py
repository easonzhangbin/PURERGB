"""User-selected neutral reference for the active scanner draft, in working RGB."""
import hashlib

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget

from .positive_float import LUMA
from .preview_fit_transport import FIT_TRANSPORT, read_fit_record
from .tone_study import GAMMA, ICC_SHA256
from .workflow_color_modes import commit_color
from .workflow_ui_model import RESULT_MODES

_CHANNELS = ("red_ev", "green_ev", "blue_ev")


def neutral_balance(patch, values):
    """Invert output_codes' contrast and saturation for a measured gray patch."""
    if patch.shape != (9, 9, 3) or patch.dtype != np.uint16:
        raise ValueError("请在画面内部选择灰卡。")
    low, rgb, high = np.percentile(patch, [10, 50, 90], axis=(0, 1)) / 65535
    if low.min() < .08 or high.max() > .95:
        raise ValueError("取样过暗或过亮，请改选中灰区域。")
    if np.any(high - low > .15 * rgb):
        raise ValueError("取样不均匀，请避开纹理、边缘和反光。")
    linear = rgb ** GAMMA
    luminance = linear @ LUMA
    saturation = values.get("saturation", 1.)
    if saturation < .25:
        raise ValueError("饱和度太低，无法可靠还原灰点，请先恢复饱和度。")
    original = luminance + (linear - luminance) / saturation
    if original.min() <= 0 or original.max() > 2 * original.min():
        raise ValueError("取样颜色过浓，请选择已知的中性灰区域。")
    # Gains precede the output power curve. Preserve the sample's luminance.
    delta = np.log2(luminance / original) / values.get("contrast", 1.)
    result = {k: round(values.get(k, 0.) + float(d), 2) for k, d in zip(_CHANNELS, delta)}
    if any(abs(v) > 2 for v in result.values()):
        raise ValueError("校准超出 RGB 平衡范围，请先检查通道设置。")
    return result


def _sample_frame(window, *, binding_only=False):
    canvas, shown = window.canvas, window.shown_context
    if (window.closing or window.step != 3 or window.tasks.busy or not shown
            or shown["engine"] not in ("flex", "nikon") or not window._shown_frame_matches()
            or window.canvas_stack.currentWidget() is not canvas or not canvas.fit_mode
            or canvas.current is None or canvas.interactive_image is not None
            or (canvas.photo_lens and canvas.photo_lens.active)
            or shown.get("preview_quality", {}).get("approximate") or window.base_display_pending):
        raise ValueError("请在 X5 或 Nikon 适屏精确预览完成后取样。")
    recipe = window.project.recipe()
    mode = RESULT_MODES[shown["engine"]]
    if recipe.get("post_controls", {}).get(mode):
        raise ValueError("请先复位当前引擎的正像后期（含色温、色相），灰点校准后再调色。")
    lease = window.snapshot_store.acquire()
    if lease is None:
        raise ValueError("未找到精确预览，请刷新后重试。")
    try:
        record = lease.current
        if not window._preview_recipe_matches(lease.context) or lease.context.get("preview_quality", {}).get("approximate"):
            raise ValueError("预览已更换，请等待当前照片刷新完成。")
        binding = (shown["photo"], mode, shown["recipe_sha256"], record["sha256"])
        if binding_only:
            return binding
        step = record.get("display_source_step", 1)
        cached = window.display_cache.cached_rgb16(record, source_step=step)
        if cached is None and record.get("transport") == FIT_TRANSPORT and not record.get("detail") and step == 1:
            # Retaining an exact fit can hard-link its file, changing ctime
            # after the first paint. Authenticate the bounded leased frame
            # again instead of weakening identity checks or reopening RAW.
            cached = read_fit_record(record)
        if cached is None or hashlib.sha256(cached[1]).hexdigest() != ICC_SHA256:
            raise ValueError("当前预览没有可用的工作 RGB16 缓存，请刷新后重试。")
        pixels = cached[0]
        if pixels.shape[:2] != (canvas.current.height(), canvas.current.width()):
            raise ValueError("画面尺寸发生变化，请等待预览刷新完成。")
        return pixels, recipe, mode, binding
    finally:
        lease.release()


class _Picker(QWidget):
    def __init__(self, window, binding):
        super().__init__(window.canvas)
        self.owner, self.binding = window, binding
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setGeometry(window.canvas.rect())
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.show()
        self.setFocus()

    def focusOutEvent(self, event):
        self.close()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            self.owner.status_message("已取消灰点校准")
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event):
        self.close()
        w = self.owner
        if event.button() != Qt.MouseButton.LeftButton:
            w.status_message("已取消灰点校准")
            return
        try:
            pixels, recipe, mode, binding = _sample_frame(w)
            if binding != self.binding or self.size() != w.canvas.size():
                raise ValueError("画面已更换，请重新选择灰点。")
            pt = (event.position() - w.canvas.origin) / w.canvas.zoom
            x, y = int(pt.x()), int(pt.y())
            if x < 4 or y < 4:
                raise ValueError("请在画面内部选择灰卡。")
            doc = recipe.setdefault("output_controls", {}).setdefault(mode, {"version": 1, "values": {}})
            values = doc["values"]
            result = neutral_balance(pixels[y-4:y+5, x-4:x+5], values)
            if all(result[k] == values.get(k, 0.) for k in _CHANNELS):
                w.status_message("该区域已为中性灰，保留当前设置。")
                return
            values.update(result)
            commit_color(w.project, recipe, "灰点校准")
            w.sync_tone_controls()
            w.schedule_tone_preview()
            w.status_message("当前引擎已按灰点校准，RGB 平衡（EV） " +
                             " / ".join(f"{result[k]:+.2f}" for k in _CHANNELS) + "，可撤销。")
        except (ValueError, OSError, RuntimeError) as error:
            w.error(error)


def calibrate_scanner_neutral(window):
    """Bind a one-shot picker. Only the click needs the verified working pixels."""
    if window.tasks.busy or window.remind_pending_drawing() or not window.flush_advanced():
        return
    window.end_history_gesture()
    try:
        binding = _sample_frame(window, binding_only=True)
    except (ValueError, OSError, RuntimeError) as error:
        window.error(error)
        return
    window.status_message("请在照片上点击已知中性灰的平坦区域，取样 9 × 9，Esc 或右键取消。")
    return _Picker(window, binding)
