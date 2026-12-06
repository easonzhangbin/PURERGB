"""Carry unclamped negative highlight detail into the positive working space."""

from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from math import log10

import numpy as np

from .measurement_method import uses_native_endpoints


HEADROOM_CONTROL = "exposure.negative_headroom"
HEADROOM_STRENGTH = "exposure.negative_headroom_strength"
PRINT_EXPOSURE_POLICY = "native-print-luminance-v1"
NATIVE_HEADROOM_POLICY = "native-paper-highlight-shoulder-v2"
TONAL_EXPOSURE_POLICY = "native-signed-negative-tonal-ev-v3"
_BLOCK_PIXELS = 2_097_152
_KNEE_FRACTION = 0.35
_SHOULDER_FRACTION = 0.94
_DENSE_RESERVE = 0.18
_TONAL_HIGHLIGHT_KNEE = .50
_TONAL_HIGHLIGHT_CORE = .85


def headroom_selected(recipe):
    values = recipe.get("native_controls", {}).get("values", {})
    return HEADROOM_STRENGTH in values or values.get(HEADROOM_CONTROL) is True


def native_headroom_strength(recipe):
    values = recipe.get("native_controls", {}).get("values", {})
    return values.get(HEADROOM_STRENGTH, float(values.get(HEADROOM_CONTROL) is True))


def metered_headroom(recipe):
    """Retain the global shoulder when the local measurement is stale or redundant."""
    from .metered_highlights import metering_binding
    area = recipe.get("metered_highlight_area")
    if area:
        base = area.get("base_strength", 0.)
        current = recipe.get("measurement_method") in ("zonal", "smart_zonal") and area["binding"] == metering_binding(recipe)
        local = native_headroom_strength(recipe)
        return (area, local) if current and local and base < 1 else (None, base)
    return None, native_headroom_strength(recipe)


def native_headroom_supported(recipe):
    values = recipe.get("native_controls", {}).get("values", {})
    linked = recipe.get("measurement_method") == "zonal" and bool(recipe.get("metered_highlight_area") or recipe.get("zonal_global_headroom"))
    native = uses_native_endpoints(recipe) and not recipe.get("native_spatial_controls") and not recipe.get("density_metering")
    return ((native or linked) and not recipe.get("source_mode")
            and not any(values.get(key) for key in ("exposure.diffusion", "exposure.contrast_mask_strength")))


def native_tonal_supported(recipe):
    """Whether the selected print path can read signed density for a tonal edit."""
    if recipe.get("source_mode") or recipe.get("measurement_method") not in ("negpy", "smart_zonal", "zonal"):
        return False
    spatial = recipe.get("native_spatial_controls") or {}
    values = (recipe.get("native_controls") or {}).get("values", {})
    if (native_local_highlight(recipe) or spatial.get("local_masks")
            or (recipe.get("density_metering") and not spatial)
            or values.get("exposure.diffusion") or values.get("exposure.contrast_mask_strength")):
        return False
    return True


def native_tonal_evs(recipe):
    from .common_positive import TONAL_EV_KEYS

    edit = recipe.get("common_positive_controls") or {}
    evs = tuple(edit.get(key, 0.) for key in TONAL_EV_KEYS)
    return evs if any(evs) and edit.get("enabled", True) and native_tonal_supported(recipe) else None


def native_tonal_receipt(evs):
    return dict(policy=TONAL_EXPOSURE_POLICY, domain="pre-paper-negative-density", ev=list(evs))


def saved_tonal_exposure_current(manifest):
    evs = native_tonal_evs(manifest.get("recipe") or {})
    saved = (manifest.get("results") or {}).get("native", {}).get("native_tonal_exposure") or {}
    return not evs or all(saved.get(k) == v for k, v in native_tonal_receipt(evs).items())


def uses_native_paper_shoulder(recipe):
    return native_headroom_active(recipe) and metered_headroom(recipe)[1] > 0


def saved_native_headroom_current(manifest):
    if not uses_native_paper_shoulder(manifest.get("recipe") or {}):
        return True
    saved = (manifest.get("results") or {}).get("native") or {}
    processing = saved.get("native_headroom_processing") or {}
    return (saved.get("native_headroom_policy") or processing.get("policy")) == NATIVE_HEADROOM_POLICY


def native_headroom_active(recipe):
    return headroom_selected(recipe) and native_headroom_supported(recipe)


def native_local_highlight(recipe):
    if recipe.get("metered_highlight_area") or recipe.get("zonal_global_headroom"):
        return None
    values = recipe.get("native_controls", {}).get("values", {})
    if uses_native_endpoints(recipe) and not recipe.get("source_mode"):
        if HEADROOM_STRENGTH in values or native_headroom_active(recipe):
            return None
    return recipe.get("highlight_controls")


def _shoulder_delta(paper_y, delta, white):
    # At the cap, a unit rise in paper luminance adds at most .45 to the
    # allowed shift. Keep the original density mapping for smaller changes.
    room = np.maximum(paper_y - white * _TONAL_HIGHLIGHT_KNEE, 0)
    room *= room / (room + .025 * white)
    room *= .45
    width = .12 * room
    magnitude = np.abs(delta)
    overlap = np.maximum(width - np.abs(room - magnitude), 0)
    # C1 smooth minimum only in the narrow crossover about the allowed shift.
    cap = np.minimum(room, magnitude) - overlap * overlap / np.maximum(4 * width, np.finfo(np.float32).tiny)
    return np.copysign(cap, delta)


@lru_cache(maxsize=32)
def _tonal_density_offsets(level_data, slope_data, cuts, mid_end, shadow_ev, midtone_ev, highlight_ev):
    """Integrate one calibrated density curve, shared by preview and export."""
    from .tonal_exposure import _smoothstep

    levels = np.frombuffer(level_data, dtype=np.float32).astype(np.float64)
    density_per_ev = np.frombuffer(slope_data, dtype=np.float64)
    # With only the highlight control active, a stationary point below the
    # highlight knee stays there for every substep of the integration.
    first = levels.searchsorted(cuts[2], side="right") if not shadow_ev and not midtone_ev else 0
    shifted = levels[first:].copy()

    def velocity(density):
        ev = shadow_ev
        if shadow_ev != midtone_ev:
            middle = _smoothstep(density, cuts[0], max(cuts[1], cuts[0] + .12))
            ev = ev + (midtone_ev - shadow_ev) * middle
        if midtone_ev:
            mid_fade = _smoothstep(density, mid_end[0], max(mid_end[1], mid_end[0] + .12))
            ev = ev - midtone_ev * mid_fade
        if highlight_ev:
            light = _smoothstep(density, cuts[2], max(cuts[3], cuts[2] + .12))
            ev = ev + highlight_ev * light
        return np.interp(density, levels, density_per_ev) * ev

    for _ in range(32):
        shifted += velocity(shifted + velocity(shifted) / 64) / 32
    offsets = np.zeros(levels.size, dtype=np.float32)
    offsets[first:] = shifted - levels[first:]
    offsets.setflags(write=False)
    return offsets


class NativeHeadroom:
    """Use pre-paper densities for luminance and the original print for chroma."""

    def __init__(self, strength=1.0, *, base_strength=0., tonal_evs=None):
        self.strength = strength
        self.base_strength = base_strength
        self.tonal_evs = tuple(tonal_evs) if tonal_evs and any(tonal_evs) else None
        self.tonal_curve = None
        self.base_tonal_offsets = None
        self.shoulder = None
        self.receipt = None

    def _calibrate(self, context, processor_fn):
        from negpy.features.exposure.logic import channel_density_ranges, normalized_neutral_axis
        from .positive_float import LUMA

        bounds = context.metrics["final_bounds"]
        ranges = np.asarray(channel_density_ranges(bounds), dtype=np.float32)
        references = context.metrics.get("neutral_axis_refs")
        neutral = normalized_neutral_axis(bounds, references) if references is not None else None
        anchor = np.asarray(neutral[0] if neutral is not None else (0.5, 0.5, 0.5), dtype=np.float32)
        radius = max(float(ranges.max()), 0.25) * 2 + 1.5
        levels = np.linspace(-radius, radius, 4097, dtype=np.float32)
        probe = np.ascontiguousarray((anchor - levels[:, None] / ranges)[None])
        response = processor_fn(probe, replace(context, metrics=context.metrics.copy()))[0]
        luma = np.asarray(LUMA, dtype=np.float32)
        peak = np.maximum.accumulate(response @ luma)
        white = float(peak[-1])
        knee_y, shoulder_y = white * _KNEE_FRACTION, white * _SHOULDER_FRACTION
        knee = float(np.interp(knee_y, peak, levels))
        limit = float(np.interp(white * .98, peak, levels)) + _DENSE_RESERVE
        width = limit - knee
        if not np.isfinite((white, knee, width)).all() or white <= 0 or width <= 0:
            raise ValueError("当前相纸设置无法建立负片高光映射")
        weights = ranges * luma
        self.shoulder = (luma, weights, float(anchor @ weights), knee, knee_y, shoulder_y,
                         (shoulder_y - knee_y) / width, white)
        self.receipt = dict(
            policy=NATIVE_HEADROOM_POLICY,
            strength=self.strength,
            luminance_source="signed, calibrated density before the NegPy paper curve",
            chroma_source="original NegPy print RGB ratios",
            output_domain="working-linear SDR before Lab, OETF and integer quantization",
            knee_density=knee,
            shoulder_span_density=width,
            extra_dense_range=_DENSE_RESERVE,
            paper_peak_linear=white,
            paper_knee_linear=knee_y,
            protected_paper_fraction=_TONAL_HIGHLIGHT_KNEE,
            display_shoulder_linear=shoulder_y,
        )
        if self.base_strength:
            self.receipt.update(base_strength=self.base_strength,
                                maximum_strength=self.base_strength + (1 - self.base_strength) * self.strength)

        if self.tonal_evs:
            self._calibrate_tones(levels, peak, ranges)

    def _calibrate_tones(self, levels, peak, ranges):
        # Locate three overlapping tone bands on this particular paper's
        # neutral wedge. The independent coordinate remains signed negative
        # density, including all values above measured white.
        cuts = np.interp(peak[-1] * np.array([.035, .135, _TONAL_HIGHLIGHT_KNEE, _TONAL_HIGHLIGHT_CORE]), peak, levels)
        # The middle control retains its calibrated roll-off when the highlight control is off.
        mid_end = np.interp(peak[-1] * np.array([.235, .58]), peak, levels)
        paper_ev = np.log2(np.maximum(peak, peak[-1] * 1e-7))
        slope = (np.interp(levels + .05, levels, paper_ev)
                 - np.interp(levels - .05, levels, paper_ev)) / .10
        density_per_ev = 1 / np.maximum(slope, 1 / log10(2.))
        shadow_ev, midtone_ev, highlight_ev = self.tonal_evs

        # Identical wedge inputs produce the same mapping in the draft, tile
        # and full render. The zero-highlight reference also survives a drag.
        wedge = (levels.tobytes(), density_per_ev.tobytes(), tuple(cuts), tuple(mid_end))
        base = (_tonal_density_offsets(*wedge, shadow_ev, midtone_ev, 0.)
                if shadow_ev or midtone_ev else np.zeros_like(levels))
        offsets = _tonal_density_offsets(*wedge, *self.tonal_evs) if highlight_ev else base
        self.base_tonal_offsets = base
        self.tonal_curve = levels, offsets, 1/ranges, cuts
        self.receipt["tonal_exposure"] = dict(
            **native_tonal_receipt(self.tonal_evs),
            density_transitions=cuts.tolist(), maximum_density_per_stop=log10(2.),
            calibration="local neutral-paper log2 luminance slope across 0.10 D",
            scope="signed negative density and current print luminance above its protected middle",
            protected_paper_fraction=_TONAL_HIGHLIGHT_KNEE,
            color="unshifted linear print RGB ratios, original print black remains black",
        )

    def _tonal_print(self, image, context, processor_fn, mask):
        from .tonal_exposure import _smoothstep

        levels, offsets, inverse_ranges, cuts = self.tonal_curve
        luma, weights, anchor, *_, white = self.shoulder
        density = anchor - np.einsum("...c,c->...", image, weights)
        shadow_ev, midtone_ev, highlight_ev = self.tonal_evs
        original = processor_fn(image, context)
        metrics = replace(context, metrics=context.metrics.copy())
        # The reference is the actual print with the same shadow/mid, global
        # preservation, local selection and print EV. Its midtones are fixed.
        base_offset = np.interp(density, levels, self.base_tonal_offsets).astype(np.float32) if shadow_ev or midtone_ev else None
        if base_offset is not None and base_offset.any():
            base_input = np.ascontiguousarray(image - base_offset[..., None] * inverse_ranges)
            base = (self._map(base_input, metrics, processor_fn, mask) if self.strength
                    else processor_fn(base_input, metrics))
            base = _print_luminance_at_baseline_color(original, base, gain_ceiling=2 ** max(0., shadow_ev, midtone_ev))
        else:
            base = self._map(image, metrics, processor_fn, mask, native=original) if self.strength else original
        if not highlight_ev:
            return base

        paper_y = np.einsum("...c,c->...", base, luma)
        pivot = white * _TONAL_HIGHLIGHT_KNEE
        offset = np.interp(density, levels, offsets).astype(np.float32)
        base_delta = 0. if base_offset is None else base_offset
        active = (paper_y > pivot) & ((offset != base_delta) | ((highlight_ev < 0) & (density > cuts[2])))
        if not active.any():
            return base

        # These supported SDK print operations are pointwise. Pack just the
        # active pixels, retaining all metering in the original frame context.
        shifted = np.ascontiguousarray((image[active] - offset[active, None] * inverse_ranges)[None])
        local = None if mask is None else mask[active][None]
        reserve = 0.
        if highlight_ev < 0:
            reserve = (1 - 2**highlight_ev) * _smoothstep(density[active], cuts[2], max(cuts[3], cuts[2] + .12))[None]
        if self.strength or highlight_ev < 0:
            adjusted = self._map(shifted, metrics, processor_fn, local, reserve=reserve)
        else:
            adjusted = processor_fn(shifted, metrics)
        altered = _print_luminance_at_baseline_color(original[active], adjusted[0],
                                                     gain_ceiling=2 ** max(0., *self.tonal_evs))
        reference_y = paper_y[active]
        delta = np.einsum("...c,c->...", altered, luma) - reference_y
        delta = _shoulder_delta(reference_y, delta, white)
        result = base.copy()
        result[active] *= (1 + delta / reference_y)[:, None]
        return result

    def _map(self, image, context, processor_fn, mask=None, *, reserve=0., native=None):
        if mask is not None and not self.tonal_evs and not self.base_strength and not mask.any():
            return processor_fn(image, context)
        luma, weights, anchor, knee, knee_y, shoulder_y, slope, white = self.shoulder
        # Density still has the variations that the stock's print response
        # will compress. The terminal rational shoulder has unit derivative
        # at onset, then converges to the measured paper white.
        density = anchor - np.einsum("...c,c->...", image, weights)
        guide = knee_y + slope * np.maximum(density - knee, 0)
        roll = np.maximum(guide - shoulder_y, 0)
        limit = white - shoulder_y
        target = np.minimum(guide, shoulder_y) + limit * (roll / (limit + roll))
        if native is None:
            native = processor_fn(image, context)
        native_y = np.einsum("...c,c->...", native, luma)
        delta = np.maximum(native_y - target, 0)
        # A smooth minimum is increasing in both luminances and retains the
        # existing output below the target. A common RGB gain keeps its hue.
        reduction = _shoulder_delta(native_y, delta * (delta / (white * .015 + delta)), white)
        if mask is None:
            weight = self.strength
        else:
            # Share one shoulder. A local edit can use only the amount of
            # highlight compression remaining after the global print adjustment.
            weight = mask.astype(np.float32) / 255
            weight *= (1 - self.base_strength) * self.strength
            weight += self.base_strength
        if self.tonal_evs and self.tonal_evs[2] < 0:
            weight = weight + (1 - weight) * reserve
        reduction *= weight
        rolled_y = native_y - reduction
        gain = np.ones_like(native_y)
        np.divide(rolled_y, native_y, out=gain, where=native_y > 0)
        return np.ascontiguousarray(native * gain[..., None])

    def render(self, image, context, processor_fn, mask=None):
        if mask is not None and mask.shape != image.shape[:2]:
            raise ValueError("高光作用区与负片采样网格不匹配")
        if self.strength == 0 and not self.tonal_evs:
            self.receipt = dict(policy=NATIVE_HEADROOM_POLICY, strength=0.0, identity=True)
            return processor_fn(image, context)
        if self.shoulder is None:
            self._calibrate(context, processor_fn)
        rows = max(1, _BLOCK_PIXELS // image.shape[1])
        render_block = self._tonal_print if self.tonal_evs else self._map
        if rows >= len(image):
            return render_block(image, context, processor_fn, mask)
        from .live_worker import preview_checkpoint

        checkpoint = preview_checkpoint()
        result = np.empty_like(image)
        for start in range(0, len(image), rows):
            checkpoint()
            block = image[start:start + rows]
            block_mask = None if mask is None else mask[start:start + len(block)]
            result[start:start + rows] = render_block(block, context, processor_fn, block_mask)
        return result


def print_exposure_receipt(ev):
    return {"policy": PRINT_EXPOSURE_POLICY, "ev": ev}


def _print_luminance_at_baseline_color(original, exposed, *, gain_ceiling=None):
    from .positive_float import LUMA

    luma = LUMA.astype(np.float32)
    target = np.einsum("...c,c->...", exposed, luma)
    baseline = np.einsum("...c,c->...", original, luma)
    peak = np.max(original, axis=-1)
    gain = np.zeros_like(baseline)
    np.divide(np.minimum(target, baseline / np.maximum(peak, 1e-10)), baseline,
              out=gain, where=baseline > 0)
    if gain_ceiling is not None:
        # Chromatic prints can have a steeper local slope than their neutral
        # calibration. Limit the actual common RGB gain smoothly at the
        # requested brightening. The last 5% of the gain range is a shoulder.
        cap = gain_ceiling - 1
        if cap > 0:
            room = .05 * cap
            excess = np.maximum(gain - (1 + cap - room), 0)
            gain -= excess * (excess / (room + excess))
        else:
            np.minimum(gain, 1., out=gain)
    result = original * gain[..., None]
    if gain_ceiling is None:
        np.copyto(result, target[..., None], where=(baseline <= 0)[..., None])
    return result


class NativePrintExposure:
    """Take exposed paper luminance and retain the unshifted linear RGB ratios."""

    def __init__(self, config, ev, *, strength=0.0, base_strength=0., tonal_evs=None):
        from negpy.features.exposure.logic import density_to_cmy

        self.ev = ev
        self.headroom = NativeHeadroom(strength, base_strength=base_strength, tonal_evs=tonal_evs)
        offset = density_to_cmy(-ev * log10(2.0))
        filters = config.exposure
        self.shifted = replace(config, exposure=replace(
            filters, wb_cyan=filters.wb_cyan + offset, wb_magenta=filters.wb_magenta + offset,
            wb_yellow=filters.wb_yellow + offset,
        ))

    @property
    def receipt(self):
        return self.headroom.receipt

    def _shifted_print(self, image, context):
        from negpy.features.process.fade import render_white_space, with_fade_white
        from negpy.features.process.hue import apply_hue_trim
        from negpy.services.rendering.engine import exposure_processor

        config = self.shifted
        measured = replace(config, process=with_fade_white(config.process, context.metrics.get("fade_white")))
        white = render_white_space(config.process, context.process_mode, context.cam_xyz, context.camera_wb)
        return apply_hue_trim(exposure_processor(measured, white).process(image, context), config.process.hue_trim)

    def _block(self, image, context, processor_fn, mask):
        original = processor_fn(image, context)
        exposed = self.headroom.render(image, replace(context, metrics=context.metrics.copy()), self._shifted_print, mask)
        return _print_luminance_at_baseline_color(original, exposed)

    def render(self, image, context, processor_fn, mask=None):
        if not self.ev:
            return self.headroom.render(image, context, processor_fn, mask)
        # SDK spatial inputs are defined on the original exposure raster.
        rows = max(1, _BLOCK_PIXELS // image.shape[1])
        if (rows >= len(image) or self.shifted.local.masks
                or context.metrics.get("contrast_mask_plane") is not None
                or context.metrics.get("diffusion_plane") is not None):
            return self._block(image, context, processor_fn, mask)
        from .live_worker import preview_checkpoint

        check = preview_checkpoint()
        result = np.empty_like(image)
        for start in range(0, len(image), rows):
            check()
            block_mask = None if mask is None else mask[start:start + rows]
            result[start:start + rows] = self._block(image[start:start + rows], context, processor_fn, block_mask)
        return result


@contextmanager
def native_headroom_engine(processor, *, strength=1.0, print_ev=0.0, area=None, proxy_shape=None, tonal_evs=None):
    """Install the same CPU print-stage adapter used by sampled previews."""
    from negpy.services.rendering.engine import DarkroomEngine

    class HeadroomEngine(DarkroomEngine):
        mapping = None

        @property
        def receipt(self):
            return self.mapping.receipt if self.mapping is not None else None

        def process(self, img, settings, source_hash, context=None):
            base = area.get("base_strength", 0.) if area else 0.
            self.mapping = (NativePrintExposure(settings, print_ev, strength=strength, base_strength=base, tonal_evs=tonal_evs)
                            if print_ev else NativeHeadroom(strength, base_strength=base, tonal_evs=tonal_evs))
            return super().process(img, settings, source_hash, context)

        def _run_stage(self, img, config, cache_field, processor_fn, context, pipeline_changed):
            if cache_field == "exposure":
                print_pixels = processor_fn

                def render_print(pixels, ctx):
                    from .metered_highlights import scope_weights
                    mask = scope_weights(area, area["source_shape"] if proxy_shape is not None else pixels.shape,
                                         proxy_shape=proxy_shape) if area and strength else None
                    return self.mapping.render(pixels, ctx, print_pixels, mask)

                processor_fn = render_print
            return super()._run_stage(img, config, cache_field, processor_fn, context, pipeline_changed)

    previous = processor.engine_cpu
    engine = HeadroomEngine()
    processor.engine_cpu = engine
    try:
        yield engine
    finally:
        processor.engine_cpu = previous
