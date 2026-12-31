"""Display samples from NegPy measurement and color conversion."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
from negpy.kernel.caching.logic import calculate_config_hash
from negpy.services.rendering.engine import DarkroomEngine

from .diagnostics import event, span
from .measurement_method import smart_support_requested, uses_native_endpoints
from .professional_controls import auto_sharpen_enabled


_METER_PROXY_MAX_EDGE = 768
_HIGHLIGHT_DRAG_MAX_EDGE = 704
_HIGHLIGHT_PAIR_DRAG_PIXELS = 256 * 224


def _tone_feedback_edge(edge, shape, size, roi, print_ev):
    # A print exposure needs two paper renders. Limit work only on the
    # transient frame. Keep narrow crops and small measuring boxes legible.
    limit = 352 if print_ev else 480
    step = (max(shape[:2]) + limit - 1) // limit
    if min(size) < 160 * step or min(roi[2] - roi[0], roi[3] - roi[1]) < 16 * step:
        return edge
    return min(edge, limit)


def _highlight_pair_step(size, fit_step, edge):
    """Bound both new prints by pixel count, keeping wide strips legible."""
    width, height = size
    limit = min(edge, _HIGHLIGHT_DRAG_MAX_EDGE)
    factor = (max(size) + limit * fit_step - 1) // (limit * fit_step)
    stride = fit_step * factor
    while len(range(0, width, stride)) * len(range(0, height, stride)) > _HIGHLIGHT_PAIR_DRAG_PIXELS:
        stride += 1
    return stride


class _BaseMismatch(Exception):
    """The SDK requested a different normalization than the retained grid."""


class _SampleForDisplay(DarkroomEngine):
    """Keep full support through the last source-dependent stage."""

    def __init__(self, rectangle, step, stage, preview_cache, *, process=None, finer_key=None,
                 companion_grid=None, point_print_lab=None, headroom=None, retained_grid=None, metered_area=None):
        super().__init__()
        self.rectangle = rectangle
        self.step = step
        self.stage = stage
        self.preview_cache = preview_cache
        self.sampled = False
        self.bounds = None
        self.base_cache_hit = False
        self.base_sample_key = None
        self.fit_base = None
        self.meter_process = process
        self.finer_key = finer_key
        self.companion_grid = companion_grid
        self.companion = None
        self.retained_grid = retained_grid
        self.point_print_lab = point_print_lab
        self.lab_schedule = None
        self.print_tile = None
        self.normalize_tile = False
        self.headroom = headroom
        self.metered_area = metered_area

    def _normalize_source(self, img, context):
        import negpy_core
        from negpy.features.exposure.normalization import (
            effective_crosstalk_matrix, normalize_log_image, unmix_log_image,
        )

        logs = negpy_core.log_density_open(np.ascontiguousarray(img))
        unmix = effective_crosstalk_matrix(self.meter_process, context.process_mode)
        return normalize_log_image(unmix_log_image(logs, unmix), context.metrics["final_bounds"])

    def _reuse_meter(self, img, context, entry):
        metrics, context.active_roi = entry
        context.metrics.update(deepcopy(metrics))
        if self.lab_schedule is not None:
            # Keep authenticated source pixels until the tile has passed both
            # point stages. No intermediate full normalized raster is needed.
            self.normalize_tile = True
            return img
        if self.stage == "base":
            x0, y0, x1, y1 = self.rectangle
            img = img[y0:y1:self.step, x0:x1:self.step]
        return self._normalize_source(img, context)

    def _grids(self):
        grids = ((self.rectangle, self.step),)
        return grids if self.companion_grid is None else grids + (self.companion_grid,)

    def _run_stage(self, img, config, cache_field, processor_fn, context, pipeline_changed):
        from .live_worker import preview_checkpoint

        args = img, config, cache_field, processor_fn, context, pipeline_changed
        key = None
        meter = None
        if cache_field == "base":
            if self.fit_base is not None:
                base = self.fit_base
                if (self.stage != "base" or context.cache_stages or img is not base.grid
                        or base.key[1:] != (calculate_config_hash(config), tuple(self.rectangle), self.step)):
                    raise _BaseMismatch
                preview_checkpoint()()
                context.metrics.update(deepcopy(base.metrics))
                context.active_roi = base.roi
                self.bounds = context.metrics["final_bounds"]
                self.base_sample_key = base.key
                self.sampled = self.base_cache_hit = True
                return base.grid, True
            cert = self.preview_cache.certificate
            identity = cert.sha256, calculate_config_hash(config)
            if self.stage == "base" and not context.cache_stages:
                # Use the SDK's normalization key. It includes meter settings
                # and target revisions while excluding independent print edits.
                key = (*identity, tuple(self.rectangle), self.step)
                self.base_sample_key = key
                entry = self.preview_cache.original_base_samples.get(key)
                if entry is None and self.finer_key is not None and self.finer_key[:2] == key[:2]:
                    fine = self.preview_cache.original_base_samples.get(self.finer_key)
                    if fine is not None:
                        grid, metrics, roi = fine
                        fx, fy, _, _ = self.finer_key[-2]
                        fine_step = self.finer_key[-1]
                        x, y, _, _ = self.rectangle
                        stride = self.step // fine_step
                        preview_checkpoint()()
                        self.preview_cache.original_base_samples.move_to_end(self.finer_key)
                        sample = self.preview_cache.remember_original_base(
                            key, grid[(y - fy) // fine_step::stride, (x - fx) // fine_step::stride], metrics, roi)
                        entry = sample, metrics, roi
                if entry is not None:
                    preview_checkpoint()()
                    sample, metrics, context.active_roi = entry
                    context.metrics.update(deepcopy(metrics))
                    self.bounds = context.metrics["final_bounds"]
                    self.preview_cache.original_base_samples.move_to_end(key)
                    self.sampled = self.base_cache_hit = True
                    return sample, True
            # Only the untouched, authenticated source with identity geometry
            # can replay the SDK's pixel-local conversion on another output grid.
            meters = self.preview_cache.original_meter_values
            replay = self.meter_process is not None and not context.cache_stages and img is cert.source
            if replay and self.point_print_lab is not None:
                from .native_lab_scheduling import (
                    grid_intersection, schedule_lab_grids, schedule_remaining_grid, shared_tile_capacity,
                )

                grids = self._grids()
                self.lab_schedule = schedule_lab_grids(img.shape, self.point_print_lab, context, grids)
                if self.retained_grid is not None:
                    partial = schedule_remaining_grid(img.shape, self.point_print_lab, context,
                                                      grids[0], self.retained_grid)
                    if partial is not None:
                        self.lab_schedule = partial
                        self.companion_grid = None
                elif self.companion_grid is not None:
                    # Flex only needs the metering ROI. Harvest a second grid
                    # for Nikon when its source pixels are already being read.
                    capacity = shared_tile_capacity()
                    primary = schedule_lab_grids(img.shape, self.point_print_lab, context, grids[:1], tile_pixels=capacity)
                    if primary is not None and (
                        self.lab_schedule is None or primary.scheduled_pixels < self.lab_schedule.scheduled_pixels
                    ):
                        self.companion_grid = grid_intersection(grids[1], self.rectangle)
                        self.lab_schedule = replace(primary, grids=self._grids())
                        # When Flex already covers much of a row, working across the
                        # full display row now also avoids two narrow vertical passes.
                        (x, _, r, _), _ = grids[1]
                        x0, y0, x1, y1 = self.rectangle
                        if x1 - x0 >= (r - x) * .55:
                            strip = grid_intersection(grids[1], (x, y0, r, y1))
                            if strip is not None:
                                wider = schedule_lab_grids(img.shape, self.point_print_lab, context,
                                                           (grids[0], strip), tile_pixels=capacity)
                                if wider is not None:
                                    self.companion_grid, self.lab_schedule = strip, wider
            meter = meters.get(identity) if replay else None
            # Look up a prior photo only here, after the cold-drag proxy choice
            # and preparation of this photo's authenticated, full-size source.
            history = getattr(self.preview_cache.owner, "native_meters", None) if replay else None
            if meter is None and history is not None:
                preview_checkpoint()()
                meter = history.lookup(self.preview_cache, identity)
            if meter is None:
                before = context.metrics.copy() if replay else None
                with span("native_preview_full_grid_measure", source_shape=list(img.shape)):
                    result, changed = super()._run_stage(*args)
                # Inspection-only raster. The print stages need the scalar
                # measurements and receive normalized pixels as their input.
                context.metrics.pop("normalized_log", None)
                if before is not None:
                    base_metrics = {name: value for name, value in context.metrics.items()
                                    if name not in before or before[name] is not value}
                    meters[identity] = deepcopy(base_metrics), context.active_roi
                    if history is not None:
                        history.stage(self.preview_cache, identity, meters[identity])
            else:
                cert.validate(img)
                with span("native_preview_replay_meter", sample_grid=self.stage == "base",
                          deferred_normalize=self.lab_schedule is not None):
                    result = self._reuse_meter(img, context, meter)
                changed = self.base_cache_hit = True
                meters[identity] = meter
                meters.move_to_end(identity)
            while len(meters) > 8:
                meters.popitem(last=False)
            self.bounds = context.metrics["final_bounds"]
        elif cache_field == "exposure":
            if self.headroom is None:
                render_print = processor_fn
            else:
                def render_print(pixels, ctx, *, origin=None):
                    mask = None
                    if self.metered_area is not None:
                        from .metered_highlights import scope_weights
                        full = self.preview_cache.certificate.source.shape
                        if origin is not None:
                            x, y = origin
                            rect = (x, y, x + pixels.shape[1], y + pixels.shape[0])
                            mask = scope_weights(self.metered_area, full, rect)
                        elif self.stage == "base":
                            mask = scope_weights(self.metered_area, full, self.rectangle, self.step)
                        else:
                            mask = scope_weights(self.metered_area, full)
                    return self.headroom.render(pixels, ctx, processor_fn, mask)

            if self.lab_schedule is not None:
                # This path admits only pointwise print with no intervening
                # CLAHE, so keep the input and run the original print callback
                # immediately before Lab on each haloed tile.
                self.print_tile = render_print
                return img, True
            with span("native_preview_grid_print", source_shape=list(img.shape)):
                return super()._run_stage(img, config, cache_field, render_print, context, pipeline_changed)
        elif cache_field == self.stage:
            from .native_lab_scheduling import sample_lab_grids

            check = preview_checkpoint()
            if not self.sampled:
                if self.print_tile is None:
                    samples = sample_lab_grids(img, config, processor_fn, context, self._grids(), check=check)
                else:
                    def print_and_lab(tile, ctx, origin):
                        if self.normalize_tile:
                            tile = self._normalize_source(tile, ctx)
                            check()
                        printed = self.print_tile(tile, ctx, origin=origin) if self.headroom else self.print_tile(tile, ctx)
                        check()
                        return processor_fn(printed, ctx)

                    samples = self.lab_schedule.render(img, print_and_lab, context, check=check, fused=True)
                if samples is not None:
                    check()
                    self.sampled = True
                    if self.companion_grid is not None:
                        self.companion = samples[1]
                    return samples[0], True
            with span("native_preview_full_grid_lab"):
                result, changed = super()._run_stage(*args)
        else:
            return super()._run_stage(*args)
        preview_checkpoint()()
        if cache_field != self.stage:
            return result, changed
        if context.cache_stages or self.sampled:
            raise ValueError("原生测量预览需要独立的完整来源统计")
        if self.companion_grid is not None:
            (a, b, c, d), stride = self.companion_grid
            self.companion = np.array(result[b:d:stride, a:c:stride], order="C", copy=True)
        x0, y0, x1, y1 = self.rectangle
        visible = result if cache_field == "base" and meter is not None else result[y0:y1:self.step, x0:x1:self.step]
        sample = (
            self.preview_cache.remember_original_base(key, visible, context.metrics, context.active_roi)
            if key is not None
            else np.array(visible, order="C", copy=True)
        )
        self.sampled = True
        return sample, changed


def _render_sample(cache, config, export, rectangle, step, stage, *, finer_key=None,
                   companion_grid=None, retained_grid=None, headroom=None, print_ev=0.0, metered_area=None, tonal_evs=None,
                   fit_base=None):
    """Keep the display grid in the original SDK working transfer function."""
    from negpy.features.geometry.models import GeometryConfig

    from .density_preview_v44 import point_c41_supported
    from .native_print_metrics import collect_print_values

    process = config.process if config.geometry == GeometryConfig() else None
    point_print_lab = None
    if stage == "lab":
        point_lab = replace(config.lab, chroma_denoise=0, sharpen=0, glow_amount=0, halation_strength=0)
        if point_c41_supported(replace(config, lab=point_lab)):
            point_print_lab = config.lab
    headroom_renderer = None
    base_strength = metered_area.get("base_strength", 0.) if metered_area else 0.
    if print_ev:
        from .native_headroom import NativePrintExposure

        headroom_renderer = NativePrintExposure(config, print_ev, strength=headroom or 0, base_strength=base_strength, tonal_evs=tonal_evs)
    elif headroom is not None or tonal_evs:
        from .native_headroom import NativeHeadroom

        headroom_renderer = NativeHeadroom(headroom or 0., base_strength=base_strength, tonal_evs=tonal_evs)
    engine = _SampleForDisplay(rectangle, step, stage, cache, process=process,
                              finer_key=finer_key, companion_grid=companion_grid,
                              point_print_lab=point_print_lab, headroom=headroom_renderer, retained_grid=retained_grid, metered_area=metered_area)
    if fit_base is None:
        processor = cache.session.processor
        path = cache.owner.records[0]["path"]
        loaded, _, _ = processor._load_source_f32(path, config)
        cache.certificate.validate(loaded)
        original_engine = processor.engine_cpu
        processor.engine_cpu = engine
        try:
            with span("native_preview_screen_render", step=step), collect_print_values(processor):
                image, target = processor.render_export(path, config, export, cache.source_key, prefer_gpu=False)
        finally:
            processor.engine_cpu = original_engine
        native_print = processor.pure_native_print
    else:
        # Only the borderless original layout with no output resizing is
        # eligible. Use the full source scale, even on the reduced Fit grid.
        from negpy.domain.interfaces import PipelineContext
        from negpy.kernel.system.config import render_scale_factor
        from .native_print_metrics import native_print_values

        shape = cache.owner.manifest["source_shape"]
        context = PipelineContext(
            original_size=tuple(shape[:2]), scale_factor=render_scale_factor(shape),
            process_mode=config.process.process_mode, wants_uv_grid=False, cache_stages=False,
            cam_xyz=fit_base.camera[0], camera_wb=fit_base.camera[1],
        )
        engine.fit_base = fit_base
        with span("native_preview_fit_reprint", step=step):
            image = engine.process(fit_base.grid, replace(config, export=export), fit_base.key[0], context)
        target = export.export_color_space
        native_print = native_print_values(config, context.metrics)
    if image is None:
        raise RuntimeError(target)
    x0, y0, x1, y1 = rectangle
    expected = ((y1 - y0 + step - 1) // step, (x1 - x0 + step - 1) // step, 3)
    if not engine.sampled or image.shape != expected:
        raise ValueError("原生测量预览没有保留约定的源像素网格")
    image.setflags(write=False)
    sample = dict(encoded=image, target=target, bounds=dict(log_dense=list(engine.bounds.floors),
                  log_thin=list(engine.bounds.ceils)), native_print=native_print,
                  export=export, base_cache_hit=engine.base_cache_hit,
                  base_sample_key=engine.base_sample_key, tone_backend="cpu")
    if headroom_renderer is not None:
        sample["native_headroom"] = headroom_renderer.receipt
    if engine.companion is not None:
        from negpy.kernel.image.logic import working_oetf_encode

        # The alternate-engine caller proves the only active step after
        # Lab is the original working-space transfer function.
        (a, b, c, d), stride = engine.companion_grid
        expected = len(range(b, d, stride)), len(range(a, c, stride)), 3
        if engine.companion.shape != expected:
            raise ValueError("原生相邻引擎预览没有保留约定的源像素网格")
        if tuple(companion_grid[0]) != tuple(engine.companion_grid[0]):
            engine.companion.setflags(write=False)
            sample["companion"] = {"retained_grid": (engine.companion_grid, engine.companion)}
        else:
            encoded = working_oetf_encode(engine.companion)
            encoded.setflags(write=False)
            sample["companion"] = {**sample, "encoded": encoded, "base_cache_hit": True}
    return sample


def _encode_sample(processor, image, export, target):
    from negpy.domain.models import ColorSpace, ExportFormat
    from negpy.infrastructure.display.color_spaces import ColorSpaceRegistry, WORKING_COLOR_SPACE

    with span("native_preview_screen_encode"):
        if (export.export_fmt == ExportFormat.TIFF and export.export_bit_depth == 16
                and not export.icc_input_path and not export.icc_output_path
                and target != ColorSpace.GREYSCALE.value
                and ColorSpaceRegistry.get_icc_path(target) is not None):
            # Reuse the exact NegPy quantizer and ICC conversion. The display
            # needs their result without building and immediately unpacking a TIFF.
            pixels, icc = processor._export_pixels(image, 16, False, WORKING_COLOR_SPACE,
                                                   target, None, None)
            if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[2] != 3 or not icc:
                raise ValueError("NegPy 预览未生成带 ICC 的 RGB16 像素")
        else:
            from .cli import inspect_tiff

            payload, status = processor.encode_export(image, export, target)
            if payload is None:
                raise RuntimeError(status)
            pixels, icc = inspect_tiff(payload)
    pixels.setflags(write=False)
    return pixels, icc


def _meter_identity(cache, config):
    from negpy.features.exposure.models import TARGETS_REVISION

    return (cache.certificate.sha256, config.process, config.geometry,
            config.exposure.cast_removal_strength > 0.0, TARGETS_REVISION)


def _meter_drag_changes_process(cache, config):
    from .native_metering_controls import PROCESS_DEFAULTS

    baseline = (cache.original_screen_base[0][1] if cache.original_screen_base is not None
                else cache.pristine_config.process)
    names = (key.removeprefix("process.") for key in PROCESS_DEFAULTS)
    return any(getattr(config.process, name) != getattr(baseline, name) for name in names)


def _render_meter_drag(owner, request, recipe, cache, config, rectangle, size, edge,
                       *, capture=None, headroom=None, print_ev=0., base_only=False, area=None, tonal_evs=None):
    """Run the NegPy meter on a bounded area-resampled source during a meter drag."""
    import negpy_core
    from negpy.domain.interfaces import PipelineContext
    from negpy.kernel.system.config import render_scale_factor

    from .live_worker import preview_checkpoint
    from .measurement_method import original_config
    from .native import native_export_settings
    from .output_orientation import orient_codes

    checkpoint = preview_checkpoint()
    if capture is None:
        source = cache.certificate.source
        digest = cache.certificate.validate()
        height, width = source.shape[:2]
        processor = cache.session.processor
        cam_xyz, camera_wb = processor._cam_xyz_by_path.get(owner.records[0]["path"], (None, None))
    else:
        from negpy.services.rendering.image_processor import ImageProcessor

        source, digest = capture.pixels, capture.digest
        height, width = owner.manifest["source_shape"][:2]
        if capture.encoder is None:
            capture.encoder = ImageProcessor(use_gpu=False)
        processor = capture.encoder
        cam_xyz, camera_wb = capture.camera
    step = (max(height, width) + edge - 1) // edge
    proxy_height, proxy_width = ((dimension + step - 1) // step for dimension in (height, width))

    def mapped(box):
        return [round(value * proxy / full) for value, proxy, full in
                zip(box, (proxy_width, proxy_height) * 2, (width, height) * 2, strict=True)]

    roi = mapped(recipe["roi"])
    x0, y0, x1, y1 = mapped(rectangle)
    if min(roi[2] - roi[0], roi[3] - roi[1]) < 8 or min(x1 - x0, y1 - y0) < 1:
        # Preserve separately drawn small analysis regions on the ordinary route.
        return None

    checkpoint()
    retained = cache.native_meter_proxy
    if source.shape[:2] == (proxy_height, proxy_width):
        proxy = source
        cache.native_meter_proxy = (digest, step, proxy)
    elif retained is None or retained[:2] != (digest, step):
        with span("native_meter_proxy_source", source_shape=list(source.shape), sample_step=step):
            proxy = negpy_core.resize_area(source, (proxy_width, proxy_height))
            proxy = np.frombuffer(proxy.tobytes(), dtype=np.float32).reshape(proxy_height, proxy_width, 3)
        checkpoint()
        cache.native_meter_proxy = (digest, step, proxy)
    else:
        proxy = retained[2]

    export = native_export_settings(config)
    proxy_config = original_config(replace(config, export=export), roi, proxy.shape)
    from negpy.features.exposure.models import TARGETS_REVISION

    base_key = (calculate_config_hash(proxy_config), tuple(rectangle), step, headroom,
                print_ev, area, tonal_evs, TARGETS_REVISION) if capture else None
    if capture is not None and capture.base_key == base_key and capture.base is not None:
        pixels, icc = capture.base
    else:
        context = PipelineContext(
            original_size=proxy.shape[:2], scale_factor=render_scale_factor(proxy.shape),
            process_mode=config.process.process_mode, wants_uv_grid=False, cache_stages=False,
            cam_xyz=cam_xyz, camera_wb=camera_wb,
        )
        with span("native_meter_proxy_render", source_shape=list(proxy.shape)):
            if headroom is not None or print_ev or tonal_evs:
                from .native_headroom import native_headroom_engine

                with native_headroom_engine(processor, strength=headroom or 0., print_ev=print_ev,
                                            area=area, proxy_shape=proxy.shape, tonal_evs=tonal_evs) as engine:
                    image = engine.process(proxy, proxy_config, digest, context)
            else:
                image = DarkroomEngine().process(proxy, proxy_config, digest, context)
        checkpoint()
        if image.shape != proxy.shape:
            raise ValueError("NegPy 拖动预览的源像素网格发生变化")
        pixels, icc = _encode_sample(processor, image[y0:y1, x0:x1], export, export.export_color_space)
        if capture is not None:
            capture.base_key, capture.base = base_key, (pixels, icc)
    if base_only:
        return True
    pixels = orient_codes(pixels, recipe.get("output_orientation"))
    current = owner._finish(pixels, recipe, "native", fit=True)
    current = np.frombuffer(current.tobytes(), dtype=np.uint16).reshape(current.shape)

    if capture is None:
        cache.certificate.validate()
    owner._validate(request)
    owner.output_size, owner.sample_step, owner.viewport_result = size, step, None
    owner.reference_label, owner.metering_receipt = "", {}
    owner.preview_quality = dict(
        mode="native-original-meter-proxy", approximate=True, interactive_frame=True,
        label="拖动预览", full_support_measurement=False, sample_step=step, full_output_size=size,
        **({"linear_capture_proxy": True} if capture is not None else {}),
    )
    return current, current, icc


def _render_metal_tone_sample(cache, config, export, rectangle, step, *, finer_key=None):
    from .live_worker import preview_checkpoint, qualify_metal_after_delivery
    from .native_metal_preview import NativeMetalTone

    checkpoint = preview_checkpoint()
    meter_identity = (*_meter_identity(cache, config), tuple(rectangle), step)
    slot = "interactive_metal_tone" if finer_key is not None else "native_metal_tone"
    metal = getattr(cache, slot)
    if metal is None:
        metal = NativeMetalTone()
        setattr(cache, slot, metal)
    checkpoint()
    result = metal.render(cache, config, export, meter_identity)
    checkpoint()
    if result is None:
        result = _render_sample(cache, config, export, rectangle, step, "base", finer_key=finer_key)
        checkpoint()
        qualify_metal_after_delivery(lambda: metal.qualify(cache, config, rectangle, step, meter_identity, result))
        checkpoint()
    return result


def _matching_highlight_reference(cached, highlight):
    reference = cached.get("highlight_reference") if cached is not None else None
    return (reference is not None and reference["roi"] == highlight["reference_roi"]
            and reference.get("reference_density_offset", 0.0)
            == highlight.get("reference_density_offset", 0.0))


def _highlight_sample(cache, config, cached, highlight, point, rectangle, step, stage, *,
                      subgrid=None, film=None, print_ev=0.0):
    from negpy.features.exposure.models import TARGETS_REVISION

    from .density_preview_v44 import _key
    from .highlight_sample_v46 import compose_native_sample
    from .highlight_workflow import _highlight_reference_render_config, highlight_reference_config
    from .positive_float import working_icc_bytes

    source = cache.session.source
    roi = highlight["reference_roi"]
    offset = highlight.get("reference_density_offset", 0.0)
    reference = cached.get("highlight_reference")
    reference_hit = _matching_highlight_reference(cached, highlight)
    if not reference_hit:
        with span("native_preview_highlight_reference"):
            # Metering reads only RAW and negative process coordinates. Paper,
            # exposure and the displayed grid can change without re-reading them.
            meter_key = (cache.certificate.sha256, tuple(roi), calculate_config_hash(config.process), TARGETS_REVISION)
            measurements = cache.original_highlight_measurements
            measured = measurements.get(meter_key)
            if measured is None:
                cache._progress("highlight_reference", .55, "正在测量高光参考…")
                settings, window = highlight_reference_config(
                    source, config, roi, reference_density_offset=offset, film=film,
                )
                measurements[meter_key] = settings.process, window
                while len(measurements) > 3:
                    measurements.popitem(last=False)
                cache.reference_measurement_calls += 1
            else:
                measurements.move_to_end(meter_key)
                process, window = measured
                settings = _highlight_reference_render_config(config, process, offset)
            reference = _render_sample(cache, settings, cached["export"], rectangle, step, stage, print_ev=print_ev)
        if (reference["target"] != cached["target"]
                or reference["encoded"].dtype != cached["encoded"].dtype):
            raise ValueError("高光参考的色彩空间或像素类型与原生正像不一致")
        reference.update(roi=roi, reference_density_offset=offset,
                         window=dict(log_dense=list(window.log_dense), log_thin=list(window.log_thin)))
        cached["highlight_reference"] = reference
    key = _key([highlight, point, subgrid])
    slot = "interactive_result" if subgrid is not None else "result"
    result = reference.get(slot)
    if result is None or result["key"] != key:
        cache._progress("sampled_color", .86, "正在合成高光找回预览…")
        masks = {
            name: cache._highlight_mask(cache.source_key, source.shape, name, highlight.get(name), rectangle, step)
            for name in ("protection", "effect_area")
        }
        encoded, reference_encoded = cached["encoded"], reference["encoded"]
        protection = masks["protection"].mask if masks["protection"] else None
        effect = masks["effect_area"].mask if masks["effect_area"] else None
        if subgrid is not None:
            y, x, stride = subgrid
            region = slice(y, None, stride), slice(x, None, stride)
            encoded = np.ascontiguousarray(encoded[region])
            reference_encoded = np.ascontiguousarray(reference_encoded[region])
            if protection is not None:
                protection = np.ascontiguousarray(protection[region])
            if effect is not None:
                effect = np.ascontiguousarray(effect[region])
        with span("native_preview_highlight_join", pixels=int(encoded.shape[0] * encoded.shape[1])):
            image, _ = compose_native_sample(
                encoded, icc=working_icc_bytes(), reference_encoded=reference_encoded,
                highlight=highlight, point=point,
                protection_mask=protection, effect_mask=effect,
            )
            pixels, icc = _encode_sample(cache.session.processor, image, cached["export"], cached["target"])
        result = reference[slot] = dict(key=key, pixels=pixels, icc=icc)
    return result["pixels"], result["icc"], reference_hit, reference["window"]


def _nikon_sample(owner, recipe, session, config, cached, phase, step):
    """Convert the neutral Native RGB16 sample with the actual Nikon CMS."""
    from .density_preview_v44 import _key
    from .nikon_research_workflow import checked_nikon_resources
    from .workflow_render import _nikon_research_export

    controls = recipe["nikon_research_controls"]
    resources = checked_nikon_resources()["binding_sha256"]
    key = _key([controls, resources])
    result = cached.get("nikon_cms")
    if result is None or result["key"] != key:
        sample = cached["pixels"]
        with span("nikon_preview_screen_cms", pixels=int(sample.shape[0] * sample.shape[1])):
            converted, other, _ = _nikon_research_export(
                session.processor, config, owner.records, sample, cached["icc"], controls,
                geometry=dict(full_source_shape=list(session.source.shape), view_roi=phase, sample_step=step),
                screen_preview=step > 1,
            )
        if other != cached["icc"] or converted.shape != sample.shape:
            raise ValueError("Nikon 预览的输出网格或工作 ICC 不一致")
        converted.setflags(write=False)
        result = cached["nikon_cms"] = {"key": key, "pixels": converted}
        return converted, False
    return result["pixels"], True


def try_original_density_screen(owner, request, recipe, mode, *, capture_only=False, base_only=False):
    """Sample before encoding and CMS. Other output contracts keep the full renderer."""
    controls = recipe.get("native_controls", {})
    values = controls.get("values", {})
    if (mode == "native" and request.get("interactive_edge") and request.get("tone_edit")
            and not any(request.get(k) for k in ("full_resolution", "viewport", "crop_locator"))
            and auto_sharpen_enabled(recipe)):
        # The automatic grain mask needs the original pixel grid. Only a
        # transient frame may omit sharpening while the user judges print tone.
        proxy_recipe = {**recipe, "native_controls": {**controls, "values": {**values, "lab.sharpen": 0.0}}}
        tone_request = {k: v for k, v in request.items() if k != "engine_proxy"}
        frame = _original_density_screen(owner, tone_request, proxy_recipe, mode,
                                         capture_only=capture_only, base_only=base_only)
        if frame is None or base_only:
            return frame
        if not (owner.preview_quality or {}).get("interactive_frame"):
            return None
        owner.preview_quality.update(approximate=True, auto_sharpen_deferred=True,
                                     label="快速预览 · 自动锐化待更新")
        return frame
    return _original_density_screen(owner, request, recipe, mode, capture_only=capture_only, base_only=base_only)


def _screen_auto_sharpen_allowed(request, mode):
    """A settled Fit may estimate the grain mask on its output grid."""
    return (mode == "native" and request.get("tone_edit") is True
            and request.get("screen_auto_sharpen") is True and request.get("defer_reference") is True
            and "viewport" not in request and request.get("repair_plan") is None
            and not any(request.get(key) for key in (
                "full_resolution", "engine_proxy", "interactive_edge", "crop_locator", "review_zonal_highlights",
            )))


def _original_density_screen(owner, request, recipe, mode, *, capture_only, base_only):
    nikon = mode == "cool-shared-rgb" and bool(recipe.get("nikon_research_controls"))
    flex = mode == "flex-endpoint" and not any(
        recipe.get(key) for key in ("flex_research_controls", "flex_profile", "experimental_film_controls")
    )
    locator = bool(request.get("crop_locator"))
    crop_grid = locator and request.get("crop_source_grid") is True
    engine_proxy = request.get("engine_proxy") is True
    if ((mode != "native" and not nikon and not flex) or not uses_native_endpoints(recipe)
            or recipe.get("source_mode")
            or request.get("full_resolution")
            or (request.get("repair_plan") is not None and locator and not crop_grid)
            or (locator and (mode != "native" or recipe["crop"] or "viewport" in request))
            or not recipe.get("roi")):
        return None
    film = recipe.get("native_film") if mode == "native" else None
    if film and film["strength"] == 0:
        film = None
    from .native_headroom import native_headroom_active, metered_headroom, native_local_highlight, native_tonal_evs
    from .professional_controls import native_print_ev

    tonal_evs = native_tonal_evs(recipe) if mode == "native" else None
    headroom = mode == "native" and native_headroom_active(recipe)
    print_ev = native_print_ev(recipe) if mode == "native" else 0.0
    area, headroom_strength = metered_headroom(recipe) if headroom else (None, None)
    old_area = area and area["version"] == 1
    highlight = native_local_highlight(recipe) if mode == "native" else None
    point = recipe.get("native_float_controls") if mode == "native" else None
    # Film unmix belongs to the SDK normalization stage for every print EV,
    # including zero. Explicit float point controls still need their renderer.
    if point and not highlight:
        return None
    if flex and set(recipe.get("engine_controls", {}).get(mode, {}).get("values", {})) - {
        "curve_contrast", "curve_offset"
    }:
        return None
    if nikon:
        from .nikon_draft_preview_v40 import NikonDraftPreview

        if recipe.get("experimental_film_controls"):
            return None
        if owner.nikon_preview is None:
            owner.nikon_preview = NikonDraftPreview(owner.manifest, owner.digest)
        if owner.nikon_preview.eligible(recipe):
            return None

    from negpy.domain.models import AspectRatio, ExportResolutionMode
    from negpy.features.exposure import models as exposure_models
    from negpy.features.lab.models import SharpenMethod
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG

    from .density_preview_v44 import _key, point_c41_supported
    from .draft_preview import _anchor_recipe, _saved_color_valid
    from .measurement_method import original_config
    from .native import native_export_settings
    from .output_orientation import orient_codes, oriented_source_sample_roi
    from .preview_grid import post_requires_full_grid
    from .professional_controls import native_config
    from .viewport_preview_v43 import (
        checked_viewport, output_size_for_recipe, source_rectangle_for_viewport,
    )
    from .workspace import output_rectangle

    if post_requires_full_grid(recipe.get("post_controls", {}).get(mode)):
        return None
    cache = owner.density_preview
    prefer_saved = (not locator and cache.certificate is None and mode in owner.manifest["results"]
                    and _anchor_recipe(recipe, mode) == _anchor_recipe(owner.recipe, mode)
                    and _saved_color_valid(owner.manifest, mode))
    if prefer_saved and not (mode == "native" and request.get("interactive_edge") and request.get("tone_edit")):
        return None
    shape = owner.manifest["source_shape"]
    roi = recipe["roi"]
    if not (0 <= roi[0] <= roi[2] - 16 < roi[2] <= shape[1]
            and 0 <= roi[1] <= roi[3] - 16 < roi[3] <= shape[0]):
        return None
    # Filter before preparing a resident full source, so an unsupported
    # spatial/look recipe does not pay for an extra source on fallback.
    # Nikon always starts from the neutral producer, including when the
    # active Native engine has its own creative controls.
    controls = (recipe.get("native_controls") if mode == "native" else None) or {"version": 1, "values": {}}
    wanted = native_config(DEFAULT_WORKSPACE_CONFIG, controls)
    point_lab = replace(wanted.lab, clahe_strength=0, chroma_denoise=0,
                        sharpen=0, glow_amount=0, halation_strength=0)
    if (not point_c41_supported(replace(wanted, lab=point_lab))
            or wanted.export.export_resolution_mode != ExportResolutionMode.ORIGINAL.value
            or wanted.export.paper_aspect_ratio != AspectRatio.ORIGINAL.value
            or wanted.export.icc_input_path or wanted.export.icc_output_path):
        return None
    auto_sharpen = wanted.lab.sharpen > 0 and wanted.lab.sharpen_auto_masking
    if auto_sharpen and (highlight or not _screen_auto_sharpen_allowed(request, mode)):
        return None
    stage = "base" if point_c41_supported(wanted) else "lab"

    size = output_size_for_recipe(recipe, shape, roi, mode)
    rectangle = output_rectangle(recipe, roi, shape)
    direction = recipe.get("output_orientation")
    native_edit = mode == "native" and request.get("tone_edit") is True
    native_tone = native_edit and not engine_proxy
    edge = request.get("interactive_edge")
    alternate_drag = bool((nikon or flex) and edge and not engine_proxy)
    fit_edge = request.get("fit_edge", 1400) if native_tone else 1400
    if auto_sharpen:
        # Match the regular Fit target. Auto masking measures gradients on this
        # grid; the exact mask still needs the original-resolution Lab image.
        fit_edge = min(fit_edge, 1400)
    if engine_proxy or alternate_drag:
        fit_edge = edge
    viewport = None
    if "viewport" in request:
        viewport = checked_viewport(request["viewport"], size)
        rectangle = source_rectangle_for_viewport(rectangle, direction, viewport)
        step = viewport["sample_step"]
    else:
        step = max(1, (max(size) + fit_edge - 1) // fit_edge)
    phase = oriented_source_sample_roi(rectangle, direction, step)
    lab = wanted.lab
    viewport_proxy = (request.get("viewport_proxy") is True and mode == "native" and viewport is not None
                      and step > 1 and request.get("defer_reference") and not highlight)
    # Confirmed repairs are replayed *after* colour sampling on the same
    # grid. Requiring full Lab support only when a mask is enabled made
    # pixels outside the mask change and reran every tile on each crop.
    screen_fit = (mode == "native" and request.get("defer_reference") is True
                  and viewport is None and not locator and not engine_proxy and not edge)
    approximate = (
        (((native_tone or engine_proxy or alternate_drag or crop_grid) and viewport is None)
         or screen_fit or viewport_proxy)
        and stage == "lab" and step > 1
        and lab.clahe_strength == lab.glow_amount == lab.halation_strength == 0
        and (lab.sharpen == 0 or lab.sharpen_method == SharpenMethod.USM)
    )
    if auto_sharpen and not approximate:
        return None
    if (engine_proxy or alternate_drag) and (highlight or stage == "lab" and step > 1 and not approximate):
        return None
    repair_proxy = (request.get("defer_repair") is True and native_tone and viewport is None
                    and edge is not None and (approximate or stage == "base"))

    masked = smart_support_requested(recipe)
    if (native_tone and edge and edge <= _METER_PROXY_MAX_EDGE and viewport is None
            and not (locator or masked or highlight or headroom or request.get("metering_edit"))):
        edge = _tone_feedback_edge(edge, shape, size, roi, print_ev)
    history = getattr(owner, "native_screens", None)
    base_key = fit_base = None
    if (history is not None and native_edit and step > 1 and viewport is None
            and (screen_fit or edge and (not request.get("repair_plan") or repair_proxy))
            and (approximate or stage == "base")
            and not (capture_only or base_only or masked or locator or old_area or headroom or highlight or auto_sharpen)):
        base_key = history.base_key(owner, request)
        if cache.certificate is None:
            fit_base = history.bases.get(base_key)
            if fit_base is not None:
                # An engine proxy specifies only its own edge. Recover the Fit stride
                # before sampling an aligned integer multiple of the delivered grid.
                stride = fit_base.key[-1] if engine_proxy else step
                origin = oriented_source_sample_roi(rectangle, direction, stride) if engine_proxy else phase
                if stride > step or fit_base.key[-2:] != (tuple(origin), stride):
                    fit_base = None
                else:
                    step = stride
    if (fit_base is None and not masked and not old_area and cache.certificate is None and getattr(owner, "path", None) is not None
            and native_tone and edge and edge <= _METER_PROXY_MAX_EDGE
            and viewport is None and not locator and not highlight
            and (request.get("repair_plan") is None or repair_proxy)):
        from negpy.domain.models import WorkspaceConfig
        from .density_preview_v44 import pristine_source_config
        from .native_capture_proxy import known_capture_digest, read_capture_proxy

        if cache.cold_capture is None:
            attested = request.get("capture_sha256")
            if not attested and not owner.manifest.get("native_capture_proxy_sha256"):
                attested = known_capture_digest(owner)
            cache.cold_capture = read_capture_proxy(owner.path.parent, owner.manifest, attested_digest=attested)
        if cache.cold_capture is not None:
            doc = owner.manifest.get("native_reference_config") or owner.manifest["native_config"]
            base = pristine_source_config(WorkspaceConfig.from_flat_dict(deepcopy(doc)))
            config = native_config(replace(base, exposure=replace(base.exposure, paper_profile=recipe["paper"])),
                                   controls)
            if film:
                from .film_profiles import film_config

                config = film_config(config, film)
            drag = _render_meter_drag(owner, request, recipe, cache, config, rectangle, size, edge,
                                      capture=cache.cold_capture, headroom=headroom_strength, print_ev=print_ev,
                                      base_only=base_only, area=area, tonal_evs=tonal_evs)
            if drag is not None:
                return drag

    if capture_only or (prefer_saved and fit_base is None):
        return None
    screen_key = history.key(owner, request) if history is not None and not base_only else None
    # The exact frame may already be in history even with a warm processor,
    # e.g. after undo or on the second visit to a 100% tile.
    if screen_key is not None:
        owner.output_size, owner.sample_step, owner.viewport_result = size, step, viewport
        restored = history.restore(screen_key, owner, request)
        if restored is not None:
            return restored
    if fit_base is None:
        with span("native_preview_source"):
            session = cache.prepare_source()
        base = cache.pristine_config
        digest = cache.certificate.sha256
    else:
        owner._validate(request)
        if owner.offline_raw_paths:
            raise ValueError("读取预览缓存时 RAW 已离线，请重新预览")
        history.bases.move_to_end(base_key)
        base, digest = fit_base.config, fit_base.key[0]
    config = native_config(
        replace(base, exposure=replace(base.exposure, paper_profile=recipe["paper"])),
        controls)
    if film is not None:
        from .film_profiles import film_config

        # SDK normalization applies this matrix to the original source exactly
        # once. The reference meter is bound to the same film configuration.
        config = film_config(config, film)
    smart_window = None
    if masked or old_area:
        config, smart_window = cache.smart_render_config(config, roi, recipe)
    else:
        config = original_config(config, roi, shape)
    if old_area:
        from .metered_highlights import upgraded_area

        bounds = {"log_dense": smart_window.log_dense, "log_thin": smart_window.log_thin}
        review = cache.smart_review_receipt(recipe, roi, bounds, smart_window, config, interactive=False)
        area = upgraded_area(area, review["highlight_evidence"])
    finer_key = None
    interactive = engine_proxy or alternate_drag
    if fit_base is not None and edge:
        interactive = True
        step *= max(1, (max(size) + edge * step - 1) // (edge * step))
        phase = oriented_source_sample_roi(rectangle, direction, step)
        fit_base = fit_base.subsample(phase, step)
    elif (edge and native_tone and viewport is None
            and not highlight and (approximate or stage == "base")
            and cache.original_screen_base is not None):
        identity, normal_key = cache.original_screen_base
        factor = (max(size) + edge * step - 1) // (edge * step)
        if (normal_key[-2:] == (tuple(phase), step)
                and normal_key in cache.original_base_samples and identity == _meter_identity(cache, config)):
            interactive = True
            if factor > 1:
                # Keep the source phase under rotations and reflections.
                finer_key = normal_key
                step *= factor
                phase = oriented_source_sample_roi(rectangle, direction, step)
    if (not masked and edge and edge <= _METER_PROXY_MAX_EDGE and native_tone and viewport is None
            and not interactive and not highlight and not headroom and not print_ev and not tonal_evs
            and (request.get("metering_edit") is True or not cache.original_meter_values
                 or _meter_drag_changes_process(cache, config))):
        drag = _render_meter_drag(owner, request, recipe, cache, config, rectangle, size, edge)
        if drag is not None:
            return drag
    if (edge and native_tone and viewport is None and not interactive
            and (approximate or stage == "base") and not highlight):
        # A dense or uncached Fit grid must not hold up the first edited frame.
        step *= max(1, (max(size) + edge * step - 1) // (edge * step))
        phase = oriented_source_sample_roi(rectangle, direction, step)
        interactive = True
    # Legacy Flex needs exactly the same ROI-origin fit grid as saving.
    from .endpoint_study import FIT_REFERENCE_STRIDE

    fit_grid = (roi, FIT_REFERENCE_STRIDE)
    screen_grid = (phase, step)
    native_rect, native_step = fit_grid if flex else screen_grid
    sample_identity = ["native-original", digest, exposure_models.TARGETS_REVISION]
    if headroom:
        sample_identity.extend(("native-headroom", headroom_strength, area))
    if tonal_evs:
        sample_identity.extend(("native-density-tonal-ev-v2", tonal_evs))
    if print_ev:
        sample_identity.extend(("native-print-exposure", print_ev))
    # The quick engine frame must leave reusable exact renders available for
    # the following refinement.
    samples = cache.engine_proxy_samples if engine_proxy or alternate_drag else cache.samples

    def grid_settings(rect, stride):
        identity = [*sample_identity, rect, stride]
        key = _key([*identity, config.to_dict(), stage])
        exact = samples.get(key)
        if exact is None and viewport_proxy:
            exact = cache.native_transient_samples.get(key)
        if not approximate or (exact is not None
                               and (not highlight or _matching_highlight_reference(exact, highlight))):
            return key, config, stage, False
        # Keep full-source metering. Both prints use the same neighbourhood
        # for screen-scale denoise and USM, and the same CPU highlight path.
        scaled = replace(config, lab=replace(config.lab,
            chroma_denoise=config.lab.chroma_denoise / stride,
            sharpen_radius=config.lab.sharpen_radius / stride))
        backend = ["highlight-cpu"] if highlight else []
        return _key([*identity, scaled.to_dict(), "base", *backend]), scaled, "base", True

    grid = grid_settings(native_rect, native_step)
    if highlight and edge and native_tone and viewport is None and (approximate or stage == "base"):
        fit_key, _, _, fit_approximate = grid
        fit = samples.get(fit_key)
        if fit is None and fit_approximate:
            fit = cache.native_transient_samples.get(fit_key)
        if not _matching_highlight_reference(fit, highlight):
            # A new exposure or reference needs two prints. Render both directly
            # on one bounded source grid. An already complete Fit pair can be
            # sampled without re-rendering either print (below).
            stride = _highlight_pair_step(size, step, edge)
            if stride != step:
                step = stride
                phase = oriented_source_sample_roi(rectangle, direction, step)
                native_rect, native_step = phase, step
                grid = grid_settings(native_rect, native_step)
            interactive = True
    key, config, stage, approximate = grid
    if (mode == "native" and (viewport is not None or (approximate and (native_tone or screen_fit))
                              or (interactive and highlight))
            and key not in samples):
        # Keep frequent reduced-scale edits and moving 100% tiles from
        # evicting exact Fit grids used when returning to the full view.
        samples = cache.native_transient_samples
    export = native_export_settings(config)
    if highlight:
        from .highlight_workflow import _configuration

        _configuration(config, export, bounds_override=None, film=film)
    prefer_metal = False
    if fit_base is None and approximate and mode == "native" and not highlight and not headroom and not print_ev and not tonal_evs:
        from .native_metal_preview import metal_tone_allowed

        prefer_metal = metal_tone_allowed(config, native_rect, native_step, controls)
    cached = samples.get(key)
    if cached is not None and cached["tone_backend"] == "metal" and not prefer_metal:
        cached = None
    companion = cache.original_companion
    companion_hit = bool(cached is None and not engine_proxy and companion is not None and companion[0] == key)
    retained_grid = None
    if companion_hit:
        cache.original_companion = None
        retained_grid = companion[1].get("retained_grid")
        if retained_grid is None:
            cached = samples[key] = companion[1]
            event("native_preview_companion_grid_hit", mode=mode, step=native_step)
        else:
            companion_hit = False
    saved_flex_binding = None
    if cached is None and flex and viewport is None and not approximate:
        from .flex_legacy_screen import read_saved_native_fit, saved_native_fit_source

        binding = saved_native_fit_source(owner, recipe, cache.certificate, config)
        if binding is not None:
            record, identity, _, _ = binding
            saved_key = _key([key, record["sha256"], identity])
            saved = samples.get(saved_key)
            if saved is None:
                try:
                    cache._progress("density_support", .28, "正在读取已保存的原生拟合参考…")
                    saved = read_saved_native_fit(binding, export)
                except (OSError, ValueError, IndexError) as exc:
                    event("flex_preview_saved_fit_fallback", error=type(exc).__name__)
            if saved is not None:
                key, cached, saved_flex_binding = saved_key, saved, binding
                samples[key] = cached
                event("flex_preview_saved_fit_reused", stride=native_step)
    hit = cached is not None
    if cached is None:
        cache._progress("density_support", .28, "正在生成 NegPy 转换预览…")
        companion_grid = None
        if (stage == "lab" and (nikon or flex) and viewport is None and not edge
                and not engine_proxy and not headroom):
            from negpy.features.toning.models import ToningConfig
            from .output_orientation_cache import cache_budget_bytes

            other_rect, other_step = screen_grid if flex else fit_grid
            a, b, c, d = other_rect
            size_bytes = len(range(a, c, other_step)) * len(range(b, d, other_step)) * 3 * np.dtype(np.float32).itemsize
            # C41 with no finishing geometry is already proven above. The
            # following guard makes the Lab output pointwise through export.
            if (config.toning == ToningConfig()
                    and 0 < size_bytes <= min(16 * 1024**2, cache_budget_bytes())):
                companion_key = _key([*sample_identity, other_rect, other_step,
                                      config.to_dict(), stage])
                if companion_key != key and companion_key not in samples:
                    companion_grid = other_rect, other_step
        try:
            cached = (
                _render_metal_tone_sample(cache, config, export, native_rect, native_step, finer_key=finer_key)
                if prefer_metal
                else _render_sample(cache, config, export, native_rect, native_step, stage,
                                    finer_key=finer_key, companion_grid=companion_grid, retained_grid=retained_grid,
                                    headroom=headroom_strength, print_ev=print_ev, metered_area=area if headroom_strength else None,
                                    tonal_evs=tonal_evs, fit_base=fit_base)
            )
        except _BaseMismatch:
            # Retry with the authenticated source. Do not normalize a proxy.
            history.bases.pop(base_key, None)
            return _original_density_screen(owner, request, recipe, mode, capture_only=False, base_only=False)
        companion_sample = cached.pop("companion", None)
        if companion_sample is not None:
            cache.original_companion = companion_key, companion_sample
        samples[key] = cached
        hit = cached["base_cache_hit"]
        cache.measurement_calls += int(not hit)
    else:
        samples.move_to_end(key)
    while len(samples) > (8 if samples is cache.samples else 6):
        samples.popitem(last=False)
    if (mode == "native" and not interactive and finer_key is None
            and viewport is None and not highlight and stage == "base"):
        sample_key = cached["base_sample_key"]
        if sample_key in cache.original_base_samples:
            cache.original_screen_base = (_meter_identity(cache, config), sample_key)
    if highlight:
        highlight_subgrid = None
        highlight_phase, highlight_step = phase, step
        if (edge and native_tone and viewport is None and not interactive
                and _matching_highlight_reference(cached, highlight)):
            # Both float grids and both masks have the same original source
            # phase. Strength is per-pixel, so decimate all four before blend.
            target = min(edge, _HIGHLIGHT_DRAG_MAX_EDGE) * step
            factor = (max(size) + target - 1) // target
            step *= factor
            phase = oriented_source_sample_roi(rectangle, direction, step)
            highlight_subgrid = ((phase[1] - highlight_phase[1]) // highlight_step,
                                 (phase[0] - highlight_phase[0]) // highlight_step, factor)
            interactive = True
        pixels, icc, highlight_hit, highlight_window = _highlight_sample(
            cache, config, cached, highlight, point, highlight_phase, highlight_step, stage,
            subgrid=highlight_subgrid, film=film, print_ev=print_ev)
    else:
        if "pixels" not in cached:
            if fit_base is None:
                processor = session.processor
            else:
                from negpy.services.rendering.image_processor import ImageProcessor

                processor = ImageProcessor(use_gpu=False)
            cached["pixels"], cached["icc"] = _encode_sample(
                processor, cached["encoded"], cached["export"], cached["target"])
        pixels, icc = cached["pixels"], cached["icc"]
    color_hit = False
    if nikon:
        cache._progress("sampled_color", .86, "正在转换当前预览的 Nikon CMS 色彩…")
        pixels, color_hit = _nikon_sample(owner, recipe, session, config, cached, phase, step)
    elif flex:
        from .flex_legacy_screen import flex_legacy_sample

        cache._progress("sampled_color", .78, "正在拟合曲线并转换当前 FlexColor 预览…")
        pixels, color_hit = flex_legacy_sample(owner, recipe, session, cached, phase, step)
    pixels = orient_codes(pixels, direction)
    if interactive or locator:
        owner.reference_label = ""
    else:
        reference = cache._reference(recipe, mode, phase, step, direction, pixels, icc,
                                     share=fit_edge > 1400 and viewport is None, bounded=viewport is not None)
    # Store just the last finish for each small RGB16 fit sample. An unchanged
    # release can publish the actual dragged pixels, while other recipes still
    # run the appropriate final colour controls.
    retain_finish = interactive and mode == "native" and not highlight
    drag_finish = cached.get("drag_finish") if mode == "native" and not highlight else None
    if retain_finish or drag_finish is not None:
        finish = _key([direction, recipe["exposure_ev"], recipe.get("common_positive_controls"),
                       recipe.get("output_controls", {}).get(mode), recipe.get("post_controls", {}).get(mode)])
    else:
        finish = None
    if drag_finish is not None and drag_finish[0] == finish:
        current = drag_finish[1]
    else:
        current = owner._finish(pixels, recipe, mode, fit=viewport is None)
        if retain_finish:
            current = np.frombuffer(current.tobytes(), dtype=np.uint16).reshape(current.shape)
            cached["drag_finish"] = (finish, current)
    if fit_base is None:
        cache.certificate.validate()
    owner._validate(request)
    if fit_base is not None and owner.offline_raw_paths:
        raise ValueError("读取预览缓存时 RAW 已离线，请重新预览")
    if saved_flex_binding is not None:
        from .flex_draft_preview_v40 import _file_identity

        record, identity, _, _ = saved_flex_binding
        if _file_identity(record["path"]) != identity:
            raise ValueError("Flex 保存参考在草稿预览期间发生变化")
    owner.output_size, owner.sample_step, owner.viewport_result = size, step, viewport
    if mode == "native" and not highlight:
        owner.native_print = cached["native_print"]
    if mode == "native" and recipe.get("measurement_method") == "smart_zonal":
        owner.metering_receipt = dict(cache.smart_review_receipt(
            recipe, roi, cached["bounds"], smart_window, config, interactive=bool(edge)))
    else:
        owner.metering_receipt = dict(roi=list(roi), metering=None, automatic=None, report={})
    if highlight:
        owner.metering_receipt["highlight_reference_roi"] = list(highlight["reference_roi"])
    owner.preview_quality = {
        "mode": "nikon-original-screen" if nikon else "flex-original-screen" if flex else "native-original-screen",
        "approximate": approximate,
    }
    if approximate:
        owner.preview_quality.update(
            label="交互预览 · 100%查看精细效果",
            full_support_measurement=True, sample_step=step, full_output_size=size,
            native_tone_backend=cached["tone_backend"],
        )
        if auto_sharpen:
            owner.preview_quality.update(screen_auto_sharpen=True, label="屏幕锐化预览 · 100% 查看原像素")
        if viewport_proxy:
            owner.preview_quality["viewport_proxy"] = True
        event("native_preview_tone_backend", backend=cached["tone_backend"], sample_step=step,
              measurement_cache_hit=hit)
    if interactive:
        reference = current
    if (nikon or flex) and viewport is None:
        current, reference, icc = owner._alternate_fit_frame(request, mode, current, reference, icc)
        interactive = owner.preview_quality.get("interactive_frame", False)
    elif interactive:
        label = "引擎快速预览" if engine_proxy else "拖动预览"
        owner.preview_quality.update(approximate=True, interactive_frame=True,
                                     label=label, sample_step=step, full_output_size=size)
    cache.last_receipt = dict(
        route="native-original-full-meter-then-screen", full_support_measured=True,
        measurement_cache_hit=hit, measurement_calls=cache.measurement_calls,
        source_prepare_calls=cache.source_prepare_calls, full_Native_exports=0,
        sample_pixels=int(pixels.shape[0] * pixels.shape[1]), full_source_shape=list(shape),
        sampled_after=stage, measurement_window=cached["bounds"],
        retained_source_bytes=int(session.source.nbytes) if fit_base is None else 0,
    )
    if fit_base is not None:
        cache.last_receipt["fit_base_reused"] = True
    if approximate:
        cache.last_receipt["native_tone_backend"] = cached["tone_backend"]
    if tonal_evs:
        cache.last_receipt["native_tonal_exposure"] = cached["native_headroom"]["tonal_exposure"]
    if headroom:
        cache.last_receipt["native_headroom"] = cached["native_headroom"]
    if print_ev:
        from .native_headroom import print_exposure_receipt

        cache.last_receipt["native_print_exposure"] = print_exposure_receipt(print_ev)
    if companion_hit:
        cache.last_receipt["native_companion_grid_hit"] = True
    if nikon:
        cache.last_receipt.update(nikon_CMS_pixels=0 if color_hit else int(pixels.shape[0] * pixels.shape[1]),
                                  nikon_CMS_cache_hit=color_hit, legacy_fit_calls=0)
    if flex:
        cache.last_receipt.update(flex_screen_cache_hit=color_hit, flex_fit_stride=native_step,
                                  flex_saved_native_fit=saved_flex_binding is not None)
    if highlight:
        cache.last_receipt.update(highlight_reference_cache_hit=highlight_hit,
                                  highlight_reference_window=highlight_window,
                                  highlight_reference_measurement_calls=cache.reference_measurement_calls)
    if interactive or locator:
        return current, current, icc
    if screen_key is not None:
        history.stage(screen_key, owner, current, icc)
        if (base_key is not None and fit_base is None and stage == "base" and cached["tone_backend"] == "cpu"
                and cached["base_sample_key"] in cache.original_base_samples):
            history.stage_base(base_key, cache, cached["base_sample_key"])
    return (current if drag_finish is not None and drag_finish[0] == finish
            else np.array(current, copy=True)), reference, icc
