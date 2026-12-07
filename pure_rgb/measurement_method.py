"""Select the density estimator and bind its result to the rendering process."""

from copy import deepcopy
from dataclasses import dataclass, replace
from .metering_regions import normalized_metering_edges
from .native_metering_controls import process_controls_active

NATIVE = "negpy"
ZONAL = "zonal"
SMART = "smart_zonal"


def uses_native_endpoints(recipe):
    return recipe.get("measurement_method") in (NATIVE, SMART)


def smart_support_requested(recipe):
    meter = (recipe.get("smart_metering") or {}).get("metering", {})
    return any(meter.get(field) for field in ("include", "exclude", "excluded_rois"))


def checked_smart_metering(document):
    from .shared_density_metering_v43 import checked_density_metering

    checked = checked_density_metering(document)
    policy = checked.get("automatic_avoidance")
    if policy and policy.get("action") != "suggest":
        raise ValueError("智能分区的异常检测只提供建议，排除区域须手工确认。")
    return checked


def checked_method(recipe):
    method = recipe.get("measurement_method")
    if method is not None and method not in (NATIVE, ZONAL, SMART):
        raise ValueError("未知密度测量算法")
    if method == SMART:
        if (
            recipe.get("source_mode")
            or recipe.get("density", NATIVE) != NATIVE
            or any(
                recipe.get(key)
                for key in (
                    "density_metering",
                    "native_spatial_controls",
                    "bw_metering",
                )
            )
        ):
            raise ValueError("智能分区需要独立的彩色负片测量配置。")
        checked_smart_metering(recipe.get("smart_metering"))
    elif "smart_metering" in recipe:
        raise ValueError("智能分区设置与所选密度算法不匹配。")
    if method == NATIVE and (
        recipe.get("native_spatial_controls") or recipe.get("density_metering")
    ):
        raise ValueError("NegPy 原生测量不能同时启用实验分区统计")
    values = recipe.get("native_controls", {}).get("values", {})
    if (
        recipe.get("native_spatial_controls") or recipe.get("density_metering")
    ) and process_controls_active(values):
        raise ValueError("实验分区测量暂不支持原生白点／黑点及范围截断，请复位后切换。")
    return method


def native_recipe(recipe):
    """Keep the ROI and creative edits while leaving experimental support dormant."""
    result = deepcopy(recipe)
    spatial = result.pop("native_spatial_controls", None)
    result.pop("density_metering", None)
    result.pop("bw_metering", None)
    result.pop("smart_metering", None)
    if spatial and spatial.get("lab"):
        values = result.setdefault("native_controls", dict(version=1, values={}))[
            "values"
        ]
        for key, value in spatial["lab"].items():
            values["lab." + key] = deepcopy(value)
    result["measurement_method"] = NATIVE
    return result


def original_config(config, roi, shape):
    """Select the exact requested rectangle and let NegPy measure its own bounds."""
    return replace(
        config,
        process=replace(
            config.process,
            analysis_rect=normalized_metering_edges(roi, shape),
            analysis_buffer=0.0,
            local_floors=(0.0, 0.0, 0.0),
            local_ceils=(0.0, 0.0, 0.0),
        ),
    )


def original_window(source, config, roi):
    """Use NegPy's original meter on the source ROI without developing a raster."""
    import numpy as np
    from negpy.features.exposure import normalization as norm
    from negpy.features.process.models import per_channel_point_offsets
    from .density_matrix import DensityWindow
    from .engines import Analysis
    from .immutable_source_v44 import certificate_for

    process = original_config(config, roi, source.shape).process

    def measure():
        # Keep the SDK's exact block origin and tail, including its fallback for
        # degenerate study rectangles. Its pointwise meter log commutes with this crop.
        region, buffer = norm.resolve_analysis_region(
            source.shape, None, process.analysis_buffer, process.analysis_rect, process.meter_rect
        )
        h, w = source.shape[:2]
        y0, y1, x0, x1 = region or (0, h, 0, w)
        certificate = certificate_for(source)
        if certificate is not None and buffer == 0 and 0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w:
            grid = certificate.prefilter_grid((x0, y0, x1, y1))
        else:
            grid = norm.prefilter_log_grid(source[y0:y1, x0:x1], analysis_buffer=buffer)
        matrix = norm.effective_crosstalk_matrix(process, process.process_mode)
        return norm.analyze_log_exposure_bounds_from_log(
            norm.unmix_log_image(grid, matrix), None, 0.0, process.luma_range_clip, process.color_range_clip
        )

    # The SDK measures the density range before applying creative point offsets.
    bounds, _ = norm.resolve_bounds_detailed(process, measure)
    white, black = per_channel_point_offsets(process)
    dense = tuple(float(value + offset) for value, offset in zip(bounds.floors, white))
    thin = tuple(float(value + offset) for value, offset in zip(bounds.ceils, black))
    analysis = Analysis(
        tuple(np.power(10.0, dense)), tuple(np.power(10.0, thin)), tuple(roi), None
    )
    return DensityWindow(
        "negpy-original",
        analysis,
        dense,
        thin,
        dict(
            source="NegPy native ROI prefilter and bound solver with active native process controls",
            luma_range_clip=process.luma_range_clip,
            color_range_clip=process.color_range_clip,
            norm_density_range=float(norm.luminance_density_range(bounds)),
            original_same_pixel_bound_rule=True,
            auxiliary_meters="unchanged NegPy native export",
        ),
    )


def smart_render_config(source, config, roi, recipe):
    """Freeze only the measured base. NegPy applies roll/point offsets during rendering."""
    from .smart_metering import smart_density_window

    config = original_config(config, roi, source.shape)
    window = smart_density_window(
        source, config, roi, recipe["smart_metering"]["metering"]
    )
    if window.provider == "smart-masked-native-v1":
        config = replace(
            config,
            process=replace(
                config.process,
                local_floors=tuple(window.metadata["base_log_dense"]),
                local_ceils=tuple(window.metadata["base_log_thin"]),
            ),
        )
    return config, window


@dataclass
class FlatfieldDraftDiagnostics:
    """One bounded report in the lifetime of an authenticated draft, never its image."""
    manifest_sha256: str
    smart_diagnostic: tuple | None = None


def smart_metering_receipt(source, roi, recipe, window, *, config=None, flatfield_draft=None):
    import hashlib
    import json
    from dataclasses import asdict
    import numpy as np
    from .immutable_source_v44 import certificate_for
    from .smart_metering_report import _digest, make_receipt

    certificate = certificate_for(source)
    holder = certificate
    binding = None
    if (flatfield_draft is not None and recipe.get("flatfield") and isinstance(source, np.ndarray)
            and source.dtype == np.float32 and source.ndim == 3 and source.shape[2] == 3
            and source.size and source.flags.c_contiguous):
        # Full-grid fallback yields a newly decoded/corrected array on each edit.
        # Bind the actual bytes, not the ndarray's identity, path or a sparse sample.
        from .workspace import source_recipe_identity
        holder = flatfield_draft
        binding = (flatfield_draft.manifest_sha256, _digest(source_recipe_identity(recipe)),
                   source.shape, source.dtype.str, hashlib.sha256(memoryview(source).cast("B")).hexdigest())
    if holder is None:
        return make_receipt(source, roi, recipe, window, config=config)
    # Zone readings, candidate trials and highlight evidence read the measured
    # window and process configuration. Printing and positive edits follow them.
    key = (binding, tuple(roi), config.process if config is not None else None,
           _digest([recipe["smart_metering"], asdict(window)]))
    cached = holder.smart_diagnostic
    if cached is not None and cached[0] == key:
        from .diagnostics import event

        event("smart_density_diagnostics_reused", roi=roi, corrected_source=binding is not None)
        return deepcopy(cached[1])
    result = make_receipt(source, roi, recipe, window, config=config)
    if certificate is not None:
        certificate.validate(source)
    advisory = result.get("automatic_avoidance") or {}
    if advisory.get("fallback") or advisory.get("candidate_trial_error"):
        return result
    size = len(json.dumps(result, allow_nan=False, separators=(",", ":")).encode())
    if size <= 4 * 1024**2:
        holder.smart_diagnostic = (key, deepcopy(result), size)
    return result


def validate_saved_smart_measurement(manifest):
    from .smart_metering_report import validate_receipt

    return validate_receipt(manifest)
