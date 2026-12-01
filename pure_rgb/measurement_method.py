"""Select the density estimator and bind its result to the rendering process."""

from copy import deepcopy
from dataclasses import replace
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
    """Read the bounds from the unchanged upstream normalization processor."""
    import numpy as np
    from negpy.domain.interfaces import PipelineContext
    from negpy.features.exposure.processor import NormalizationProcessor
    from negpy.kernel.system.config import render_scale_factor
    from .density_matrix import DensityWindow
    from .engines import Analysis

    config = original_config(config, roi, source.shape)
    context = PipelineContext(
        original_size=source.shape[:2],
        scale_factor=render_scale_factor(source.shape),
        process_mode=config.process.process_mode,
        wants_uv_grid=False,
        cache_stages=False,
    )
    NormalizationProcessor(config.process).process(source, context)
    bounds = context.metrics["final_bounds"]
    dense, thin = tuple(map(float, bounds.floors)), tuple(map(float, bounds.ceils))
    analysis = Analysis(
        tuple(np.power(10.0, dense)), tuple(np.power(10.0, thin)), tuple(roi), None
    )
    return DensityWindow(
        "negpy-original",
        analysis,
        dense,
        thin,
        dict(
            source="Unchanged NegPy NormalizationProcessor with active native process controls",
            luma_range_clip=config.process.luma_range_clip,
            color_range_clip=config.process.color_range_clip,
            norm_density_range=float(context.metrics["norm_density_range"]),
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


def smart_metering_receipt(source, roi, recipe, window, *, config=None):
    from .smart_metering_report import make_receipt

    return make_receipt(source, roi, recipe, window, config=config)


def validate_saved_smart_measurement(manifest):
    from .smart_metering_report import validate_receipt

    return validate_receipt(manifest)
