"""Independent original-processor and known spatial-support auxiliary oracles."""

from dataclasses import replace
import hashlib

import numpy as np
import pytest

from pure_rgb import native_masked_meters as masked
from pure_rgb import metering_snapshot as snapshot
from pure_rgb.metering_masks import build_metering_mask

from negpy.domain.interfaces import PipelineContext
from negpy.features.exposure.processor import NormalizationProcessor
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG


def source(h=128, w=160):
    yy, xx = np.mgrid[:h, :w]
    plane = 0.015 + 0.6 * xx / w + 0.2 * yy / h + 0.04 * np.sin(xx / 3) * np.cos(yy / 5)
    image = np.maximum(plane[..., None] * np.array([0.8, 1.0, 0.7]), 1e-4).astype(
        np.float32
    )
    image.setflags(write=False)
    return image


def identity(image):
    return {
        "policy": "generated-native-meters-v1",
        "shape": list(image.shape),
        "dtype": image.dtype.str,
        "source_pixels_sha256": hashlib.sha256(memoryview(image).cast("B")).hexdigest(),
        "geometry_token": hashlib.sha256(b"fixed generated no-op geometry").hexdigest(),
        "coordinate_space": snapshot.COORDINATE_SPACE,
        "domain": snapshot.SOURCE_DOMAIN,
        "channel_order": "RGB",
        "source_read_only": True,
    }


def frozen(image, roi=None, **kwargs):
    roi = roi or (0, 0, image.shape[1], image.shape[0])
    return snapshot.freeze_zonal_metering(
        image, identity(image), roi, zones=(2, 3), blocks_per_zone=(2, 2), **kwargs
    )


@pytest.mark.parametrize(
    "shape,roi", [((128, 160), (8, 16, 152, 112)), ((1059, 1105), (15, 11, 1098, 1048))]
)
def test_all_selected_is_exact_original_processor_with_same_frozen_bounds(shape, roi):
    image = source(*shape)
    bundle = frozen(image, roi)
    actual = masked.analyze_native_masked_meters(
        image, DEFAULT_WORKSPACE_CONFIG, bundle, identity(image)
    )
    context = PipelineContext(
        original_size=image.shape[:2], scale_factor=1.0, cache_stages=False
    )
    NormalizationProcessor(actual.effective_config.process).process(image, context)
    expected = {
        key: context.metrics[key]
        for key in masked.METRIC_KEYS
        if key != "anchor_bounds"
    }
    expected["anchor_bounds"] = masked.norm.luma_source_bounds(
        actual.effective_config.process, context.metrics["log_bounds_base"]
    )
    assert masked.native_masked_metrics_payload(
        actual.metrics
    ) == masked.native_masked_metrics_payload(expected)
    assert actual.receipt["all_selected_original_helpers"]
    assert actual.receipt["grid_origin_source_xy"] == list(roi[:2])
    if max(shape) > 1024:
        assert actual.receipt["grid_block_size"] == 2
        assert actual.receipt["grid_tail_pixel_area"] > 0
    assert masked.validate_native_masked_result(
        actual, image, DEFAULT_WORKSPACE_CONFIG, bundle, identity(image)
    )


def test_confirmed_bad_pixels_cannot_change_retained_metrics():
    clean = source()
    bad = clean.copy()
    box = (64, 16, 96, 112)
    bad[16:112, 64:96] = [4.0, -0.5, 1e-8]
    bad.setflags(write=False)
    clean_result = masked.analyze_native_masked_meters(
        clean,
        DEFAULT_WORKSPACE_CONFIG,
        frozen(clean, excluded_rois=[box]),
        identity(clean),
    )
    bad_result = masked.analyze_native_masked_meters(
        bad, DEFAULT_WORKSPACE_CONFIG, frozen(bad, excluded_rois=[box]), identity(bad)
    )
    assert masked.native_masked_metrics_payload(
        clean_result.metrics
    ) == masked.native_masked_metrics_payload(bad_result.metrics)
    for key in (
        "support_signature_sha256",
        "retained_grid_RGB_sha256",
        "normalized_texture",
        "raw_log_texture",
    ):
        assert clean_result.receipt[key] == bad_result.receipt[key]
    assert not bad_result.receipt["all_selected_original_helpers"]
    np.testing.assert_array_equal(
        bad[16:112, 64:96],
        np.broadcast_to([4.0, -0.5, 1e-8], (96, 32, 3)).astype(np.float32),
    )


def test_known_same_histogram_layouts_have_different_texture_support():
    # One active sector among three known flat sectors. Re-distribute exactly
    # the same values so every 8x8 block has the same mean: then no sector votes.
    spatial = np.empty((32, 32), dtype=np.float32)
    spatial[:16, :16] = np.tile(np.repeat([0.0, 1.0], 8).astype(np.float32), (16, 1))
    spatial[:16, 16:] = 0.25
    spatial[16:, :16] = 0.5
    spatial[16:, 16:] = 0.75
    pattern = np.repeat(
        np.array([0.0, 1.0, 0.25, 0.5, 0.75], np.float32), [8, 8, 16, 16, 16]
    ).reshape(8, 8)
    redistributed = np.tile(pattern, (4, 4))
    np.testing.assert_array_equal(
        np.sort(spatial.ravel()), np.sort(redistributed.ravel())
    )
    valid = np.ones((32, 32), dtype=bool)
    chosen, receipt = masked._spatial_activity(spatial, valid)
    expected = np.zeros_like(valid)
    expected[:16, :16] = True
    np.testing.assert_array_equal(chosen, expected)
    assert (
        receipt["active_sector_count"] == 1 and not receipt["fallback_all_valid_cells"]
    )
    other, fallback = masked._spatial_activity(redistributed, valid)
    np.testing.assert_array_equal(other, valid)
    assert fallback["active_sector_count"] == 0 and fallback["fallback_all_valid_cells"]
    # A hole in the only active sector must never be filled by the fallback.
    valid[0, 0] = False
    other, fallback = masked._spatial_activity(spatial, valid)
    np.testing.assert_array_equal(other, valid)
    assert fallback["complete_valid_sector_count"] == 3


def test_partial_pixel_mask_rejects_whole_original_b2_cell_and_keeps_phase():
    image = source(1080, 1100)
    roi = (35, 27, 1077, 1069)
    selection = build_metering_mask(
        image.shape, roi, exclude=[{"type": "rectangle", "bounds": [37, 29, 38, 30]}]
    )
    result = masked.analyze_native_masked_meters(
        image,
        DEFAULT_WORKSPACE_CONFIG,
        frozen(image, roi, selection_mask=selection),
        identity(image),
    )
    r = result.receipt
    assert r["grid_origin_source_xy"] == [35, 27] and r["grid_block_size"] == 2
    assert r["grid_shape"] == [521, 521]
    assert r["available_pixel_area"] == 1042**2 - 1
    assert r["supported_pixel_area"] == 1042**2 - 4
    assert r["valid_grid_cell_count"] == 521**2 - 1


def test_small_fragmented_grid_has_explicit_safe_fallback():
    image = source(24, 36)
    box = (15, 0, 17, 24)
    result = masked.analyze_native_masked_meters(
        image,
        DEFAULT_WORKSPACE_CONFIG,
        frozen(image, excluded_rois=[box]),
        identity(image),
    )
    for key in ("normalized_texture", "raw_log_texture"):
        assert result.receipt[key]["fallback_all_valid_cells"]
        assert result.receipt[key]["fallback_reason"] == "no-complete-valid-sectors"


def test_complete_cell_support_below_required_fraction_is_refused():
    image = source(1040, 1040)
    # Reject one pixel column out of 32. The pixel mask retains >95%, but
    # conservatively dropping each touched 2x2 cell retains <95%.
    rectangles = [
        {"type": "rectangle", "bounds": [x, 0, x + 1, 1040]} for x in range(0, 1040, 32)
    ]
    selection = build_metering_mask(image.shape, (0, 0, 1040, 1040), exclude=rectangles)
    bundle = frozen(image, selection_mask=selection, min_area_fraction=0.95)
    with pytest.raises(ValueError, match="complete valid"):
        masked.analyze_native_masked_meters(
            image, DEFAULT_WORKSPACE_CONFIG, bundle, identity(image)
        )


def test_scalar_packet_has_no_second_block_median_or_spatial_texture_selection():
    packet = np.empty((4096, 1, 3), dtype=np.float32)
    packet[:2048] = -3.0
    packet[2048:] = -1.0
    # Long dimension would request b=4, but width1<b makes the original
    # prefilter return the identical array. Rust then has ws=0 at any block.
    assert masked.norm._block_median_grid(packet) is packet
    assert masked.norm.measure_textural_range_from_log(packet, None, 0.0) == 2.0
    bounds = masked.norm.LogNegativeBounds((-3.0,) * 3, (-1.0,) * 3)
    assert masked.norm.measure_shadow_point_from_log(packet, bounds, None, 0.0) == 1.0
    assert (
        masked.norm.measure_highlight_point_from_log(packet, bounds, None, 0.0) == 0.0
    )


def test_validate_does_not_repeat_any_auxiliary_or_density_meter(monkeypatch):
    image = source()
    bundle = frozen(image)
    result = masked.analyze_native_masked_meters(
        image, DEFAULT_WORKSPACE_CONFIG, bundle, identity(image)
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Validation may not repeat measurement")

    for name in (
        "prefilter_log_grid",
        "measure_anchor_from_log",
        "measure_textural_range_from_log",
        "measure_neutral_axis_from_log",
        "measure_shadow_point_from_log",
        "measure_highlight_point_from_log",
    ):
        monkeypatch.setattr(masked.norm, name, forbidden)
    monkeypatch.setattr(snapshot, "analyze_zonal_density", forbidden)
    assert masked.validate_native_masked_result(
        result, image, DEFAULT_WORKSPACE_CONFIG, bundle, identity(image)
    )
    result.metrics["metered_anchor"] += 0.01
    with pytest.raises(ValueError, match="binding changed"):
        masked.validate_native_masked_result(
            result, image, DEFAULT_WORKSPACE_CONFIG, bundle, identity(image)
        )


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("exposure", "diffusion", 0.1),
        ("exposure", "contrast_mask_strength", 0.1),
        ("lab", "clahe_strength", 0.1),
        ("geometry", "rotation", 90),
        ("process", "crosstalk_strength", 0.1),
        ("process", "white_point_offset", 0.1),
        ("process", "use_cast_average", True),
        ("process", "fade_density_shift", 0.1),
        ("retouch", "dust_remove", True),
    ],
)
def test_unsupported_options_fail_explicitly(section, field, value):
    image = source()
    config = replace(
        DEFAULT_WORKSPACE_CONFIG,
        **{
            section: replace(
                getattr(DEFAULT_WORKSPACE_CONFIG, section), **{field: value}
            )
        },
    )
    with pytest.raises(ValueError):
        masked.analyze_native_masked_meters(
            image, config, frozen(image), identity(image)
        )


def test_masked_grid_uses_symmetric_three_pixel_cells_on_even_sensor():
    image = source(96, 2122)
    roi = (0, 0, 2122, 96)
    # Width 2122 leaves one column at b=3. NegPy removes two on each edge.
    selection = build_metering_mask(
        image.shape, roi, exclude=[{"type": "rectangle", "bounds": [0, 0, 2, 96]}]
    )
    result = masked.analyze_native_masked_meters(
        image, DEFAULT_WORKSPACE_CONFIG, frozen(image, roi, selection_mask=selection), identity(image)
    )
    assert result.receipt["grid_shape"] == [32, 706]
    assert result.receipt["grid_origin_source_xy"] == [2, 0]
    assert result.receipt["supported_pixel_area"] == 2118 * 96
    from negpy.features.exposure.models import EXPOSURE_CONSTANTS
    expected = (image[:, 2:-2] >= EXPOSURE_CONSTANTS["scan_clip_level"]).mean(axis=(0, 1))
    np.testing.assert_array_equal(result.metrics["scan_clip_fractions"], expected)
