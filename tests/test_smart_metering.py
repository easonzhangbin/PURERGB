from dataclasses import replace

import numpy as np
import pytest
from negpy.features.exposure import normalization as norm
from negpy.features.process.models import ProcessMode, per_channel_point_offsets
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG

from pure_rgb.immutable_source_v44 import ImmutableSourceCertificate
from pure_rgb.measurement_method import original_window
from pure_rgb.smart_metering import smart_density_window, smart_pixel_support
from pure_rgb.workflow_ui_model import metering_document


ROI = (18, 12, 1144, 168)


def source():
    y, x = np.mgrid[:180, :1160]
    log_t = -0.3 - 1.15 * x / 1160 - 0.07 * np.sin(y / 18)
    return np.ascontiguousarray(
        10.0 ** (log_t[..., None] * [1.03, 0.98, 1.12]), dtype=np.float32
    )


def endpoints(window):
    return np.array((window.log_dense, window.log_thin))


def test_unmasked_exact_native_including_a_mask_outside_roi():
    image = source()
    config = DEFAULT_WORKSPACE_CONFIG
    native = original_window(image, config, ROI)
    for meter in (
        None,
        metering_document(),
        metering_document(excluded_rois=[[0, 2, 6, 7]]),
        metering_document(include=[dict(type="rectangle", bounds=list(ROI))]),
    ):
        smart = smart_density_window(image, config, ROI, meter)
        assert smart.provider == native.provider
        np.testing.assert_array_equal(endpoints(smart), endpoints(native))
        assert smart_pixel_support(image.shape, ROI, meter) is None


@pytest.mark.parametrize(
    "luma_clip,color_clip,matrix",
    [(0.0, 1.0, False), (1.4, 3.0, True), (-0.02, -0.03, True)],
)
def test_weighted_endpoints_match_pixel_expansion_in_upstream_solver(
    luma_clip, color_clip, matrix
):
    # Full cells represent four source pixels. Only the odd mask edges
    # contribute individual RGB triplets, including mixtures above 1.0.
    image = source()
    image[34:90, 800:1032, 1] *= 4.7
    doc = metering_document(excluded_rois=[[85, 33, 302, 91]])
    cfg = DEFAULT_WORKSPACE_CONFIG
    cfg = replace(
        cfg,
        process=replace(
            cfg.process,
            luma_range_clip=luma_clip,
            color_range_clip=color_clip,
            crosstalk_strength=0.63 if matrix else 0.0,
            white_point_trim_blue=0.015,
            black_point_offset=-0.012,
        ),
    )
    x, y, x1, y1 = ROI
    h, w = y1 - y, x1 - x
    mask = smart_pixel_support(image.shape, ROI, doc)
    cells = mask.reshape(h // 2, 2, w // 2, 2)
    full = cells.all(axis=(1, 3))
    mixed = cells.any(axis=(1, 3)) & ~full
    edge = np.repeat(np.repeat(mixed, 2, axis=0), 2, axis=1) & mask
    logs = norm.to_log_density(image[y:y1, x:x1])
    grid = norm._block_median_grid(logs)
    # Independent small oracle literally expands the area-weighted population.
    population = np.concatenate((np.repeat(grid[full], 4, axis=0), logs[edge])).reshape(
        -1, 1, 3
    )
    packet = norm.unmix_log_image(
        population, norm.effective_crosstalk_matrix(cfg.process, ProcessMode.C41)
    )
    base = norm.analyze_log_exposure_bounds_from_log(
        packet, None, 0.0, luma_clip, color_clip
    )
    actual = smart_density_window(image, cfg, ROI, doc)
    np.testing.assert_allclose(
        actual.metadata["base_log_dense"], base.floors, atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        actual.metadata["base_log_thin"], base.ceils, atol=1e-6, rtol=0
    )
    wp, bp = per_channel_point_offsets(cfg.process)
    np.testing.assert_allclose(
        endpoints(actual),
        [np.array(base.floors) + wp, np.array(base.ceils) + bp],
        atol=1e-6,
        rtol=0,
    )
    assert actual.metadata["selected_pixels"] == int(mask.sum())


def test_thin_real_highlight_survives_when_adjacent_bad_pixels_change():
    image = source()
    doc = metering_document(excluded_rois=[[519, 32, 580, 140]])
    cfg = DEFAULT_WORKSPACE_CONFIG
    no_line = smart_density_window(image, cfg, ROI, doc)
    # x=518 shares its 2x2 cell with the excluded column at x=519.
    image[32:140, 518] = 0.0025
    with_line = smart_density_window(image, cfg, ROI, doc)
    assert max(np.abs(np.subtract(with_line.log_dense, no_line.log_dense))) > 0.75
    assert with_line.metadata["edge_pixels"] == 108
    image[32:140, 519:580] = [np.nan, 0.99, 0.000001]
    poisoned = smart_density_window(image, cfg, ROI, doc)
    np.testing.assert_array_equal(endpoints(poisoned), endpoints(with_line))
    image[40, 518] = [np.nan, 0.29, 0.1]
    with pytest.raises(ValueError, match="无效"):
        smart_density_window(image, cfg, ROI, doc)


def test_freeze_local_base_before_manual_endpoints_and_point_trims():
    image = source()
    doc = metering_document(excluded_rois=[[89, 33, 302, 91]])
    cfg = DEFAULT_WORKSPACE_CONFIG
    masked = smart_density_window(image, cfg, ROI, doc)
    cfg = replace(
        cfg,
        process=replace(
            cfg.process, manual_dmax=(-2.4, -2.3, -2.2), white_point_offset=0.035
        ),
    )
    actual = smart_density_window(image, cfg, ROI, doc)
    assert actual.metadata["base_log_dense"] == masked.metadata["base_log_dense"]
    offsets, _ = per_channel_point_offsets(cfg.process)
    expected = np.array(cfg.process.manual_dmax) + offsets
    np.testing.assert_allclose(actual.log_dense, expected)
    assert not np.allclose(actual.log_dense, actual.metadata["base_log_dense"])


def test_reuses_certificate_prefilter_on_changed_selection():
    with_source = ImmutableSourceCertificate.create(source())
    try:
        for box in ([100, 36, 400, 104], [95, 40, 360, 101]):
            smart_density_window(
                with_source.source,
                DEFAULT_WORKSPACE_CONFIG,
                ROI,
                metering_document(excluded_rois=[box]),
            )
        assert with_source.grid_misses == 1
        assert with_source.grid_hits >= 1
    finally:
        with_source.close()


def test_supplied_mask_never_falls_back_to_entire_frame():
    image = source()
    doc = metering_document(excluded_rois=[list(ROI)])
    with pytest.raises(ValueError, match="有效采样不足"):
        smart_density_window(image, DEFAULT_WORKSPACE_CONFIG, ROI, doc)
    doc = metering_document(exclude=[dict(type="ellipse", bounds=[85, 33, 302, 91])])
    cfg = DEFAULT_WORKSPACE_CONFIG
    positive = replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.BW))
    with pytest.raises(ValueError, match="彩色负片"):
        smart_density_window(image, positive, ROI, doc)


def test_odd_roi_smart_mask_uses_same_centre_and_outer_rows_as_negpy():
    image = source()
    cfg = DEFAULT_WORKSPACE_CONFIG
    roi = (18, 12, 1145, 169)
    # A 2x2 cell on odd dimensions discards the centre line on each axis.
    yy, xx = np.delete(np.arange(157), 78), np.delete(np.arange(1127), 563)
    doc = metering_document(excluded_rois=[[87, 31, 264, 95], [808, 100, 949, 152]])
    support = smart_pixel_support(image.shape, roi, doc)[np.ix_(yy, xx)]
    blocks = support.reshape(78, 2, 563, 2)
    full, any_kept = blocks.all(axis=(1, 3)), blocks.any(axis=(1, 3))
    mixed = np.repeat(np.repeat(any_kept & ~full, 2, axis=0), 2, axis=1)
    logs = norm.to_log_density(image[12:169, 18:1145])
    packet = np.concatenate((np.repeat(norm._block_median_grid(logs)[full], 4, axis=0),
                             logs[np.ix_(yy, xx)][mixed & support])).reshape(-1, 1, 3)
    expected = norm.analyze_log_exposure_bounds_from_log(
        packet, None, 0.0, cfg.process.luma_range_clip, cfg.process.color_range_clip
    )
    actual = smart_density_window(image, cfg, roi, doc)
    assert actual.metadata["selected_pixels"] == support.sum()
    np.testing.assert_allclose(actual.metadata["base_log_dense"], expected.floors, atol=1e-6, rtol=0)
    np.testing.assert_allclose(actual.metadata["base_log_thin"], expected.ceils, atol=1e-6, rtol=0)
