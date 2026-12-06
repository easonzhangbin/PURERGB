"""Native mode follows upstream rules and explicit legacy jobs keep their route."""

from dataclasses import replace

import numpy as np
import pytest

import pure_rgb  # noqa: F401
from negpy.domain.interfaces import PipelineContext
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.processor import NormalizationProcessor
from negpy.kernel.system.config import render_scale_factor
from pure_rgb.measurement_method import native_recipe, original_config, original_window
from pure_rgb.workflow_ui_model import metering_document, spatial_document
from pure_rgb.workspace import checked_recipe, freeze_render_request


pytest_plugins = ("native_sensor_fixtures",)


def linear_source():
    y, x = np.mgrid[:143, :191].astype(np.float32)
    value = .008 + .32 * (x / 190) ** 2 + .51 * (y / 142) ** 3
    return np.stack([value * .8, value * .65 + .02, value * .47 + .004], axis=-1)


@pytest.mark.parametrize('luma,color', [(0., 1.), (-.1, -1.), (.1, .2)])
def test_native_bounds_match_unchanged_processor_with_active_range_controls(luma, color):
    source = linear_source()
    roi = [17, 13, 172, 129]
    config = WorkspaceConfig()
    config = replace(config, process=replace(config.process, luma_range_clip=luma,
                                             color_range_clip=color))
    configured = original_config(config, roi, source.shape)
    context = PipelineContext(original_size=source.shape[:2],
                              scale_factor=render_scale_factor(source.shape),
                              process_mode=config.process.process_mode,
                              wants_uv_grid=False, cache_stages=False)
    NormalizationProcessor(configured.process).process(source, context)
    actual = original_window(source, config, roi)
    assert actual.log_dense == tuple(context.metrics['final_bounds'].floors)
    assert actual.log_thin == tuple(context.metrics['final_bounds'].ceils)
    assert actual.metadata['norm_density_range'] == context.metrics['norm_density_range']
    assert configured.exposure == config.exposure and configured.lab == config.lab
    assert configured.process.manual_dmin == config.process.manual_dmin


def test_range_controls_genuinely_change_native_bounds():
    source = linear_source()
    config = WorkspaceConfig()
    first = original_window(source, config, [0, 0, 191, 143])
    modified = replace(config, process=replace(config.process, luma_range_clip=-.2,
                                                color_range_clip=-1.))
    second = original_window(source, modified, [0, 0, 191, 143])
    assert first.log_dense != second.log_dense and first.log_thin != second.log_thin


def test_native_roi_grid_reuse_keeps_unmix_trims_and_roll_bounds_exact():
    from pure_rgb.immutable_source_v44 import ImmutableSourceCertificate

    rng = np.random.default_rng(23)
    # Cross the block-median threshold with an off-grid origin and a partial tail.
    source = rng.uniform(-.08, 1.24, size=(147, 1201, 3)).astype(np.float32)
    roi = [11, 13, 1178, 136]
    config = WorkspaceConfig()
    process = replace(config.process, white_point_trim_red=.03, black_point_trim_blue=-.04,
                      locked_floors=(-1.8, -2.0, -1.5), locked_ceils=(-.2, -.3, -.1))
    unmix = replace(process, crosstalk_strength=.8,
                    crosstalk_matrix=(1.1, -.1, 0., 0., 1.05, -.05, -.12, 0., 1.12),
                    luma_range_clip=-.1, color_range_clip=.22)
    certificate = ImmutableSourceCertificate.create(source)
    try:
        for case in (process, unmix, replace(unmix, use_luma_average=True,
                                            manual_dmin=(-.2, -.25, -.16)),
                     replace(unmix, use_luma_average=True, use_color_average=True)):
            cfg = replace(config, process=case)
            configured = original_config(cfg, roi, source.shape)
            context = PipelineContext(original_size=source.shape[:2],
                                      scale_factor=render_scale_factor(source.shape),
                                      process_mode=case.process_mode, wants_uv_grid=False,
                                      cache_stages=False)
            NormalizationProcessor(configured.process).process(source, context)
            for pixels in (source, certificate.source):
                actual = original_window(pixels, cfg, roi)
                assert actual.log_dense == tuple(context.metrics['final_bounds'].floors)
                assert actual.log_thin == tuple(context.metrics['final_bounds'].ceils)
                assert actual.metadata['norm_density_range'] == context.metrics['norm_density_range']
        assert certificate.grid_misses == 1 and certificate.grid_hits == 2
    finally:
        certificate.close()


def test_legacy_render_request_and_explicit_algorithm_remain_distinct(tmp_path):
    recipe = dict(raw=[str(tmp_path / (c + '.RW2')) for c in 'RGB'], roi=[0, 0, 80, 64],
                  density='negpy', paper='neutral', exposure_ev=0, crop=False, flatfield=None)
    recipe['native_spatial_controls'] = spatial_document(metering_document(), 'off')
    legacy = checked_recipe(recipe)
    for path in legacy['raw']:
        from pathlib import Path
        Path(path).write_bytes(b'generated source identity')
    assert 'measurement_method' not in legacy
    assert freeze_render_request(legacy)['recipe']['native_spatial_controls'] == legacy['native_spatial_controls']
    explicit = checked_recipe({**recipe, 'measurement_method': 'zonal'})
    native = checked_recipe(native_recipe(explicit))
    assert native['measurement_method'] == 'negpy' and 'native_spatial_controls' not in native
    assert native['roi'] == explicit['roi']
    with pytest.raises(ValueError, match='原生测量'):
        checked_recipe({**explicit, 'measurement_method': 'negpy'})


def test_original_point_controls_roundtrip_and_match_vendor(tmp_path):
    from pure_rgb.professional_controls import native_config
    from pure_rgb.workflow_advanced import advanced_groups, apply_advanced, advanced_values

    recipe = dict(raw=[str(tmp_path / (c + '.RW2')) for c in 'RGB'], roi=[0, 0, 191, 143],
                  density='negpy', paper='neutral', exposure_ev=0, crop=False,
                  flatfield=None, measurement_method='negpy')
    keys = [group.key for group in advanced_groups(recipe, 'native', False, 2)]
    assert keys == ['native_metering']
    recipe = apply_advanced(recipe, 'native', False, {'native_metering': {
        'process.white_point_offset': -.25, 'process.black_point_offset': -.11,
    }})
    assert advanced_values(recipe, 'native_metering') == {
        'process.white_point_offset': -.25, 'process.black_point_offset': -.11,
    }
    config = native_config(WorkspaceConfig(), recipe['native_controls'])
    assert config.process.white_point_offset == -.25 and config.process.black_point_offset == -.11
    original = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process,
                       white_point_offset=-.25, black_point_offset=-.11))
    assert original_window(linear_source(), config, recipe['roi']) == original_window(linear_source(), original, recipe['roi'])
    experimental = {**recipe, 'measurement_method': 'zonal',
                    'native_spatial_controls': spatial_document(metering_document(), 'off')}
    with pytest.raises(ValueError, match='白点'):
        checked_recipe(experimental)


def test_native_range_sliders_use_negpy_units_and_reach_the_pipeline(tmp_path):
    from pure_rgb.professional_controls import native_config
    from pure_rgb.workflow_advanced import advanced_values, apply_advanced

    recipe = checked_recipe(dict(raw=[str(tmp_path / (c + '.RW2')) for c in 'RGB'],
        roi=[17, 13, 172, 129], measurement_method='negpy'))
    changed = apply_advanced(recipe, 'native', False, {'native_metering': {
        'process.luma_range_clip': -10., 'process.color_range_clip': -100.,
        'process.white_point_offset': -.25, 'process.black_point_offset': -.11,
    }})
    config = native_config(WorkspaceConfig(), changed['native_controls'])
    assert config.process.luma_range_clip == pytest.approx(-3.981071705534969e-6)
    assert config.process.color_range_clip == 1e-6
    assert advanced_values(changed, 'native_metering') == pytest.approx({
        'process.luma_range_clip': -10., 'process.color_range_clip': -100.,
        'process.white_point_offset': -.25, 'process.black_point_offset': -.11,
    })
    reference = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process,
        luma_range_clip=-3.981071705534969e-6, color_range_clip=1e-6,
        white_point_offset=-.25, black_point_offset=-.11))
    assert original_window(linear_source(), config, recipe['roi']) == original_window(linear_source(), reference, recipe['roi'])
    assert apply_advanced(changed, 'native', False, {'native_metering': {}}) == recipe


def test_native_point_edits_match_full_export_in_a_live_session(tmp_path, generated_standard_input):
    from copy import deepcopy
    from pathlib import Path
    from pure_rgb import live_worker, workflow_render
    from pure_rgb.native import native_export, sha256
    from pure_rgb.cli import inspect_tiff
    from pure_rgb.preview_data import verified_pixels
    from pure_rgb.professional_controls import native_config

    paths, inputs, _, _, _ = generated_standard_input
    base = checked_recipe(dict(raw=paths, raw_import='standard-crop-v1',
        measurement_method='negpy', roi=[12, 9, 112, 84], paper='kodak_2383', crop=False))
    original = workflow_render.render(dict(recipe=base, inputs=inputs,
        directory=str(tmp_path / 'native-default'), only_mode='native'))
    manifest = Path(tmp_path / 'native-default/manifest.json')
    document = dict(version=1, values={'process.white_point_offset': -.25,
                                      'process.black_point_offset': -.11,
                                      'process.luma_range_clip': -3.981071705534969e-6,
                                      'process.color_range_clip': 1e-6})
    changed = checked_recipe({**base, 'native_controls': document})
    exported = workflow_render.render(dict(recipe=changed, inputs=inputs,
        directory=str(tmp_path / 'native-edited'), only_mode='native'))
    saved, saved_icc = verified_pixels(exported['results']['native'])
    unchanged, _ = verified_pixels(original['results']['native'])
    assert not np.array_equal(saved, unchanged)
    frozen = manifest.read_bytes()
    session = live_worker.Session(manifest, sha256(manifest), tmp_path / 'native-session')
    try:
        preview, _, icc = session.render(dict(mode='native', full_resolution=True,
            controls=dict(measurement_method='negpy', native_controls=deepcopy(document))))
        np.testing.assert_array_equal(preview, saved)
        assert icc == saved_icc
        config = native_config(session.config, document)
        config = original_config(config, exported['roi'], session.source.shape)
        expected, _ = native_export(session.processor, config, inputs)
        assert session.native_print == session.processor.pure_native_print
        assert session.native_print['auto_density'] and session.native_print['auto_grade']
        oracle, oracle_icc = inspect_tiff(expected)
        np.testing.assert_array_equal(saved, oracle)
        assert saved_icc == oracle_icc
        assert manifest.read_bytes() == frozen
    finally:
        session.processor.cleanup()
        session.processor.destroy_all()


@pytest.mark.parametrize("density", ["negpy", "percentile"])
def test_native_only_creative_edits_measure_and_export_once(
    tmp_path, generated_standard_input, monkeypatch, density,
):
    from pathlib import Path
    from pure_rgb import workflow_render

    paths, inputs, *_ = generated_standard_input
    recipe = checked_recipe(dict(raw=paths, raw_import="standard-crop-v1",
        measurement_method="negpy", density=density, roi=[12, 9, 112, 84],
        paper="kodak_2383", crop=True,
        native_controls=dict(version=1, values={"exposure.density": 1.27})))
    request = dict(recipe=recipe, inputs=inputs)
    full = workflow_render.render(
        {**request, "directory": str(tmp_path / "with-reference")}, emit_callback=lambda **_: None,
    )
    exports = []
    measures = []
    original_export = workflow_render.native_export
    original_window = workflow_render.original_window

    def count_export(processor, config, records):
        exports.append(config)
        return original_export(processor, config, records)

    def count_measure(source, config, roi):
        measures.append(config.process)
        return original_window(source, config, roi)

    def overwritten_legacy_window(*args, **kwargs):
        pytest.fail("The explicit original NegPy route has no legacy density window")

    monkeypatch.setattr(workflow_render, "native_export", count_export)
    monkeypatch.setattr(workflow_render, "original_window", count_measure)
    monkeypatch.setattr(workflow_render, "negpy_window", overwritten_legacy_window)
    monkeypatch.setattr(workflow_render, "percentile_window", overwritten_legacy_window)
    native = workflow_render.render(
        {**request, "only_mode": "native", "directory": str(tmp_path / "native-only")},
        emit_callback=lambda **_: None,
    )

    assert len(exports) == len(measures) == 1
    assert native["native_reference_config"] == full["native_reference_config"]
    assert native["native_metering_window"] == full["native_metering_window"]
    assert native["native_print"] == full["native_print"]
    # Exact final TIFF bytes include the pixels, ICC, DPI, crop and orientation tags.
    assert Path(native["results"]["native"]["path"]).read_bytes() == Path(
        full["results"]["native"]["path"]
    ).read_bytes()


def test_bw_keeps_existing_native_controls_without_exposing_unsupported_point_edits(tmp_path):
    from pure_rgb.workflow_ui_model import base_recipe
    from pure_rgb.workflow_advanced import advanced_groups

    recipe = base_recipe([str(tmp_path / 'bw.RW2')], 'bw')
    assert not any(group.key == 'native_metering'
                   for group in advanced_groups(recipe, 'native', True, 2))
    recipe['native_controls'] = dict(version=1, values={'process.white_point_offset': -.25})
    with pytest.raises(ValueError, match='黑白测量'):
        checked_recipe(recipe)
