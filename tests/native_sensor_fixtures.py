"""Synthetic camera identities and sensor planes for Native viewport and density tests."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pure_rgb import live_worker, raw_import, workflow_render
from pure_rgb.native import sha256
from pure_rgb.raw_validity import StandardCropPlan
from pure_rgb.workspace import checked_recipe


@pytest.fixture
def generated_standard_input(tmp_path, monkeypatch):
    from negpy.features.retouch.models import RetouchConfig
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
    from negpy.services.rendering.image_processor import ImageProcessor

    monkeypatch.setenv("NEGPY_USER_DIR", str(tmp_path / "initial-state"))
    paths = [str(tmp_path / f"{role}.RW2") for role in "RGB"]
    for role, path in zip("RGB", paths):
        Path(path).write_bytes(
            ("Generated test identity, no RAW raster: " + role).encode()
        )
    inputs = [
        {"role": role, "path": path, "sha256": sha256(path)}
        for role, path in zip("RGB", paths)
    ]
    plan = StandardCropPlan(
        (104, 144, 3), (108, 160), (4, 2), (8, 6, 140, 102), (4, 4, 136, 100)
    )
    yy, xx = np.mgrid[:104, :144]
    frames = {}
    for band, path in enumerate(paths):
        value = 1800 + xx * 170 + yy * 115 + ((xx // 13 + yy // 9) % 2) * 2500
        frames[path] = np.stack(
            [
                value * (0.8 + 0.08 * band) + channel * (120 + band * 95)
                for channel in range(3)
            ],
            axis=-1,
        ).astype(np.uint16)
    generated_plane_reads, factory_policies, processors = [], [], []

    def generated_decode(processor, path, linear_raw, **kwargs):
        assert linear_raw and kwargs["wb_override"] == [1, 1, 1, 1]
        assert kwargs["highlight_mode"] == 0 and not kwargs["fast"]
        generated_plane_reads.append(path)
        return frames[path], {"orientation": 1, "cam_xyz": None}

    monkeypatch.setattr(ImageProcessor, "_decode_sensor_rgb", generated_decode)
    monkeypatch.setattr(
        raw_import,
        "inspect_raw_header",
        lambda path: {"plan": plan, "orientation": 1, "camera": ["generated", "test"]},
    )
    original_factory = raw_import.create_processor

    def factory(policy="legacy-v1", **kwargs):
        factory_policies.append(policy)
        processor = original_factory(policy, **kwargs)
        processors.append(processor)
        return processor

    config = replace(
        DEFAULT_WORKSPACE_CONFIG,
        process=replace(
            DEFAULT_WORKSPACE_CONFIG.process,
            linear_raw=True,
            highlight_reconstruction=0,
        ),
        rgbscan=replace(
            DEFAULT_WORKSPACE_CONFIG.rgbscan,
            enabled=True,
            green_path=paths[1],
            blue_path=paths[2],
            align=False,
        ),
        retouch=RetouchConfig(),
    )

    def open_generated(selected_paths, *, raw_import="legacy-v1",
                       configure_source=None, decode_cache=None, frozen_roles=None, authenticated_inputs=None):
        assert selected_paths == paths
        if frozen_roles is not None:
            assert frozen_roles == inputs
        if authenticated_inputs is not None:
            from pure_rgb.raw_import import file_identity

            for record in inputs:
                assert authenticated_inputs[record["path"], record["sha256"]] == file_identity(record["path"])
        processor = factory(raw_import)
        document = config.to_dict() if decode_cache is not None else None
        initial_config = (
            configure_source(processor, config, deepcopy(inputs))
            if configure_source else config
        )
        if decode_cache is not None and decode_cache.records == inputs:
            restored = decode_cache.restore(
                processor, document, paths[0], initial_config
            )
            if restored is not None:
                return processor, initial_config, restored, deepcopy(inputs)
        source, ir, color_space = processor._load_source_f32(paths[0], initial_config)
        if decode_cache is not None and decode_cache.records == inputs:
            decode_cache.store(
                processor, document, paths[0], source, ir, color_space
            )
        return processor, initial_config, source, deepcopy(inputs)

    monkeypatch.setattr(workflow_render, "open_triplet", open_generated)
    monkeypatch.setattr(live_worker, "create_processor", factory)
    yield paths, inputs, generated_plane_reads, factory_policies, processors
    for processor in processors:
        processor.cleanup()
        processor.destroy_all()


@pytest.fixture
def wide_standard_input(generated_standard_input, monkeypatch):
    from negpy.services.rendering.image_processor import ImageProcessor

    paths, inputs, *_ = generated_standard_input
    # Stretch the generated sensor width past the real fit sample threshold.
    scale = 12
    decode = ImageProcessor._decode_sensor_rgb
    header = raw_import.inspect_raw_header(paths[0])
    plan = header["plan"]
    h, w, channels = plan.source_shape
    rh, rw = plan.raw_shape
    left, top = plan.visible_origin_raw
    x0, y0, x1, y1 = plan.visible_roi
    wide_plan = replace(
        plan, source_shape=(h, w * scale, channels), raw_shape=(rh, rw * scale),
        visible_roi=(x0 * scale, y0, x1 * scale, y1),
        raw_roi=(x0 * scale + left, y0 + top, x1 * scale + left, y1 + top),
    )

    def wide_decode(*args, **kwargs):
        pixels, metadata = decode(*args, **kwargs)
        return np.repeat(pixels, scale, axis=1), metadata

    monkeypatch.setattr(ImageProcessor, "_decode_sensor_rgb", wide_decode)
    monkeypatch.setattr(raw_import, "inspect_raw_header", lambda path: {**header, "plan": wide_plan})
    base = checked_recipe(dict(raw=paths, raw_import="standard-crop-v1", density="negpy",
                              measurement_method="negpy", roi=[30, 9, 1450, 84], crop=False))
    return base, inputs
