"""Import integration: pre-registration selection, immutable sources and caches."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from pure_rgb import raw_import
from pure_rgb.raw_import import (
    LEGACY_IMPORT,
    STANDARD_IMPORT,
    StandardRawProcessor,
    create_processor,
    frozen_import_receipt,
    migrate_full_visible_recipe,
    validate_frozen_import,
)
from pure_rgb.raw_validity import StandardCropPlan
from pure_rgb.workspace import checked_recipe


@pytest.fixture
def synthetic_triplet(tmp_path, monkeypatch):
    from negpy.services.rendering.image_processor import ImageProcessor
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG

    paths = [str(tmp_path / f"{band}.RW2") for band in "RGB"]
    for path in paths:
        from pathlib import Path

        Path(path).write_bytes(b"synthetic-only")
    plan = StandardCropPlan(
        (80, 96, 3), (84, 104), (4, 2), (10, 6, 94, 78), (6, 4, 90, 76)
    )
    headers = {
        p: {"plan": plan, "orientation": 1, "camera": ["test", "camera"]} for p in paths
    }
    y, x = np.mgrid[:80, :96]
    frames = {
        p: np.stack(
            [1000 + band * 5000 + x * 31 + y * 57 + c * 73 for c in range(3)], axis=-1
        ).astype(np.uint16)
        for band, p in enumerate(paths)
    }
    # The tail and surrounding pixels must not enter any selected plane.
    for pixels in frames.values():
        pixels[-2:] = 65535
    decodes = []

    def decode(processor, path, linear_raw, **kwargs):
        assert linear_raw and kwargs["wb_override"] == [1, 1, 1, 1]
        assert kwargs["highlight_mode"] == 0 and not kwargs["fast"]
        assert kwargs["demosaic"] == "AHD"
        decodes.append(path)
        return frames[path], {
            "orientation": headers[path]["orientation"],
            "cam_xyz": None,
        }

    monkeypatch.setattr(
        raw_import, "inspect_raw_header", lambda p: deepcopy(headers[p])
    )
    monkeypatch.setattr(ImageProcessor, "_decode_sensor_rgb", decode)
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
    )
    return paths, frames, headers, config, decodes


@pytest.mark.parametrize("orientation", range(1, 9))
def test_crop_precedes_merge_and_shared_exif_is_applied_once(
    synthetic_triplet, orientation
):
    from negpy.kernel.image.logic import uint16_to_float32

    paths, frames, headers, config, decodes = synthetic_triplet
    for header in headers.values():
        header["orientation"] = orientation
    originals = {path: value.copy() for path, value in frames.items()}
    processor = create_processor(STANDARD_IMPORT)
    source, ir, _ = processor._load_source_f32(paths[0], config)
    channels = []
    operations = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }
    for band, path in enumerate(paths):
        selected = uint16_to_float32(originals[path][4:76, 6:90, band])
        expected = Image.fromarray(selected)
        if orientation in operations:
            expected = expected.transpose(operations[orientation])
        channels.append(np.array(expected))
    np.testing.assert_array_equal(source, np.stack(channels, axis=-1))
    assert source.dtype == np.float32 and ir is None and decodes == paths
    assert not source.flags.writeable
    for path in paths:
        np.testing.assert_array_equal(frames[path], originals[path])
    receipt = frozen_import_receipt(processor)
    assert receipt["registration"]["status"] == "disabled"
    assert receipt["decode"]["demosaic"] == "AHD"
    assert receipt["source_shape"] == list(source.shape)
    assert not receipt["raw_files_modified"] and not receipt["LibRaw_decoder_patched"]
    receipt["bands"][0]["role"] = "changed by caller"
    assert frozen_import_receipt(processor)["bands"][0]["role"] == "R"


def test_parallel_decode_matches_serial_pixels_and_receipt(synthetic_triplet, monkeypatch):
    paths, _, _, config, _ = synthetic_triplet
    monkeypatch.setattr(raw_import, "_raw_decode_workers", lambda shape: 1)
    serial = create_processor(STANDARD_IMPORT)
    expected, _, color = serial._load_source_f32(paths[0], config)
    receipt = frozen_import_receipt(serial)

    monkeypatch.setattr(raw_import, "_raw_decode_workers", lambda shape: 3)
    parallel = create_processor(STANDARD_IMPORT)
    actual, _, actual_color = parallel._load_source_f32(paths[0], config)
    np.testing.assert_array_equal(actual, expected)
    assert actual_color == color
    assert frozen_import_receipt(parallel) == receipt


def test_decode_workers_follow_cpu_and_available_memory(monkeypatch):
    from pure_rgb import workflow_exports

    monkeypatch.setenv("RAYON_NUM_THREADS", "6")
    monkeypatch.setattr(workflow_exports, "_available_memory", lambda: 16 * 1024**3)
    assert raw_import._raw_decode_workers((4000, 6000, 3)) == 3
    monkeypatch.setattr(workflow_exports, "_available_memory", lambda: 5 * 1024**3)
    assert raw_import._raw_decode_workers((4000, 6000, 3)) == 1
    monkeypatch.setattr(workflow_exports, "_available_memory", lambda: None)
    assert raw_import._raw_decode_workers((4000, 6000, 3)) == 1
    monkeypatch.setattr(workflow_exports, "_available_memory", lambda: 16 * 1024**3)
    monkeypatch.setenv("RAYON_NUM_THREADS", "1")
    assert raw_import._raw_decode_workers((4000, 6000, 3)) == 1


def test_cache_tracks_sibling_identity_even_if_mtime_and_size_stay_equal(
    synthetic_triplet,
):
    import os
    from pathlib import Path

    paths, frames, _, config, decodes = synthetic_triplet
    processor = create_processor(STANDARD_IMPORT)
    first, _, _ = processor._load_source_f32(paths[0], config)
    expected = first.copy()
    assert processor._load_source_f32(paths[0], config)[0] is first
    assert len(decodes) == 3
    stat = Path(paths[2]).stat()
    Path(paths[2]).write_bytes(b"synthetic-else")
    # ctime/inode must still guard a replacement whose mtime is restored.
    os.utime(paths[2], ns=(stat.st_atime_ns, stat.st_mtime_ns))
    frames[paths[2]] = frames[paths[2]] + np.uint16(17)
    second, _, _ = processor._load_source_f32(paths[0], config)
    assert len(decodes) == 6 and second is not first
    np.testing.assert_array_equal(first, expected)
    assert np.all(second[..., 2] > first[..., 2])


def test_geometry_mismatch_rejected_before_any_full_decode(synthetic_triplet):
    paths, _, headers, config, decodes = synthetic_triplet
    headers[paths[2]]["orientation"] = 6
    processor = create_processor(STANDARD_IMPORT)
    with pytest.raises(ValueError, match="geometry|EXIF"):
        processor._load_source_f32(paths[0], config)
    assert not decodes and processor._source_cache_value is None
    assert processor.pure_raw_import_receipt is None


def test_explicit_legacy_migration_preserves_full_roi_and_rejects_partial_output(
    synthetic_triplet,
):
    paths, _, _, config, _ = synthetic_triplet
    processor = create_processor(STANDARD_IMPORT)
    processor._load_source_f32(paths[0], config)
    receipt = frozen_import_receipt(processor)
    old = {
        "raw": paths,
        "roi": [12, 10, 80, 70],
        "output_roi": [10, 8, 84, 72],
        "density": "negpy",
    }
    migrated = migrate_full_visible_recipe(old, receipt)
    assert migrated["roi"] == [6, 6, 74, 66]
    assert migrated["output_roi"] == [4, 4, 78, 68]
    assert migrated["raw_import"] == STANDARD_IMPORT
    assert "raw_import" not in old
    with pytest.raises(ValueError, match="wholly within"):
        migrate_full_visible_recipe({**old, "output_roi": [0, 0, 96, 80]}, receipt)
    with pytest.raises(ValueError, match="full-visible output"):
        migrate_full_visible_recipe({**old, "crop": False}, receipt)
    with pytest.raises(ValueError, match="legacy-coordinate"):
        migrate_full_visible_recipe(migrated, receipt)


def test_frozen_analysis_cannot_replay_on_new_geometry(synthetic_triplet):
    paths, _, _, config, _ = synthetic_triplet
    processor = create_processor(STANDARD_IMPORT)
    source, _, _ = processor._load_source_f32(paths[0], config)
    manifest = {
        "recipe": {"raw_import": STANDARD_IMPORT},
        "source_shape": list(source.shape),
        "raw_import_receipt": frozen_import_receipt(processor),
    }
    validate_frozen_import(processor, manifest, source)
    original_token = manifest["raw_import_receipt"]["source_pixels_sha256"]
    manifest["raw_import_receipt"]["source_pixels_sha256"] = "different decoded pixels"
    with pytest.raises(ValueError, match="recompute analysis"):
        validate_frozen_import(processor, manifest, source)
    manifest["raw_import_receipt"]["source_pixels_sha256"] = original_token
    manifest["raw_import_receipt"]["geometry_token"] = "stale"
    with pytest.raises(ValueError, match="recompute analysis"):
        validate_frozen_import(processor, manifest, source)
    del manifest["raw_import_receipt"]
    with pytest.raises(ValueError, match="recompute analysis"):
        validate_frozen_import(processor, manifest, source)


def test_legacy_factory_and_missing_recipe_policy_keep_existing_semantics(
    synthetic_triplet,
):
    from negpy.services.rendering.image_processor import ImageProcessor

    paths, _, _, _, _ = synthetic_triplet
    assert type(create_processor()) is ImageProcessor
    assert type(create_processor(LEGACY_IMPORT)) is ImageProcessor
    assert isinstance(create_processor(STANDARD_IMPORT), StandardRawProcessor)
    recipe = checked_recipe({"raw": paths, "roi": None})
    assert "raw_import" not in recipe
    with pytest.raises(ValueError):
        create_processor("guess")
    with pytest.raises(ValueError):
        checked_recipe({**recipe, "raw_import": "guess"})


def test_half_size_and_nontriplet_fail_explicitly(synthetic_triplet):
    paths, _, _, config, _ = synthetic_triplet
    processor = create_processor(STANDARD_IMPORT)
    with pytest.raises(ValueError, match="half-size"):
        processor._load_source_f32(paths[0], config, fast_decode=True)
    single = replace(config, rgbscan=replace(config.rgbscan, enabled=False))
    with pytest.raises(ValueError, match="RGB triplet"):
        processor._load_source_f32(paths[0], single)


def test_flatfield_reference_binding_is_part_of_the_source_cache(
    synthetic_triplet, monkeypatch
):
    from negpy.features.flatfield import logic
    from negpy.kernel.image.logic import uint16_to_float32

    paths, frames, _, config, decodes = synthetic_triplet
    gain = np.linspace(0.7, 1.8, 3 * 5 * 3, dtype=np.float32).reshape(3, 5, 3)
    monkeypatch.setattr(
        logic, "_resolve", lambda profile: logic.GainEntry(gain, "fixed", True)
    )
    config = replace(
        config, flatfield=replace(config.flatfield, apply=True, profile_id="fixed")
    )
    processor = create_processor(STANDARD_IMPORT)
    with pytest.raises(ValueError, match="reference HWC shape"):
        processor._load_source_f32(paths[0], config)
    assert processor._source_cache_value is None
    processor.pure_flatfield_reference_shape = (80, 96, 3)
    source, _, _ = processor._load_source_f32(paths[0], config)
    full = uint16_to_float32(
        np.stack([frames[path][..., band] for band, path in enumerate(paths)], axis=-1)
    )
    expected = logic.apply_flatfield(full, config.flatfield, orientation=1)[4:76, 6:90]
    np.testing.assert_array_equal(source, expected)
    assert processor._load_source_f32(paths[0], config)[0] is source
    assert len(decodes) == 6
    processor.pure_flatfield_reference_shape = (72, 84, 3)
    with pytest.raises(ValueError, match="reference shape must match"):
        processor._load_source_f32(paths[0], config)
    assert len(decodes) == 9 and processor.pure_raw_import_receipt is None


def test_preview_prepare_failure_leaves_no_half_initialized_processor(
    tmp_path, monkeypatch
):
    from pure_rgb import live_worker
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
    from negpy.features.flatfield import logic

    session = live_worker.Session.__new__(live_worker.Session)
    session.recipe = {
        "raw": [str(tmp_path / f"{c}.RW2") for c in "RGB"],
        "raw_import": STANDARD_IMPORT,
        "flatfield": None,
    }
    pixels = np.zeros((6, 8, 3), np.float32)
    receipt = {
        "policy": STANDARD_IMPORT,
        "geometry_token": "expected",
        "source_pixels_sha256": "expected-pixels",
    }
    session.manifest = {
        "native_config": DEFAULT_WORKSPACE_CONFIG.to_dict(),
        "recipe": deepcopy(session.recipe),
        "source_shape": list(pixels.shape),
        "raw_import_receipt": receipt,
    }
    session.processor = session.source = session.config = session.export = None
    created = []

    class Prepared:
        def __init__(self, token):
            self.pure_raw_import_receipt = {**receipt, "geometry_token": token}

        def _load_source_f32(self, *args):
            return pixels, None, "working"

    def factory(*args, **kwargs):
        created.append(True)
        return Prepared("stale" if len(created) == 1 else "expected")

    monkeypatch.setattr(live_worker, "create_processor", factory)
    monkeypatch.setattr(logic, "set_gain_provider", lambda provider: None)
    monkeypatch.setenv("NEGPY_USER_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="recompute analysis"):
        session.prepare_raw()
    assert session.processor is None and session.source is None
    session.prepare_raw()
    assert session.processor is not None and session.source is pixels
    session.prepare_raw()
    assert len(created) == 2


def test_existing_recipe_editor_keeps_structural_import_policy_without_new_controls(
    synthetic_triplet, monkeypatch
):
    paths, _, _, _, _ = synthetic_triplet
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from pure_rgb.preview_ui import prepare_plugins
    from pure_rgb.recipe_dialog import RecipeDialog

    prepare_plugins()
    app = QApplication.instance() or QApplication([])
    initial = checked_recipe(
        {"raw": paths, "roi": [1, 2, 60, 50], "raw_import": STANDARD_IMPORT}
    )
    dialog = RecipeDialog([paths], initial=initial)
    assert dialog.recipes()[0]["raw_import"] == STANDARD_IMPORT
    dialog.reject()
    plain = RecipeDialog([paths])
    assert "raw_import" not in plain.recipes()[0]
    plain.reject()
    app.processEvents()


@pytest.mark.parametrize("tiled", [True, False])
def test_crop_probe_respects_cfa_phase_without_full_colour_map(monkeypatch, tmp_path, tiled):
    from types import SimpleNamespace
    import rawpy
    from negpy.features.rgbscan.logic import _scene_signature

    y, x = np.indices((77, 103))
    mosaic = (300 + 13 * y + x * x).astype(np.uint16)
    cfa = np.array([[1, 0], [2, 3]], np.uint8)
    colors = cfa[(y + 2) % 2, (x + 3) % 2]
    box = (3, 1, 100, 73)
    view = np.s_[1:73, 3:100]

    class Raw:
        sizes = SimpleNamespace(_asdict=lambda: dict(height=77, width=103, top_margin=2, left_margin=3))
        raw_pattern = cfa if tiled else None
        raw_image_visible = mosaic
        black_level_per_channel = [64] * 4

        def raw_color(self, row, col):
            return cfa[row % 2, col % 2]

        @property
        def raw_colors_visible(self):
            assert not tiled
            return colors

    from contextlib import nullcontext
    monkeypatch.setattr(rawpy, "imread", lambda path: nullcontext(Raw()))
    monkeypatch.setattr(raw_import, "plan_standard_crop", lambda *a, **k: SimpleNamespace(visible_roi=box))
    probe = raw_import.probe_standard_frame(tmp_path)
    expected = [mosaic[view][np.isin(colors[view], group)].mean() - 64 for group in ([0], [1, 3], [2])]
    np.testing.assert_allclose(probe.means, expected, rtol=1e-6)
    np.testing.assert_array_equal(probe.signature, _scene_signature(mosaic[view], 64))
