"""Cross-resolution gain reuse retains sensor coordinates and frozen profiles."""

from copy import deepcopy
import json

import negpy_core
import numpy as np
import pytest

from pure_rgb.flatfield import attach_calibration, compatibility, sensor_mapping
from pure_rgb.native import sha256
from pure_rgb.raw_flatfield import apply_standard_flatfield, map_gain_to_sensor
from pure_rgb.raw_validity import StandardCropPlan
from negpy.features.flatfield.models import FlatFieldConfig
from negpy.kernel.image.logic import apply_exif_orientation
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG


def capture(shape=(32, 48, 3), *, origin=None, canvas=None, **extra):
    value = dict(sensor_shape=list(shape), make="Panasonic", model="DC-S1H", **extra)
    if canvas is not None:
        value["raw_geometry"] = dict(raw_shape=list(canvas), visible_origin_raw=list(origin or (0, 0)))
    return value


def gain_values():
    yy, xx = np.indices((8, 12), dtype=np.float32)
    return np.stack([.7 + xx / 30, .9 + yy / 35, 1 + xx / 40 + yy / 50], axis=2)


def test_same_camera_full_field_accepts_resolution_and_ignores_file_bytes(monkeypatch):
    reference = capture()
    target = capture((64, 96, 3))
    monkeypatch.setattr("pure_rgb.flatfield.capture_info", lambda path: target)
    report = compatibility(dict(capture=reference), ["small-file.RW2", "large-file.RW2"])
    assert report["checked"] and not report["warnings"]
    assert len(report["sensor_mappings"]) == 2
    assert report["sensor_mappings"][0]["camera_verified"]
    assert report["sensor_mappings"][0]["method"] == "normalized-full-sensor-resize"
    original = gain_values()
    assert map_gain_to_sensor(original, report["sensor_mappings"][0]) is original


@pytest.mark.parametrize("shape", [(32, 48, 3), (64, 96, 3)])
def test_different_camera_is_rejected_even_when_resolution_matches(monkeypatch, shape):
    target = capture(shape)
    target["model"] = "DC-S5"
    monkeypatch.setattr("pure_rgb.flatfield.capture_info", lambda path: target)
    with pytest.raises(ValueError, match="相机型号"):
        compatibility(dict(capture=capture()), ["other.RW2"])


def test_legacy_same_size_remains_compatible_but_unknown_camera_cannot_cross_resolution(monkeypatch):
    reference = dict(sensor_shape=[32, 48, 3])
    target = deepcopy(reference)
    monkeypatch.setattr("pure_rgb.flatfield.capture_info", lambda path: target)
    assert compatibility(dict(capture=reference), ["legacy.RW2"])["checked"]
    target["sensor_shape"] = [64, 96, 3]
    with pytest.raises(ValueError, match="相同相机型号"):
        compatibility(dict(capture=reference), ["legacy.RW2"])


@pytest.mark.parametrize("target", [
    capture((32, 40, 3)),
    capture((48, 32, 3)),
    capture((16, 24, 3), focal_length=50, focal_length_35mm=75),
    capture((16, 24, 3), digital_zoom=2),
])
def test_uncertain_aspect_and_exif_crop_never_stretch_full_reference(target):
    reference = capture(focal_length=50, focal_length_35mm=50, digital_zoom=0)
    with pytest.raises(ValueError, match="裁切|比例"):
        sensor_mapping(reference, target)


def test_exif_equivalent_rounding_allows_same_native_aps_c_coverage():
    reference = capture(focal_length=32, focal_length_35mm=48)
    target = capture((64, 96, 3), focal_length=70, focal_length_35mm=105)
    assert sensor_mapping(reference, target)["method"] == "normalized-full-sensor-resize"


def test_explicit_off_center_sensor_crop_matches_full_sensor_oracle_without_mutation():
    reference = capture(canvas=(40, 60), origin=(4, 3))
    target = capture((16, 24, 3), canvas=(40, 60), origin=(10, 7),
                     focal_length=50, focal_length_35mm=75)
    mapping = sensor_mapping(reference, target)
    assert mapping["method"] == "explicit-raw-canvas-crop"
    assert mapping["reference_roi_normalized_xyxy"] == [6 / 48, 4 / 32, 30 / 48, 20 / 32]
    gain = gain_values()
    original = gain.copy()
    gain.flags.writeable = False
    mapped = map_gain_to_sensor(gain, mapping)
    # Independent Native full-reference resize followed by the physical crop.
    expected = negpy_core.resize_linear(original, (48, 32))[4:20, 6:30]
    np.testing.assert_allclose(mapped, expected, rtol=2e-7, atol=2e-7)
    np.testing.assert_array_equal(gain, original)
    assert not gain.flags.writeable and mapped.flags.c_contiguous
    wrong = negpy_core.resize_linear(original, (24, 16))
    assert np.max(np.abs(mapped - wrong)) > .05


def test_crop_reference_cannot_extrapolate_out_to_full_sensor():
    reference = capture((16, 24, 3), canvas=(40, 60), origin=(10, 7))
    target = capture(canvas=(40, 60), origin=(4, 3))
    with pytest.raises(ValueError, match="未覆盖"):
        sensor_mapping(reference, target)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_mapping_precedes_exif_orientation_and_output_crop(monkeypatch, orientation):
    from negpy.features.flatfield import logic
    from negpy.features.flatfield.logic import GainEntry

    mapping = sensor_mapping(capture(canvas=(32, 48)), capture((16, 24, 3), canvas=(32, 48), origin=(6, 4)))
    mapped = map_gain_to_sensor(gain_values(), mapping)
    monkeypatch.setattr(logic, "_resolve", lambda profile: GainEntry(mapped, "mapped", True))
    plan = StandardCropPlan((16, 24, 3), (16, 24), (0, 0), (2, 3, 20, 14), (2, 3, 20, 14))
    x0, y0, x1, y1 = plan.oriented_full_roi(orientation)
    image = np.full((y1 - y0, x1 - x0, 3), 1.5, np.float32)
    actual, receipt = apply_standard_flatfield(
        image, FlatFieldConfig(True, "mapped"), plan,
        orientation=orientation, full_sensor_shape=[16, 24, 3],
    )
    expected = apply_exif_orientation(mapped, orientation)[y0:y1, x0:x1] * 1.5
    np.testing.assert_array_equal(actual, expected)
    assert receipt["reference_full_sensor_shape"] == [16, 24, 3]
    assert np.max(actual) > 1, "Full floating-point headroom must survive flatfield"


def test_attach_binds_target_shape_keeps_frozen_reference_and_rejects_mixed_triplet(tmp_path, monkeypatch):
    from negpy.features.flatfield import logic

    reference = capture()
    target = capture((64, 96, 3))
    provenance = dict(version=1, capture=reference)
    path = tmp_path / "reference.npz"
    gain = gain_values()
    np.savez_compressed(path, gain=gain, layout="sensor", pure_rgb_provenance=json.dumps(provenance))
    digest = sha256(path)
    monkeypatch.setattr("pure_rgb.flatfield.capture_info", lambda name: target)
    config, report = attach_calibration(DEFAULT_WORKSPACE_CONFIG, dict(path=str(path), sha256=digest), tmp_path, ["R", "G", "B"])
    assert report["provenance"]["capture"]["sensor_shape"] == [64, 96, 3]
    assert report["reference_provenance"] == provenance
    assert report["sensor_mapping"]["method"] == "normalized-full-sensor-resize"
    np.testing.assert_array_equal(logic._resolve(config.flatfield.profile_id).gain, gain)
    assert sha256(path) == digest
    monkeypatch.setattr("pure_rgb.flatfield.capture_info", lambda name: reference if name == "R" else target)
    with pytest.raises(ValueError, match="同一 RGB 组"):
        attach_calibration(DEFAULT_WORKSPACE_CONFIG, dict(path=str(path), sha256=digest), tmp_path, ["R", "G", "B"])


@pytest.mark.parametrize("region", [None, [-.1, 0, 1, 1], [0, 0, 1.1, 1], [0, 0, float("nan"), 1]])
def test_mapping_never_clamps_an_invalid_reference_region(region):
    with pytest.raises(ValueError):
        map_gain_to_sensor(gain_values(), dict(target_sensor_shape=[16, 24, 3], reference_roi_normalized_xyxy=region))
