"""Authenticated dust sidecars survive real healing after output geometry edits."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import ImageCms
import pytest
import tifffile

from pure_rgb import repair_pipeline, repair_replay
from pure_rgb.native import sha256
from pure_rgb.output_orientation import orient_codes
from pure_rgb.preview_data import verified_pixels
from pure_rgb.repair_plan import make_plan, validate_frame
from pure_rgb.workflow_ui_model import base_recipe
from pure_rgb.workspace import write_json
from test_repair_replay import backend  # noqa: F401


@pytest.fixture
def review(tmp_path, backend):  # noqa: F811
    """A confirmed original TIFF/mask with complete provenance, not a forged plan."""
    raw = []
    for role in "RGB":
        path = tmp_path / (role + ".RW2")
        path.write_bytes(("Geometry replay source identity " + role).encode())
        raw.append(str(path))
    recipe = base_recipe(raw, "rgb")
    recipe["roi"] = [0, 0, 64, 64]
    y, x = np.mgrid[:64, :64]
    original = np.stack([9000 + 37 * x + 29 * y + 1700 * c for c in range(3)], axis=-1).astype(np.uint16)
    current = np.rint(original.astype(np.float32) * np.array([1.5, 1.3, 1.1]) + 2300).astype(np.uint16)
    mask = np.zeros((64, 64), np.uint8)
    mask[29:34, 30:35] = 255
    original[mask > 0] = current[mask > 0] = 65535
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    old_path, cleaned_path, mask_path = (tmp_path / name for name in (
        "reviewed-original.tiff", "reviewed-cleaned.tiff", "reviewed-mask.tiff"))
    repair_replay._write_tiff(old_path, original, icc)
    cleaned = original.copy()
    cleaned[mask > 0] = 18000
    repair_replay._write_tiff(cleaned_path, cleaned, icc)
    tifffile.imwrite(mask_path, mask, photometric="minisblack", metadata=None)
    source = dict(path=str(old_path), sha256=sha256(old_path), shape=[64, 64, 3],
                  icc_sha256=sha256_bytes(icc))
    receipt = dict(state="confirmed", source=source, revision=source["sha256"], backend=backend,
        preview=dict(path=str(cleaned_path), sha256=sha256(cleaned_path), shape=[64, 64, 3],
                     icc_sha256=source["icc_sha256"], mask_path=str(mask_path),
                     mask_sha256=sha256(mask_path), outside_mask_changed_pixels=0),
        edits=dict(strokes=[dict(kind="add", radius=3, points=[[32, 31]])], excludedRegions=[]))
    receipt_path, manifest_path = tmp_path / "receipt.json", tmp_path / "manifest.json"
    manifest = dict(state="complete", recipe=recipe, roi=list(recipe["roi"]),
                    source_shape=[64, 64, 3],
                    inputs=[dict(role=role, path=path, sha256=sha256(path))
                            for role, path in zip("RGB", raw)],
                    raw_import_receipt=dict(source_pixels_sha256="1" * 64, geometry_token="2" * 64),
                    results=dict(native=source))
    write_json(receipt_path, receipt)
    write_json(manifest_path, manifest)
    plan = make_plan(receipt_path, manifest_path, "native")
    return dict(root=tmp_path, plan=plan, recipe=recipe, manifest=manifest,
                pixels=current, mask=mask, icc=icc,
                evidence=[old_path, cleaned_path, mask_path, receipt_path, manifest_path,
                          *(Path(path) for path in raw)])


def sha256_bytes(value):
    import hashlib

    return hashlib.sha256(value).hexdigest()


def _recipe(review, change):
    recipe = deepcopy(review["recipe"])
    recipe.update(crop=True, output_roi=[5, 7, 59, 57])
    if change in ("crop-turn-flip", "straighten-crop-turn"):
        recipe["output_orientation"] = dict(version=1, quarter_turns=1,
                                            flip_horizontal=True, flip_vertical=False)
    if change == "straighten-crop-turn":
        recipe["post_controls"] = {"native": dict(version=1, values={
            "geometry.fine_rotation": -7.5, "geometry.crop_to_valid": True})}
    return recipe


def _render_geometry(pixels, mask, recipe):
    """Use the actual NegPy processors as the output and coverage oracle."""
    from negpy.domain.interfaces import PipelineContext
    from negpy.features.geometry.models import GeometryConfig
    from negpy.features.geometry.processor import CropProcessor, GeometryProcessor
    from negpy.features.process.models import ProcessMode

    x0, y0, x1, y1 = recipe["output_roi"]
    pixels = pixels[y0:y1, x0:x1].copy()
    coverage = mask[y0:y1, x0:x1].copy()
    values = recipe.get("post_controls", {}).get("native", {}).get("values", {})
    if values:
        config = GeometryConfig(fine_rotation=values["geometry.fine_rotation"],
                                crop_to_valid=values["geometry.crop_to_valid"])

        def process(frame):
            context = PipelineContext(original_size=frame.shape[:2], scale_factor=1,
                process_mode=ProcessMode.C41, wants_uv_grid=False, cache_stages=False,
                readback_metrics=False)
            actual = GeometryProcessor(config).process(frame, context)
            return CropProcessor(config).process(actual, context)

        pixels = np.rint(np.clip(process(pixels.astype(np.float32) / 65535), 0, 1) * 65535).astype(np.uint16)
        mask_rgb = np.repeat((coverage.astype(np.float32) / 255)[..., None], 3, axis=2)
        coverage = (process(mask_rgb)[..., 0] > 0).astype(np.uint8) * 255
    if recipe.get("output_orientation"):
        pixels = orient_codes(pixels, recipe["output_orientation"])
        coverage = orient_codes(np.repeat(coverage[..., None], 3, axis=2).astype(np.uint16),
                                recipe["output_orientation"])[..., 0].astype(np.uint8)
    return pixels, coverage


@pytest.mark.parametrize("change", ["crop", "crop-turn-flip", "straighten-crop-turn"])
def test_real_render_and_export_keep_hidden_dust_on_the_transformed_pixels(review, change):
    recipe = _recipe(review, change)
    pixels, expected_mask = _render_geometry(review["pixels"], review["mask"], recipe)
    before = {path: path.read_bytes() for path in review["evidence"]}
    baseline_path = review["root"] / "edited-baseline.tiff"
    repair_replay._write_tiff(baseline_path, pixels, review["icc"])
    source = dict(path=str(baseline_path), sha256=sha256(baseline_path), shape=list(pixels.shape),
                  icc_sha256=sha256_bytes(review["icc"]))
    manifest = {**deepcopy(review["manifest"]), "recipe": recipe, "results": dict(native=source)}
    plan_before = deepcopy(review["plan"])
    record = repair_pipeline.render_repair(dict(repair_plan=review["plan"]), manifest, source, "native",
        directory=review["root"] / "derived", on_progress=lambda event: None)

    actual, icc = verified_pixels(record)
    actual_mask = tifffile.imread(record["mask_path"])
    assert actual.shape == pixels.shape and icc == review["icc"]
    assert actual_mask.shape == actual.shape[:2]
    np.testing.assert_array_equal(actual_mask, expected_mask)
    np.testing.assert_array_equal(actual[expected_mask == 0], pixels[expected_mask == 0])
    assert np.any(actual[expected_mask > 0] != pixels[expected_mask > 0])
    assert sha256(record["mask_path"]) == record["mask_sha256"]
    assert record["mask_path"] != review["plan"]["mask_path"]
    assert record["repair_plan"] == review["plan"] == plan_before
    assert record["repair_replay"]["mask_pixels"] == np.count_nonzero(expected_mask)
    assert record["outside_mask_changed_pixels"] == record["repair_replay"]["detector_calls"] == 0
    assert repair_pipeline.export_record(manifest, "native", repair_required=True) is record
    assert sha256(baseline_path) == source["sha256"]
    assert {path: path.read_bytes() for path in before} == before


def test_crop_excluding_all_reviewed_dust_preserves_a_real_empty_mask_without_detection(review, monkeypatch):
    recipe = {**review["recipe"], "crop": True, "output_roi": [0, 0, 16, 16]}
    pixels, expected_mask = _render_geometry(review["pixels"], review["mask"], recipe)
    mapping = validate_frame(review["plan"], recipe, review["manifest"], "native")
    monkeypatch.setattr(repair_replay, "_run_helper", lambda *args: pytest.fail("empty crop must not rerun healing"))
    path = review["root"] / "empty-crop.tiff"
    repair_replay._write_tiff(path, pixels, review["icc"])
    record = repair_replay.replay_record(dict(path=str(path), sha256=sha256(path)), review["plan"],
        directory=review["root"] / "empty-derived", frame_mapping=mapping)
    actual, _ = verified_pixels(record)
    np.testing.assert_array_equal(actual, pixels)
    np.testing.assert_array_equal(tifffile.imread(record["mask_path"]), expected_mask)
    assert record["repair_replay"]["mask_pixels"] == record["repair_replay"]["changed_pixels"] == 0


def test_real_viewport_repair_uses_the_exact_current_output_phase_for_both_comparison_frames(review):
    recipe = _recipe(review, "straighten-crop-turn")
    full, full_mask = _render_geometry(review["pixels"], review["mask"], recipe)
    output_size = list(full.shape[1::-1])
    viewport = dict(x=3, y=5, width=32, height=33, sample_step=2, output_size=output_size)
    pixels, expected = full[5:38:2, 3:35:2], full_mask[5:38:2, 3:35:2]
    assert np.count_nonzero(expected)
    reference = np.clip(pixels.astype(np.uint32) + 1300, 0, 65535).astype(np.uint16)
    original, compared = pixels.copy(), reference.copy()
    session = SimpleNamespace(manifest=review["manifest"], sample_step=2,
                              output_size=output_size, viewport_result=viewport)
    request = dict(mode="native", draft_recipe=recipe, repair_plan=review["plan"],
                   directory=str(review["root"] / "viewport"))
    actual, actual_reference, provenance = repair_pipeline.preview_repair(
        request, session, pixels, reference, review["icc"], on_progress=lambda event: None)
    np.testing.assert_array_equal(pixels, original)
    np.testing.assert_array_equal(reference, compared)
    np.testing.assert_array_equal(actual[expected == 0], original[expected == 0])
    np.testing.assert_array_equal(actual_reference[expected == 0], compared[expected == 0])
    assert np.any(actual[expected > 0] != original[expected > 0])
    assert np.any(actual_reference[expected > 0] != compared[expected > 0])
    assert provenance["quality"] == "screen-approximation"
    assert provenance["grid"]["x"] == 3 and provenance["grid"]["y"] == 5
    assert provenance["grid"]["sample_step"] == 2
    assert provenance["mask_pixels"] == np.count_nonzero(expected)
    assert provenance["outside_mask_changed_pixels"] == provenance["detector_calls"] == 0


def test_a_forged_original_geometry_is_rejected_before_healing(review, monkeypatch):
    recipe = _recipe(review, "crop-turn-flip")
    pixels, _ = _render_geometry(review["pixels"], review["mask"], recipe)
    mapping = validate_frame(review["plan"], recipe, review["manifest"], "native")
    mapping["source"]["orientation"] = dict(version=1, quarter_turns=0,
                                            flip_horizontal=True, flip_vertical=False)
    monkeypatch.setattr(repair_replay, "_run_helper", lambda *args: pytest.fail("forged geometry must not start the healer"))
    with pytest.raises(ValueError):
        repair_replay.replay_pixels(pixels, review["icc"], review["plan"],
            directory=review["root"] / "forged", frame_mapping=mapping)


def test_live_repair_reuses_mapped_coverage_only_on_identical_viewport(review, monkeypatch):
    from pure_rgb import repair_geometry
    from pure_rgb.repair_preview_worker import RepairPreviewWorker

    recipe = _recipe(review, "straighten-crop-turn")
    full, full_mask = _render_geometry(review["pixels"], review["mask"], recipe)
    size = list(full.shape[1::-1])
    worker = RepairPreviewWorker()
    session = SimpleNamespace(manifest=review["manifest"], sample_step=2, output_size=size,
                              repair_worker=worker)
    request = dict(mode="native", draft_recipe=recipe, repair_plan=review["plan"],
                   directory=str(review["root"]))
    sample = repair_geometry.sample_repair_mask
    mapped = []

    def sample_once(*args, **kwargs):
        mapped.append(kwargs["viewport"]["x"])
        return sample(*args, **kwargs)

    monkeypatch.setattr(repair_geometry, "sample_repair_mask", sample_once)
    try:
        for x in (3, 3, 4):
            session.viewport_result = dict(x=x, y=5, width=32, height=33, sample_step=2, output_size=size)
            pixels = full[5:38:2, x:x + 32:2]
            expected = full_mask[5:38:2, x:x + 32:2]
            actual, _, proof = repair_pipeline.preview_repair(
                request, session, pixels, pixels, review["icc"], on_progress=lambda _: None)
            assert proof["mask_pixels"] == np.count_nonzero(expected)
            np.testing.assert_array_equal(actual[expected == 0], pixels[expected == 0])
            assert proof["grid"]["x"] == x
        assert mapped == [3, 4]
    finally:
        worker.close()
