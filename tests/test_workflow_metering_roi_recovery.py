"""Reopen Build 75 drafts after a tiny density selection was autosaved."""

from copy import deepcopy

import pytest

from pure_rgb.workflow_ui_model import WorkflowProject, metering_document, spatial_document
from pure_rgb.workspace import write_json


BAD_ROI = [12, 8, 19, 10]


@pytest.fixture
def project(tmp_path):
    captures = [tmp_path / (role + ".RW2") for role in "RGB"]
    for path in captures:
        path.write_bytes(path.name.encode("ascii"))
    result = WorkflowProject(tmp_path / "project", create=True)
    result.add_photo(captures, "rgb")
    return result


def _complete_measurement(project):
    job = project.enqueue()
    directory = project.workspace.root / "runs" / job["id"]
    geometry = [60, 100, 3]
    # These tests reopen staged metadata. Rendering real RAWs is independent
    # of the persisted workspace/manifest contract exercised here.
    write_json(directory / "manifest.json", dict(
        state="complete", recipe=job["recipe"], inputs=job["inputs"],
        roi=job["recipe"]["roi"] or [5, 5, 95, 55], source_shape=geometry,
        results={"native": dict(path=str(directory / "native.tiff"), sha256="a" * 64,
                                shape=geometry, icc_sha256="b" * 64)},
    ))
    project.completed(job["id"])


def _store_legacy_roi(project, roi):
    photo = project.photo()
    photo["measurement"]["roi"] = list(roi)
    for draft in photo["drafts"].values():
        draft["roi"] = list(roi)
    project.save()


def test_bad_roi_reopens_on_last_completed_measurement_across_engines(project):
    _complete_measurement(project)
    previous = [13, 9, 66, 41]
    project.set_recipe({**project.recipe(), "roi": previous})
    _complete_measurement(project)
    for engine in ("nikon", "flex", "native"):
        project.select_engine(engine)
    project.set_recipe({**project.recipe(), "exposure_ev": -0.5, "crop": True,
                        "output_roi": [2, 4, 88, 55]})
    original = deepcopy(project.photo()["drafts"])
    _store_legacy_roi(project, BAD_ROI)
    before = project.path.read_bytes()
    worker_history = project.workspace.path.read_bytes()
    reopened = WorkflowProject(project.workspace.root)
    assert reopened.photo()["analysis_roi"] != previous
    assert reopened.photo()["measurement"]["roi"] == previous
    assert reopened.photo()["drafts"] == original
    assert reopened.path.read_bytes() == before
    assert reopened.workspace.path.read_bytes() == worker_history
    reopened.save()
    assert WorkflowProject(project.workspace.root).photo()["drafts"] == original


def test_restores_import_region_and_removes_only_linked_zonal_include(project):
    _complete_measurement(project)
    photo = project.photo()
    frame = photo["analysis_roi"]
    keep = dict(type="ellipse", bounds=[20, 12, 80, 52])
    bad = dict(type="rectangle", bounds=BAD_ROI)
    avoid = dict(type="rectangle", bounds=[14, 26, 23, 34])
    spatial = spatial_document(metering_document(include=[bad, keep], exclude=[avoid]), "off")
    project.set_recipe({**project.recipe(), "measurement_method": "zonal", "native_spatial_controls": spatial})
    _store_legacy_roi(project, BAD_ROI)
    reopened = WorkflowProject(project.workspace.root)
    assert reopened.recipe()["roi"] == frame
    meter = reopened.recipe()["native_spatial_controls"]["metering"]
    assert meter["include"] == [keep]
    assert meter["exclude"] == [avoid]
    reopened.select_engine("nikon")
    assert reopened.recipe()["density_metering"]["metering"] == meter


def test_unmeasured_photo_recovers_to_automatic_detection(project):
    assert project.photo()["analysis_roi"] is None
    _store_legacy_roi(project, BAD_ROI)
    reopened = WorkflowProject(project.workspace.root)
    assert reopened.recipe()["roi"] is None
    assert reopened.photo()["initial_job"] is None


@pytest.mark.parametrize("roi", [BAD_ROI, [0, 5, 16, 20], [0, 0, 101, 40]])
def test_invalid_measurement_never_alters_draft_or_history(project, roi):
    _complete_measurement(project)
    before = deepcopy(project.photo())
    before_file = project.path.read_bytes()
    with pytest.raises(ValueError):
        project.set_recipe({**project.recipe(), "roi": roi}, confirmed_frame=True)
    assert project.photo() == before
    assert project.path.read_bytes() == before_file
    assert not project.can_undo()
    project.set_recipe({**project.recipe(), "roi": [3, 4, 19, 20]})
    assert WorkflowProject(project.workspace.root).recipe()["roi"] == [3, 4, 19, 20]


def test_reimporting_unloaded_bw_photo_recovers_without_altering_print_settings(project, tmp_path):
    raw = tmp_path / "black-and-white.dng"
    raw.write_bytes(b"single source identity")
    bw = project.add_photo([raw], "bw")
    _complete_measurement(project)
    imported = list(bw["analysis_roi"])
    project.set_recipe({**project.recipe(), "exposure_ev": -0.5})
    _store_legacy_roi(project, BAD_ROI)
    project.remove_photo(bw)
    reopened = WorkflowProject(project.workspace.root)
    reopened.add_photo([raw], "bw")
    assert reopened.recipe()["roi"] == imported
    assert reopened.recipe()["exposure_ev"] == -0.5
