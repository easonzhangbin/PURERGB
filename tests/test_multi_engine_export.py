"""Per-photo TIFF deliveries keep independent engine recipes and retry receipts."""

from copy import deepcopy
from pathlib import Path

import pytest
from PyQt6.QtCore import Qt

from pure_rgb import workflow_ui_model
from pure_rgb.workflow_export_dialog import ExportEnginesDialog
from pure_rgb.workflow_exports import export_batch, remaining_export_items, retry_export_request
from pure_rgb.workflow_ui_model import RESULT_MODES, WorkflowProject
from pure_rgb.workspace import write_json


pytest_plugins = ("headroom_preview_fixtures",)


@pytest.fixture
def sources(tmp_path):
    paths = []
    for role in "RGB":
        path = tmp_path / (role + ".RW2")
        path.write_bytes(
            b"Synthetic identity fixture, not a camera RAW: " + role.encode()
        )
        paths.append(str(path))
    bw = tmp_path / "BW.DNG"
    bw.write_bytes(b"Synthetic single BW identity fixture, not a camera RAW")
    return paths, str(bw)


@pytest.fixture
def project(tmp_path, sources):
    project = WorkflowProject(tmp_path / "project", create=True)
    project.add_photo(sources[0], "rgb")
    return project


def saved_fixture(project):
    job = project.enqueue()
    directory = project.workspace.root / "runs" / job["id"]
    record = dict(
        path=str(directory / "native.tiff"),
        sha256="a" * 64,
        shape=[60, 100, 3],
        icc_sha256="b" * 64,
    )
    manifest = dict(
        state="complete",
        recipe=job["recipe"],
        inputs=job["inputs"],
        roi=[5, 5, 95, 55],
        source_shape=[60, 100, 3],
        results={"native": record, RESULT_MODES[project.photo()["engine"]]: record},
    )
    write_json(directory / "manifest.json", manifest)
    project.completed(job["id"])
    return job, record


@pytest.fixture
def export_source(tmp_path):
    import hashlib

    import numpy as np
    from PIL import ImageCms
    import tifffile

    path = tmp_path / "source.tiff"
    # Uncompressed 1.5MiB pixel payload, larger than one copy chunk.
    pixels = np.arange(256 * 1024 * 3, dtype=np.uint16).reshape(256, 1024, 3)
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    tifffile.imwrite(
        path,
        pixels,
        photometric="rgb",
        metadata=None,
        extratags=[(34675, 7, len(icc), icc, False)],
    )
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_selection_freezes_saved_dirty_and_unvisited_versions_without_switching(project, tmp_path):
    photo = project.photo()
    _, record = saved_fixture(project)
    project.select_engine("nikon")
    project.set_recipe({**project.recipe(), "exposure_ev": -.4})
    project.set_export_engines({photo["id"]: ["native", "nikon", "flex"]})
    restored = WorkflowProject(project.workspace.root)
    before = deepcopy(restored.data)
    items = restored.export_request(tmp_path)["items"]
    assert [item["mode"] for item in items] == list(RESULT_MODES.values())
    assert len({item["destination"] for item in items}) == 3
    assert items[0]["record"] == record
    assert items[1]["render"]["recipe"]["exposure_ev"] == -.4
    assert items[2]["render"]["recipe"]["exposure_ev"] == 0
    assert all(item["render"]["only_mode"] == item["mode"] for item in items[1:])
    assert restored.data == before and "flex" not in restored.photo()["drafts"]
    assert restored.photo()["engine"] == restored.color_engine() == "nikon"


def test_multiple_photos_follow_independent_routes_and_bw_rejects_color(project, sources, tmp_path):
    color = project.photo()["id"]
    bw = project.add_photo([sources[1]], "bw")["id"]
    project.select_photos([color, bw])
    project.set_export_engines({color: ["nikon", "flex"]})
    before = deepcopy(project.data)
    with pytest.raises(ValueError, match="不适用"):
        project.set_export_engines({color: ["native"], bw: ["nikon"]})
    assert project.data == before
    items = project.export_items(tmp_path)
    assert [(i["id"], i["mode"]) for i in items] == [
        (color, RESULT_MODES["nikon"]), (color, RESULT_MODES["flex"]), (bw, "native")]
    project.set_export_engines({color: []})
    assert "export_engines" not in project.photo(color)
    assert [i["mode"] for i in project.export_items(tmp_path)] == ["native", "native"]


def test_same_raw_and_gain_read_once_per_batch(project, monkeypatch, tmp_path):
    gain = tmp_path / "gain.npz"
    gain.write_bytes(b"gain")
    project.set_recipe({**project.recipe(), "flatfield": str(gain)})
    project.set_export_engines({project.photo()["id"]: list(RESULT_MODES)})
    seen = []
    digest = workflow_ui_model.sha256

    def counted(path):
        seen.append(path)
        return digest(path)

    monkeypatch.setattr(workflow_ui_model, "sha256", counted)
    items = project.export_items(tmp_path)
    assert sorted(seen) == sorted([*project.recipe()["raw"], str(gain)])
    assert all(i["render"]["inputs"] == items[0]["render"]["inputs"] for i in items)
    assert all(i["render"]["calibration"] == items[0]["render"]["calibration"] for i in items)


def test_export_page_uses_checkbox_choices_and_real_batch_settings(headroom_window, sources, monkeypatch):
    window = headroom_window
    monkeypatch.setattr(window, "load_records", lambda *args, **kwargs: None)
    monkeypatch.setattr(window, "request_preview", lambda *args, **kwargs: None)
    window.project.add_photo(sources[0], "rgb")
    saved_fixture(window.project)
    photo = window.project.photo()
    window.set_stage(5)
    before = window.project.photo()["engine"]

    def pick(dialog):
        assert dialog.choices() == {photo["id"]: []}
        for col in (2, 4):
            dialog.table.item(0, col).setCheckState(Qt.CheckState.Checked)
        return 1

    monkeypatch.setattr(ExportEnginesDialog, "exec", pick)
    window.export_engines_button.click()
    assert "2 份完整 TIFF" in window.export_note.text()
    requests = []
    monkeypatch.setattr(window.tasks, "start", requests.append)
    window.export_button.click()
    assert [i["mode"] for i in requests[0]["items"]] == ["native", RESULT_MODES["flex"]]
    assert window.project.photo()["engine"] == before
    reopened = WorkflowProject(window.project.workspace.root)
    assert reopened.photo()["export_engines"] == ["native", "flex"]
    dialog = ExportEnginesDialog([dict(reopened.photo(), source_mode="bw", export_engines=None)])
    assert not dialog.table.item(0, 3).flags() & Qt.ItemFlag.ItemIsEnabled


def test_partial_same_photo_conflict_retries_only_that_engine(tmp_path, export_source):
    targets = [tmp_path / f"photo_{engine}.tif" for engine in RESULT_MODES]
    targets[1].write_bytes(b"existing")
    items = [dict(id="photo", mode=mode, destination=str(path), record=export_source)
             for mode, path in zip(RESULT_MODES.values(), targets)]
    request = dict(action="export_batch", directory=str(tmp_path / "run"), items=items)
    result = export_batch(request, lambda event: None)
    assert {r["mode"] for r in result["saved"]} == {"native", RESULT_MODES["flex"]}
    assert result["errors"][0]["mode"] == RESULT_MODES["nikon"]
    failed = remaining_export_items(request, result)
    assert failed == items[1:2]
    old_receipt = {**result, "errors": [{"id": "photo", "message": "conflict"}]}
    assert remaining_export_items(request, old_receipt) == failed
    retry = retry_export_request({**request, "items": failed})
    done = export_batch(retry, lambda event: None)
    assert done["state"] == "complete" and targets[1].read_bytes() == b"existing"
    assert Path(done["saved"][0]["path"]).read_bytes() == Path(export_source["path"]).read_bytes()


def test_full_render_names_missing_raw_and_does_not_submit_job(tmp_path):
    project = WorkflowProject(tmp_path / "offline-project", create=True)
    paths = [tmp_path / f"band-{band}.RW2" for band in "RGB"]
    for path in paths:
        path.write_bytes(path.name.encode())
    project.add_photo([str(path) for path in paths], "rgb")
    paths[1].unlink()
    with pytest.raises(ValueError, match=r"G 通道原始 RAW.*band-G\.RW2"):
        project.enqueue()
    assert project.workspace.data["jobs"] == []


def test_unavailable_engine_names_the_failed_version_without_mutating_project(project, tmp_path, monkeypatch):
    def missing_flex():
        raise ValueError("Flex 已验证资源配方不可用")

    monkeypatch.setattr(workflow_ui_model, "flex_controls", missing_flex)
    project.set_export_engines({project.photo()["id"]: ["native", "flex"]})
    before = deepcopy(project.data)
    with pytest.raises(ValueError, match=r"R\.RW2.*FlexColor.*资源配方不可用"):
        project.export_request(tmp_path)
    assert project.data == before


def test_confirmed_review_only_replaces_its_own_saved_engine(project, tmp_path):
    from pure_rgb.workspace import write_json

    _, native_record = saved_fixture(project)
    project.select_engine("nikon")
    _, nikon_record = saved_fixture(project)
    cleaned = {**native_record, "path": str(tmp_path / "cleaned.tif"), "sha256": "c" * 64}
    receipt = tmp_path / "review.json"
    write_json(receipt, dict(state="confirmed", source=native_record, revision=native_record["sha256"],
                             preview=cleaned))
    project.workspace.data["repairs"] = [str(receipt)]
    project.set_export_engines({project.photo()["id"]: ["native", "nikon"]})
    items = project.export_items(tmp_path)
    assert [item["record"] for item in items] == [cleaned, nikon_record]
