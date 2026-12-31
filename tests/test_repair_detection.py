"""Software dust detection is independent of the photograph's grading pipeline."""

import pytest

from pure_rgb import workflow_render
from pure_rgb.repair_detection import DetectionSettings, detection_summary

pytest_plugins = ("headroom_preview_fixtures",)


def test_detection_choices_and_availability(tmp_path, preview_application):
    panel = DetectionSettings()
    panel.backend = tmp_path
    panel.show()
    assert panel.options() == dict(polarity="auto", detect="dust,scratches,fibers", sensitivity=1)
    assert "0.4.11" in panel.hint.text()
    (tmp_path / "src").mkdir()
    (tmp_path / "src/film-dust-v8.cjs").touch()
    panel.choices["dust"].click()
    assert "FibreNet + v8" in panel.hint.text()
    panel.choices["fibers"].click()
    assert not panel.sensitivity.isEnabled() and "不使用" in panel.hint.text()
    panel.choices["patches"].click()
    panel.polarity.setCurrentIndex(panel.polarity.findData("dark"))
    assert not panel.choices["patches"].isEnabled()
    assert panel.options()["detect"] == "scratches"
    panel.polarity.setCurrentIndex(panel.polarity.findData("bright"))
    assert panel.options()["detect"] == "scratches,patches"
    panel.close()


@pytest.mark.parametrize("status,description", [
    ("predicted", "已检测"), ("cached", "已复用"), ("unavailable", "已回退"),
])
def test_detection_summary_is_evidence_based(status, description):
    model = dict(status=status, polarity="bright", input="complement-proxy")
    summary, details = detection_summary(dict(stats=dict(film_dust=model, learned_fibre_map=True)))
    assert description in summary and "白色灰尘" in summary and "FibreNet" in summary
    assert "反色近似" in details
    assert "已检测" not in detection_summary({})[0]


def test_settings_are_frozen_for_save_and_cancel(headroom_window, generated_triplet, monkeypatch):
    window = headroom_window
    recipe, _ = generated_triplet
    monkeypatch.setattr(window.live, "submit", lambda req: None)
    window.project.add_photo(recipe["raw"], "rgb")
    window.project.set_recipe(recipe)
    job = window.project.enqueue()
    directory = window.project.workspace.root / "runs" / job["id"]
    workflow_render.render(dict(recipe=job["recipe"], inputs=job["inputs"],
                               directory=str(directory), only_mode="native"))
    window.project.completed(job["id"])
    window.set_stage(4)
    window.sync_controls()
    panel = window.repair_detection
    seen = []
    monkeypatch.setattr(window.tasks, "start", seen.append)
    for box in panel.choices.values():
        box.setChecked(False)
    assert not window.repair_button.isEnabled()
    window.start_repair()
    assert not seen
    panel.choices["fibers"].click()
    panel.polarity.setCurrentIndex(panel.polarity.findData("dark"))
    panel.sensitivity.setValue(135)
    assert window.repair_button.isEnabled()
    window.repair_button.click()
    assert len(seen) == 1 and seen[0]["action"] == "repair_prepare"
    assert (seen[0]["detect"], seen[0]["sensitivity"], seen[0]["polarity"]) == ("fibers", 1.35, "dark")
    assert seen[0]["revision"] == seen[0]["source"]["sha256"]
    window.repair_preparing.detection_options = panel.options()
    window.pending_repair_save = job["id"]
    panel.choices["dust"].click()
    window._resume_repair_save(job["id"])
    assert len(seen) == 2 and seen[1]["detect"] == "fibers"
    window.pending_repair_save = job["id"]
    window._cancel_repair_prepare()
    window._resume_repair_save(job["id"])
    assert len(seen) == 2 and window.repair_preparing is None
