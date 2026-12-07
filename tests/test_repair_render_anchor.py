"""Dust review may adopt only authenticated, full-resolution Native grading."""
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from pure_rgb import repair_render_anchor, workflow_render
from pure_rgb.draft_preview import _anchor_recipe
from pure_rgb.workflow_ui_model import metering_document, smart_meter_document

pytest_plugins = ("headroom_preview_fixtures",)


def test_full_dust_source_matches_fresh_render_and_rejects_stale_evidence(
    generated_triplet, tmp_path, monkeypatch
):
    recipe, inputs = generated_triplet
    recipe.update(measurement_method="smart_zonal", smart_metering=smart_meter_document(metering_document(), "off", []),
                  native_controls={"version": 1, "values": {"exposure.negative_headroom_strength": .8}},
                  exposure_ev=.2, crop=True)
    origin = tmp_path / "live" / "draft-analysis" / "active"
    producer = dict(recipe=_anchor_recipe(recipe, "native"), inputs=inputs, only_mode="native",
                    directory=str(origin), transient_preview=True)
    report = workflow_render.render(producer)
    offer = repair_render_anchor.offer_for_anchor(dict(mode="native", owned=True, directory=origin, manifest=report))
    assert offer
    live = SimpleNamespace(directory=origin.parent.parent, repair_source_offer=offer)
    lease, ticket = repair_render_anchor.borrow_offer(live, tmp_path)
    assert lease and ticket
    shutil.rmtree(origin)
    events = []
    monkeypatch.setattr(workflow_render, "event", lambda name, **kw: events.append(name))

    def render(name, *, current=recipe, ticket=None):
        events.clear()
        req = dict(recipe=current, inputs=inputs, only_mode="native", directory=str(tmp_path / name))
        if ticket:
            req["repair_render_anchor"] = ticket
        return workflow_render.render(req)["results"]["native"]

    with lease as pinned:
        expected = render("fresh")
        exact = render("warm", ticket=ticket)
        assert (exact["sha256"], exact["icc_sha256"]) == (expected["sha256"], expected["icc_sha256"])
        assert {"dust_render_full_native_reused", "dust_render_diagnostics_reused"} <= set(events)
        different = {**recipe, "native_controls": {"version": 1, "values": {"exposure.negative_headroom_strength": .4}}}
        reference = render("different-fresh", current=different)
        assert render("different", current=different, ticket=ticket)["sha256"] == reference["sha256"]
        assert "dust_render_diagnostics_reused" in events and "dust_render_full_native_reused" not in events
        (Path(pinned) / "native.tiff").write_bytes(b"changed TIFF")
        assert render("modified-tiff", ticket=ticket)["sha256"] == expected["sha256"]
        assert "dust_render_full_native_reused" not in events
        (Path(pinned) / "manifest.json").write_text("{}")
        assert render("modified-manifest", ticket=ticket)["sha256"] == expected["sha256"]
        assert "dust_render_diagnostics_reused" not in events
        Path(inputs[0]["path"]).unlink()
        with pytest.raises((FileNotFoundError, ValueError)):
            render("offline", ticket=ticket)
