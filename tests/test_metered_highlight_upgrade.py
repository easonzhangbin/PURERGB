"""Build 79 completed TIFFs must not stand in for the new local highlight render."""

from copy import deepcopy
from types import SimpleNamespace

from pure_rgb.draft_preview import DraftPreview, _saved_color_valid
from pure_rgb.metered_highlights import metering_binding
from pure_rgb.metered_highlight_policy import METERED_HIGHLIGHT_RENDER_POLICY
from pure_rgb.native_headroom import HEADROOM_STRENGTH, NATIVE_HEADROOM_POLICY
from pure_rgb.output_orientation_cache import cached_preview
from pure_rgb.workflow_ui_model import WorkflowProject, metering_document, spatial_document
from pure_rgb.workspace import write_json
from smart_zonal_fixtures import add_photo


def test_stale_native_matte_refreshes_edited_export_review_and_live_orientation(tmp_path):
    project = WorkflowProject(tmp_path / "project", create=True)
    photo = add_photo(project, tmp_path, "negative")
    roi = photo["analysis_roi"]
    settings = {**project.recipe(), "measurement_method": "zonal",
                "native_spatial_controls": spatial_document(metering_document(), "off")}
    shape = {"type": "rectangle", "bounds": roi}
    settings["metered_highlight_area"] = dict(version=1, source_shape=photo["source_shape"],
                                              binding=metering_binding(settings), include=[shape])
    settings["native_controls"] = dict(version=1, values={HEADROOM_STRENGTH: .5})
    project.set_recipe(settings)
    job = project.enqueue()
    recipe = job["recipe"]
    folder = project.workspace.root / "runs" / job["id"]
    manifest = dict(state="complete", recipe=recipe, inputs=job["inputs"], roi=roi,
                    results={"native": dict(path=str(folder / "native.tiff"), sha256="a" * 64,
                                             shape=photo["source_shape"], icc_sha256="b" * 64)},
                    source_shape=photo["source_shape"],
                    native_spatial_processing={"highlight_evidence": {"version": 1, "regions": [{"shape": shape}]}})
    manifest_path = folder / "manifest.json"
    write_json(manifest_path, manifest)
    project.completed(job["id"])
    previous = manifest_path.read_bytes()
    assert project.native_render_updates() == ("highlight",)
    assert project.dirty() and "render" in project.export_items(tmp_path)[0]
    assert manifest_path.read_bytes() == previous
    assert not _saved_color_valid(manifest, "native")
    assert _saved_color_valid(manifest, "flex-endpoint") and _saved_color_valid(manifest, "cool-shared-rgb")
    assert "highlight_evidence" not in project.metering_receipt()
    assert "highlight_evidence" not in DraftPreview._metering_receipt(manifest, "native")
    # Exercise exactly the orientation entry point used by live_worker.
    worker = SimpleNamespace(recipe=recipe, manifest=manifest)
    direction = dict(version=1, quarter_turns=1, flip_horizontal=False, flip_vertical=False)
    assert cached_preview(worker, {**recipe, "output_orientation": direction}, "native", False) is None

    for base, local in ((1., .8), (0., 0.)):
        dormant = deepcopy(manifest)
        dormant["recipe"]["metered_highlight_area"]["base_strength"] = base
        dormant["recipe"]["native_controls"]["values"][HEADROOM_STRENGTH] = local
        # A dormant local matte may still render a nonzero global shoulder.
        assert _saved_color_valid(dormant, "native") == (base == 0.)
    stale = deepcopy(manifest)
    stale["recipe"]["metered_highlight_area"]["binding"] = "e" * 64
    assert _saved_color_valid(stale, "native")
    manifest["metered_highlight_render_policy"] = METERED_HIGHLIGHT_RENDER_POLICY
    assert not _saved_color_valid(manifest, "native")
    manifest["results"]["native"]["native_headroom_policy"] = NATIVE_HEADROOM_POLICY
    write_json(manifest_path, manifest)
    assert _saved_color_valid(manifest, "native")
    assert project.native_render_updates() == () and not project.dirty()
    assert "record" in project.export_items(tmp_path)[0]
