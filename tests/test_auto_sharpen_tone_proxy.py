from copy import deepcopy
from types import SimpleNamespace

import pytest

from pure_rgb import native_original_preview as preview


@pytest.mark.parametrize("request_args,expected", [
    ({"tone_edit": True, "interactive_edge": 448}, True),
    ({"tone_edit": True, "interactive_edge": 448, "engine_proxy": True}, True),
    ({"tone_edit": True}, False),
    ({"full_resolution": True}, False),
    ({"viewport": {"sample_step": 1}}, False),
    ({"crop_locator": True}, False),
])
def test_auto_mask_recipe_only_changes_for_transient_frames(monkeypatch, request_args, expected):
    owner = SimpleNamespace(preview_quality={})
    recipe = {"native_controls": {"version": 1, "values": {
        "lab.sharpen_auto_masking": True, "lab.sharpen": .99, "exposure.print_exposure_ev": .2}}}
    unchanged = deepcopy(recipe)
    frame = object()

    def render(_owner, request, effective, mode, **kwargs):
        values = effective["native_controls"]["values"]
        assert values["lab.sharpen"] == (0 if expected else .99)
        assert values["exposure.print_exposure_ev"] == .2
        owner.preview_quality = {"interactive_frame": expected}
        return frame

    monkeypatch.setattr(preview, "_original_density_screen", render)
    assert preview.try_original_density_screen(owner, request_args, recipe, "native") is frame
    assert bool(owner.preview_quality.get("auto_sharpen_deferred")) == expected
    assert recipe == unchanged


def test_auto_mask_proxy_cannot_publish_as_settled_frame(monkeypatch):
    recipe = {"native_controls": {"version": 1, "values": {"lab.sharpen_auto_masking": True}}}
    owner = SimpleNamespace(preview_quality={"interactive_frame": False})
    monkeypatch.setattr(preview, "_original_density_screen", lambda *args, **kwargs: object())
    assert preview.try_original_density_screen(owner, {"interactive_edge": 448, "tone_edit": True},
                                               recipe, "native") is None
