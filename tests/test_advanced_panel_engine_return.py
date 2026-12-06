from copy import deepcopy

import pytest

from pure_rgb.workflow_advanced_ui import AdvancedPanel

pytest_plugins = ("headroom_preview_fixtures",)


def test_panel_reuses_fields_but_reads_current_recipe_on_engine_return(generated_triplet):
    base, _ = generated_triplet
    panel = AdvancedPanel()
    try:
        panel.configure(base, "native", False, 3)
        native_page = panel.pages["native_print"]
        shared_page = panel.pages["common_positive"]
        panel.headers["common_positive"].setChecked(True)
        panel.configure(base, "nikon", False, 3)
        assert "native_print" not in panel.pages and native_page.isHidden()
        assert panel.pages["common_positive"] is shared_page
        assert panel.headers["common_positive"].isChecked()

        modified = deepcopy(base)
        modified["native_controls"] = {"version": 1, "values": {"exposure.density": 0.73}}
        panel.configure(modified, "native", False, 3)
        assert panel.pages["native_print"] is native_page
        assert native_page.values()["exposure.density"] == pytest.approx(0.73)
        assert not panel.timer.isActive()
        panel.rebase(base)
        assert "exposure.density" not in native_page.values()
        # Black-and-white has different controls under the same group key.
        panel.configure(base, "native", True, 3)
        assert panel.pages["native_print"] is not native_page
        assert "exposure.cast_removal_strength" not in panel.pages["native_print"].controls
    finally:
        panel.deleteLater()
