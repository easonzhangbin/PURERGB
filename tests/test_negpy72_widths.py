"""NegPy 0.72 folded global print widths into Toe and Shoulder."""

from copy import deepcopy
import math

import numpy as np
import pytest

from pure_rgb.positive_post import POST_SPECS, post_linear
from pure_rgb.professional_controls import NATIVE_SPECS, OUTPUT_SPECS, checked_controls, native_config
from pure_rgb.workspace import checked_recipe


def test_sparse_widths_migrate_once_and_leave_the_original_recipe_untouched():
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG

    assert not any("_width" in spec.key for spec in NATIVE_SPECS + POST_SPECS)
    old = {"version": 1, "values": {
        "exposure.shoulder_width": 3, "exposure.shoulder": .2,
        "exposure.toe_width_trim_red": .1, "exposure.toe_trim_blue": .3,
    }}
    recipe = {"raw": [f"/tmp/{c}.RW2" for c in "RGB"], "roi": None,
              "native_controls": old, "post_controls": {"native": old}}
    original = deepcopy(recipe)
    migrated = checked_recipe(recipe)
    assert recipe == original
    assert checked_recipe(migrated) == migrated
    expected = 1.4 * .2 + math.log(3 / 2.5, 1.9)
    assert migrated["native_controls"]["values"] == {
        "exposure.shoulder": pytest.approx(expected), "exposure.toe_trim_blue": .3,
    }
    actual = native_config(DEFAULT_WORKSPACE_CONFIG, old)
    assert actual.exposure.shoulder == pytest.approx(expected)
    positive = migrated["post_controls"]["native"]
    assert positive["values"] == {"exposure.shoulder": .2, "exposure.toe_trim_blue": .3}
    ramp = np.linspace(.01, .99, 90, dtype=np.float32).reshape(3, 10, 3)
    np.testing.assert_array_equal(post_linear(ramp, old)[0], post_linear(ramp, positive)[0])
    assert recipe == original


def test_widths_still_validate_before_conversion_and_do_not_leak_to_other_groups():
    def checked(values, specs=NATIVE_SPECS):
        return checked_controls({"version": 1, "values": values}, specs)["values"]

    assert checked({"exposure.toe_width": 3.5}) == {"exposure.toe": pytest.approx(.12)}
    assert checked({"exposure.toe_width": 2.5}) == {}
    assert checked({"exposure.shoulder": -.3}) == {"exposure.shoulder": -.3}
    assert checked({"exposure.shoulder_width": 3.5}, POST_SPECS) == {}
    for values in ({"exposure.toe_width": True}, {"exposure.shoulder_width": np.nan},
                   {"exposure.toe_width_trim_green": 2.1}, {"exposure.toe_width_trim_gray": .5},
                   {"exposure.toe_width": 1, "exposure.toe": 10}):
        with pytest.raises(ValueError):
            checked(values)
    with pytest.raises(ValueError):
        checked({"exposure.shoulder_width": 3}, OUTPUT_SPECS)
