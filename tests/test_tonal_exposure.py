"""Three-band brightness edits must keep gradients, colour and the white shoulder."""

from itertools import product

import numpy as np
import pytest

from pure_rgb.positive_float import LUMA
from pure_rgb.tonal_exposure import (
    GAMMA, apply_tonal_exposure, apply_tonal_exposure_codes,
)


def _greys(levels):
    return np.broadcast_to(np.asarray(levels)[None, :, None], (1, len(levels), 3))


def test_zero_is_exact_and_noncontiguous_input_matches_the_full_frame():
    rng = np.random.default_rng(2581)
    codes = rng.integers(0, 65536, (97, 115, 3), np.uint16)
    selection = np.s_[5:80:3, 4:90:2, :]
    view = codes[selection]
    assert apply_tonal_exposure_codes(view) is view
    linear = (view / 65535) ** GAMMA
    assert apply_tonal_exposure(linear) is linear
    controls = (-.6, .4, 1.3)
    expected = apply_tonal_exposure_codes(codes, *controls)
    np.testing.assert_array_equal(apply_tonal_exposure_codes(view, *controls), expected[selection])
    direct = np.rint(apply_tonal_exposure(linear, *controls) ** (1 / GAMMA) * 65535)
    np.testing.assert_array_equal(direct, expected[selection])


def test_three_controls_act_in_their_regions_both_directions():
    points = _greys([.012, .18, .78])
    for i in range(3):
        for ev in (.75, -.75):
            params = [0.] * 3
            params[i] = ev
            result = apply_tonal_exposure(points, *params)
            delta = (result - points)[0, :, 0]
            assert ev * delta[i] > .003
            np.testing.assert_allclose(np.delete(delta, i), 0., atol=1e-12)
    assert apply_tonal_exposure(points, shadow_ev=1)[0, 0, 0] == pytest.approx(.024)
    assert apply_tonal_exposure(_greys([1.]), highlight_ev=-.6)[0, 0, 0] < .8


def test_regions_depend_only_on_working_luminance_and_keep_rgb_ratios():
    grey = np.array([.18, .18, .18])
    colour = np.array([.28, .18 - .1 * LUMA[0] / LUMA[1], .18])
    saturated = np.array([.998, .33, .002])
    image = np.array([[grey, colour, saturated, [1., .21, .09], [0., 0., 0.]]])
    out = apply_tonal_exposure(image, midtone_ev=1., highlight_ev=2.)
    np.testing.assert_allclose(out[0, :2] @ LUMA, [out[0, 0] @ LUMA]*2, atol=1e-12)
    gain = out[0, :4, 0] / image[0, :4, 0]
    np.testing.assert_allclose(out[0, :4], image[0, :4] * gain[:, None], rtol=2e-15)
    assert .998 < out[0, 2].max() < 1
    np.testing.assert_array_equal(out[0, 3:], image[0, 3:])


@pytest.mark.parametrize("evs", product([-2., 0., 2.], repeat=3))
def test_extreme_adjacent_edits_preserve_tone_order_all_the_way_to_white(evs):
    codes = _greys(np.arange(65536, dtype=np.uint16))
    mapped = apply_tonal_exposure_codes(codes, *evs)[0, :, 0].astype(int)
    assert mapped[0] == 0 and np.all(np.diff(mapped) >= 0)
    if evs[2] > 0:
        assert mapped[-2] < mapped[-1] == 65535


def test_channel_headroom_rolloff_remains_monotone_on_a_saturated_colour_ramp():
    # A coloured ramp hits the channel boundary well below Y=1.
    intensity = np.linspace(0, 1, 65536)
    ratios = np.array([1., .65, .02])
    image = intensity[None, :, None] * ratios
    mapped = apply_tonal_exposure(image, shadow_ev=-.7, midtone_ev=2., highlight_ev=1.4)
    assert np.all(np.diff(mapped[0, :, 0]) > 0)
    assert mapped[0, -1, 0] == 1 and mapped[0, -2, 0] < 1
    np.testing.assert_allclose(mapped, mapped[..., :1] * ratios, atol=1e-15)


def test_invalid_control_is_rejected():
    with pytest.raises(ValueError):
        apply_tonal_exposure_codes(_greys(np.arange(4, dtype=np.uint16)), midtone_ev=np.nan)
