"""Release guard for density texture, color and stacking Native exposure."""

import numpy as np
import pytest

from pure_rgb.native_headroom import NativeHeadroom, NativePrintExposure
from pure_rgb.native_headroom_check import run_check


def test_release_wedge_exercises_all_papers_and_the_full_strength_range():
    result = run_check()
    assert result["strips"] == ["neutral", "green", "magenta", "warm mix", "cool mix"]
    assert set(result["papers"]) == {"neutral", "kodak_2383", "kodak_2393"}
    for rows in result["papers"].values():
        for ev in (0, -0.5):
            measurements = [row for row in rows if row["ev"] == ev]
            assert [row["strength"] for row in measurements] == [0, 0.25, 0.5, 0.75, 1]
            baseline, recovered = measurements[0], measurements[-1]
            assert np.all(np.array(recovered["dense_levels"]) >= baseline["dense_levels"])
            assert sum(recovered["dense_levels"]) > sum(baseline["dense_levels"])
            assert recovered["minimum_shoulder_span"] > baseline["minimum_shoulder_span"]


def test_release_wedge_rejects_an_unchanged_print(monkeypatch):
    monkeypatch.setattr(NativeHeadroom, "render", lambda self, image, context, paper, mask=None: paper(image, context))
    with pytest.raises(ValueError, match="more separation"):
        run_check()


@pytest.mark.parametrize("green_change", [-0.02, 0.02])
def test_release_wedge_rejects_chromatic_highlight_darkening(monkeypatch, green_change):
    original = NativeHeadroom._map

    def green_channel_error(self, image, context, paper, mask=None):
        pixels = original(self, image, context, paper, mask)
        pixels[..., 1] *= np.where(pixels.mean(axis=-1) > 0.55, 1 + self.strength * green_change, 1)
        return pixels

    monkeypatch.setattr(NativeHeadroom, "_map", green_channel_error)
    with pytest.raises(ValueError, match="RGB-ratio change"):
        run_check()


def test_release_wedge_rejects_ev_being_ignored(monkeypatch):
    def skip_ev(self, image, context, paper, mask=None):
        return self.headroom.render(image, context, paper, mask)

    monkeypatch.setattr(NativePrintExposure, "render", skip_ev)
    with pytest.raises(ValueError, match="stacked -0.5 EV"):
        run_check()
