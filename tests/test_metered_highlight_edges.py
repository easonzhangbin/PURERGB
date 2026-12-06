"""Regression tests for the visible scanline stripes and rectangular seams in Build 79."""

import base64
import zlib

import numpy as np
import pytest

from pure_rgb.metered_highlights import checked_area, scope_weights, upgraded_area
from pure_rgb.zonal_highlights import highlight_evidence


def _old_scope(source, roi):
    return dict(version=1, binding="a" * 64, source_shape=list(source.shape),
                include=[dict(type="rectangle", bounds=roi)], base_strength=.3)


def test_proposal_limit_cannot_cut_holes_or_horizontal_stripes_in_print():
    h, w = 600, 860
    yy, xx = np.ogrid[:h, :w]
    # Adjacent bright ridges contain many holes and forks, as in the bedding.
    negative = np.full((h, w, 3), .065, np.float32)
    holes = (xx % 27 < 8) & (yy % 39 < 9)
    negative[holes] = .6
    roi = [9, 17, 833, 582]
    report = highlight_evidence(negative, roi, [-1]*3, [0]*3)
    assert report["mapped_count"] == report["highlight_count"] > report["outlined_count"]
    assert len(report["regions"]) == 64
    area = upgraded_area(_old_scope(negative, roi), report)
    mask = scope_weights(area, negative.shape)
    # Every horizontal scanline between the holes retains the same high support;
    # dropping a strip from the 64 preview annotations must leave no bright seam.
    interior_rows = np.flatnonzero((np.arange(h) % 39 > 16) & (np.arange(h) % 39 < 33))
    interior_rows = interior_rows[(interior_rows > 100) & (interior_rows < 470)]
    assert mask[interior_rows, 115:755].min() >= 245
    assert max(abs(np.diff(mask[44:120, 338].astype(int)))) <= 20
    assert 0 < mask[:, 10:24].max() < 255
    assert not (mask[:17].any() or mask[:, :9].any() or mask[:, 833:].any() or mask[582:].any())
    for step in (1, 5, 7):
        actual = scope_weights(area, negative.shape, (47, 25, 771, 490), step)
        np.testing.assert_array_equal(actual, mask[25:490:step, 47:771:step])
    ph, pw = 49, 110
    expected = mask[np.ix_(((np.arange(ph)+.5)*h/ph).astype(int),
                           ((np.arange(pw)+.5)*w/pw).astype(int))]
    np.testing.assert_array_equal(scope_weights(area, negative.shape, proxy_shape=(ph, pw)), expected)


def test_density_ramp_varies_continuously_and_excluded_pixel_stays_zero():
    h, w = 313, 1513
    roi = [53, 23, 1481, 293]
    log_density = -np.linspace(.55, 1.08, w, dtype=np.float32)
    source = np.broadcast_to(10.**log_density[None, :, None], (h, w, 3))
    valid = np.ones((270, 1428), bool)
    valid[51:197, 1041] = False
    evidence = highlight_evidence(source, roi, [-1]*3, [0]*3, support=valid)
    area = upgraded_area(_old_scope(source, roi), evidence)
    mask = scope_weights(area, source.shape)
    row = mask[127].astype(int)
    assert row[231] == 0 and row[1240] == 255
    assert np.count_nonzero(np.diff(row[475:1010])) > 130
    assert np.abs(np.diff(row[500:1000])).max() <= 2
    assert not mask[74:220, 1094].any()
    assert 0 < row[1080] < 255 and 0 < row[1108] < 255
    assert area["base_strength"] == .3 and area["binding"] == "a"*64


def test_old_scope_without_any_current_highlight_has_zero_local_weight():
    image = np.full((257, 381, 3), .5, np.float32)
    roi = [0, 0, 381, 257]
    report = highlight_evidence(image, roi, [-1]*3, [0]*3)
    assert report["regions"] == []
    area = upgraded_area(_old_scope(image, roi), report)
    assert area["base_strength"] == .3
    assert not scope_weights(area, image.shape).any()
    with pytest.raises(ValueError):
        checked_area({**area, "matte": {**area["matte"], "data": base64.b64encode(zlib.compress(b"A"*98_000)).decode()}})
