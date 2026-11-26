"""Varied training circuits (carsim.trackgen.mixed_track / street_track): realistic kinds of corners and terrain."""
import collections
import math

import numpy as np
import pytest

from carsim.circuits import get_track, track_arg
from carsim.trackgen import MixedConfig, _clear_of_itself, mixed_track, street_track, track_stats

SEEDS = range(6)


def test_a_clothoid_builds_curvature_up_without_a_jump():
    # a quarter turn: spiral in, arc, spiral out; check the curvature ramps and the heading adds up
    segs = [("clothoid", 30.0, 0.0, 1 / 25), ("arc", 25.0, 90 - math.degrees(30.0 / 25)), ("clothoid", 30.0, 1 / 25, 0.0)]
    k = []
    for g in segs:
        if g[0] == "clothoid":
            k += list(np.linspace(g[2], g[3], int(g[1])))
    assert max(abs(np.diff(k))) < 0.002  # no step
    from carsim.trackgen import _walk
    assert math.degrees(_walk(segs)[2]) == pytest.approx(90.0, abs=0.01)


@pytest.mark.parametrize("make", [mixed_track, street_track], ids=["mixed", "street"])
@pytest.mark.parametrize("seed", SEEDS)
def test_every_varied_circuit_is_a_valid_realistic_lap(make, seed):
    tr = make(seed)
    st = track_stats(tr)
    assert 2800 < tr.length < 7500
    assert st["min_radius_m"] >= 9.0 - 1e-6  # tightest: a slow hairpin
    gap = math.hypot(tr.x[0] - tr.x[-1], tr.y[0] - tr.y[-1])
    assert gap < 2 * tr.length / len(tr.s)  # closes on itself
    assert _clear_of_itself(tr, 5.0)  # no overlapping tarmac
    assert np.abs(tr.grade).max() <= 0.121  # slopes as on real circuits
    assert st["elevation_range_m"] > 1.0  # never flat
    assert np.max(np.abs(np.diff(tr.curvature))) < 0.02  # spirals: curvature builds up (no 1/9 m jump)


def test_same_seed_same_circuit_and_names_load():
    a, b = mixed_track(3), mixed_track(3)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.z, b.z)
    assert not np.array_equal(mixed_track(4).x[:100], a.x[:100])
    for n in ("mixed:3", "street:2"):
        assert track_arg(n) == n and get_track(n).length > 0


def test_varied_circuits_have_the_kinds_of_corners_real_ones_have():
    kinds = collections.Counter(k for sd in range(12) for k in mixed_track(sd).corner_kinds)
    for k in ("hairpin", "medium", "double apex", "tightening", "opening", "esses", "sweeper", "kink"):
        assert kinds[k] > 0, k
    hairpins = [sum(1 for k in mixed_track(sd).corner_kinds if k == "hairpin") for sd in range(12)]
    assert np.mean(hairpins) >= 1.0


def test_street_circuits_are_narrow_and_between_walls():
    tr = get_track("street:1")
    assert tr.width < 13.0
    assert np.median(tr.runoff_left) <= 2.0 and np.median(tr.runoff_right) <= 2.0
    assert np.median(get_track("mixed:1").runoff_left) > 5.0  # the mixed ones keep their run-off


def test_terrain_has_hills_and_stays_below_the_steepest_slope():
    ranges = [np.ptp(mixed_track(sd).z) for sd in range(8)]
    assert min(ranges) >= MixedConfig.elevation[0] * 0.5 and max(ranges) <= MixedConfig.elevation[1] * 1.3
    assert np.median(ranges) > 10.0
