"""Asphalt abrasion per circuit: Pirelli's rating reaches the track and scales the car's tyre wear rate."""
import csv

import pytest

from carsim import thermal
from carsim.circuits import ABRASION_FILE, get_track
from carsim.conditions import Conditions, Weather
from carsim.dynamics import Car2D
from carsim.f1_calendar import track_names


def _wear_rate(name):
    return Car2D(conditions=Conditions(get_track(name), Weather.dry())).thermal.wear_rate


def test_ratings_file_covers_the_calendar_with_a_source_each():
    with open(ABRASION_FILE) as f:
        rows = {r["key"]: r for r in csv.DictReader(line for line in f if not line.startswith("#"))}
    unrated = {"madring", "sepang"}  # no race in 2025: the default applies
    assert {n[3:] for n in track_names()} - set(rows) == unrated
    for r in rows.values():
        assert 1 <= int(r["asphalt_abrasion"]) <= 5
        assert r["source"].startswith("https://www.pirelli.com/")


@pytest.mark.parametrize("name, rating", [("f1:bahrain", 5), ("f1:monaco", 1), ("monza", 2), ("f1:monza", 2),
                                          ("f1:madring", 3), ("random:3", 3)])
def test_track_carries_its_rating(name, rating):
    assert get_track(name).abrasion == rating


def test_wear_rate_scales_with_abrasion():
    base = _wear_rate("random:3")
    assert _wear_rate("f1:bahrain") == pytest.approx(base * thermal.ABRASION_STEP ** 2)
    assert _wear_rate("f1:monaco") == pytest.approx(base / thermal.ABRASION_STEP ** 2)
    assert Car2D().thermal.wear_rate == pytest.approx(base)  # no conditions: the middle rating
