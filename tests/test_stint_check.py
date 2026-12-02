"""tools/stint_check.py: race weather for the simulated stints."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from stint_check import set_race_weather  # noqa: E402

from carsim.circuits import get_track  # noqa: E402
from carsim.conditions import Conditions  # noqa: E402


def _car():
    return SimpleNamespace(cond=Conditions(get_track("monza")))


@pytest.mark.parametrize("air, track", [(20.1, 28.0), (17.9, 23.6), (27.1, 31.9)])
def test_race_weather_holds_track_temperature(air, track):
    """The cloud cover is chosen so the track stays at the race's temperature for a whole stint."""
    car = _car()
    set_race_weather(car, air, track)
    for _ in range(3000):  # 50 min
        car.cond.update(1.0, 0.0, 0.0)
    assert car.cond.now.air_temp_c == pytest.approx(air)
    assert car.cond.track_temp == pytest.approx(track, abs=1e-6)


def test_race_weather_hotter_than_the_sun_allows_starts_there():
    """A track more than solar_gain above the air (clear sky) starts at the race value and cools slowly."""
    car = _car()
    set_race_weather(car, 29.1, 48.5)  # Barcelona 2025
    assert car.cond.track_temp == 48.5 and car.cond.now.cloud == 0.0
    for _ in range(600):
        car.cond.update(1.0, 0.0, 0.0)
    assert 29.1 + car.cond.sp.solar_gain < car.cond.track_temp < 48.5
