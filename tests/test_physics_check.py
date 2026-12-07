"""The 2025 car against real data (physics check, Dec 2026): gears and the downforce the dynamic car really gets."""
import pytest

from carsim.dynamics import Car2D
from carsim.params import GEARS_2025, f1_2025
from carsim.powertrain import RPM_TO_RADS, overall_ratio
from carsim.vehicle import Inputs


def test_gears_are_the_measured_ones():
    """Overall ratios as measured on the 2025 pole laps: 8th gear runs ~28.3 km/h per 1000 rpm (OpenF1)."""
    p = f1_2025()
    assert [overall_ratio(p.gearbox, g) for g in range(1, 9)] == pytest.approx(GEARS_2025)
    kmh_per_krpm = 1000 * RPM_TO_RADS * p.chassis.wheel_radius / GEARS_2025[-1] * 3.6
    assert kmh_per_krpm == pytest.approx(28.3, abs=0.3)


@pytest.mark.parametrize("kmh", [180.0, 220.0])
def test_dynamic_car_gets_the_calibrated_downforce_in_fast_corners(kmh):
    """At cornering speeds the dynamic car rides at the aero reference heights, so its downforce is the calibrated
    ClA's (the calibration's lap model has no ride height). Was 83-89 % with the generic 20 / 40 mm references."""
    car = Car2D(f1_2025(10.0))
    car.set_speed(kmh / 3.6)
    car.state.gear = 7
    for _ in range(1500):  # 1.5 s at constant speed: the body settles on its springs
        row = car.step(Inputs(throttle=0.35), 0.001)
        car.state.vx = kmh / 3.6
    nominal = 0.5 * car.env.air_density * car.p.aero.ClA * (kmh / 3.6) ** 2
    assert row["downforce"] / nominal == pytest.approx(1.0, abs=0.06)
