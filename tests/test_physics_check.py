"""The 2025 car against real data (physics check, Dec 2026): gears and the downforce the dynamic car really gets."""
import pytest

from carsim.dynamics import Car2D
from carsim.params import Aero, Gearbox, f1_2025, f1_2026
from carsim.powertrain import full_throttle_torque, overall_ratio
from carsim.vehicle import Inputs


def _best_upshift_rpm(p, gear: int) -> float:
    """Lowest rpm at which the next gear gives more wheel force (FullThrottleDriver's rule)."""
    r_now, r_next = overall_ratio(p.gearbox, gear), overall_ratio(p.gearbox, gear + 1)
    for rpm in range(9000, int(p.engine.rev_limit_rpm), 50):
        if full_throttle_torque(p.engine, rpm * r_next / r_now) * r_next > full_throttle_torque(p.engine, rpm) * r_now:
            return rpm
    return p.engine.rev_limit_rpm


@pytest.mark.parametrize("gear", [3, 4, 5, 6, 7])
def test_best_upshift_is_where_real_cars_shift(gear):
    """Real 2025 pole laps shift at ~11,500-12,500 rpm and never pass ~12,500 (OpenF1, notebooks/LOG.md "Physics
    check"); with the generic gears and the old torque curve the best upshift was at 13-14,000 rpm."""
    assert 11000 <= _best_upshift_rpm(f1_2025(), gear) <= 13000


def test_2026_car_keeps_its_calibrated_powertrain_and_aero():
    """The physics check refitted only the 2025 car: the 2026 car keeps the generic gears and aero reference
    heights it was calibrated with (docs/calibration)."""
    p = f1_2026()
    assert p.gearbox.ratios == Gearbox().ratios
    assert (p.aero.ride_height_ref, p.aero.rear_height_ref) == (Aero().ride_height_ref, Aero().rear_height_ref)


@pytest.mark.parametrize("kmh", [180.0, 220.0])
def test_dynamic_car_gets_the_calibrated_downforce_in_fast_corners(kmh):
    """At cornering speeds the dynamic car rides at the aero reference heights, so its downforce is the calibrated
    ClA's (the calibration's lap model has no ride height). Was 83-96 % with the generic 20 / 40 mm references."""
    car = Car2D(f1_2025(10.0))
    car.set_speed(kmh / 3.6)
    car.state.gear = 7
    for _ in range(1500):  # 1.5 s at constant speed: the body settles on its springs
        row = car.step(Inputs(throttle=0.35), 0.001)
        car.state.vx = kmh / 3.6
    nominal = 0.5 * car.env.air_density * car.p.aero.ClA * (kmh / 3.6) ** 2
    assert row["downforce"] / nominal == pytest.approx(1.0, abs=0.06)
