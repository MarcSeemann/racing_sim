"""The 2025 car against real data (physics check, Dec 2026): gears and the downforce the dynamic car really gets."""
import math

import numpy as np
import pytest

from carsim.circuits import get_track
from carsim.dynamics import Car2D
from carsim.learn import EpisodeConfig, make_car
from carsim.params import Aero, Chassis, Gearbox, TYRE_2026_BASE, f1_2025, f1_2026
from carsim.racing_line import cached_racing_line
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
    assert (p.chassis.heave_stiffness_front, p.chassis.heave_stiffness_rear) == \
        (Chassis().heave_stiffness_front, Chassis().heave_stiffness_rear)
    assert p.tyres.load_sensitivity == TYRE_2026_BASE["load_sensitivity"]
    assert math.degrees(p.tyres.lateral.peak_slip) == pytest.approx(TYRE_2026_BASE["lateral_peak_slip_deg"])


def test_2025_tyres_peak_inside_the_published_slip_range():
    """Published peak slip angles for racing slicks run from ~3 to 7 deg (params.TYRE_2025)."""
    assert 3.0 <= math.degrees(f1_2025().tyres.lateral.peak_slip) <= 7.0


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


@pytest.mark.parametrize("name", ["random:0", "street:2", "mixed:6"])
def test_racing_line_is_not_tighter_than_the_centreline(name):
    """The line through a corner uses the track's width, so its tightest radius is at least the centreline's. The
    old solve (one linearization about the centreline) bunched its points on the inside of hairpins and ran
    tighter than the centreline (f1:austin T1 4-6 m against 10-12 m); it also gave single-sample curvature spikes."""
    tr = get_track(name)
    line = cached_racing_line(tr, 0.0, 8)[0]
    k = np.abs(line.curvature)
    assert k.max() <= np.abs(tr.curvature).max()
    assert np.all(k <= 1.25 * np.maximum.reduce([np.roll(k, d) for d in (-4, -3, 3, 4)]) + 1e-3)


def test_hot_brakes_warm_the_tyre_through_the_rim():
    """Brake heat reaches the tyre's core through the rim (thermal.update core_heat; Brakes.rim_conductance)."""
    def core_after(conductance):
        car = Car2D(f1_2025(10.0))
        car.p.brakes.rim_conductance = conductance
        car.state.brake_temp = [800.0] * 4
        for _ in range(2000):
            car.step(Inputs(), 0.001)
        return car.state.tyres[0].t_core
    assert core_after(5.0) > core_after(0.0) + 0.5


def test_laps_from_the_line_start_on_tyres_warmed_by_an_out_lap():
    """Slicks start as after an out-lap from the 70 C blankets (fronts cooler than rears); wets off the blankets."""
    tr = get_track("random:0")
    fl, _, rl, _ = make_car(tr, EpisodeConfig(track="random:0")).state.tyres
    assert 70.0 < fl.t_surface < rl.t_surface and fl.t_core > 70.0
    assert all(t.t_surface == 70.0 for t in make_car(tr, EpisodeConfig(track="random:0", compound="wet")).state.tyres)


@pytest.mark.parametrize("name", ["power:6", "mixed:10", "street:2"])
def test_training_guide_line_stays_on_the_tarmac_abeam_of_each_sample(name):
    """The guide's coarse line (step 16, 1.5 m margin) gives an offset per centreline sample: each line point must lie
    on that sample's normal, and inside the track. Before the fix the points slid metres along the track in corners
    and the coarse spline cut hairpins 4-6 m beyond its bound: the trained drivers went off at every lap."""
    from carsim.learn import RUBBER_LINE_STEP
    tr = get_track(name)
    line, n = cached_racing_line(tr, step=RUBBER_LINE_STEP)
    h = np.asarray(tr.heading)
    along = (line.x - tr.x) * np.cos(h) + (line.y - tr.y) * np.sin(h)
    side = (line.y - tr.y) * np.cos(h) - (line.x - tr.x) * np.sin(h)
    assert np.abs(along).max() < 0.05
    assert np.all(side <= tr.width_left + 0.1) and np.all(side >= -tr.width_right - 0.1)
