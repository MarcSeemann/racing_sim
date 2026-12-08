"""Car and environment parameters.

Generic, plausible values for a modern single-seater (F1-style) race car; `f1_2025()` sizes
it to the 2025 F1 rules (mass, wheelbase, width, wheels).
All units SI: kg, m, s, N, W, rad. Engine speeds are given in rpm for readability.

Where each number comes from (tag after the value):
  [FIA25 x]  FIA 2025 Formula 1 Technical Regulations, Issue 3 (7 April 2025), article x:
             https://www.fia.com/sites/default/files/documents/fia_2025_formula_1_technical_regulations_-_issue_03_-_2025-04-07.pdf
  [DOC26]    2026 rules as reported by F1 and the teams: sources listed in docs/car_2026.md
  [CAL]      fitted to the 2025 / 2026 pole laps: docs/calibration/2025.md
  [DATA]     measured from real 2025 telemetry (OpenF1, https://openf1.org; how: on the line, figures in
             notebooks/figures/physics/, notebooks/LOG.md "Physics check", Dec 2026)
  [STD]      physical constant or standard atmosphere (ISO 2533)
  [REPORTED] widely reported or from a manufacturer's statement in the press, not a primary source (see the line)
  [EST]      estimate: a plausible value for a modern single-seater, not from a published source; the
             overall car is checked against real lap times by the calibration ([CAL])
  [DESIGN]   a model setting, not a property of a real car
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .thermal import ThermalParams
from .tyres import TyreParams

G = 9.81  # m/s^2  [STD] standard gravity 9.80665 m/s^2, rounded
R_AIR = 287.05  # J/(kg K), specific gas constant for dry air  [STD]


@dataclass
class Engine:
    # Full-throttle torque curve (rpm -> N m), combined ICE + hybrid deployment.
    rpm_points: tuple = (3000, 5000, 7000, 9000, 10500, 11500, 12500, 13500, 15000)  # [EST]
    torque_points: tuple = (300, 420, 520, 600, 620, 610, 560, 500, 380)  # [EST] peaks at ~735 kW at 11500-12500 rpm
    # Checked (notebooks/LOG.md "Physics check" (Dec 2026)): reported 2025 power is an ICE of ~850-900 hp plus the 120 kW MGU-K, i.e. ~755-790 kW
    # (https://www.motorauthority.com/news/1138958_how-f1-engines-make-1-000-hp), so the curve may be ~3-7 % low;
    # the fuel-flow limit makes power peak from ~10,500 rpm, and real 2025 pole laps never pass ~12,500 rpm
    # (OpenF1). Full-throttle acceleration over 150-340 km/h matches the real laps (figure 01).
    idle_rpm: float = 4000.0  # [EST]
    rev_limit_rpm: float = 15000.0  # [REPORTED] the rules allow 15,000 rpm (https://www.motorauthority.com/news/1138958_how-f1-engines-make-1-000-hp)
    # Engine braking torque at closed throttle, scales with rpm fraction.
    engine_brake_torque: float = 60.0  # [EST]
    inertia: float = 0.04  # kg m^2, crankshaft + flywheel, seen at the crank  [EST]
    # Air density effect on power: P ~ (rho / rho_ref)^k. A turbo compensates
    # much of it, so k is well below the 1.0 of a naturally aspirated engine.
    ref_density: float = 1.204  # [STD] dry air at 20 C, sea level
    density_exponent: float = 0.3  # [EST]


@dataclass
class Gearbox:
    # Gearbox ratios (gear 1..8). Overall ratio = gear ratio * final_drive.
    ratios: tuple = (4.25, 3.547, 2.96, 2.47, 2.062, 1.72, 1.437, 1.20)  # [EST]
    final_drive: float = 4.0  # [EST]
    efficiency: float = 0.92  # crank-to-wheel  [EST]
    shift_time: float = 0.03  # s of torque interruption per shift  [EST] (real "seamless" gearboxes cut less: the simulated
    # car's acceleration dips at each shift, the real laps' do not, figure 01; ~4 Hz data cannot resolve a 30 ms gap)


@dataclass
class Aero:
    CdA: float = 1.10  # drag coefficient * frontal area, m^2, at the reference ride height  [EST] (f1_2025 replaces it with the calibrated TRIMS)
    ClA: float = 4.00  # downforce coefficient * area, m^2, at the reference ride height  [EST] (f1_2025: TRIMS)
    # Slightly rearward of the 45% weight split: keeps the car stable in fast corners.
    front_balance: float = 0.42  # share of downforce on the front axle, at the reference ride height  [EST]
    # Ride-height sensitivity (phase 6). All heights are the front ride height, m.
    ride_height_ref: float = 0.020  # where ClA and balance take the values above  [EST]
    ride_height_sensitivity: float = 0.25  # +25% ClA for the full drop from h_ref to 0 (before stall)  [EST]
    stall_height: float = 0.008  # below this the floor stalls  [EST]
    stall_loss: float = 0.30  # share of downforce lost from stall height down to 0  [EST]
    balance_per_m: float = 2.0  # front-balance shift per m of front drop (2% per 10 mm)  [EST]
    induced_drag: float = 0.08  # extra CdA per unit of extra ClA  [EST]
    drs_rear_loss: float = 0.32  # share of rear downforce lost with DRS open  [EST]
    drs_drag_reduction: float = 0.10  # CdA removed with DRS open  [EST]
    # 2026 active aero: with `active_aero`, the drs flag means "straight mode": BOTH wings flatten,
    # ClA and CdA scale by these factors (the balance stays). Estimates: ~55 % less drag was the
    # pre-season prediction; calibrate against 2026 lap times (tools/calibrate.py --car 2026).
    active_aero: bool = False
    straight_cla_factor: float = 0.55  # [EST] [DOC26]
    straight_cda_factor: float = 0.55  # [EST] [DOC26]
    side_force_area: float = 1.5  # Cy * side area, m^2 (crosswind force)  [EST]
    # Phase 14: rake (rear ride height) and yaw sensitivity, drag pitching moment.
    rear_height_ref: float = 0.040  # m, rear ride height (at speed) at which ClA/balance take their nominal values  [EST]
    rake_sensitivity: float = 0.6  # +ClA share per m of extra rear height (+3% per +50 mm), until it stalls the diffuser  [EST]
    rake_balance_per_m: float = 0.5  # front-balance gain per m of extra rear height  [EST]
    yaw_loss: float = 16.0  # ClA share lost per rad^2 of sideslip (~12% at 5 deg)  [EST]
    yaw_loss_max: float = 0.40  # [EST]
    drag_height: float = 0.40  # m, height at which drag acts (pitches the car nose-up on the straight)  [EST]


@dataclass
class Chassis:
    mass: float = 850.0  # kg, car + driver + some fuel  [EST] (f1_2025 sets the rule minimum)
    wheelbase: float = 3.60  # [FIA25 3.4.2] max 3600 mm
    cog_height: float = 0.30  # [EST]
    front_weight: float = 0.45  # static share of weight on the front axle  [EST]; the rules require >= 44.6 % front, >= 53.9 % rear of the minimum mass [FIA25 4.2]
    wheel_radius: float = 0.36  # [FIA25 10.8.1] tyre diameter <= 725 mm
    crr: float = 0.012  # rolling resistance coefficient  [EST]
    wheel_inertia_front: float = 2.0  # kg m^2 per axle (two wheels, tyres, brake discs)  [EST]
    wheel_inertia_rear: float = 2.8  # kg m^2 per axle, incl. driveshafts  [EST]
    # Torque cut above the target rear slip. On by default: it stands in for a driver
    # modulating the throttle until the driver model (phase 11) does that itself.
    traction_control: bool = True
    tc_target_slip: float = 0.10  # [EST]
    track_front: float = 1.60  # m  [EST]
    track_rear: float = 1.55  # [EST]
    yaw_inertia: float = 1000.0  # kg m^2  [EST]
    # Share of lateral load transfer taken by the front axle (springs + anti-roll
    # bars). More front share = more understeer.
    roll_stiffness_front: float = 0.55  # [EST]
    load_transfer_lag: float = 0.02  # s, stands in for suspension dynamics  [EST]
    diff_locking: float = 60.0  # N m per rad/s of left-right rear wheel speed difference  [EST]
    max_steer: float = 0.35  # rad at the road wheel  [EST]
    # Suspension heave (phase 6): parked ride heights and axle heave stiffness.
    ride_height_front: float = 0.035  # m  [EST]
    ride_height_rear: float = 0.080  # [EST]
    heave_stiffness_front: float = 500e3  # N/m per axle, body to the ground (springs and tyres in series)  [EST]
    heave_stiffness_rear: float = 300e3  # [EST]
    min_ride_height: float = 0.002  # skid blocks  [EST]
    max_brake_force: float = 40000.0  # N at full pedal, before grip limit  [EST]
    brake_front_bias: float = 0.58  # [EST]
    # Physical limits on how fast the controls can move (applied inside the car, so they bind
    # every driver: human, scripted or learned). A driver's hands and the steering rack cannot
    # flick from lock to lock in an instant, and it gets harder as the tyres load up with speed.
    # Rates are at the road wheel: 1.6 rad/s ~ 92 deg/s ~ 500 deg/s at a 5.5:1 single-seater wheel.
    actuator_limits: bool = True
    max_steer_rate: float = 1.6  # rad/s at the road wheel, low speed  [EST]
    max_steer_rate_fast: float = 0.9  # rad/s at the road wheel at steer_rate_speed and above (heavy steering)  [EST]
    steer_rate_speed: float = 80.0  # m/s  [EST]
    throttle_rate_up: float = 8.0  # pedal travel per s (0 -> full in 0.125 s)  [EST]
    throttle_rate_down: float = 20.0  # lifting is quicker (0.05 s)  [EST]
    brake_rate_up: float = 10.0  # 0 -> full brake pressure in 0.1 s (foot + hydraulics)  [EST]
    brake_rate_down: float = 15.0  # [EST]
    # Tyre relaxation length (phase 13): a tyre needs to roll this far for its lateral force
    # to build up after the slip angle changes. 0 = instant (the old behaviour).
    relaxation_length: float = 0.35  # m  [EST]
    overrev_protection: bool = True  # the gearbox refuses a downshift that would over-rev the engine
    # Differential (phase 14): clutch-pack limited slip. Locking torque = preload + ramp x input torque
    # (power ramp on throttle, coast ramp under engine braking); diff_locking adds a viscous part.
    diff_preload: float = 80.0  # N m  [EST]
    diff_power_lock: float = 0.35  # share of the drive torque that can be locked across on power  [EST]
    diff_coast_lock: float = 0.20  # same, off throttle (engine braking)  [EST]
    # Suspension (phase 14): "dynamic" = sprung body with heave, pitch and roll on springs, dampers
    # and anti-roll bars, four unsprung wheels on tyre springs, roll centres, anti-dive/squat and a
    # plank that touches the ground. "quasi_static" = the old lagged load-transfer model.
    suspension: str = "dynamic"
    unsprung_front: float = 18.0  # kg per corner (wheel, tyre, upright, brakes, half the links)  [EST]
    unsprung_rear: float = 20.0  # [EST]
    roll_inertia: float = 120.0  # kg m^2, sprung body about its roll axis  [EST]
    pitch_inertia: float = 850.0  # kg m^2, sprung body about its pitch axis  [EST]
    roll_gradient_deg_per_g: float = 0.35  # body roll per g of lateral acceleration (springs + bars)  [EST]
    roll_centre_front: float = 0.04  # m above the ground  [EST]
    roll_centre_rear: float = 0.07  # [EST]
    anti_dive: float = 0.30  # share of the braking pitch moment taken by the links (not the springs)  [EST]
    anti_squat: float = 0.25  # [EST]
    damping_bump: float = 0.45  # damping ratio of the body on each corner's spring, compression  [EST]
    damping_rebound: float = 0.65  # extension  [EST]
    bump_travel: float = 0.030  # m of wheel travel before the bump stop  [EST]
    bump_stop_rate: float = 2.0e6  # N/m of the (packer) bump stop  [EST]
    tyre_vertical_rate: float = 350e3  # N/m per tyre (low-profile 18-inch race tyre)  [EST]
    tyre_vertical_damping: float = 400.0  # N s/m per tyre  [EST]
    plank_rate: float = 3.0e6  # N/m of the skid plank on the track when the floor bottoms out  [EST]
    plank_friction: float = 0.35  # friction of the plank sliding on the track  [EST]
    # Camber (phase 14): static camber and how much of the body roll the wheels follow.
    camber_front_deg: float = -3.0  # [EST]
    camber_rear_deg: float = -1.5  # [EST]
    camber_roll_follow: float = 0.45  # share of body roll that tilts the wheel (1 = rigid to the body)  [EST]
    camber_opt_deg: float = -3.5  # camber (leaning into the corner) of peak lateral grip  [EST]
    camber_lat_loss: float = 0.0010  # lateral grip lost per deg^2 away from the optimum  [EST]
    camber_long_loss: float = 0.0020  # braking/traction grip lost per deg^2 of camber  [EST]
    ackermann: float = 0.0  # 0 = parallel steer, 1 = full Ackermann (inner wheel steers more)  [EST]


@dataclass
class Brakes:
    """Carbon-carbon brake temperature (phase 13). Carbon has little bite when cold, a wide
    window when hot, and fades (and wears) once it overheats."""
    thermal: bool = True
    heat_capacity: float = 1500.0  # J/K per corner, disc + pads  [EST]
    heat_share: float = 0.9  # share of the braking power that ends up in the disc and pads  [EST]
    h_base: float = 5.0  # W/K to the air at standstill  [EST]
    h_per_ms: float = 1.0  # W/K per m/s through the brake ducts (time constant ~20 s at 250 km/h)  [EST]
    start_temp: float = 450.0  # deg C at the start (already warm; set lower for an out-lap)  [EST]
    # Brake heat soaks through the wheel rim into the tyre: teams use it to warm the fronts and duct it away at the
    # rear; "roughly every 10 C of rim temperature adds about 1 C to the tyre" (Formula1.com Tech Tuesday on brake
    # ducts: https://www.formula1.com/en/latest/article/tech-tuesday-the-very-different-red-bull-ferrari-and-mercedes-solutions-to.4g7wKT5yJCzEwqJtXfDkCN).
    # Modelled as one conductance from the disc to the tyre's core: 5 W/K gives ~0.045 C of tyre per C of disc
    # against the core's other heat paths, i.e. ~0.1 per C of a rim halfway between disc and tyre.  [EST]
    rim_conductance: float = 5.0  # W/K
    # Below t_cold the carbon loses bite. Brembo: the best temperature at the start of braking is "from 200-250 to
    # 500-550 degrees" (Brembo engineer in The Race: https://the-race.com/promoted/how-brembo-tailors-brakes-for-all-11-f1-teams)
    t_cold: float = 250.0  # [REPORTED] (was 350 [EST])
    cold_floor_temp: float = 100.0  # temperature of the cold_mu value  [EST]
    cold_mu: float = 0.65  # friction factor of a stone-cold brake  [EST]
    t_hot: float = 1000.0  # above this the brake fades  [REPORTED] peaks ~1000 C (Jalopnik: https://jalopnik.com/1962265/formula-1-brembo-brakes-factory/), up to 1200 C (The Race)
    fade_per_100k: float = 0.10  # friction lost per 100 K over t_hot  [EST]
    min_mu: float = 0.5  # [EST]


def brake_friction(b: Brakes, temp_c: float) -> float:
    """Friction factor (1 = full bite) of a carbon brake at temp_c."""
    if temp_c < b.t_cold:
        x = min(max((temp_c - b.cold_floor_temp) / (b.t_cold - b.cold_floor_temp), 0.0), 1.0)
        return b.cold_mu + (1 - b.cold_mu) * x
    if temp_c > b.t_hot:
        return max(1 - b.fade_per_100k * (temp_c - b.t_hot) / 100.0, b.min_mu)
    return 1.0


def pressure_at_altitude(altitude_m: float) -> float:
    """Standard-atmosphere air pressure (Pa) at a height above sea level."""
    return 101325.0 * (1.0 - 2.25577e-5 * altitude_m) ** 5.25588


@dataclass
class Environment:
    air_temp_c: float = 20.0  # [DESIGN] default weather
    pressure_pa: float = 101325.0  # [STD] sea-level standard atmosphere
    track_temp_c: float = 30.0  # [DESIGN] default weather
    headwind: float = 0.0  # m/s, positive opposes the car's motion
    grade: float = 0.0  # road slope, rad (positive = uphill)

    @property
    def air_density(self) -> float:
        return self.pressure_pa / (R_AIR * (self.air_temp_c + 273.15))


@dataclass
class Fuel:
    """Fuel load (roadmap phase 10). start_kg = 0 keeps the car at its chassis mass (earlier phases)."""
    start_kg: float = 0.0
    capacity_kg: float = 110.0  # [REPORTED] see F1_2025['max_fuel_kg']
    lhv: float = 43.0e6  # J/kg, lower heating value of race fuel  [EST] typical petrol 42-44 MJ/kg
    efficiency: float = 0.60  # crank power per unit fuel power; >0.5 because ~120 kW is hybrid (about 100 kg/h at full power)  [EST]
    idle_flow: float = 0.0003  # kg/s with the throttle closed  [EST]
    front_share: float = 0.47  # where the tank sits, as a front-axle weight share  [EST]
    cog_height: float = 0.25  # m, tank centre of mass  [EST]
    yaw_radius: float = 0.35  # m, radius of gyration of the fuel about the car's centre  [EST]


@dataclass
class ERS:
    """Hybrid energy recovery (phase 14): the MGU-K adds up to `power` at the crank while the battery
    has charge, and harvests up to `harvest_power` from the rear axle under braking (brake-by-wire
    takes that share off the rear friction brakes). The engine torque curve includes the full
    deployment, so with charge in the battery the car is exactly as fast as before; flat, it loses
    `power` at full throttle."""
    enabled: bool = True
    power: float = 120e3  # W at full throttle  [FIA25 5.3] MGU-K <= 120 kW
    harvest_power: float = 120e3  # W  [FIA25 5.3] MGU-K <= 120 kW
    store: float = 4.0e6  # J usable in the battery  [REPORTED] 4 MJ per lap from the store to the MGU-K (energy flow diagram, Art. 5.3.2)
    start_soc: float = 1.0  # share of `store` at the start  [DESIGN]
    deploy_efficiency: float = 0.95  # battery to crank  [EST]
    harvest_efficiency: float = 0.85  # wheel to battery  [EST]
    min_harvest_speed: float = 8.0  # m/s  [EST]
    exhaust_harvest: float = 40e3  # W recovered from the exhaust (MGU-H) at full throttle, high revs  [EST]
    max_torque_share: float = 0.5  # the MGU-K never gives more than this share of the full torque curve  [EST]
    # 2026: deployment tapers with speed: full up to the first value (km/h), nothing at the second.
    deploy_taper_kmh: tuple | None = None
    # Deployment strategy of the ECU: full power above soc_taper, tapering to nothing at soc_floor
    # ("clipping" at the end of the straights instead of running the battery flat).
    soc_floor: float = 0.08  # [EST]
    soc_taper: float = 0.35  # [EST]


@dataclass
class CarParams:
    engine: Engine = field(default_factory=Engine)
    gearbox: Gearbox = field(default_factory=Gearbox)
    aero: Aero = field(default_factory=Aero)
    chassis: Chassis = field(default_factory=Chassis)
    tyres: TyreParams = field(default_factory=TyreParams)
    thermal: ThermalParams = field(default_factory=ThermalParams)
    fuel: Fuel = field(default_factory=Fuel)
    brakes: Brakes = field(default_factory=Brakes)
    ers: ERS = field(default_factory=ERS)
    tyre_thermals: bool = True  # False = tyres always at optimum, never wear


# 2025 F1 technical regulations (the last year of the 2022-2025 rules). Hard limits from the
# rules; the rest are typical values for a car built to them.
F1_2025 = {
    "min_mass_kg": 800.0,  # car + driver (driver and seat at least 80 kg), no fuel; 798 kg in 2023-24  [FIA25 4.1]
    "max_wheelbase_m": 3.60,  # [FIA25 3.4.2]
    "max_width_m": 2.00,  # [FIA25 3.4.1] nothing outboard of Y = 1000 mm
    "wheel_rim_in": 18,  # [FIA25 10.7] rims with a 490.6 mm outer lip (18-inch)
    "tyre_diameter_m": (0.720, 0.725),  # front, rear (Pirelli 18-inch)  [FIA25 10.8.1] <= 725 mm (front 720 mm: EST)
    "tyre_width_m": (0.305, 0.405),  # front, rear tread width, roughly  [EST] NOTE: the rules give 345-375 mm front and 440-470 mm rear [FIA25 10.8.1]; to revisit with the tyre model
    "max_fuel_kg": 110.0,  # [REPORTED] not in the 2025 rules' text, which limit the fuel flow to 100 kg/h [FIA25 5.2.3]
}

# Overall gear ratios (engine : wheel) of a 2025 car, gears 1-8: rpm x wheel radius / speed, median of the
# full-throttle samples of the ten 2025 pole laps in each gear (OpenF1 car data, 2025 qualifying: Monza,
# Silverstone, Monaco, Bahrain, Suzuka, Spa, Barcelona, Hungaroring, Austin, Zandvoort; tools/real_telemetry.py).
# Gears 3-8 measured [DATA]; 2 (5 samples) and 1 (none: qualifying laps never use it) continue the measured 3-8
# step (x1.161 per gear) [EST].
GEARS_2025 = (13.72, 11.82, 10.18, 8.40, 7.16, 6.21, 5.44, 4.82)
# Full-throttle torque (N m, ICE + MGU-K) of the 2025 car at Engine.rpm_points. Power reaches the fuel-flow limit
# (100 kg/h) at ~10,500 rpm and stays there ("power effectively peaks at 10,500 rpm":
# https://www.motorauthority.com/news/1138958_how-f1-engines-make-1-000-hp) [REPORTED]: a flat 735 kW from 10,500 to
# 12,500 rpm, the old curve's peak [EST]; above 12,500 rpm it falls off much like the old curve [EST]. With the measured gears the
# best upshift is then at ~12,200 rpm, as on the real pole laps (all below ~12,500 rpm, OpenF1); the old curve
# (power still rising to 11,500) shifted at 13-14,000 rpm. notebooks/LOG.md "Physics check" (Dec 2026).
TORQUE_2025 = (300, 420, 520, 600, 668, 610, 561, 495, 380)

# Downforce trims: (ClA, CdA, front balance) of a 2022-2025 car: "low" is a Monza wing, "high" a
# Monaco/Hungary wing. First calibrated (docs/calibration/2025.md, Nov 2026) against the 2025 pole lap times with the
# lap-time model; drag from the top speeds. ClA x1.52 (Dec 2026): downforce = weight (795 kg) at ~150 km/h, as Mercedes
# states (https://mercedesamgf1.com/news/feature-downforce-in-formula-one-explained; was ~185 km/h), and ~4x the
# weight at 300 km/h ("three or four times", Mercedes' Mike Elliott, same claim) [REPORTED]; other estimates put the
# crossover at 110-165 km/h. With the racing line fixed (racing_line.py), the real pole laps' speed traces
# (OpenF1 positions projected on the line) barely pin ClA down (RMS within 0.2 % from x1.4 to x2.4), so the
# published figure sets it and the tyres' grip is fitted with it (TYRE_2025): notebooks/cache/physics_2026-12-07/
# fit_trace.py, notebooks/LOG.md "Physics check, part 2", Dec 2026.
# High wing's drag refitted (Dec 2026) to the real 2025 pole-lap top speeds at the circuits that run it (Barcelona,
# Hungaroring, Zandvoort; OpenF1): 1.89 left the lap model 17 km/h short of them on average; the best fit, ~1.58,
# would have less drag than the medium wing, so the high wing takes 1.62, just above it (top speeds ~2 km/h short)
# and Barcelona / Hungaroring now ~0 % of pole (were +1.5 / +1.0 %). The data may also mean those circuits run less
# wing than our "high" trim. Fit: notebooks/cache/physics_2026-12-07/fit_high_drag.py.
TRIMS = {  # ClA [REPORTED + CAL], CdA [CAL], balance [EST]
    "low": (6.08, 1.23, 0.41), "medium": (7.60, 1.60, 0.42), "high": (8.94, 1.62, 0.43)}
# Tyres of the calibrated car, fitted (Dec 2026) with the downforce above to the speed traces of the ten 2025 pole
# laps (lap model on the racing line, wheels allowed to the white line): mu0 x0.835 on the Nov 2026 calibration's
# 2.38 / 2.10 (one factor for both directions) and load sensitivity -0.15, i.e. grip down 15 % per doubling of load,
# inside the published 7-19 % (Wikipedia, Tire load sensitivity; Milliken: -12 %) (was -0.25, which with too little
# downforce made slow corners too fast and fast ones too slow). Speed-trace error 8.3 -> 7.8 %, the lap model 1.7 %
# faster than the poles on average (it drives perfectly). Fit: notebooks/cache/physics_2026-12-07/fit_trace.py.
TYRE_2025 = {  # [CAL]
    "lateral_mu0": 1.99, "longitudinal_mu0": 1.75, "load_sensitivity": -0.15,
    # Slip angle of peak cornering force: published figures for F1 / racing slicks run from ~3 deg (P. Wright,
    # Formula 1 Technology, via Wikipedia "Tire load sensitivity"; "3-4 deg" for modern slicks, Autosport forum)
    # to 5-7 deg (Wright as quoted on the Autosport forum; Milliken's racing tyre 5.6-6.7 deg; ~6 deg,
    # http://www.racer.nl/reference/pacejka.htm). The middle of that range; was 7 deg, the top of it.  [EST]
    "lateral_peak_slip_deg": 5.0}
# The tyres the 2026 car was calibrated with (docs/calibration, Nov 2026): it keeps them (not refitted).
TYRE_2026_BASE = {"lateral_mu0": 2.38, "longitudinal_mu0": 2.10, "load_sensitivity": -0.25,  # [CAL]
                  "lateral_peak_slip_deg": 7.0}  # [EST]
# Ride heights at which the trims' ClA applies. The calibration's lap model has no ride height, so ClA must be the
# downforce of the dynamic car where the corners are: its ride heights at 170-220 km/h (median of a driven lap of
# Silverstone: front 29 mm, rear 63 mm). The generic 20 / 40 mm gave the dynamic car only 83-96 % of the
# calibrated downforce in corners (notebooks/LOG.md "Physics check", Dec 2026). The springs (SUSPENSION_2025) are
# sized so that these ride heights hold with the Dec 2026 downforce.  [CAL]
AERO_REF_HEIGHTS_2025 = (0.030, 0.065)  # front, rear (m)
# Heave stiffness (front, rear axle; N/m) of the 2025 car: the generic 500 / 300 kN/m x1.52, with the downforce
# (a team sizes the springs to its downforce), so the car sits at the same heights at speed as before the Dec 2026
# downforce change: with the old springs it sank to the floor's stall height at ~300 km/h.  [EST]
SUSPENSION_2025 = (760e3, 456e3)


def f1_2025(fuel_kg: float = 0.0, downforce: str = "medium", **kw) -> CarParams:
    """A car built to the 2025 F1 rules: 800 kg with driver, 3.60 m wheelbase, 2.0 m wide on
    18-inch wheels (track = overall width less a tyre width, at each axle), plus fuel.
    `downforce` picks the wing trim: "low" (Monza), "medium", "high"."""
    p = CarParams(**kw)
    c, r = p.chassis, F1_2025
    c.mass = r["min_mass_kg"]
    c.wheelbase = r["max_wheelbase_m"]
    c.wheel_radius = sum(r["tyre_diameter_m"]) / 4
    c.track_front = r["max_width_m"] - r["tyre_width_m"][0]  # 1.695 m
    c.track_rear = r["max_width_m"] - r["tyre_width_m"][1]  # 1.595 m
    p.fuel.capacity_kg = r["max_fuel_kg"]
    p.fuel.start_kg = fuel_kg
    p.gearbox.ratios = tuple(g / p.gearbox.final_drive for g in GEARS_2025)
    p.engine.torque_points = TORQUE_2025
    p.aero.ClA, p.aero.CdA, p.aero.front_balance = TRIMS[downforce]
    p.aero.ride_height_ref, p.aero.rear_height_ref = AERO_REF_HEIGHTS_2025
    c.heave_stiffness_front, c.heave_stiffness_rear = SUSPENSION_2025
    p.tyres.lateral.mu0 = TYRE_2025["lateral_mu0"]
    p.tyres.longitudinal.mu0 = TYRE_2025["longitudinal_mu0"]
    p.tyres.load_sensitivity = TYRE_2025["load_sensitivity"]
    p.tyres.lateral.peak_slip = math.radians(TYRE_2025["lateral_peak_slip_deg"])
    return p


def race_car(fuel_kg: float = 100.0, spec: str = "2025", **kw) -> CarParams:
    """Race-weekend setup: the 2025-spec car (800 kg with driver, minimum weight) plus fuel, or the
    2026-spec car (spec="2026")."""
    return f1_2026(fuel_kg, **kw) if str(spec) == "2026" else f1_2025(fuel_kg, **kw)


# The 2026 rules (FIA 2026 Technical Regulations, as reported by F1 and the teams; see
# docs/car_2026.md for sources). Hard numbers from the rules; the power-unit split and the aero are
# estimates to calibrate against 2026 lap times.
F1_2026 = {
    "min_mass_kg": 768.0,  # car + driver, no fuel (2025: 800)  [DOC26]
    "max_wheelbase_m": 3.40,  # 2025: 3.60  [DOC26]
    "max_width_m": 1.90,  # 2025: 2.00  [DOC26]
    "tyre_diameter_m": (0.720, 0.725),  # 18-inch, as before  [DOC26]
    "tyre_width_m": (0.280, 0.375),  # front 25 mm, rear 30 mm narrower than 2025  [DOC26]
    "max_fuel_kg": 110.0,
    "ice_kw": 400.0,  # estimate: about half the power is electric  [DOC26]
    "mguk_kw": 350.0,  # 2025: 120 kW (and an MGU-H, now gone)  [DOC26]
    "deploy_taper_kmh": (290.0, 355.0),  # full MGU-K power up to 290 km/h, none at 355  [DOC26]
}
# Corner-mode trims (ClA, CdA, front balance), calibrated (docs/calibration/2025.md) against the 2026
# pole laps: ~26 % less downforce than the calibrated 2025 car (the FIA aimed for ~30 %), drag a
# little lower; straight mode scales them in the aero zones.
TRIMS_2026 = {  # [CAL]
    "low": (3.09, 1.13, 0.41), "medium": (3.72, 1.38, 0.42), "high": (4.36, 1.60, 0.43)}
TYRE_GRIP_2026 = 0.94  # narrower tyres (25 mm front, 30 mm rear): grip relative to the 2025 car  [EST]


def f1_2026(fuel_kg: float = 0.0, downforce: str = "medium", **kw) -> CarParams:
    """A car built to the 2026 F1 rules: 768 kg with driver, 3.40 m wheelbase, 1.90 m wide on
    narrower 18-inch tyres; ~400 kW engine + 350 kW MGU-K (tapering from 290 to 355 km/h), no MGU-H;
    active aero (straight mode in the aero zones). Plus fuel."""
    from .powertrain import RPM_TO_RADS
    p = f1_2025(fuel_kg, downforce=downforce, **kw)
    # The 2026 car keeps the generic gears, aero reference heights and springs it was calibrated with (docs/calibration);
    # the Dec 2026 physics check refitted only the 2025 car.
    p.gearbox.ratios = Gearbox().ratios
    p.aero.ride_height_ref, p.aero.rear_height_ref = Aero().ride_height_ref, Aero().rear_height_ref
    p.chassis.heave_stiffness_front, p.chassis.heave_stiffness_rear = (Chassis().heave_stiffness_front,
                                                                         Chassis().heave_stiffness_rear)
    c, r = p.chassis, F1_2026
    c.mass = r["min_mass_kg"]
    c.wheelbase = r["max_wheelbase_m"]
    c.wheel_radius = sum(r["tyre_diameter_m"]) / 4
    c.track_front = r["max_width_m"] - r["tyre_width_m"][0]
    c.track_rear = r["max_width_m"] - r["tyre_width_m"][1]
    p.fuel.capacity_kg = r["max_fuel_kg"]
    p.aero.ClA, p.aero.CdA, p.aero.front_balance = TRIMS_2026[downforce]
    p.tyres.lateral.mu0 = TYRE_2026_BASE["lateral_mu0"] * TYRE_GRIP_2026
    p.tyres.longitudinal.mu0 = TYRE_2026_BASE["longitudinal_mu0"] * TYRE_GRIP_2026
    p.tyres.load_sensitivity = TYRE_2026_BASE["load_sensitivity"]
    p.tyres.lateral.peak_slip = math.radians(TYRE_2026_BASE["lateral_peak_slip_deg"])
    p.aero.active_aero = True
    # Engine: the 2025 curve's shape scaled to a ~400 kW ICE, plus up to 350 kW of MGU-K.
    e, rpm = p.engine, np.asarray(p.engine.rpm_points, float)
    t25 = np.asarray(Engine().torque_points, float)  # the shape the 2026 car was calibrated with (docs/calibration)
    omega = rpm * RPM_TO_RADS
    ers25 = np.minimum(120e3 / omega, 0.5 * t25)
    ice = t25 - ers25
    ice *= r["ice_kw"] * 1e3 / float(np.max(ice * omega))
    mguk = np.minimum(r["mguk_kw"] * 1e3 / omega, 1.5 * ice)  # never more than 60 % of the total
    e.torque_points = tuple(float(x) for x in ice + mguk)
    p.ers.power = p.ers.harvest_power = r["mguk_kw"] * 1e3
    p.ers.exhaust_harvest = 0.0  # no MGU-H
    p.ers.max_torque_share = 0.6
    p.ers.deploy_taper_kmh = r["deploy_taper_kmh"]
    return p
