"""Tyre temperature, pressure and wear — roadmap phase 7.

Each tyre has two thermal masses: the surface (tread skin) and the core
(carcass + inflation gas). Heat sources and sinks:

  * sliding friction: |Fx * slip speed_x| + |Fy * slip speed_y|; a share goes into the tread
  * carcass flexing: proportional to load * speed, heats the core
  * surface -> core conduction
  * surface -> air convection (grows with speed) and surface -> track conduction
  * core -> rim/air, and brake heat into the core through the rim (Brakes.rim_conductance)

Grip factor = temperature window x pressure window x wear. Wear grows with
sliding energy and accelerates when the tread runs hot. Past the wear "cliff"
grip falls away quickly.

Where the numbers come from (tag after each value):
  [EST]     estimate: a plausible value, not from a published source. The tyre model is being rebuilt
            against real stint data and Pirelli's published figures (notebooks/LOG.md, tyre work, Nov 2026).
  [RULE]    a rule value, source on the line
  [DESIGN]  a model setting, not a property of a real tyre or track
  [FIT]     fitted on real data, source on the line
"""
import math
from dataclasses import dataclass


# Asphalt abrasion (Pirelli's 1-5 rating per circuit, Track.abrasion) scales the wear rate by ABRASION_STEP per
# rating step away from ABRASION_REF (3, the calendar's median rating). Fitted together with wear_rate below on
# 30-lap stints of fp-88 at the 2025 race temperatures against the real 2025 dry-race degradation of 7 circuits
# (log of real / simulated s per lap against the rating): step 1.2 (90 % bootstrap range 0.9-1.7, i.e. weak),
# overall scale 0.54 (0.35-0.74; wear_rate uses 0.53, the value the check stints ran with). Fit:
# notebooks/cache/stints_2026-12-04/fit.py, notebooks/LOG.md "Tyre wear per circuit", 4 Dec 2026.
ABRASION_REF = 3.0  # [DESIGN]
ABRASION_STEP = 1.2  # wear-rate factor per rating step  [FIT, source above]


def abrasion_factor(rating: float) -> float:
    """Wear-rate factor of an asphalt with this abrasion rating (1.0 at ABRASION_REF)."""
    return ABRASION_STEP ** (rating - ABRASION_REF)


@dataclass
class ThermalParams:
    c_surface: float = 2500.0  # J/K, tread skin heat capacity  [EST]
    c_core: float = 14000.0  # J/K, carcass + gas  [EST]
    k_surface_core: float = 120.0  # W/K  [EST]
    h_air_base: float = 5.0  # W/K, surface to air at standstill  [EST]
    h_air_per_ms: float = 0.6  # W/K per m/s of road speed  [EST]
    k_track: float = 15.0  # W/K, surface to track  [EST]
    k_core_out: float = 50.0  # W/K, core to rim, brake ducts and air  [EST]
    slide_heat_share: float = 0.35  # share of sliding power that enters the tyre  [EST]
    flex_coeff: float = 0.016  # core heating = coeff * Fz * v (W)  [EST]

    # t_opt checked (notebooks/LOG.md "Physics check" (Dec 2026)): Pirelli's latest published working ranges (2019) are C1 110-140, C2 110-135, C3 105-135,
    # C4 90-120, C5 85-115 C (https://press.pirelli.com/whats-new-with-pirellis-2019-formula-1-tyres/). 100 C sits in
    # the soft compounds' range, below the hard ones'; simulated race stints run the tread at ~78-94 C (figure 05).
    t_opt: float = 100.0  # deg C, peak-grip tread temperature  [EST]
    t_window: float = 30.0  # deg C, hot side of the window  [EST]
    t_window_cold: float = 45.0  # deg C, cold side: a cold tyre loses grip more gently than an overheated one  # deg C, half-width of the window  [EST]
    temp_penalty: float = 0.08  # grip lost at one window-width off the optimum  [EST]
    surface_weight: float = 0.7  # effective grip temperature = mix of surface and core  [EST]

    # Off the tarmac: grass and gravel coat the tread (dirt costs grip until it wears off on the asphalt)
    # and the cool, damp ground draws heat out of it.
    dirt_grip_loss: float = 0.10  # grip lost with a fully dirty tread  [EST]
    dirt_pickup_m: float = 4.0  # m rolled on grass/gravel to pick up ~63 % of full dirt  [EST]
    dirt_clean_m: float = 250.0  # m on asphalt to shed ~63 % of it (a corner or two)  [EST]
    offtrack_cooling: float = 40.0  # W/K, extra tread cooling into grass/gravel  [EST]

    pressure_set: float = 1.45  # bar gauge, cold set at blanket temperature  [EST]
    pressure_opt: float = 1.60  # bar gauge, hot optimum  [EST]
    pressure_penalty: float = 2.0  # [EST]

    wear_rate: float = 0.265e-7  # tread fraction per joule of sliding energy (at t_opt)  [FIT, see ABRASION_STEP;
    # was 0.5e-7 [EST], which wore fp-88's tyres ~2x too fast at the real race temperatures]
    wear_temp_scale: float = 30.0  # wear doubles roughly every 21 deg C above t_opt  [EST]
    wear_grip_loss: float = 0.10  # linear grip loss over the useful life  [EST]
    cliff: float = 0.75  # wear fraction where the cliff starts  [EST]
    cliff_loss: float = 1.2  # extra grip loss per unit wear past the cliff  [EST]

    blanket_temp: float = 70.0  # deg C at the start of a stint  [RULE] slicks may be heated to at most 70 C, tread and sidewall, checked with a heat gun (The Race, 2025: https://www.the-race.com/formula-1/f1-teams-warned-over-tyre-temperature-tricks-after-two-breach-limit)
    # Tyres at the end of an out-lap from the blankets (surface, core; deg C): where a qualifying lap starts.
    # [FIT] the scripted LapDriver at 90 % of the grip limit, 40 kg fuel, 25 C air, one lap from the pit exit
    # (80 km/h) on f1:austin, bahrain, monza, silverstone and suzuka: fronts 74-83 / 91-98, rears 90-101 /
    # 99-110 (notebooks/LOG.md, "Physics check, part 2"). The core ends hotter than the tread: the brakes heat
    # it through the rim, and the tread cools on the last straight.
    outlap_front: tuple = (80.0, 95.0)
    outlap_rear: tuple = (95.0, 105.0)


@dataclass
class TyreThermalState:
    t_surface: float
    t_core: float
    wear: float = 0.0  # 0 new .. 1 worn through
    p_slide: float = 0.0  # last sliding power, W (for telemetry)
    dirt: float = 0.0  # 0 clean .. 1 coated with grass/gravel dust

    @classmethod
    def from_blankets(cls, tp: ThermalParams):
        return cls(tp.blanket_temp, tp.blanket_temp)

    @classmethod
    def after_outlap(cls, tp: ThermalParams, front: bool):
        """Tyre at the line after an out-lap (ThermalParams.outlap_front / outlap_rear)."""
        return cls(*(tp.outlap_front if front else tp.outlap_rear))


def pressure(tp: ThermalParams, st: TyreThermalState) -> float:
    """Hot gauge pressure (bar) from the core temperature: ideal gas, constant volume."""
    abs_set = tp.pressure_set + 1.013
    return abs_set * (st.t_core + 273.15) / (tp.blanket_temp + 273.15) - 1.013


def grip_factor(tp: ThermalParams, st: TyreThermalState) -> float:
    t_eff = tp.surface_weight * st.t_surface + (1 - tp.surface_weight) * st.t_core
    window = tp.t_window if t_eff > tp.t_opt else tp.t_window_cold
    g_temp = max(0.6, 1 - tp.temp_penalty * ((t_eff - tp.t_opt) / window) ** 2)
    dp = (pressure(tp, st) - tp.pressure_opt) / (tp.pressure_opt + 1.013)
    g_press = max(0.85, 1 - tp.pressure_penalty * dp * dp)
    g_wear = 1 - tp.wear_grip_loss * min(st.wear, 1.0)
    if st.wear > tp.cliff:
        g_wear -= tp.cliff_loss * (st.wear - tp.cliff)
    g_dirt = 1 - tp.dirt_grip_loss * st.dirt
    return max(g_temp * g_press * max(g_wear, 0.3) * g_dirt, 0.3)


def roll_surface(tp: ThermalParams, st: TyreThermalState, surface: str, ds: float) -> None:
    """Dirt on the tread after rolling ds metres on `surface`: picked up on grass and gravel, worn off
    on asphalt (track, kerbs, asphalt run-off)."""
    if surface in ("grass", "gravel"):
        st.dirt += (1.0 - st.dirt) * (1.0 - math.exp(-ds / tp.dirt_pickup_m))
    elif st.dirt > 0.0:
        st.dirt *= math.exp(-ds / tp.dirt_clean_m)


def update(tp: ThermalParams, st: TyreThermalState, p_slide: float, fz: float, v: float,
           t_air: float, t_track: float, dt: float, extra_cooling: float = 0.0, core_heat: float = 0.0):
    """Advance one tyre's temperatures and wear by dt. extra_cooling (W/K) = e.g. water on track;
    core_heat (W) = heat into the core from outside the tyre (the brake, through the rim)."""
    st.p_slide = p_slide
    q_slide = tp.slide_heat_share * p_slide
    q_flex = tp.flex_coeff * fz * abs(v)
    q_sc = tp.k_surface_core * (st.t_surface - st.t_core)
    q_air = (tp.h_air_base + tp.h_air_per_ms * abs(v)) * (st.t_surface - t_air)
    q_track = tp.k_track * (st.t_surface - t_track) + extra_cooling * (st.t_surface - min(t_air, t_track))
    q_core_out = tp.k_core_out * (st.t_core - t_air)
    st.t_surface += dt * (q_slide - q_sc - q_air - q_track) / tp.c_surface
    st.t_core += dt * (q_flex + q_sc - q_core_out + core_heat) / tp.c_core
    hot = math.exp((st.t_surface - tp.t_opt) / tp.wear_temp_scale)
    st.wear = min(st.wear + dt * tp.wear_rate * p_slide * hot, 1.0)
