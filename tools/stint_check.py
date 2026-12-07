"""Tyre degradation check: real race stints (OpenF1 timing data) against the simulator's long stints.

    python tools/stint_check.py real --year 2025 --keys bahrain,barcelona,monza --out real.csv
    python tools/stint_check.py sim --keys bahrain --laps 30 --run ../carsim-tv/cluster_runs/r-a100 --out sim.csv

real: every green-flag race lap with its compound (C1-C6 by the circuit's allocation, or INTER/WET) and
      tyre age, corrected for fuel burning off, written per lap. Pit in/out laps, the first lap, laps under
      safety car / VSC / red flag (the whole field slow), and laps slower than 107 % of the driver's median
      are left out.
sim:  a trained driver (default V8, the best so far: cluster_runs/r-a100) drives `laps` laps from the line on
      a calendar circuit with a full tank, tyre temperatures and wear on; one row per lap. (The physics guide
      alone cannot: its speed targets assume warm tyres and crash it at Monza's first chicane on lap 1.)

Fuel correction: a lap with more fuel on board is slower by FUEL_S_PER_KG per kg. Both sides are corrected
the same way, so what is left is the tyres (plus track evolution on the real side).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibrate import CACHE  # noqa: E402

# s of lap time per kg of fuel. Rule of thumb "10 kg of fuel costs around 0.3-0.4 s per lap, depending on the
# circuit" (Gary Anderson, The Race: https://www.the-race.com/formula-1/gary-anderson-how-to-decipher-fuel-loads-in-f1-testing/);
# we take the low end. Not a primary source: to be checked against the simulator's own fuel sensitivity.
FUEL_S_PER_KG = 0.03
# kg of fuel at the race start: an estimate (actual loads are not published). A 110 kg race limit is widely
# reported (e.g. Motor Sport Magazine:
# https://motorsportmagazine.com/articles/opinions/mph-why-rivals-are-suspicious-ferraris-fuel-error-behind-controversy),
# but it is not in the text of the FIA 2025 Technical Regulations (Issue 3) or Sporting Regulations (Issue 4);
# the 2025 rules limit the fuel flow instead: 100 kg/h (Technical Regulations Art. 5.2.3).
START_FUEL_KG = 100.0

# Pirelli's 2025 race allocation per circuit (hard, medium, soft), from Pirelli's pre-race press releases and
# formula1.com's "What tyres will the teams have" previews (checked 27 Nov 2026; Spa, Austin, Mexico skip a step).
ALLOCATION_2025 = {
    "melbourne": ("C3", "C4", "C5"), "shanghai": ("C2", "C3", "C4"), "suzuka": ("C1", "C2", "C3"),
    "bahrain": ("C1", "C2", "C3"), "jeddah": ("C3", "C4", "C5"), "miami": ("C3", "C4", "C5"),
    "monaco": ("C4", "C5", "C6"), "barcelona": ("C1", "C2", "C3"), "montreal": ("C4", "C5", "C6"),
    "spielberg": ("C3", "C4", "C5"), "silverstone": ("C2", "C3", "C4"), "spa": ("C1", "C3", "C4"),
    "hungaroring": ("C3", "C4", "C5"), "zandvoort": ("C2", "C3", "C4"), "monza": ("C3", "C4", "C5"),
    "baku": ("C4", "C5", "C6"), "singapore": ("C3", "C4", "C5"), "austin": ("C1", "C3", "C4"),
    "mexico": ("C2", "C4", "C5"), "interlagos": ("C2", "C3", "C4"), "las_vegas": ("C3", "C4", "C5"),
    "lusail": ("C1", "C2", "C3"), "yas_marina": ("C3", "C4", "C5"),
}


OPENF1 = "https://api.openf1.org/v1"
UA = {"User-Agent": "carsim-track-builder/0.1"}
OPENF1_PAUSE_S = 2.0  # wait after each download: OpenF1's free tier answers 429 to quick bursts [DESIGN]
# How OpenF1 names the circuit of each calendar key (its `circuit_short_name`).
OPENF1_NAME = {
    "melbourne": "Melbourne", "shanghai": "Shanghai", "suzuka": "Suzuka", "bahrain": "Sakhir", "jeddah": "Jeddah",
    "miami": "Miami", "monaco": "Monte Carlo", "barcelona": "Catalunya", "montreal": "Montreal",
    "spielberg": "Spielberg", "silverstone": "Silverstone", "spa": "Spa-Francorchamps", "hungaroring": "Hungaroring",
    "zandvoort": "Zandvoort", "monza": "Monza", "baku": "Baku", "singapore": "Singapore", "austin": "Austin",
    "mexico": "Mexico City", "interlagos": "Interlagos", "las_vegas": "Las Vegas", "lusail": "Lusail",
    "yas_marina": "Yas Marina Circuit",
}
# A lap whose field median is this much slower than the race's median ran under a safety car, VSC or red flag.
# Design choice: SC/VSC laps are 30-40 % slower, ordinary traffic or tyre phases a few %.
NEUTRALISED = 1.05
SLOW_LAP = 1.07  # laps slower than this times the driver's median are dropped (the 107 % rule's figure, reused)


def _openf1(endpoint: str, cache_name: str, **query):
    """One OpenF1 endpoint as a list of dicts, downloaded once into the local cache."""
    import json
    import urllib.parse
    import urllib.request
    f = CACHE / "openf1" / f"{cache_name}.json"
    if not f.exists():
        url = f"{OPENF1}/{endpoint}?{urllib.parse.urlencode(query)}"
        data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        time.sleep(OPENF1_PAUSE_S)
    return json.loads(f.read_text())


def _race_session(year: int, key: str) -> int:
    """OpenF1's session key of `year`'s Grand Prix at calendar circuit `key`."""
    sessions = _openf1("sessions", f"sessions_{year}_race", year=year, session_name="Race")
    match = [x for x in sessions if x["circuit_short_name"] == OPENF1_NAME[key]]
    if not match:
        raise KeyError(f"no {year} race at {OPENF1_NAME[key]!r}; OpenF1 has: "
                       f"{', '.join(sorted(x['circuit_short_name'] for x in sessions))}")
    return match[0]["session_key"]


def race_temps(year: int, key: str) -> tuple:
    """Mean air and track temperature (deg C) during `year`'s Grand Prix at `key`, from OpenF1's weather
    feed (the circuit's official weather station, about one sample a minute)."""
    sk = _race_session(year, key)
    weather = _openf1("weather", f"{sk}_weather", session_key=sk)
    return (float(np.mean([w["air_temperature"] for w in weather])),
            float(np.mean([w["track_temperature"] for w in weather])))


def set_race_weather(car, air_c: float, track_c: float):
    """Dry weather with this air and track temperature for the whole stint. The simulator's track drifts
    towards air + solar_gain * (1 - cloud), so the cloud cover is chosen to hold `track_c` there (clipped to
    0..1: a track hotter than air + solar_gain starts at track_c and cools slowly, tau = track_tau)."""
    from carsim.conditions import Weather
    cond = car.cond
    cloud = float(np.clip(1.0 - (track_c - air_c) / cond.sp.solar_gain, 0.0, 1.0))
    cond.weather = Weather.dry(air_temp_c=air_c, cloud=cloud)
    cond.now = cond.weather.at(cond.t)
    cond.track_temp = track_c


def real_laps(year: int, key: str, log=print) -> list:
    """Green-flag race laps of `year`'s Grand Prix at `key`, one dict per lap (see the module docstring).
    Lap times and stints (compound, tyre age) from OpenF1, which publishes the official timing data."""
    sk = _race_session(year, key)
    laps = _openf1("laps", f"{sk}_laps", session_key=sk)
    stints = _openf1("stints", f"{sk}_stints", session_key=sk)
    total = max(x["lap_number"] for x in laps)
    air, track_t = race_temps(year, key)
    names = dict(zip(("HARD", "MEDIUM", "SOFT"), ALLOCATION_2025.get(key, ("H", "M", "S"))))
    # Laps run under a safety car, VSC or red flag: the whole field is slow.
    by_lap = {}
    for x in laps:
        if x["lap_duration"]:
            by_lap.setdefault(x["lap_number"], []).append(x["lap_duration"])
    race_med = float(np.median([t for v in by_lap.values() for t in v]))
    neutral = {n for n, v in by_lap.items() if np.median(v) > NEUTRALISED * race_med}
    stint_of = {}
    for st in stints:
        if st["lap_start"] is None or st["lap_end"] is None:
            continue
        for n in range(st["lap_start"], st["lap_end"] + 1):
            stint_of[(st["driver_number"], n)] = st
    rows = []
    for x in laps:
        n, t, st = x["lap_number"], x["lap_duration"], stint_of.get((x["driver_number"], x["lap_number"]))
        if (not t or st is None or n <= 1 or n in neutral or x["is_pit_out_lap"] or not st["compound"]
                or (n == st["lap_end"] and n < total)):  # the in-lap ends in the pit lane
            continue
        fuel = START_FUEL_KG * (1 - (n - 0.5) / total)
        rows.append({"circuit": key, "year": year, "driver": x["driver_number"], "stint": st["stint_number"],
                     "lap": n, "tyre_age": st["tyre_age_at_start"] + n - st["lap_start"] + 1,
                     "compound": st["compound"], "c_number": names.get(st["compound"], st["compound"]),
                     "lap_s": round(t, 3), "fuel_kg": round(fuel, 1),
                     "lap_s_fuel_corr": round(t - FUEL_S_PER_KG * fuel, 3),
                     "air_c": round(air, 1), "track_c": round(track_t, 1)})
    med = {}
    for r in rows:
        med.setdefault(r["driver"], []).append(r["lap_s"])
    med = {d: float(np.median(v)) for d, v in med.items()}
    rows = [r for r in rows if r["lap_s"] <= SLOW_LAP * med[r["driver"]]]
    log(f"{year} {key}: {len(rows)} green-flag laps of {total}-lap race, {len(neutral)} neutralised laps, "
        f"air {air:.0f} C, track {track_t:.0f} C")
    return rows


def sim_stint(key: str, laps: int, run: Path, fuel_kg: float = START_FUEL_KG, adaptive: bool | None = None,
              compound: str = "slick", temps: tuple | None = None, log=print) -> list:
    """A trained driver (run folder `run`: its best driver, as it was trained to drive) drives `laps` laps of
    f1:<key> from the line with `fuel_kg` on board, tyres from the blankets; one row per lap. adaptive: force the
    adaptive guide on or off (None: as the run was trained). temps: (air, track) deg C for the stint
    (see race_temps); None keeps the training weather (Weather.dry(): 22 C air, about 36 C track)."""
    return drive_laps(key, laps, run, fuel_kg, adaptive, compound, temps, log=log)[0]


def drive_laps(key: str, laps: int, run: Path, fuel_kg: float = START_FUEL_KG, adaptive: bool | None = None,
               compound: str = "slick", temps: tuple | None = None, telemetry: bool = False, log=print):
    """sim_stint's drive, returning (lap rows, telemetry rows). telemetry=True also keeps the car's full
    telemetry row (Car2D.step: forces, temperatures, wear, rpm, fuel...) once per control step (CONTROL_DT),
    plus "lap" (laps completed so far); otherwise the telemetry list stays empty.
    `key` may also name any circuit by its full name ("power:3"); a bare key is the calendar's f1:<key>."""
    from carsim import learn
    from carsim.dynamics import WHEELS
    name = key if ":" in key else f"f1:{key}"
    track = learn._track(name)
    hidden = learn._run_hidden(run)
    theta = learn.adapt_theta(np.load(run / "policy.npy"), hidden, learn._saved_obs_names(run))[0]
    policy = learn.Policy(learn.N_OBS, hidden, theta=theta)
    driver = learn.run_driver(run)
    if adaptive is not None:
        driver["adaptive_guide"] = adaptive
    cfg = learn.EpisodeConfig(track=name, laps=laps, max_time=laps * 400.0, fuel_kg=fuel_kg, compound=compound, **driver)
    car = learn.make_car(track, cfg, 0)
    learn.set_driver(car, driver)
    if temps is not None:
        set_race_weather(car, *temps)
    car.offtrack_time = 0.0
    s = car.state
    s.x, s.y, s.psi = float(track.x[0]), float(track.y[0]), float(track.heading[0])
    car.set_speed(cfg.start_speed)
    s.gear = learn._start_gear(car, cfg.start_speed)
    n_sub = max(int(round(learn.CONTROL_DT / cfg.phys_dt)), 1)
    i, last_s, lap_start, rows, tele = 0, float(track.s[0]), 0.0, [], []
    while s.t < cfg.max_time and len(rows) < laps:
        i = track.nearest(s.x, s.y, i)
        inp = learn.controls(policy.act(learn.observe(car, track, i)), car, track, i)
        for k in range(n_sub):
            r = car.step(inp, cfg.phys_dt, row=telemetry and k == n_sub - 1)
        if telemetry:
            tele.append({**r, "lap": len(rows)})
        i = track.nearest(s.x, s.y, i)
        if track.s[i] - last_s < -track.length / 2:  # crossed the line
            ty = s.tyres
            rows.append({"circuit": key, "compound": compound, "lap": len(rows) + 1, "lap_s": round(s.t - lap_start, 3),
                         "fuel_kg": round(car.fuel, 2), "guide_grip": round(getattr(car, "_guide_grip", 1.0), 3),
                         "lap_s_fuel_corr": round(s.t - lap_start - FUEL_S_PER_KG * car.fuel, 3),
                         "air_c": round(car.cond.now.air_temp_c, 1), "track_c": round(car.cond.track_temp, 1),
                         **{f"tsurf_{n}": round(ty[k].t_surface, 1) for k, n in enumerate(WHEELS)},
                         **{f"tcore_{n}": round(ty[k].t_core, 1) for k, n in enumerate(WHEELS)},
                         **{f"wear_{n}": round(ty[k].wear, 4) for k, n in enumerate(WHEELS)}})
            log(f"{key} lap {len(rows):2d}: {rows[-1]['lap_s']:.3f} s, fuel {car.fuel:5.1f} kg, "
                f"wear rr {ty[3].wear:.3f}, surface rr {ty[3].t_surface:.0f} C", flush=True)
            lap_start = s.t
        last_s = float(track.s[i])
        learn.update_offtrack(car, learn.CONTROL_DT)
        if "barrier" in car.surfaces or car.offtrack_time > learn.DSQ_OFFTRACK_S:
            log(f"{key}: crashed or disqualified on lap {len(rows) + 1} at {track.s[i]:.0f} m", flush=True)
            break
    return rows, tele


def _write(rows, out: Path):
    """Rows (dicts with the same keys) as a CSV file; nothing is written when there are no rows."""
    if not rows:
        print(f"no rows: {out} not written")
        return
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    """Command line (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["real", "sim"])
    ap.add_argument("--keys", required=True, help="comma-separated calendar circuit keys")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--laps", type=int, default=30)
    ap.add_argument("--run", type=Path, default=Path("cluster_runs/r-a100"), help="sim: the driver's run folder")
    ap.add_argument("--adaptive-guide", action="store_true", help="sim: force the adaptive guide on")
    ap.add_argument("--compound", default="slick", help="sim: tyre compound (C1-C6, intermediate, wet, slick)")
    ap.add_argument("--race-temps", action="store_true",
                    help="sim: the mean air and track temperature of --year's race there (OpenF1 weather)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows = []
    for key in (k.strip() for k in a.keys.split(",")):
        if a.cmd == "real":
            rows += real_laps(a.year, key)
        else:
            temps = race_temps(a.year, key) if a.race_temps else None
            rows += sim_stint(key, a.laps, a.run, adaptive=True if a.adaptive_guide else None,
                              compound=a.compound, temps=temps)
    _write(rows, a.out)


if __name__ == "__main__":
    main()
