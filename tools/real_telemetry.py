"""Real telemetry of a qualifying pole lap from OpenF1 (https://openf1.org, no account needed), for the physics checks.

    python tools/real_telemetry.py --year 2025 --keys monza,silverstone,monaco --out-dir DIR

For each calendar circuit: the fastest lap of `year`'s qualifying (all drivers), with OpenF1's car data
(speed km/h, rpm, gear, throttle %, brake on/off, DRS; ~3.7 Hz) and the car's position (x, y, z in OpenF1's
1/10 m circuit frame, ~3.7 Hz), merged on time. One CSV per circuit: <year>_<key>_q.csv, first line a comment
with the driver and lap time. Downloads are cached as JSON in the same folder as stint_check's OpenF1 cache.

Limits of the data (OpenF1 docs, https://openf1.org/#car-data): the samples are not evenly spaced, about 270 ms
apart, so peak accelerations computed from them are smoothed; brake is on/off only. OpenF1's laps carry no
"deleted" flag: the fastest lap could be one later deleted for track limits, so check lap_s against the official pole.
"""
import argparse
import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stint_check import OPENF1_NAME, _openf1  # noqa: E402


def _time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _quali_session(year: int, key: str) -> int:
    """OpenF1's session key of `year`'s qualifying at calendar circuit `key`."""
    sessions = _openf1("sessions", f"sessions_{year}_quali", year=year, session_name="Qualifying")
    match = [x for x in sessions if x["circuit_short_name"] == OPENF1_NAME[key]]
    if not match:
        raise KeyError(f"no {year} qualifying at {OPENF1_NAME[key]!r}")
    return match[0]["session_key"]


def pole_lap(year: int, key: str):
    """(driver number, lap time s, rows) of the fastest qualifying lap. rows: dicts with t (s from the lap start),
    kmh, rpm, gear, throttle, brake, drs, x, y, z (m, position interpolated onto the car-data times)."""
    sk = _quali_session(year, key)
    laps = [x for x in _openf1("laps", f"{sk}_laps", session_key=sk) if x.get("lap_duration") and x.get("date_start")]
    best = min(laps, key=lambda x: x["lap_duration"])
    drv, t0, dur = best["driver_number"], _time(best["date_start"]), float(best["lap_duration"])
    window = {"session_key": sk, "driver_number": drv,
              "date>": (t0 - timedelta(seconds=2)).isoformat(), "date<": (t0 + timedelta(seconds=dur + 2)).isoformat()}
    car = _openf1("car_data", f"{sk}_{drv}_car_{best['lap_number']}", **window)
    loc = _openf1("location", f"{sk}_{drv}_loc_{best['lap_number']}", **window)
    lt = np.array([(_time(p["date"]) - t0).total_seconds() for p in loc])
    ct = np.array([(_time(c["date"]) - t0).total_seconds() for c in car])
    pos = {a: np.round(np.interp(ct, lt, [p[a] for p in loc]) / 10.0, 2) if len(lt) else [""] * len(ct)
           for a in ("x", "y", "z")}
    rows = [{"t": round(float(t), 3), "kmh": c["speed"], "rpm": c["rpm"], "gear": c["n_gear"],
             "throttle": c["throttle"], "brake": c["brake"], "drs": c["drs"],
             **{a: (float(pos[a][i]) if len(lt) else "") for a in pos}}
            for i, (t, c) in enumerate(zip(ct, car))]
    return drv, dur, rows


def main(argv=None):
    """Command line (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--keys", required=True, help="calendar keys, comma-separated (e.g. monza,silverstone)")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for key in (k.strip() for k in a.keys.split(",")):
        drv, dur, rows = pole_lap(a.year, key)
        out = a.out_dir / f"{a.year}_{key}_q.csv"
        with open(out, "w", newline="") as f:
            f.write(f"# {a.year} qualifying {key}, fastest lap: car {drv}, lap_s={dur:.3f}, source OpenF1\n")
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{key}: car {drv} {dur:.3f} s, {len(rows)} samples -> {out}")


if __name__ == "__main__":
    main()
