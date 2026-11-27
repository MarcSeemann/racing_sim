"""Evaluate trained drivers: 3 laps from the line on the standard tests, on any circuits, on the F1 calendar.

    python tools/evaluate.py --runs r-a100,v-mix --dir cluster_runs --out results.csv
    python tools/evaluate.py --runs v-mix --end --tracks mixed:100,street:100 --no-tests --out end.csv
    python tools/evaluate.py --runs r-a100 --calendar --no-tests --out f1.csv

Each run is a folder <dir>/<run>/ (policy.npy, config.json, checkpoint.npz). Its best driver drives
(policy.npy), or with --end also the weights where training stood (checkpoint.npz, labelled <run>-end).
Every drive uses carsim.learn.drive_run, so it drives exactly as the run was trained to.
One CSV row per (driver, circuit): laps done, clean laps (no track-limit violation), lap times, how it ended.
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carsim.f1_calendar import PREFIX, track_names  # noqa: E402
from carsim.learn import drive_run  # noqa: E402

# The circuits every notebook's "standard tests" use: the old held-out training kinds and Monza.
STANDARD_TESTS = ("random:0", "random:1", "random:2", "random:3", "power:0", "power:1", "monza")
UNSEEN_NEW = tuple(f"mixed:{i}" for i in range(100, 106)) + tuple(f"street:{i}" for i in range(100, 103))


def _drive(job) -> dict:
    """One CSV row: the driver `label` (folder `path`, best or end of run) on `track`."""
    label, path, end, track, laps = job
    info = drive_run(Path(path), track, laps, end_of_run=end)
    lt = info["laps"][:laps]
    valid = info.get("laps_valid", [True] * len(lt))[:laps]
    return {"driver": label, "track": track, "group": "f1" if track.startswith(PREFIX) else track.split(":")[0],
            "laps_done": len(lt), "clean_laps": sum(valid), "finished": len(lt) >= laps,
            "total_s": round(sum(lt), 3) if len(lt) >= laps else "", "lap_times": " ".join(f"{x:.3f}" for x in lt),
            "progress_m": round(info["progress"]), "time_s": round(info["time"], 1),
            "reason": info["reason"], "violations": info["violations"]}


def main(argv=None):
    """Command line (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="comma-separated run names")
    ap.add_argument("--dir", type=Path, default=Path(os.environ.get("CARSIM_RUNS", "ai_runs")),
                    help="folder holding the runs (default: $CARSIM_RUNS or ai_runs)")
    ap.add_argument("--end", action="store_true", help="also drive each run's end-of-run weights")
    ap.add_argument("--no-tests", action="store_true", help="skip the standard tests")
    ap.add_argument("--unseen", action="store_true", help=f"the new kinds no run trains on: {', '.join(UNSEEN_NEW)}")
    ap.add_argument("--tracks", help="further circuits, comma-separated")
    ap.add_argument("--calendar", action="store_true", help="the 2026 F1 calendar (held out: report only)")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, required=True, help="CSV file to write")
    a = ap.parse_args(argv)

    tracks = [] if a.no_tests else list(STANDARD_TESTS)
    tracks += list(UNSEEN_NEW) if a.unseen else []
    tracks += [t.strip() for t in a.tracks.split(",")] if a.tracks else []
    tracks += track_names() if a.calendar else []
    drivers = []
    for run in (r.strip() for r in a.runs.split(",")):
        drivers.append((run, a.dir / run, False))
        if a.end:
            drivers.append((f"{run}-end", a.dir / run, True))
    jobs = [(label, str(path), end, t, a.laps) for label, path, end in drivers for t in tracks]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(_drive, jobs))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for label, _, _ in drivers:
        mine = [r for r in rows if r["driver"] == label]
        print(f"{label:16s} clean laps {sum(r['clean_laps'] for r in mine):3d}/{a.laps * len(mine)}, "
              f"finished {sum(r['finished'] for r in mine)}/{len(mine)} circuits")


if __name__ == "__main__":
    main()
