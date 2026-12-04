"""Every circuit the simulator knows, by name.

    get_track("short")       1.1 km club circuit          (made-up)
    get_track("test")        2.5 km test circuit          (made-up)
    get_track("hill")        the test circuit with 23 m of elevation
    get_track("monza")       Autodromo Nazionale Monza, 5.79 km, real centreline and widths
    get_track("random:42")   a random circuit (carsim.trackgen), the same one for the same seed
    get_track("power:42")    a random Monza-like circuit: narrow, long straights, tight chicanes
    get_track("f1:suzuka")   a circuit of the 2026 F1 calendar (carsim.f1_calendar): a HELD-OUT
                             test set, never trained on (learn.py refuses it as a training track)

Real circuits come from surveyed data in carsim/data/tracks (see the README there for
sources and licence).
"""
import csv
import functools
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .track import Track, circular_gaussian, hill_circuit, short_circuit
from .track import test_circuit as long_circuit
from .trackgen import mixed_track, power_track, random_track, street_track

DATA = Path(__file__).parent / "data" / "tracks"


def load_tum_csv(path, name: str, ds: float = 1.0) -> Track:
    """A circuit in the TUM racetrack-database format: x_m, y_m, w_tr_right_m, w_tr_left_m.

    The surveyed points (~5 m apart) are joined with a periodic cubic spline and sampled every
    `ds` m, so curvature is smooth instead of jumping at every survey point."""
    d = np.loadtxt(path, delimiter=",", comments="#")
    x, y, w_right, w_left = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    seg = np.hypot(np.diff(np.append(x, x[0])), np.diff(np.append(y, y[0])))
    u = np.concatenate([[0.0], np.cumsum(seg)])
    close = lambda a: np.append(a, a[0])
    splines = [CubicSpline(u, close(a), bc_type="periodic") for a in (x, y, w_left, w_right)]
    n = int(round(u[-1] / ds))
    t = np.linspace(0.0, u[-1], n, endpoint=False)
    xs, ys, wl, wr = (sp(t) for sp in splines)
    return Track.from_points(name, xs, ys, ds=ds, smooth=5, width_left=wl, width_right=wr)


ELEVATION = DATA / "elevation"  # <key>.csv: s_m, z_m (m above sea level), tools/build_elevation.py


# Height difference between the lowest and highest point of the lap (m), as published by
# Formula1.com ("Highs and lows - which F1 track has the most elevation changes?", 2016). Terrain
# models see trees and stands, so where our profile's range is more than RANGE_TOL off, the profile
# is scaled about its mean to this range (its shape kept). Circuits kept flat stay flat.
PUBLISHED_RANGE_M = {"spa": 102.2, "spielberg": 63.5, "interlagos": 43.0, "suzuka": 40.4, "hungaroring": 34.7,
                     "austin": 30.9, "barcelona": 29.6, "baku": 26.8, "sepang": 22.0, "bahrain": 16.9,
                     "monza": 12.8, "silverstone": 11.3, "yas_marina": 10.7, "shanghai": 7.4, "montreal": 5.2,
                     "melbourne": 2.6}
RANGE_TOL = 0.10


def published_scale(key: str, z: np.ndarray) -> float:
    """Factor the height profile of `key` is scaled by (1.0: no published figure, flat, or close enough)."""
    rng = float(z.max() - z.min())
    pub = PUBLISHED_RANGE_M.get(key)
    if pub is None or rng < 0.5 or abs(rng / pub - 1) <= RANGE_TOL:
        return 1.0
    return pub / rng


def with_elevation(track: Track, key: str) -> Track:
    """The track with its surveyed height profile, if there is one (and `altitude_m`, the mean
    height above sea level, which sets the air pressure). Unchanged if there is no file. The
    profile is scaled to the published height range where it is known (PUBLISHED_RANGE_M)."""
    f = ELEVATION / f"{key}.csv"
    if not f.exists():
        return track
    d = np.loadtxt(f, delimiter=",", comments="#")
    s_m, z_m = d[:, 0], d[:, 1]
    # The file's points are OUT_DS apart (tools/build_elevation.py). Joined by straight lines, the grade would jump at
    # every point and the vertical curvature (what lifts the car over a crest) would be a train of spikes, up to
    # +-3 g at 270 km/h. A Gaussian as wide as the point spacing rounds off those kinks; the hills themselves were
    # already smoothed over 30 m when the file was built, so they are unchanged.
    ds = track.length / len(track.s)
    z = circular_gaussian(np.interp(track.s, s_m, z_m, period=track.length), float(np.median(np.diff(s_m))) / ds)
    k = published_scale(key, z)  # after the smoothing, so the range driven is the published one
    if k != 1.0:
        z = z.mean() + (z - z.mean()) * k
    out = track.with_elevation(lambda s: float(np.interp(s, track.s, z, period=track.length)))
    out.altitude_m = float(z.mean())
    return out


def monza(elevation: bool = True) -> Track:
    """Autodromo Nazionale Monza, the F1 layout (5.793 km officially), run clockwise.

    The lap starts on the main straight, just before the start/finish line. Heights from
    data/tracks/elevation/monza.csv (terrain model, smoothed) unless elevation=False."""
    tr = load_tum_csv(DATA / "monza.csv", "Monza")
    return with_elevation(tr, "monza") if elevation else tr


def sepang(elevation: bool = True) -> Track:
    """Sepang International Circuit (5.543 km officially), the F1 layout, from the TUM survey: a
    circuit you may train on, like `monza` (its calendar twin "f1:sepang" stays held out)."""
    tr = load_tum_csv(DATA / "sepang.csv", "Sepang")
    return with_elevation(tr, "sepang") if elevation else tr


ABRASION_FILE = DATA.parent / "pirelli_abrasion.csv"  # Pirelli's rating per circuit key, with the source of each


@functools.cache
def abrasion_ratings() -> dict:
    """Pirelli's asphalt abrasion rating (1-5) per circuit key (f1_calendar keys), from ABRASION_FILE."""
    with open(ABRASION_FILE) as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {r["key"]: float(r["asphalt_abrasion"]) for r in rows}


def abrasion_of(name: str) -> float:
    """The asphalt abrasion of circuit `name`: Pirelli's rating for a real circuit (f1:<key>, monza, sepang), else
    Track's default (the middle rating: generated circuits, and real ones Pirelli has not rated)."""
    from .runoff import calendar_key
    key = calendar_key(name)
    return abrasion_ratings().get(key, Track.abrasion) if key else Track.abrasion


NAMED = {"short": short_circuit, "test": long_circuit, "hill": hill_circuit, "monza": monza, "sepang": sepang}
REAL = {"monza", "sepang"}  # circuits built from survey data


def get_track(name: str, runoff: bool = True) -> Track:
    """A circuit by name: one of NAMED, "random:<seed>" (also "random" = seed 0), "power:<seed>"
    or "f1:<key>" (the 2026 calendar, carsim.f1_calendar). With run-off areas and barriers beyond
    the kerbs (carsim.runoff) unless runoff=False (the old open field of grass)."""
    tr = _get_track(name)
    if runoff:
        from .runoff import with_runoff
        tr = with_runoff(tr, name)
    tr.abrasion = abrasion_of(name)
    return tr


def _get_track(name: str) -> Track:
    """Build a track from its name: f1:<key> (2026 calendar), power:/mixed:/street:/random:<seed> (generated
    training circuits), or one of the NAMED test circuits. Uncached; get_track caches it."""
    if name.startswith("f1:"):
        from . import f1_calendar
        return f1_calendar.load(name[3:])
    if name.startswith("power:"):
        return power_track(int(name.partition(":")[2]))
    if name.startswith("mixed:"):
        return mixed_track(int(name.partition(":")[2]))
    if name.startswith("street:"):
        return street_track(int(name.partition(":")[2]))
    if name.startswith("random"):
        _, _, seed = name.partition(":")
        return random_track(int(seed or 0))
    if name not in NAMED:
        raise KeyError(f"unknown track {name!r}: choose from {', '.join(NAMED)} or random:<seed>")
    return NAMED[name]()


def track_arg(value: str) -> str:
    """argparse type: a valid track name."""
    import argparse
    if value in NAMED:
        return value
    if value.startswith("random"):
        _, _, seed = value.partition(":")
        if seed == "" or seed.isdigit():
            return value
    for kind in ("power:", "mixed:", "street:"):
        if value.startswith(kind) and value.partition(":")[2].isdigit():
            return value
    if value.startswith("f1:"):
        from .f1_calendar import BY_KEY
        if value[3:] in BY_KEY:
            return value
    raise argparse.ArgumentTypeError(f"unknown track {value!r}: choose from {', '.join(NAMED)}, random:<seed>, "
                                     "power:<seed>, mixed:<seed>, street:<seed> or f1:<key> (python -m carsim.f1_calendar list)")


class _Registry(dict):
    """dict-like TRACKS that also answers random:<seed> (old code does TRACKS[name]())."""

    def __getitem__(self, name):
        if name in NAMED:
            return NAMED[name]
        return lambda: get_track(name)

    def __contains__(self, name):
        try:
            track_arg(name)
            return True
        except Exception:
            return False


TRACKS = _Registry(NAMED)
