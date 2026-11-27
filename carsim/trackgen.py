"""Random circuits — for teaching the AI driver to drive ANY track, not one it memorised.

A random circuit is built the way real ones are drawn: straights joined by constant-radius
corners. Steps:

1. A random star-shaped polygon (corner points at sorted random angles and random distances
   from the middle). Star-shaped means it can never cross itself; pulling one point in deep
   between two far-out ones makes a hairpin, a nearly straight run of points a fast sweep.
2. It is scaled to a target lap length and every corner point is rounded off with an arc of
   random radius (tight hairpins to fast sweepers), never longer than half of either straight
   next to it, so neighbouring corners never overlap.
3. The lap starts part-way down the longest straight (the "main straight"), runs clockwise or
   anticlockwise at random, and gets a width that varies slowly round the lap (each side on
   its own) and, optionally, rolling elevation.
4. A circuit is rejected and redrawn if a corner would be tighter than `r_min`, or if two parts
   of the track that are far apart along the lap come too close side by side (no overlapping
   tarmac and room for run-off).

Everything comes from one seed, so `random_track(42)` is the same circuit every time.

    from carsim.trackgen import random_track
    tr = random_track(7)                       # 2.5-6 km, 11-16 m wide
    tr = random_track(7, elevation=15.0)       # with up to ~15 m of climbs and drops
    tr = power_track(7)                        # Monza-like: narrow, long straights, tight chicanes

Numbers in this file are design choices for the generated training circuits. The mixed and street
circuits were compared with the F1 calendar circuits (bends per km, esses, hairpins, elevation, slopes) in
notebook 20 and notebooks/LOG.md (26 Nov 2026); the F1 values there come from the calendar data.
"""
import dataclasses
import math

import numpy as np
from scipy.spatial import cKDTree

from .track import Track


@dataclasses.dataclass
class TrackGenConfig:
    length: tuple = (2500.0, 6000.0)  # m, target lap length range
    corners: tuple = (7, 16)  # number of corner points of the polygon (inclusive)
    width: tuple = (11.0, 16.0)  # m, nominal track width range (FIA Grade 1 minimum is 12 m)
    width_variation: float = 1.0  # m, how much each side wanders from nominal
    r_min: float = 15.0  # m, tightest corner allowed (a slow F1 hairpin)
    r_max: float = 300.0  # m, widest corner radius drawn
    dent: float = 0.45  # corner points sit 1-dent .. 1 of the way out: bigger = more hairpins
    deep_dent: float = 0.2  # chance that a corner point is pulled in much deeper (hairpins, infields)
    chicane: float = 0.35  # chance that a straight over 350 m gets a chicane
    chicane_radius: tuple = (15.0, 45.0)  # m
    chicane_angle: tuple = (25.0, 55.0)  # deg, how far the first part of a chicane turns
    chicane_min_straight: float = 350.0  # m, only straights longer than this can get a chicane
    min_half_width: float = 4.0  # m, the narrowest each side of the centreline may get
    runoff: float = 10.0  # m of space required between two separate parts of the track
    elevation: float = 0.0  # m, peak-to-peak height range (0 = flat)
    kerb_width: float = 1.5


def _turn_angle(a, b):
    """Signed angle (rad) from direction a to direction b, anticlockwise positive."""
    return math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])


def _smooth_periodic(rng, n, amplitude, modes=(1, 2, 3, 5)):
    """A smooth random function round the lap, n samples, peak-to-peak about `amplitude`."""
    t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    f = np.zeros(n)
    for k in modes:
        f += rng.uniform(0.3, 1.0) / k * np.sin(k * t + rng.uniform(0, 2 * math.pi))
    span = f.max() - f.min()
    return f * (amplitude / span) if span > 0 else f


def _segments(rng, cfg: TrackGenConfig):
    """One attempt: a list of ("straight", L) / ("arc", R, deg) that closes, or None."""
    n = int(rng.integers(cfg.corners[0], cfg.corners[1] + 1))
    ang = np.sort((np.arange(n) + rng.uniform(-0.35, 0.35, n)) * 2 * math.pi / n)
    rad = rng.uniform(1.0 - cfg.dent, 1.0, n)
    deep = rng.random(n) < cfg.deep_dent
    rad[deep] = rng.uniform(0.15, 0.5, deep.sum())
    pts = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    # Scale so the polygon is a little longer than the target (rounding corners shortens it).
    target = rng.uniform(*cfg.length)
    edges = np.roll(pts, -1, axis=0) - pts
    pts *= 1.06 * target / np.hypot(edges[:, 0], edges[:, 1]).sum()
    edges = np.roll(pts, -1, axis=0) - pts  # edge k runs from point k to point k+1
    lens = np.hypot(edges[:, 0], edges[:, 1])
    dirs = edges / lens[:, None]
    turns = np.array([_turn_angle(dirs[k - 1], dirs[k]) for k in range(n)])  # at point k
    radii, tans = np.zeros(n), np.zeros(n)
    log_lo, log_hi = math.log(cfg.r_min), math.log(cfg.r_max)
    for k in range(n):
        half_turn = abs(turns[k]) / 2
        if half_turn < 1e-3:
            continue
        r = math.exp(rng.uniform(log_lo, log_hi))
        t_max = 0.5 * min(lens[k - 1], lens[k])
        if r * math.tan(half_turn) > t_max:
            r = t_max / math.tan(half_turn)
        if r < cfg.r_min:
            return None
        radii[k], tans[k] = r, r * math.tan(half_turn)
    segs = []
    for k in range(n):  # corner k, then the straight from corner k to corner k+1
        if radii[k] > 0:
            segs.append(("arc", float(radii[k]), float(math.degrees(turns[k]))))
        straight = lens[k] - tans[k] - tans[(k + 1) % n]
        if straight > cfg.chicane_min_straight and rng.random() < cfg.chicane:
            segs += _chicane(rng, cfg, straight)
        elif straight > 0.5:
            segs.append(("straight", float(straight)))
    return segs


def _chicane(rng, cfg: TrackGenConfig, straight: float):
    """A straight of this length with a chicane in it. Both shapes leave the car on the same
    line and heading as the plain straight would, so the lap still closes:
      "bump":  left-right-left (or mirrored), like Monza's first chicane,
      "s-s":   an S-bend out and an S-bend back, with a short straight in between."""
    r = rng.uniform(*cfg.chicane_radius)
    a = rng.uniform(*cfg.chicane_angle)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    along = 4 * r * math.sin(math.radians(a))  # distance covered along the straight's direction
    if rng.random() < 0.5:
        shape, mid = [("arc", r, sign * a), ("arc", r, -2 * sign * a), ("arc", r, sign * a)], 0.0
    else:
        mid = rng.uniform(0.0, 60.0)
        shape = [("arc", r, sign * a), ("arc", r, -sign * a), ("straight", mid),
                 ("arc", r, -sign * a), ("arc", r, sign * a)]
    rest = straight - along - mid
    if rest < 150.0:
        return [("straight", straight)]
    pre = rest * rng.uniform(0.3, 0.8)
    return [("straight", pre)] + shape + [("straight", rest - pre)]


def _start_on_main_straight(segs, frac=0.6):
    """Rotate the segment list so the lap starts `frac` of the way down the longest straight."""
    k = max((i for i, s in enumerate(segs) if s[0] == "straight"), key=lambda i: segs[i][1])
    L = segs[k][1]
    return [("straight", L * (1 - frac))] + segs[k + 1:] + segs[:k] + [("straight", L * frac)]


def _clear_of_itself(tr: Track, runoff: float) -> bool:
    """No two parts of the track that are far apart along the lap overlap or nearly touch."""
    pts = np.c_[tr.x, tr.y][::2]
    s = tr.s[::2]
    half = ((tr.width_left + tr.width_right) / 2)[::2]
    need = 2 * half.max() + 2 * tr.kerb_width + runoff
    pairs = cKDTree(pts).query_pairs(need, output_type="ndarray")
    if len(pairs) == 0:
        return True
    i, j = pairs[:, 0], pairs[:, 1]
    gap_s = np.abs(s[i] - s[j])
    gap_s = np.minimum(gap_s, tr.length - gap_s)
    d = np.hypot(*(pts[i] - pts[j]).T)
    # Points close along the lap are naturally close in space; for points that are far apart
    # along the lap, the straight-line distance must leave room for both widths and run-off.
    far = gap_s > np.maximum(3.0 * d, 2.5 * need)
    req = half[i] + half[j] + 2 * tr.kerb_width + runoff
    return not np.any(far & (d < req))


def _mirrored(segs):
    """The same layout driven the other way round (every bend turns the other way): a clockwise circuit."""
    return [(g[0], g[1], -g[2]) if g[0] == "arc" else (g[0], g[1], -g[2], -g[3]) if g[0] == "clothoid" else g
            for g in segs]


def _with_varied_width(rng, cfg, tr: Track) -> Track | None:
    """`tr` with a random nominal width from cfg.width, each side wandering by up to cfg.width_variation, or
    None if two parts of the lap then come closer than the tarmac plus cfg.runoff (overlapping circuit)."""
    n = len(tr.s)
    w = rng.uniform(*cfg.width)
    wl = np.maximum(w / 2 + _smooth_periodic(rng, n, cfg.width_variation), cfg.min_half_width)
    wr = np.maximum(w / 2 + _smooth_periodic(rng, n, cfg.width_variation), cfg.min_half_width)
    tr = dataclasses.replace(tr, width_left=wl, width_right=wr, kerb_width=cfg.kerb_width, grade=None, vert_curv=None)
    return tr if _clear_of_itself(tr, cfg.runoff) else None


def _with_heights(tr: Track, z) -> Track:
    """`tr` with heights z (m, one per sample) round the lap."""
    return tr.with_elevation(lambda s: float(np.interp(s, tr.s, z, period=tr.length)))


def random_track(seed: int, cfg: TrackGenConfig | None = None, name: str | None = None,
                 elevation: float | None = None, max_tries: int = 500) -> Track:
    """A random closed circuit, the same one for the same seed (and config)."""
    cfg = cfg or TrackGenConfig()
    if elevation is not None:
        cfg = dataclasses.replace(cfg, elevation=elevation)
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        segs = _segments(rng, cfg)
        if segs is None:
            continue
        if rng.random() < 0.5:
            segs = _mirrored(segs)
        segs = _start_on_main_straight(segs)
        try:
            tr = Track.from_segments(name or f"Random {seed}", segs, width=12.0)
        except ValueError:
            continue
        tr = _with_varied_width(rng, cfg, tr)
        if tr is None:
            continue
        if cfg.elevation > 0:
            z = _smooth_periodic(rng, len(tr.s), cfg.elevation, modes=(1, 2, 3))
            tr = _with_heights(tr, z - z[0])
        return tr
    raise RuntimeError(f"no valid circuit for seed {seed} after {max_tries} tries")


# "Power circuits", like Monza: few corners on a long lap (so long straights), narrow (~8-11 m,
# Monza averages 9.4 m), and tight chicanes at the end of the straights (Monza's first chicane is
# R ~9 m after 940 m flat out). The ordinary random circuits never go below R 15 m or 10.6 m wide.
POWER = TrackGenConfig(length=(4500.0, 7000.0), corners=(5, 9), width=(8.0, 11.0), r_min=15.0,
                       chicane=0.7, chicane_radius=(9.0, 20.0), chicane_angle=(35.0, 70.0),
                       chicane_min_straight=300.0, min_half_width=3.6)


def power_track(seed: int, elevation: float | None = None) -> Track:
    """A random Monza-like circuit (see POWER), the same one for the same seed."""
    return random_track(seed, POWER, name=f"Power {seed}", elevation=elevation)


def track_stats(tr: Track) -> dict:
    """Summary numbers used in tests and reports."""
    k = np.abs(tr.curvature)
    straight = k < 1 / 1000
    # Longest run of straight-ish track (wrapping round the lap).
    run = best = 0
    for v in np.concatenate([straight, straight]):
        run = run + 1 if v else 0
        best = max(best, run)
    ds = tr.length / len(tr.s)
    return {"length_m": tr.length, "min_radius_m": 1 / k.max() if k.max() > 0 else math.inf,
            "corners": int(np.sum((k[1:] > 1 / 500) & (k[:-1] <= 1 / 500))),
            "longest_straight_m": min(best, len(tr.s)) * ds, "width_mean_m": tr.width,
            "width_min_m": float((tr.width_left + tr.width_right).min()),
            "direction": "anticlockwise" if np.sum(tr.curvature) > 0 else "clockwise",
            "elevation_range_m": float(tr.z.max() - tr.z.min())}


# ---- varied circuits: real kinds of corners and terrain -------------------------------------------
# The random circuits above are polygons with one constant-radius arc per corner, flat. Real circuits have
# corner *complexes*: hairpins at the end of long straights, double apexes, corners that tighten or open
# up, long sweepers, fast kinks, flowing esses; corners entered on a spiral (curvature builds up, it does
# not jump); and terrain: hills, crests on the straights, compressions at the bottom of a drop, corners
# on a slope. `mixed_track` draws such circuits (kinds of corners as on F1 circuits, never their layouts:
# the F1 calendar stays a clean test); `street_track` a narrower version between walls (carsim.runoff).


@dataclasses.dataclass
class MixedConfig:
    length: tuple = (3500.0, 7000.0)  # m
    corners: tuple = (9, 18)  # corner points of the polygon
    width: tuple = (11.0, 16.0)
    width_variation: float = 1.0
    min_half_width: float = 4.0
    dent: float = 0.45
    deep_dent: float = 0.3  # deep dents make the sharp turns: hairpins
    stretch: tuple = (1.0, 2.8)  # length / width of the layout
    r_min: float = 9.0  # m: a hairpin (Monaco's Grand Hotel, Yas Marina's hairpin are ~10 m)
    hairpin_r: tuple = (9.0, 16.0)  # m, turns over 110 degrees (real hairpins: R ~10-15 m)
    medium_r: tuple = (18.0, 120.0)  # m, 50-110 degrees
    fast_r: tuple = (80.0, 450.0)  # m, under 50 degrees: kinks and sweepers
    spiral: tuple = (0.15, 0.45)  # spiral entry/exit length as a share of the corner's arc length
    esses: float = 0.55  # chance that a straight over esses_min_straight gets flowing esses
    esses_min_straight: float = 300.0
    esses_r: tuple = (50.0, 260.0)  # m
    esses_angle: tuple = (8.0, 30.0)  # deg
    chicane: float = 0.25  # chance of a slow chicane on a long straight (as random_track)
    chicane_radius: tuple = (10.0, 35.0)
    chicane_angle: tuple = (25.0, 60.0)
    chicane_min_straight: float = 350.0
    runoff: float = 10.0
    elevation: tuple = (5.0, 80.0)  # m peak to peak, drawn log-uniformly (Monza ~13 m, Spa ~100 m)
    max_grade: float = 0.12  # steepest slope (Spa's Raidillon is ~18 %, most circuits under 10 %)
    crest: float = 0.5  # chance per long straight of a crest
    compression: float = 0.35  # chance per corner of a dip just before it
    kerb_width: float = 1.5


STREET = MixedConfig(length=(3000.0, 6200.0), corners=(10, 20), width=(9.5, 12.5), min_half_width=3.6,
                     dent=0.55, deep_dent=0.25, hairpin_r=(9.0, 16.0), medium_r=(10.0, 45.0),
                     fast_r=(60.0, 300.0), esses=0.2, chicane=0.35, chicane_radius=(9.0, 20.0),
                     elevation=(2.0, 30.0), runoff=6.0)


def _walk(segs, ds=1.0):
    """End point (x, y) and heading (rad) of a segment list from (0, 0) heading 0, integrated like
    Track.from_segments (so lengths computed from it close the lap exactly)."""
    x = y = h = 0.0
    for seg in segs:
        k0 = k1 = 0.0
        if seg[0] == "straight":
            n = max(int(round(seg[1] / ds)), 1); step = seg[1] / n
        elif seg[0] == "clothoid":
            n = max(int(round(seg[1] / ds)), 1); step, k0, k1 = seg[1] / n, seg[2], seg[3]
        else:
            ln = seg[1] * abs(math.radians(seg[2]))
            n = max(int(round(ln / ds)), 1); step = ln / n
            k0 = k1 = math.copysign(1.0 / seg[1], seg[2])
        for j in range(n):
            k = k0 + (k1 - k0) * (j + 0.5) / n
            hm = h + k * step / 2
            x += step * math.cos(hm); y += step * math.sin(hm); h += k * step
    return x, y, h


K_RATE = 0.006  # [DESIGN] 1/m per m: the fastest curvature builds up (a 9 m hairpin over ~18 m of spiral)


def _bend(r, turn, spiral):
    """One bend: spiral in, arc of radius r, spiral out; total turn `turn` (rad, signed). The spirals are
    `spiral` of the arc's length, but never build curvature faster than K_RATE; a bend too short in angle
    for its spirals gets a wider radius (two spirals and no arc, at worst)."""
    k = 1.0 / r
    sp = max(spiral * abs(turn) * r, k / K_RATE)  # each spiral turns k*sp/2: the arc keeps the rest
    if k * sp > 0.95 * abs(turn):
        k = math.sqrt(0.95 * abs(turn) * K_RATE)  # spirals at the rate limit take 95 % of the turn
        sp = k / K_RATE
    a = abs(turn) - k * sp
    k = math.copysign(k, turn)
    out = [("clothoid", sp, 0.0, k)]
    if a > 1e-4:
        out.append(("arc", 1.0 / abs(k), math.degrees(math.copysign(a, turn))))
    out.append(("clothoid", sp, k, 0.0))
    return out


def _chicane_smooth(rng, cfg, straight: float):
    """random_track's chicane shapes ("bump" and "s-s"), built from spiral bends (no curvature jumps).
    Symmetric, so the car leaves on the straight's line and heading."""
    r = rng.uniform(*cfg.chicane_radius)
    a = math.radians(rng.uniform(*cfg.chicane_angle))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    sp = 0.3
    if rng.random() < 0.5:
        shape = _bend(r, sign * a, sp) + _bend(r, -2 * sign * a, sp) + _bend(r, sign * a, sp)
    else:
        shape = (_bend(r, sign * a, sp) + _bend(r, -sign * a, sp) + [("straight", rng.uniform(0.0, 60.0))] +
                 _bend(r, -sign * a, sp) + _bend(r, sign * a, sp))
    along = _walk(shape)[0]
    rest = straight - along
    if rest < 150.0:
        return [("straight", straight)]
    pre = rest * rng.uniform(0.3, 0.8)
    return [("straight", pre)] + shape + [("straight", rest - pre)]


SHRINK_MIN = 0.85  # [DESIGN] a corner complex may be shrunk to this share to fit between its straights


def _peak_curvature(segs):
    return max([abs(1.0 / g[1]) for g in segs if g[0] == "arc"] +
               [max(abs(g[2]), abs(g[3])) for g in segs if g[0] == "clothoid"] or [0.0])


def _complex(rng, cfg, turn):
    """A corner complex turning `turn` (rad, signed): (segments, kind)."""
    a = abs(turn)
    lg = lambda lo, hi: math.exp(rng.uniform(math.log(lo), math.log(hi)))  # noqa: E731
    sp = rng.uniform(*cfg.spiral)
    if a > math.radians(110):
        u = rng.random()
        if u < 0.65:
            return _bend(lg(*cfg.hairpin_r), turn, sp), "hairpin"
        # tightening into the hairpin (a fast entry that closes up), or opening out of it
        r2 = lg(*cfg.hairpin_r)
        r1 = min(r2 * rng.uniform(2.0, 4.0), cfg.medium_r[1])
        f = rng.uniform(0.3, 0.5)
        if u < 0.85:
            return _bend(r1, turn * f, sp) + _bend(r2, turn * (1 - f), sp), "tightening"
        return _bend(r2, turn * (1 - f), sp) + _bend(r1, turn * f, sp), "opening"
    if a > math.radians(50):
        u = rng.random()
        r = lg(*cfg.medium_r)
        if u < 0.25:
            return _bend(r, turn, sp), "medium"
        if u < 0.4:  # S: a flick the other way first, then the corner (Maggotts-Becketts, Suzuka's esses)
            x = math.copysign(math.radians(rng.uniform(15, 40)), turn)
            return (_bend(lg(*cfg.fast_r) / 2, -x, sp) + [("straight", rng.uniform(0, 25))] +
                    _bend(r, turn + x, sp)), "esses"
        if u < 0.65:  # double apex: two bends, a short run between
            f = rng.uniform(0.35, 0.65)
            return (_bend(r, turn * f, sp) + [("straight", rng.uniform(15, 70))] +
                    _bend(r * rng.uniform(0.7, 1.4), turn * (1 - f), sp)), "double apex"
        r2 = max(r * rng.uniform(0.35, 0.7), cfg.r_min)
        f = rng.uniform(0.3, 0.6)
        if u < 0.85:
            return _bend(r, turn * f, sp) + _bend(r2, turn * (1 - f), sp), "tightening"
        return _bend(r2, turn * (1 - f), sp) + _bend(r, turn * f, sp), "opening"
    if rng.random() < 0.35:  # a fast S: the bend, then a flick back the other way
        x = math.copysign(math.radians(rng.uniform(8, 25)), turn)
        return (_bend(lg(*cfg.fast_r), turn + x, max(sp, 0.3)) + [("straight", rng.uniform(0, 30))] +
                _bend(lg(*cfg.fast_r), -x, max(sp, 0.3))), "esses"
    return _bend(lg(*cfg.fast_r), turn, max(sp, 0.3)), ("sweeper" if a > math.radians(20) else "kink")


def _esses(rng, cfg, straight):
    """Flowing esses in a straight: bumps (+a, -2a, +a) of alternating side; net zero turn and offset."""
    r = math.exp(rng.uniform(math.log(cfg.esses_r[0]), math.log(cfg.esses_r[1])))
    a = rng.uniform(*cfg.esses_angle)
    n = int(rng.integers(1, 3))
    side = 1.0 if rng.random() < 0.5 else -1.0
    shape = []
    a = math.radians(a)
    for i in range(n):
        sgn = side * (1 if i % 2 == 0 else -1)
        shape += _bend(r, sgn * a, 0.4) + _bend(r, -2 * sgn * a, 0.4) + _bend(r, sgn * a, 0.4)
    along = _walk(shape)[0]
    rest = straight - along
    if rest < 120.0:
        return [("straight", straight)]
    pre = rest * rng.uniform(0.2, 0.8)
    return [("straight", pre)] + shape + [("straight", rest - pre)]


def _mixed_segments(rng, cfg):
    """One attempt: (segments, corner kinds) that close, or None."""
    n = int(rng.integers(cfg.corners[0], cfg.corners[1] + 1))
    ang = np.sort((np.arange(n) + rng.uniform(-0.35, 0.35, n)) * 2 * math.pi / n)
    rad = rng.uniform(1.0 - cfg.dent, 1.0, n)
    deep = rng.random(n) < cfg.deep_dent
    rad[deep] = rng.uniform(0.15, 0.5, deep.sum())
    pts = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    # real circuits are long rather than round (Suzuka, Spa, Monza: 2-3 times as long as wide): stretch along
    # a random direction (a star-shaped polygon stays star-shaped, so it still never crosses itself)
    stretch = rng.uniform(*cfg.stretch)
    th = rng.uniform(0, math.pi)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    pts = (pts @ rot) * [stretch, 1.0] @ rot.T
    target = rng.uniform(*cfg.length)
    edges = np.roll(pts, -1, axis=0) - pts
    pts *= 1.04 * target / np.hypot(edges[:, 0], edges[:, 1]).sum()
    edges = np.roll(pts, -1, axis=0) - pts
    lens = np.hypot(edges[:, 0], edges[:, 1])
    dirs = edges / lens[:, None]
    t_in, t_out, cx, kinds = np.zeros(n), np.zeros(n), [None] * n, [None] * n
    for k in range(n):
        turn = _turn_angle(dirs[k - 1], dirs[k])
        if abs(turn) < math.radians(2):
            continue
        # the complex starts on the incoming edge t_in before the corner point and ends on the outgoing
        # edge t_out after it: D = t_in * d_in + t_out * d_out (in the incoming edge's frame). A complex too
        # big for its straights is drawn again (smaller radii come up); a little too big is shrunk a bit.
        c, s_ = math.cos(turn), math.sin(turn)
        room_in, room_out = 0.5 * lens[k - 1], 0.5 * lens[k]
        for _ in range(12):
            segs, kind = _complex(rng, cfg, turn)
            ex, ey, _h = _walk(segs)
            ti, to = ex - ey * c / s_, ey / s_
            if ti <= 0 or to <= 0:
                continue
            scale = min(1.0, room_in / ti, room_out / to)
            if scale < SHRINK_MIN:
                continue
            if scale < 1.0:  # radii and runs scaled: the spirals build curvature up to 1/SHRINK_MIN^2 faster
                segs = [(g[0], g[1] * scale) if g[0] == "straight" else
                        (g[0], g[1] * scale, g[2]) if g[0] == "arc" else
                        (g[0], g[1] * scale, g[2] / scale, g[3] / scale) for g in segs]
                ex, ey, _h = _walk(segs)
                ti, to = ex - ey * c / s_, ey / s_
            if _peak_curvature(segs) > 1 / cfg.r_min + 1e-9:
                continue
            break
        else:
            return None
        t_in[k], t_out[k], cx[k], kinds[k] = ti, to, segs, kind
    out = []
    for k in range(n):
        if cx[k] is not None:
            out += cx[k]
        straight = lens[k] - t_out[k] - t_in[(k + 1) % n]
        if straight < 0.5:
            if straight < -0.5:
                return None
            continue
        u = rng.random()
        if straight > cfg.chicane_min_straight and u < cfg.chicane:
            out += _chicane_smooth(rng, cfg, straight)
        elif straight > cfg.esses_min_straight and u < cfg.chicane + cfg.esses:
            out += _esses(rng, cfg, straight)
        else:
            out.append(("straight", float(straight)))
    return out, [k for k in kinds if k]


def _terrain(rng, cfg, tr):
    """Height along the lap (m): long hills, crests on the straights, dips before corners, then limited
    to cfg.max_grade. Closed (the same height after a lap)."""
    n, L = len(tr.s), tr.length
    span = math.exp(rng.uniform(math.log(cfg.elevation[0]), math.log(cfg.elevation[1])))
    z = _smooth_periodic(rng, n, span, modes=(1, 2, 3, 4, 6, 9))  # long hills and shorter rises
    k = np.abs(tr.curvature)
    straight = k < 1 / 600
    d = lambda c: np.abs(((tr.s - c + L / 2) % L) - L / 2)  # noqa: E731  distance along the lap
    # crests: a hump in the middle of some long straights (the car goes light over the top)
    i = 0
    while i < n:
        if straight[i]:
            j = i
            while j < n and straight[j]:
                j += 1
            if (j - i) * L / n > 250 and rng.random() < cfg.crest:
                c = tr.s[(i + j) // 2]
                w = rng.uniform(40, 110)
                z += rng.uniform(1.5, 5.0) * np.exp(-0.5 * (d(c) / w) ** 2)
            i = j
        else:
            i += 1
    # compressions: a dip just before a corner (the car is pressed into the track on the way in)
    entries = np.flatnonzero((k[1:] > 1 / 150) & (k[:-1] <= 1 / 150))
    for e in entries:
        if rng.random() < cfg.compression:
            c = tr.s[e] - rng.uniform(20, 80)
            z -= rng.uniform(1.0, 4.0) * np.exp(-0.5 * (d(c) / rng.uniform(30, 70)) ** 2)
    # limit the steepest slope by flattening the whole profile (keeps its shape)
    g = np.abs(np.gradient(z, tr.s)).max()
    if g > cfg.max_grade:
        z *= cfg.max_grade / g
    return z - z[0]


def _varied(seed, cfg, name):
    """A mixed or street circuit (cfg: MixedConfig or STREET), the same one for the same seed: corner complexes
    and straights (_mixed_segments), either way round, varied width, terrain. `tr.corner_kinds` lists the kind
    of every corner complex, in order. Street walls come from the name (runoff.is_street)."""
    rng = np.random.default_rng(seed)
    for _ in range(800):
        got = _mixed_segments(rng, cfg)
        if got is None:
            continue
        segs, kinds = got
        if rng.random() < 0.5:
            segs = _mirrored(segs)
        segs = _start_on_main_straight(segs)
        try:
            tr = Track.from_segments(name, segs, width=12.0)
        except ValueError:
            continue
        if np.abs(tr.curvature).max() > 1 / cfg.r_min + 1e-6:
            continue
        tr = _with_varied_width(rng, cfg, tr)
        if tr is None:
            continue
        tr = _with_heights(tr, _terrain(rng, cfg, tr))
        tr.corner_kinds = kinds
        return tr
    raise RuntimeError(f"no valid circuit for seed {seed}")


def mixed_track(seed: int) -> Track:
    """A varied circuit (MixedConfig): corner complexes, spirals, esses, hills; the same for the same seed."""
    return _varied(seed, MixedConfig(), f"Mixed {seed}")


def street_track(seed: int) -> Track:
    """A street-style varied circuit (STREET): narrower, slower corners; walls close by (carsim.runoff)."""
    return _varied(seed, STREET, f"Street {seed}")
