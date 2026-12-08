"""Racing line — roadmap phase 11.

Minimum-curvature line: choose a lateral offset n(s) from the centreline at every
point, within the track limits less a safety margin, that minimises the summed
squared curvature of the resulting path. Curvature is approximated by the second
difference of the path points, which is linear in the offsets, so this is a
bounded linear least-squares problem (scipy lsq_linear).

A minimum-curvature line is the classic first approximation of the fastest line:
it straightens corners (outside-apex-outside), so corner speeds go up.
"""
import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import lsq_linear
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import splu

from .track import Track

# Optional disk cache of the solved line (off by default: training makes thousands of random circuits).
# The 3D server turns it on, so a circuit's line is solved once (minutes on a 5-km circuit) and then
# loaded at every start. The key hashes the track's geometry, so a changed track is solved afresh.
_DISK_CACHE: Path | None = None
_CACHE_VERSION = 3  # bump when _solve changes
LINE_PASSES = 3  # solves about the centreline, then about the previous solution twice  [DESIGN]
ADMM_RHO, ADMM_TOL, ADMM_MAX_ITER = 1.0, 1e-4, 20000  # solver settings (m)  [DESIGN]
NEAREST_WINDOW = 80  # centreline samples searched either side when projecting a line point  [DESIGN]
# Spacing of the re-linearised passes: the line hugs the inside of a hairpin on a ~6 m radius, and with the coarse
# step (16 m in training) between points it cut straight across, 4-6 m beyond its bound (power:6, mixed:10).
# At 2.5 m the chord leaves the arc by ~0.1 m.  [DESIGN]
RESAMPLE_M = 2.5
ABEAM_NEWTON_STEPS = 6  # [DESIGN] converges to <1 cm in 3-4 steps (see _line_points)


def use_disk_cache(path) -> None:
    """Keep solved racing lines in `path` (None: off)."""
    global _DISK_CACHE
    _DISK_CACHE = Path(path) if path else None


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "carsim" / "racing_lines"


def _cache_file(track: Track, margin: float, step: int) -> Path:
    # Rounded to 0.1 mm / 1e-6 rad: numpy versions build the same track with last-bit differences, and
    # the 3D view may run under another Python than the one that filled the cache.
    h = hashlib.sha1(f"v{_CACHE_VERSION}:{margin!r}:{step}:{len(track.s)}".encode())
    for a in (track.s, track.x, track.y, track.width_left, track.width_right):
        h.update(np.round(np.asarray(a, dtype=np.float64), 4).tobytes())
    h.update(np.round(np.asarray(track.heading, dtype=np.float64), 6).tobytes())
    return _DISK_CACHE / f"{h.hexdigest()}.npz"


def _solve(track: Track, margin: float, step: int):
    """The solved coarse line, from the disk cache if on: (x, y, centreline index of each point, unwrapped)."""
    if _DISK_CACHE is None:
        return _solve_lsq(track, margin, step)
    f = _cache_file(track, margin, step)
    try:
        with np.load(f) as d:
            return d["x"], d["y"], d["j"]
    except (OSError, KeyError, ValueError):
        pass
    x, y, j = _solve_lsq(track, margin, step)
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, x=x, y=y, j=j)
        tmp.replace(f)
    except OSError:
        pass  # a cache that cannot be written only costs time
    return x, y, j


def _closed_spline(x, y):
    """Periodic cubic splines X(u), Y(u) through closed polyline points, u = chord length; and the lap length."""
    seg = np.hypot(np.diff(np.append(x, x[0])), np.diff(np.append(y, y[0])))
    u = np.concatenate([[0.0], np.cumsum(seg)])
    return (CubicSpline(u, np.append(x, x[0]), bc_type="periodic"),
            CubicSpline(u, np.append(y, y[0]), bc_type="periodic"), u)


def _nearest_centreline(track: Track, x, y, guess, window: int = NEAREST_WINDOW):
    """Index (unwrapped) of the nearest centreline sample to each point, searched within `window` samples of
    `guess`: a global nearest point could lie on another part of the circuit (Suzuka's crossover, hairpins)."""
    n = len(track.s)
    cand = np.round(guess).astype(int)[:, None] + np.arange(-window, window + 1)[None, :]
    d2 = (track.x[cand % n] - x[:, None]) ** 2 + (track.y[cand % n] - y[:, None]) ** 2
    return cand[np.arange(len(x)), np.argmin(d2, axis=1)]


def _box_lsq(A, b, lo, hi, rho: float = ADMM_RHO, tol: float = ADMM_TOL, max_iter: int = ADMM_MAX_ITER):
    """min |A n - b|^2 subject to lo <= n <= hi, by ADMM (Boyd et al., "Distributed optimization and statistical
    learning via the alternating direction method of multipliers", Found. Trends Mach. Learn. 3(1), 2011, sec. 5.2):
    one sparse factorisation of A'A + rho I, then cheap iterations. Same answer as scipy's lsq_linear to ~1 mm, many
    times faster on these banded problems."""
    solve = splu((A.T @ A + rho * identity(A.shape[1], format="csc")).tocsc()).solve
    atb = A.T @ b
    z = np.clip(np.zeros(A.shape[1]), lo, hi)
    u = np.zeros_like(z)
    for _ in range(max_iter):
        x = solve(atb + rho * (z - u))
        z_old = z
        z = np.clip(x + u, lo, hi)
        u += x - z
        if max(np.abs(x - z).max(), np.abs(z - z_old).max()) < tol:
            break
    return z


def _solve_lsq(track: Track, margin: float, step: int, passes: int = LINE_PASSES):
    """Minimum-curvature line as bounded least squares, re-linearised: every point of a reference line may move
    sideways along the reference's normal (staying `margin` inside the track edges) so that the summed squared
    second difference, i.e. curvature x spacing^2, is smallest. The first reference is the centreline sampled every
    `step` m; each further pass takes the previous solution, resampled evenly along its own length, as the new
    reference. The second difference only measures curvature while the spacing stays even: solved once about the
    centreline, the points bunch up on the inside of hairpins and the line cut them tighter than the centreline
    itself (Austin T1: 6 m instead of 12 m), which capped the lap model's hairpin speeds at about half the real ones
    (notebooks/LOG.md "Physics check", Dec 2026). Iterating about the new line is the usual remedy (Heilmeier et al.,
    "Minimum curvature trajectory planning and control for an autonomous race car", Vehicle System Dynamics 58(10),
    2020). Returns the line's coarse points (x, y) and each point's nearest centreline index (unwrapped)."""
    n_s = len(track.s)
    m = max(n_s // step, 8)
    j = np.arange(m) * n_s / m  # evenly spaced samples all the way round (an odd gap at the line would kink it)
    px, py = track.x[j.astype(int)], track.y[j.astype(int)]
    for k in range(passes):
        if k:  # resample the previous solution evenly along its own length, at most RESAMPLE_M apart
            sx, sy, u = _closed_spline(px, py)
            m = max(m, int(np.ceil(u[-1] / RESAMPLE_M)))
            u_new = np.arange(m) * u[-1] / m
            j = np.interp(u_new, u[:-1], j)
            px, py = sx(u_new), sy(u_new)
            j = _nearest_centreline(track, px, py, j)
        else:
            j = j.astype(int)
        tx, ty = np.roll(px, -1) - np.roll(px, 1), np.roll(py, -1) - np.roll(py, 1)
        norm = np.hypot(tx, ty)
        nx, ny = -ty / norm, tx / norm  # left-pointing normals of the reference
        # Track limits along those normals: the reference point's lateral position c on the centreline's normal
        # and the angle between the two normals turn the edge offsets into offsets along the reference normal.
        jc = j % n_s
        cnx, cny = -np.sin(track.heading[jc]), np.cos(track.heading[jc])
        c = (px - track.x[jc]) * cnx + (py - track.y[jc]) * cny
        cos_t = np.maximum(nx * cnx + ny * cny, 0.3)
        lo = (-(track.width_right[jc] - margin) - c) / cos_t
        hi = (track.width_left[jc] - margin - c) / cos_t
        bad = lo >= hi  # narrower than twice the margin: stay on the middle of the tarmac
        mid = (hi + lo) / 2
        lo, hi = np.where(bad, mid - 1e-3, np.minimum(lo, 0.0)), np.where(bad, mid + 1e-3, np.maximum(hi, 0.0))
        # Rows 2i, 2i+1: x and y of the second difference at point i; columns: the offsets of i-1, i, i+1.
        i = np.arange(m)
        cols = np.stack([(i - 1) % m, i, (i + 1) % m], axis=1)
        w = np.array([1.0, -2.0, 1.0])
        vals = np.concatenate([(w * nx[cols]), (w * ny[cols])], axis=1).reshape(m, 2, 3)
        rows = np.repeat(np.arange(2 * m), 3)
        A = csr_matrix((vals.reshape(-1), (rows, np.repeat(cols, 2, axis=0).reshape(-1))), shape=(2 * m, m))
        b = -np.stack([np.roll(px, 1) - 2 * px + np.roll(px, -1), np.roll(py, 1) - 2 * py + np.roll(py, -1)],
                      axis=1).reshape(-1)
        n = _box_lsq(A, b, lo, hi)
        px, py = px + n * nx, py + n * ny
    return px, py, _nearest_centreline(track, px, py, j)


def _line_points(track: Track, margin: float, step: int):
    """Dense (x, y) of the line, one point per centreline sample, and the lateral offsets from the centreline there.

    The line is a periodic cubic spline through the solved coarse points (chord-length parameter), not
    "centreline + interpolated offset": the latter kept every few-metre wiggle of the surveyed centreline (and, with
    linear interpolation, a kink at each coarse point). Centreline sample i takes the spline point on its normal
    (abeam of it), found from a first guess interpolated between the coarse points' centreline indices. Also returns the line's curvature, taken from the
    spline's derivatives: that parameter map is piecewise linear, so the spacing of the dense points jumps at each
    coarse point (0.42 -> 0.90 m in a mixed:6 corner), and finite differences turned each jump into a curvature
    spike of up to 1.4x (a false slow point for the lap model)."""
    px, py, j = _solve(track, margin, step)
    sx, sy, u = _closed_spline(px, py)
    n_s = len(track.s)
    j = np.asarray(j, float)
    j = j - n_s * np.floor(j[0] / n_s)  # first point in [0, n_s)
    jj = np.append(j, j[0] + n_s)
    i = np.arange(n_s, dtype=float)
    i = np.where(i < jj[0], i + n_s, i)  # samples before the first point belong to the lap's end
    ui = np.interp(i, jj, u)
    # That interpolated parameter can sit metres along the track from sample i in corners (the coarse points are not
    # evenly spread over the centreline there), and everything indexed per sample (the guide's offset, speed and
    # curvature) would then describe the wrong place: 4-6 m "beyond the edge" in tight corners at step 16. So move
    # each point onto sample i's normal: Newton steps on (S(u) - c_i) . t_i = 0.
    cx, cy = np.asarray(track.x, float), np.asarray(track.y, float)
    tx, ty = np.cos(track.heading), np.sin(track.heading)
    for _ in range(ABEAM_NEWTON_STEPS):
        f = (sx(ui) - cx) * tx + (sy(ui) - cy) * ty
        df = sx(ui, 1) * tx + sy(ui, 1) * ty
        ui = ui - np.clip(f / np.where(np.abs(df) > 0.1, df, 0.1), -20.0, 20.0)
    x, y = sx(ui), sy(ui)
    x1, y1, x2, y2 = sx(ui, 1), sy(ui, 1), sx(ui, 2), sy(ui, 2)
    k = (x1 * y2 - y1 * x2) / np.maximum(np.hypot(x1, y1), 1e-9) ** 3
    n = (y - cy) * tx - (x - cx) * ty
    lo, hi = -(track.width_right - margin), track.width_left - margin
    return x, y, np.clip(n, np.minimum(lo, hi), np.maximum(lo, hi)), k


def min_curvature_offsets(track: Track, margin: float = 1.5, step: int = 4) -> np.ndarray:
    """Lateral offsets (m, + = left of centreline) at every centreline point."""
    return _line_points(track, margin, step)[2]


def racing_line(track: Track, margin: float = 1.5, step: int = 4):
    """(line Track with one sample per centreline sample, offsets array)."""
    x, y, n, k = _line_points(track, margin, step)
    line = Track.from_samples(f"{track.name} racing line", x, y, track.z, track.width,
                              width_left=track.width_left - n, width_right=track.width_right + n)
    line.curvature = k  # exact, from the spline (see _line_points)
    return line, n


def cached_racing_line(track: Track, margin: float = 1.5, step: int = 4):
    """racing_line(), computed once per track object and kept ON that object, so it is freed with
    the track (training on random circuits makes thousands of tracks; a global cache keyed by id()
    grew without bound, and a new track could even reuse a freed track's id)."""
    cache = track.__dict__.setdefault("_racing_lines", {})
    key = (margin, step)
    if key not in cache:
        cache[key] = racing_line(track, margin, step)
    return cache[key]
