"""Closed circuits — roadmap phase 8.

A track is a centreline sampled every ~1 m: position, heading, curvature,
elevation, grade and vertical curvature against distance s along the lap.
Build one from straights and arcs (`from_segments`), from surveyed points
(`from_points`, `from_csv` — e.g. a real circuit's x, y, z), and add elevation
with `with_elevation`.

Width can vary round the lap: `width_left` / `width_right` are the distances (m) from
the centreline to the left and right track edges at every sample (real circuits are
rarely symmetric about their surveyed centreline). `width` is the nominal (mean) width.
"""
import bisect
import math
from dataclasses import dataclass

import numpy as np


SURFACES = ("asphalt", "grass", "gravel", "barrier")  # codes of Track.surf_left / surf_right


def circular_mean(a, n: int):
    """Moving average over n samples of a closed lap's samples: the window wraps from the lap's end to its start."""
    if n <= 1:
        return a
    pad = np.concatenate([a[-n:], a, a[:n]])
    return np.convolve(pad, np.ones(n) / n, mode="same")[n:-n]


def circular_gaussian(a, sigma: float):
    """Gaussian smoothing (sigma in samples) of a closed lap's samples, wrapping round from the end to the start."""
    h = int(4 * sigma)
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.concatenate([a[-h:], a, a[:h]]), k, "valid")


@dataclass
class Track:
    name: str
    s: np.ndarray  # distance along the centreline, m
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray  # rad
    curvature: np.ndarray  # 1/m, positive = left
    length: float
    width: float = 12.0
    z: np.ndarray | None = None  # elevation, m
    grade: np.ndarray | None = None  # slope dz/ds (rad, small-angle), positive = uphill
    vert_curv: np.ndarray | None = None  # d(grade)/ds, 1/m: positive = dip (compression), negative = crest
    kerb_width: float = 1.5  # m of kerb outside each track edge
    # Pirelli's asphalt abrasion rating, 1 (smooth) to 5 (very abrasive): scales the tyre wear rate (carsim.thermal).
    # Real circuits get theirs in circuits.get_track; generated circuits keep the middle value.
    abrasion: float = 3.0
    width_left: np.ndarray | None = None  # m from the centreline to the left edge, per sample
    width_right: np.ndarray | None = None  # m from the centreline to the right edge, per sample
    # Beyond the kerbs (carsim.runoff): run-off width (m) before the barrier on each side, and its
    # surface ("grass", "asphalt" or "gravel"). None = the old open field of grass, no barrier.
    runoff_left: np.ndarray | None = None
    runoff_right: np.ndarray | None = None
    runoff_kind_left: list | None = None
    runoff_kind_right: list | None = None
    # Finer surface data (carsim.runoff): where the kerbs are (bool per sample; None = kerbs all the
    # way round), and what lies beyond the white line metre by metre (uint8 codes of SURFACES, shape
    # (samples, metres); the last metre repeats outwards). Without them: runoff_* above.
    kerb_left: np.ndarray | None = None
    kerb_right: np.ndarray | None = None
    surf_left: np.ndarray | None = None
    surf_right: np.ndarray | None = None

    def __post_init__(self):
        if self.z is None:
            self.z = np.zeros_like(self.s)
        n = len(self.s)
        if self.width_left is None and self.width_right is None:
            self.width_left = np.full(n, self.width / 2)
            self.width_right = np.full(n, self.width / 2)
        else:
            wl = self.width_left if self.width_left is not None else self.width_right
            wr = self.width_right if self.width_right is not None else self.width_left
            self.width_left = np.broadcast_to(np.asarray(wl, float), (n,)).copy()
            self.width_right = np.broadcast_to(np.asarray(wr, float), (n,)).copy()
            self.width = float(np.mean(self.width_left + self.width_right))
        if self.grade is None or self.vert_curv is None:
            self._derive_vertical()
        # Plain-float copies for the per-step lookups (much faster than numpy on scalars).
        self._sl = [float(v) for v in self.s]
        self._xl = [float(v) for v in self.x]
        self._yl = [float(v) for v in self.y]
        self._wl = [float(v) for v in self.width_left]
        self._wr = [float(v) for v in self.width_right]
        self._rl = None if self.runoff_left is None else [float(v) for v in self.runoff_left]
        self._rr = None if self.runoff_right is None else [float(v) for v in self.runoff_right]
        self._kl = None if self.kerb_left is None else [bool(v) for v in self.kerb_left]
        self._kr = None if self.kerb_right is None else [bool(v) for v in self.kerb_right]
        self._prof = self.surf_left is not None and self.surf_right is not None

    def _derive_vertical(self):
        ds = np.gradient(self.s)
        dz = np.gradient(self.z)
        # Closed loop: wrap the ends.
        dz[0] = (self.z[1] - self.z[-1]) / 2
        dz[-1] = (self.z[0] - self.z[-2]) / 2
        self.grade = np.arctan(dz / ds)
        g = self.grade
        dg = np.gradient(g)
        dg[0] = (g[1] - g[-1]) / 2
        dg[-1] = (g[0] - g[-2]) / 2
        self.vert_curv = dg / ds

    def with_elevation(self, z_of_s, name: str | None = None) -> "Track":
        """Copy of this track with elevation z(s) (m). z_of_s must return to its start value."""
        z = np.array([z_of_s(v) for v in self.s])
        return Track(name or self.name, self.s, self.x, self.y, self.heading, self.curvature,
                     self.length, self.width, z, kerb_width=self.kerb_width,
                     width_left=self.width_left, width_right=self.width_right,
                     runoff_left=self.runoff_left, runoff_right=self.runoff_right,
                     runoff_kind_left=self.runoff_kind_left, runoff_kind_right=self.runoff_kind_right,
                     kerb_left=self.kerb_left, kerb_right=self.kerb_right,
                     surf_left=self.surf_left, surf_right=self.surf_right)

    @classmethod
    def from_points(cls, name: str, x, y, z=None, width: float = 12.0, ds: float = 1.0, smooth: int = 7,
                    width_left=None, width_right=None, kerb_width: float = 1.5):
        """Closed track through surveyed centreline points (the loop closes from last to first).

        Points are resampled every `ds` m along the polyline, then heading and curvature are
        taken from a lightly smoothed (moving average over `smooth` samples) centreline.
        `width_left` / `width_right` (m, one per point) give a varying width; otherwise the
        track is `width` wide everywhere.
        """
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = np.zeros_like(x) if z is None else np.asarray(z, float)
        varying = width_left is not None or width_right is not None
        wl = np.broadcast_to(np.asarray(width_left if width_left is not None else width_right, float), x.shape) \
            if varying else np.full_like(x, width / 2)
        wr = np.broadcast_to(np.asarray(width_right if width_right is not None else width_left, float), x.shape) \
            if varying else np.full_like(x, width / 2)
        close = lambda a: np.append(a, a[0])
        xc, yc, zc, wlc, wrc = (close(a) for a in (x, y, z, wl, wr))
        seg = np.hypot(np.diff(xc), np.diff(yc))
        sc = np.concatenate([[0.0], np.cumsum(seg)])
        length = float(sc[-1])
        n = int(round(length / ds))
        s = np.linspace(0.0, length, n, endpoint=False)
        xs, ys, zs, wls, wrs = (np.interp(s, sc, a) for a in (xc, yc, zc, wlc, wrc))
        xs, ys, zs, wls, wrs = (circular_mean(a, smooth) for a in (xs, ys, zs, wls, wrs))
        dx, dy = np.gradient(xs), np.gradient(ys)
        dx[0], dy[0] = (xs[1] - xs[-1]) / 2, (ys[1] - ys[-1]) / 2
        dx[-1], dy[-1] = (xs[0] - xs[-2]) / 2, (ys[0] - ys[-2]) / 2
        heading = np.unwrap(np.arctan2(dy, dx))
        dh = np.gradient(heading)
        dh[0] = math.remainder(heading[1] - heading[-1], 2 * math.pi) / 2
        dh[-1] = math.remainder(heading[0] - heading[-2], 2 * math.pi) / 2
        curvature = dh / np.hypot(dx, dy)
        if not varying:
            return cls(name, s, xs, ys, heading, curvature, length, width, zs, kerb_width=kerb_width)
        return cls(name, s, xs, ys, heading, curvature, length, width, zs, kerb_width=kerb_width,
                   width_left=wls, width_right=wrs)

    @classmethod
    def from_samples(cls, name: str, x, y, z=None, width: float = 12.0, width_left=None, width_right=None):
        """Closed track through already-dense samples, keeping one sample per input point
        (used for racing lines, so line index i matches centreline index i)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = np.zeros_like(x) if z is None else np.asarray(z, float)
        seg = np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)
        s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        dx = (np.roll(x, -1) - np.roll(x, 1)) / 2
        dy = (np.roll(y, -1) - np.roll(y, 1)) / 2
        heading = np.unwrap(np.arctan2(dy, dx))
        dh = np.array([math.remainder(a, 2 * math.pi) for a in (np.roll(heading, -1) - np.roll(heading, 1)) / 1.0]) / 2
        curvature = dh / np.maximum(np.hypot(dx, dy), 1e-9)
        return cls(name, s, x, y, heading, curvature, float(seg.sum()), width, z,
                   width_left=width_left, width_right=width_right)

    @classmethod
    def from_csv(cls, path: str, name: str | None = None, width: float = 12.0):
        """Load a centreline from a CSV with columns x, y and optionally z, width_left and
        width_right (metres, header row)."""
        data = np.genfromtxt(path, delimiter=",", names=True)
        col = lambda k: data[k] if k in data.dtype.names else None
        return cls.from_points(name or path, data["x"], data["y"], col("z"), width,
                               width_left=col("width_left"), width_right=col("width_right"))

    @classmethod
    def from_segments(cls, name: str, segments, ds: float = 1.0, width: float = 12.0):
        """segments: ("straight", length), ("arc", radius, angle_deg) — angle > 0 turns left — or
        ("clothoid", length, k0, k1): a spiral whose curvature (1/m, > 0 left) changes linearly from k0
        to k1, the way real corners are entered and left (no jump in curvature)."""
        xs, ys, hs, ks = [0.0], [0.0], [0.0], [0.0]
        x = y = h = 0.0
        for seg in segments:
            k0 = k1 = 0.0
            if seg[0] == "straight":
                n = max(int(round(seg[1] / ds)), 1)
                step = seg[1] / n
            elif seg[0] == "clothoid":
                n = max(int(round(seg[1] / ds)), 1)
                step, k0, k1 = seg[1] / n, float(seg[2]), float(seg[3])
            else:
                radius, ang = seg[1], math.radians(seg[2])
                length = radius * abs(ang)
                n = max(int(round(length / ds)), 1)
                step = length / n
                k0 = k1 = math.copysign(1.0 / radius, ang)
            for j in range(n):
                k = k0 + (k1 - k0) * (j + 0.5) / n
                h_mid = h + k * step / 2
                x += step * math.cos(h_mid)
                y += step * math.sin(h_mid)
                h += k * step
                xs.append(x), ys.append(y), hs.append(h), ks.append(k)
        xs, ys = np.array(xs), np.array(ys)
        gap = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
        if gap > 0.5 or abs(math.remainder(hs[-1], 2 * math.pi)) > 1e-3:
            raise ValueError(f"track {name!r} does not close: gap {gap:.2f} m")
        d = np.hypot(np.diff(xs), np.diff(ys))
        s = np.concatenate([[0.0], np.cumsum(d)])
        # Drop the duplicate closing point.
        return cls(name, s[:-1], xs[:-1], ys[:-1], np.array(hs[:-1]), np.array(ks[:-1]), float(s[-1]), width)

    def lateral_offset(self, i: int, x: float, y: float) -> float:
        return self.cross_track_error(i, x, y)

    def edges(self, i: int) -> tuple[float, float]:
        """(left, right) distances (m) from the centreline to the track edges at index i."""
        return float(self.width_left[i]), float(self.width_right[i])

    def edge_beyond(self, i: int, offset: float) -> float:
        """How far (m) a lateral offset is outside the track edge at index i (negative = inside)."""
        return offset - self._wl[i] if offset >= 0 else -offset - self._wr[i]

    def off_track(self, i: int, offset: float, margin: float = 0.0) -> bool:
        return self.edge_beyond(i, offset) > margin

    def normalised_offset(self, i: int, offset: float) -> float:
        """Position across the track: -1 = right edge, 0 = middle of the tarmac, +1 = left edge."""
        wl, wr = self.width_left[i], self.width_right[i]
        return (offset - (wl - wr) / 2) / ((wl + wr) / 2)

    def surface_at(self, offset: float, i: int | None = None) -> str:
        """'track', 'kerb', then the run-off ('grass', 'asphalt', 'gravel') and 'barrier' beyond it,
        for a lateral offset from the centreline (m), at index i (without i: the nominal, symmetric
        width). A track without run-off data is an open field of grass."""
        out = self.edge_beyond(i, offset) if i is not None else abs(offset) - self.width / 2
        if out <= 0:
            return "track"
        if i is not None and self._kl is not None:
            if out <= self.kerb_width and (self._kl[i] if offset >= 0 else self._kr[i]):
                return "kerb"
        elif out <= self.kerb_width:
            return "kerb"
        if self._prof and i is not None:
            prof = self.surf_left if offset >= 0 else self.surf_right
            j = int(out)
            return SURFACES[prof[i, j if j < prof.shape[1] else -1]]
        if self._rl is None or i is None:
            return "grass"
        room = self._rl[i] if offset >= 0 else self._rr[i]
        if out - self.kerb_width > room:
            return "barrier"
        return (self.runoff_kind_left if offset >= 0 else self.runoff_kind_right)[i]

    def room_to_barrier(self, i: int, side: int) -> float:
        """Run-off width (m) beyond the kerb on the left (side=+1) or right (-1); inf without data."""
        r = self._rl if side > 0 else self._rr
        return float("inf") if r is None else r[i]

    def index_at(self, s: float) -> int:
        return bisect.bisect_right(self._sl, s % self.length) - 1

    def nearest(self, x: float, y: float, guess: int, window: int = 60) -> int:
        """Nearest centreline index, searching around a guess (cars move forward).

        With the default window this walks from the guess to the nearest point (a car moves at
        most a few samples per step); a larger window searches the whole window."""
        n = len(self._sl)
        if window == 60:
            xs, ys = self._xl, self._yl
            i = guess % n
            d = (xs[i] - x) ** 2 + (ys[i] - y) ** 2
            for _ in range(70):
                j = (i + 1) % n
                dj = (xs[j] - x) ** 2 + (ys[j] - y) ** 2
                if dj < d:
                    i, d = j, dj
                    continue
                j = (i - 1) % n
                dj = (xs[j] - x) ** 2 + (ys[j] - y) ** 2
                if dj < d:
                    i, d = j, dj
                    continue
                return i
            # walked far: fall back to the window search around where it got to
            guess = i
        idx = (np.arange(guess - 10, guess + window) % n)
        d2 = (self.x[idx] - x) ** 2 + (self.y[idx] - y) ** 2
        return int(idx[int(np.argmin(d2))])

    def cross_track_error(self, i: int, x: float, y: float) -> float:
        """Signed lateral offset from the centreline at index i, positive = left of it."""
        h = self.heading[i]
        return -(x - self.x[i]) * math.sin(h) + (y - self.y[i]) * math.cos(h)


def test_circuit() -> Track:
    """2.5 km test circuit, anticlockwise: a chicane on the main straight (left-right,
    then right-left), a hairpin (R 30), a fast right-angle (R 120), a medium corner
    (R 60) and a flat-out sweeper (R 200)."""
    r1, r2, r3, r4 = 30.0, 120.0, 60.0, 200.0
    bottom, right = 700.0, 250.0
    top = bottom + r1 - r2 - r3 + r4
    left = r1 + right + r2 - r3 - r4
    rc, ac = 50.0, 40.0  # chicane arcs; the two S-bends cancel sideways
    s_len = 2 * rc * math.sin(math.radians(ac))
    pre, mid = 250.0, 100.0
    post = bottom - pre - mid - 2 * s_len
    return Track.from_segments("Test circuit", [
        ("straight", pre), ("arc", rc, ac), ("arc", rc, -ac), ("straight", mid),
        ("arc", rc, -ac), ("arc", rc, ac), ("straight", post),
        ("arc", r1, 90), ("straight", right), ("arc", r2, 90),
        ("straight", top), ("arc", r3, 90), ("straight", left), ("arc", r4, 90),
    ])


def hill_circuit() -> Track:
    """The test circuit with elevation: a long climb and descent (about 23 m), a crest
    on the flat-out top straight (s ~ 1600 m, the car goes light) and a compression
    in the R 200 sweeper (s ~ 2300 m, the car is pressed into the track)."""
    base = test_circuit()
    L = base.length
    bump = lambda s, s0, h, w: h * math.exp(-((s - s0) / w) ** 2)
    z = lambda s: (9.0 * math.sin(2 * math.pi * s / L - 0.6) + 3.0 * math.sin(6 * math.pi * s / L)
                   + bump(s, 1600.0, 1.5, 80.0) + bump(s, 2300.0, -1.0, 60.0))
    return base.with_elevation(z, name="Hill circuit")


def short_circuit() -> Track:
    """1.1 km club circuit (anticlockwise): hairpin, two medium corners, a fast one.
    Short laps for quick experiments and tests."""
    r1, r2, r3, r4 = 25.0, 60.0, 40.0, 80.0
    bottom, right = 300.0, 120.0
    top = bottom + r1 - r2 - r3 + r4
    left = r1 + right + r2 - r3 - r4
    return Track.from_segments("Short circuit", [
        ("straight", bottom), ("arc", r1, 90), ("straight", right), ("arc", r2, 90),
        ("straight", top), ("arc", r3, 90), ("straight", left), ("arc", r4, 90),
    ])
