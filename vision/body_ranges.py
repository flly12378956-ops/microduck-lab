"""Additional veto from a rigid synthetic 165-beam range frame.

No simulated state, obstacle labels, motion output or imagery enter this file.
Coverage estimates are diagnostics. A short scan cannot authorize clear travel.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from vision.floor_watch import DELAY_MS, PERIOD_MS, PLANE_MM, RANGE_ERROR, X, Y
from vision.floor_watch import Echo, FloorWatch

ORIGIN_MM = (100, 0, -86)
BEAMS = 165


@lru_cache(maxsize=16, typed=True)
def directions(pitch_offset):
    """Each offset rotates the entire fan rigidly about the body's positive Y."""
    if type(pitch_offset) is not int or not 0 <= pitch_offset <= 12:
        raise ValueError("expected an integer mounting offset from 0 to 12 degrees")
    h, v = np.deg2rad(np.meshgrid(np.arange(-25, 26, 5), np.arange(12, 41, 2)))
    raw = np.stack(
        (np.cos(h) * np.cos(v), np.sin(h) * np.cos(v), -np.sin(v)), axis=-1
    ).reshape(-1, 3)
    a = np.deg2rad(pitch_offset)
    c, s = np.cos(a), np.sin(a)
    rays = raw @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    rays.flags.writeable = False
    return rays


@lru_cache(maxsize=16)
def _operator(pitch):
    a = -directions(pitch)
    m = np.linalg.pinv(a)
    return a, m, np.abs(m), np.abs(a @ m)


@dataclass(frozen=True)
class Estimate:
    fault: str | None = None
    height: float | None = None
    min_height: float | None = None
    max_height: float | None = None
    tilt_deg: float | None = None
    suspects: int = 0
    tiles: int = 0
    peak_mm: float | None = None

    @property
    def full_coverage(self):
        return self.tiles == len(X) * len(Y)


def _tiles(a, normal, measured, inverse, height):
    """Nominal 10 mm tile centres at 15 mm above the fitted plane.

    This is an optimistic count, not a lower bound. Ignore beams intercepted
    before the plane of interest. Pose and absolute floor level are unavailable.
    """
    along = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    along /= np.linalg.norm(along)
    left = np.cross(normal, along)
    dist = (1.0 - PLANE_MM / height) / inverse
    xy = (ORIGIN_MM - dist[:, None] * a) @ np.stack((along, left), axis=1)
    x, y = np.rint(xy / 10).astype(int).T
    use = (
        (x >= min(X) // 10) & (x <= max(X) // 10)
        & (y >= min(Y) // 10) & (y <= max(Y) // 10)
        & (measured - RANGE_ERROR >= dist)
    )
    return int(np.unique(x[use] * 100 + y[use]).size)


@lru_cache(maxsize=1)
def _angles():
    v = np.deg2rad(np.arange(12, 41, 2))
    h = np.deg2rad(np.arange(-25, 26, 5))
    return (
        np.cos(v)[:, None], np.tan(v)[:, None], np.triu_indices(len(v), 1),
        np.cos(h), np.tan(h), np.triu_indices(len(h), 1),
    )


def _slope(lo, hi, t, indices):
    i, j = indices
    dt = t[j] - t[i]
    return np.max((lo[j] - hi[i]) / dt), np.min((hi[j] - lo[i]) / dt)


def plane_conflict(ranges):
    """Necessary conditions on a validated 15 by 11 fan, independent of attitude.

    All rigid rotations preserve the form 1/(r cos v) = A cos h + B sin h
    + C tan v. Each pair of elevations at one azimuth bounds the same C.
    If their intersection is nonempty, bound B using all azimuth pairs.
    Passing these two tests does not establish a clear path.
    """
    cv, tv, iv, ch, th, ih = _angles()
    r = np.asarray(ranges, dtype=float).reshape(15, 11)
    lo = 1.0 / ((r + RANGE_ERROR) * cv)
    hi = 1.0 / ((r - RANGE_ERROR) * cv)
    c_min, c_max = _slope(lo, hi, tv, iv)
    tol = 1e-12
    if c_min > c_max + tol:
        return True
    lo = np.max(lo - (c_max + tol) * tv, axis=0) / ch
    hi = np.min(hi - (c_min - tol) * tv, axis=0) / ch
    b_min, b_max = _slope(lo, hi, th, ih)
    return bool(b_min > b_max + tol)


def analyze(packet, pitch_offset):
    """Fit the null hypothesis of a flat floor using this frame alone.

    For unit rays d the ideal inverse distances obey 1/r = -d dot (n/h).
    Bound the maximum error of the fitted inverse plane from distance error
    intervals. A failed fit cannot establish a height or a free path.
    """
    if type(packet) is not Echo:
        return Estimate("body_invalid")
    r = packet.ranges_mm
    if type(r) is not tuple or len(r) != BEAMS:
        return Estimate("body_invalid")
    if any(type(x) is not int or not 40 <= x <= 600 for x in r):
        return Estimate("body_invalid")
    if all(x == r[0] for x in r):
        return Estimate("body_frozen")
    a, m, abs_m, abs_project = _operator(pitch_offset)
    r = np.asarray(r, dtype=float)
    b = 1.0 / r
    err = RANGE_ERROR / (r * (r - RANGE_ERROR))
    coef = m @ b
    norm = np.linalg.norm(coef)
    bound = np.linalg.norm(abs_m @ err) + 1e-12
    fit = a @ coef
    pad = abs_project @ err + 1e-12
    if norm <= bound or (fit <= pad).any() or coef[2] <= 0:
        return Estimate("body_mismatch")
    normal = coef / norm
    height = 1.0 / norm
    h_min, h_max = 1.0 / (norm + bound), 1.0 / (norm - bound)
    tilt = np.rad2deg(np.arctan2(np.hypot(*normal[:2]), normal[2]))
    # Never infer a clear obstacle corridor merely because a fitted plane exists.
    peak = h_max * (1.0 - (r - RANGE_ERROR) * (fit - pad))
    short = (r + RANGE_ERROR) * (fit + pad) < 1.0
    long = (r - RANGE_ERROR) * (fit - pad) > 1.0
    suspects = int((short | long | (peak >= PLANE_MM)).sum())
    if (peak >= PLANE_MM).any():
        fault = "body_close"
    elif suspects:
        fault = "body_mismatch"
    elif h_min > 131 or h_max < 106 or tilt > 12:
        # Only the nominal R2 simulations were studied. Reject extrapolation.
        fault = "body_plane"
    elif plane_conflict(r):
        fault = "body_mismatch"
    else:
        fault = None
    tiles = 0 if fault else _tiles(a, normal, r, fit, height)
    return Estimate(
        fault, float(height), float(h_min), float(h_max), float(tilt),
        suspects, tiles, float(peak.max()),
    )


class BodyWatch:
    """Latch the first veto. None does not imply clearance or motion permission."""

    hardware_output = False
    authorizes_motion = False

    def __init__(self, pitch_offset, *, require_full=False):
        directions(pitch_offset)
        if type(require_full) is not bool:
            raise ValueError("expected a coverage flag")
        self.pitch_offset = pitch_offset
        self.require_full = require_full
        self.now = -10
        self.expected = 0
        self.when = self.fault = self.last = None
        self.seen = set()

    def _latch(self, why):
        self.when, self.fault = self.now, why
        return why

    def tick(self, now, packet=None):
        if self.fault is not None:
            return self.fault
        if type(now) is not int or now != self.now + 10:
            return self._latch("body_clock")
        self.now = now
        if packet is None:
            if now >= self.expected + DELAY_MS:
                return self._latch("body_timeout")
            return None
        if type(packet) is not Echo:
            return self._latch("body_invalid")
        t = packet.captured
        if type(t) is not int or t != self.expected or not 0 < now - t <= DELAY_MS:
            return self._latch("body_clock")
        self.last = analyze(packet, self.pitch_offset)
        if self.last.fault:
            return self._latch(self.last.fault)
        if packet.ranges_mm in self.seen:
            return self._latch("body_frozen")
        if self.require_full and not self.last.full_coverage:
            return self._latch("body_coverage")
        self.seen.add(packet.ranges_mm)
        self.expected += PERIOD_MS
        return None


class JointWatch:
    """Original mandatory checks plus an independent, veto-only body frame.

    The two sensors may have different delays. Both clocks run on every tick.
    A repeated primary raster also latches, even with a new timestamp.
    """

    hardware_output = False
    authorizes_motion = False

    def __init__(self):
        self.original = FloorWatch()
        self.extra = BodyWatch(6)
        self.fault = self.when = None
        self.seen = set()

    def tick(self, now, primary=None, supplement=None):
        if self.fault:
            return self.fault
        a = self.original.tick(now, primary)
        b = self.extra.tick(now, supplement)
        self.fault = a or b
        if not self.fault and primary is not None:
            raw = np.asarray(primary.ranges_mm, dtype="<u2").tobytes()
            if raw in self.seen:
                self.fault = "floor_frozen"
            self.seen.add(raw)
        if self.fault:
            self.when = self.original.now
        return self.fault
