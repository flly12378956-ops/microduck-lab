"""Offline M27. Add IMU-only decisions to M26, never discard an alarm.

The two early tests are empirical flags for extrapolation on simulated
calibration histories. They are not measurements of payload or a guarantee
of available torque. No hardware, episode labels or contact feedback here.
"""

from functools import lru_cache
import math

import numpy as np
from sim import plant, stride_plans as plans, stride_focus as m26

START = 1110
LAST = 1124
SIDE = "lateral_envelope"
FRONT = "forward_envelope"


def _valid(*args):
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in args):
        raise ValueError("invalid inertial diagnostic")


def side(estimated, error):
    mass, y = estimated
    _valid(mass, y, error)
    if error < 0:
        raise ValueError("negative residual")
    # Outside the lateral or upper mass span of the primary fit AND outside the unit
    # ellipsoid of M26's three individual limits. Keep the original vetoes.
    return (abs(y) > 0.72 or mass > 50) and (mass / 60) ** 2 + y**2 + (
        error / 0.25
    ) ** 2 >= 1


def forward(mass, x):
    _valid(mass, x)
    # A simultaneous large positive load estimate and forward shift brought
    # a reduced-drive knee close to saturation near the fourth transfer.
    return mass > 0 and x > 0 and (mass / 50) * (x / 0.72) > 0.60


def at_support(checks):
    v = [h["dps"] for h in checks if h["source"] == "support" and h["at"] == 250]
    if len(v) != 1:
        raise ValueError("missing or duplicate support check")
    return v[0]


@lru_cache(maxsize=1)
def damped():
    """Blend halfway to the final reference over 300 ms, in integer ticks."""
    a = m26.full()
    out = a.copy()
    u = np.minimum(1.0, np.arange(1, len(a) - LAST + 1) / 30)[:, None]
    weight = 0.5 * (u * u * (3 - 2 * u))
    out[LAST:] += plant.TICK * np.rint(weight * (a[-1] - a[LAST:]) / plant.TICK)
    if plans.first(out, a) != (11260, 11260):
        raise ValueError("unexpected first action")
    return plans.check(out)


def choice(k):
    n, table = m26.choice(k)
    if START <= k <= LAST:
        if n != 12 or table is not None:
            raise ValueError("cannot replace an existing return")
        return n, damped()
    return n, table


class M27(m26.M26):
    """Only already released gyro data, using M26's original fits and clocks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        damped()

    def _gates(self, k):
        original = super()._gates(k)
        if original is not None:
            return original
        if k == 250 and side(self.estimated, at_support(self.audit)):
            return SIDE
        if k == 433 and forward(self.estimated[0], self.longitudinal):
            return FRONT
        return None

    def _choice(self, k):
        return choice(k)
