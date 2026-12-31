"""M33. Adjust only two return paths and check the preceding support estimate.
The path indices are offline model coordinates. No device access or control I/O.
"""

from functools import lru_cache
import math

from sim import (
    plant,
    stride_caution as bounds,
    stride_pitch_hold as old,
    stride_plans as plans,
    stride_route_check as route,
)

REASON = "early_load_residual"


def precaution(mass, support):
    """Positive fitted load and an unusually poor opening match together."""
    if (
        not all(type(x) in (float, int) and math.isfinite(x) for x in (mass, support))
        or support < 0
    ):
        raise ValueError("invalid support regression")
    return mass > 0 and support > 0.20


@lru_cache(maxsize=2)
def _trim(n):
    if n not in (4, 6):
        raise ValueError("unexpected return length")
    _, path = old.choice(540 if n == 4 else 600)
    y = path.copy()
    if n == 4:
        y[572:605, 5] -= plant.TICK
    else:
        y[649:651, 3] += plant.TICK
    y = plans.check(y)
    if plans.first(y, old.full()) != plans.first(path, old.full()):
        raise ValueError("return deadline changed")
    return path, y


def choice(k):
    n, branch = old.choice(k)
    if n in (4, 6):
        before, after = _trim(n)
        if branch is not before:
            raise ValueError("unexpected M31 source")
        return n, after
    return n, branch


class M33(route.M32):
    """No new sensor inputs. Only the support history already seen by M32."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _trim(4)
        _trim(6)

    def _gates(self, k):
        received = super()._gates(k)
        if received is not None or k != 251:
            return received
        if self.seen < 501 or self.estimated is None:
            raise ValueError("unavailable prior support")
        if precaution(self.estimated[0], bounds.at_support(self.audit)):
            return REASON
        return None

    def _choice(self, k):
        return choice(k)
