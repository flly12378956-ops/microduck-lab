"""M25: localized integer changes to the offline M23 motion and returns.

Zero-based simulated columns and time slots. No motor identifiers or I/O.
Each edit precedes the whole-count departure or belongs to a single return.
"""

from functools import lru_cache
import numpy as np
from sim import plant, stride_extension as old, stride_plans as plans, stride_relief

_EDITS = (
    (1, 343, (1, 0, -1)),
    (3, 475, (1, 2, 1)),
    (3, 510, (-1, 0, 1)),
    (5, 515, (1, 1, 1)),
    (9, 809, (1,)),
    (2, 889, (-1,)),
    (2, 1020, (-1,)),
    (9, 1077, (-1, -1, -1)),
)


def _trim(parent, n, limit):
    w = parent.copy()
    for col, begin, values in _EDITS:
        if begin < limit:
            if begin + len(values) > limit:
                raise ValueError("edit crosses a command fork")
            w[begin : begin + len(values), col] += np.array(values) * plant.TICK
    if n == 6:
        w[680:682, 8] += plant.TICK
    return plans.check(w)


@lru_cache(maxsize=1)
def full():
    return _trim(stride_relief.motion(12), 12, plant.SAMPLES)


@lru_cache(maxsize=1)
def _options():
    rows = []
    for k in (0, 51, 251, 375, 434, 494, 566, 625, 756, 887, 1044):
        n, w = old.choice(k)
        fork = plans.first(w, stride_relief.motion(12))
        target = _trim(w, n, fork[1] // 10) if n else w
        if plans.first(target, full()) != fork:
            raise ValueError("changed a return deadline")
        rows.append((w, n, target))
    return tuple(rows)


def choice(k):
    n, w = old.choice(k)
    if w is None:
        return n, None
    for parent, steps, y in _options():
        if n == steps and (w is parent or np.array_equal(w, parent)):
            return n, y
    raise RuntimeError("unknown M23 return")


class M25(old.M23):
    """M23 gates with a sparse reference, compatible returns and its own fit."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.walk = self.selected = full()
        _options()

    def _choice(self, k):
        return choice(k)
