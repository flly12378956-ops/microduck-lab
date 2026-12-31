"""M29 experiment. Four early samples in simulation, with a separate gyro fit.

The policy can only see released gyro history. The additional return is
conservative and never cancels a veto. No real motor IDs, motion I/O or
assumptions about the live driver's current are present.
"""

from functools import lru_cache
import math
from sim import (
    stride_caution as guard,
    stride_focus as base,
    stride_plans as plans,
    plant,
)

RETURN = "joint_forward_warning"


def _edit(w):
    y = w.copy()
    y[363:367, 3] += plant.TICK
    return plans.check(y)


@lru_cache(maxsize=1)
def full():
    ref = _edit(base.full())
    if plans.first(ref, base.full()) != (3630, 3630):
        raise ValueError("unexpected prefix")
    return ref


@lru_cache(maxsize=1)
def _choices():
    table = {}
    for k in range(1400):
        n, w = guard.choice(k)
        if w is None or id(w) in table:
            continue
        target = _edit(w) if n else w
        if plans.first(target, full()) != plans.first(w, base.full()):
            raise ValueError("changed brake timing")
        table[id(w)] = (w, target)
    return table


def choice(k):
    if type(k) is not int or not 0 <= k < 1400:
        raise ValueError("expected a decision index")
    n, w = guard.choice(k)
    if w is None:
        return n, None
    prior, updated = _choices()[id(w)]
    if prior is not w:
        raise ValueError("unrecognized plan")
    return n, updated


def warning(mass, forward):
    if any(
        type(v) not in (float, int) or not math.isfinite(v) for v in (mass, forward)
    ):
        raise ValueError("invalid inertial estimate")
    # Independent additional precaution, based on the joint fitted shift only.
    return mass > 0 and forward > 0 and mass * forward > 16.0


class M29(guard.M27):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.walk = self.selected = full()
        _choices()

    def _choice(self, k):
        return choice(k)

    def _gates(self, k):
        original = super()._gates(k)
        if original is not None:
            return original
        if k == 433 and warning(self.estimated[0], self.longitudinal):
            return RETURN
        return None
