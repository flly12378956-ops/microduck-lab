"""Experimental alternative to only M27's new forward-envelope veto.

The earlier M26 monitors remain active. This is a simulation study, without
a device backend. Never copy a table or an index to the physical robot.
"""

from functools import lru_cache
from sim import (
    plant,
    stride_plans as plans,
    stride_focus as base,
    stride_caution as safe,
)


def _edit(w):
    x = w.copy()
    x[496, 4] -= plant.TICK
    x[498, 4] += plant.TICK
    return plans.check(x)


@lru_cache(maxsize=1)
def active():
    x = _edit(base.full())
    if plans.first(x, base.full()) != (4960, 4960):
        raise ValueError("unexpected command prefix")
    return x


def reference(alarm):
    # Up to and including 493 the original three-step branch wins before
    # command 496 can be committed. Its float and integer forks differ.
    return base.full() if alarm is not None and alarm <= 4930 else active()


@lru_cache(maxsize=1)
def _routes():
    options = {}
    for k in range(434, 1400):
        n, w = safe.choice(k)
        if w is None or id(w) in options:
            continue
        shifted = w if n <= 3 else _edit(w)
        if plans.first(w, base.full()) != plans.first(shifted, reference(k * 10)):
            raise ValueError("initial correction masks a later brake")
        options[id(w)] = (w, shifted)
    return options


def option(k):
    if type(k) is not int or not 434 <= k < 1400:
        raise ValueError("requires a prior adaptive decision")
    n, w = safe.choice(k)
    if w is None:
        return n, None
    original, target = _routes()[id(w)]
    if w is not original:
        raise ValueError("unexpected plan replacement")
    return n, target


class M28(safe.M27):
    """Select a previously checked profile at 4.33 s using earlier gyro only."""

    def __init__(self, *args, **kwargs):
        self.relieved = False
        super().__init__(*args, **kwargs)
        active()
        _routes()

    def _gates(self, k):
        reason = super()._gates(k)
        if reason != safe.FRONT:
            return reason
        if k != 433 or self.relieved or self.selected is not base.full():
            raise ValueError("repeated or mistimed forward decision")
        self.walk = self.selected = active()
        self.relieved = True
        return None

    def _choice(self, k):
        if self.relieved:
            choice = option(k)
            self.walk = reference(k * 10)
            return choice
        return super()._choice(k)
