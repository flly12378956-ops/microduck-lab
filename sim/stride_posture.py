"""M24, fixed pitch trim shared across the moving branches of M23.

All arrays use simulator coordinates. No hardware IDs or measured calibration.
Neither observations nor plant labels can alter these ten-axis offsets.
"""

from functools import lru_cache
import numpy as np

from sim import plant, stride_extension as old, stride_plans as plans, stride_relief


def _blend(a, b):
    u = np.clip((np.arange(plant.SAMPLES) - a) / (b - a), 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


@lru_cache(maxsize=1)
def _offset():
    delta = np.zeros((plant.SAMPLES, 10))
    value = 5 * (_blend(269, 337) - _blend(1110, 1238))
    delta[:, 2] = delta[:, 7] = np.rint(value) * plant.TICK
    delta.flags.writeable = False
    return delta


@lru_cache(maxsize=1)
def full():
    return plans.check(stride_relief.motion(12) + _offset())


@lru_cache(maxsize=1)
def _options():
    rows = []
    for k in (0, 51, 251, 375, 434, 494, 566, 625, 756, 887, 1044):
        n, w = old.choice(k)
        target = plans.check(w + _offset()) if n else w
        if plans.first(w, stride_relief.motion(12)) != plans.first(target, full()):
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


class M24(old.M23):
    """Only the reference, prevalidated returns, and matched calibration change."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.walk = self.selected = full()
        _options()

    def _choice(self, k):
        return choice(k)
