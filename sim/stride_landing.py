"""M34: a shorter two-count ease on one simulation column during four-step braking."""

from functools import lru_cache
import numpy as np
from sim import (
    plant,
    stride_pitch_hold as original,
    stride_return_trim as old,
    stride_plans as plans,
)


@lru_cache(maxsize=1)
def four():
    base = original.choice(540)[1]
    y = base.copy()
    y[569:586, 5] += np.array([-1] * 3 + [-2] * 11 + [-1] * 3) * plant.TICK
    y = plans.check(y)
    if plans.first(y, original.full()) != (5670, 5670):
        raise ValueError("changed four-step decision deadline")
    return y


def choice(k):
    n, u = old.choice(k)
    return n, four() if n == 4 else u


class M34(old.M33):
    """Inherit all M33 observations and decisions. No hardware interface."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        four()

    def _choice(self, k):
        return choice(k)
