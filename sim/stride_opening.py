"""A two-step return for an early, already-issued offline gyro alert."""

from functools import lru_cache

import numpy as np

from sim import plant, stride_plans as plans, stride_routes as routes
from sim.stride_active import M18

START = 376
LAST_ALERT = START - 2


@lru_cache(maxsize=1)
def early_return():
    """Preserve every M18 command before the 3.76 s fork."""
    w = routes.plan("m18", 2).copy()
    w[START : START + 5, 2] += np.array([1, 2, 3, 2, 1]) * plant.TICK
    if plans.first(w, routes.plan("m18", 12)) != (10 * START, 10 * START):
        raise ValueError("invalid early two-step prefix")
    return plans.check(w)


def choice(sample):
    """Use the alarm tick only. The ordinary M18 selector validates the input."""
    n, target = routes.choose("m18", sample)
    if n == 2 and sample <= LAST_ALERT:
        return n, early_return()
    return n, target


class M19(M18):
    """Keep M18 calibration, alert thresholds, full motion and all late returns."""

    def __init__(self, fit, stats, *, second, assessor, prior, forward, prefix=None):
        super().__init__(
            fit,
            stats,
            second=second,
            assessor=assessor,
            prior=prior,
            forward=forward,
            prefix=prefix,
        )
        early_return()

    def _choice(self, k):
        return choice(k)
