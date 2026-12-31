"""M21 fixed, integer offline relief near the fourth and sixth transfers.

The predictor remains the earlier M18 calibration. No measurements after
the current tick and no mass, terrain or power labels select these edits.
"""

from functools import lru_cache

import numpy as np

from sim import (
    plant,
    stride_brake as brake,
    stride_plans as plans,
    stride_routes as routes,
)


@lru_cache(maxsize=5, typed=True)
def motion(n):
    """Change the shared portion first, then the already selected six-step tail."""
    if type(n) is not int or n not in (6, 8, 10, 11, 12):
        raise ValueError("only six and longer tables are modified")
    y = routes.plan("m18", n).copy()
    y[574:579, 5] += plant.TICK * np.array([-2, -3, -3, -3, -2])
    y[587:592, 4] += plant.TICK * np.array([-1, -2, -2, -2, -1])
    if n == 6:
        y[640:645, 1] += plant.TICK
    return plans.check(y)


def choice(sample):
    n, y = brake.choice(sample)
    if n >= 6 and y is not None:
        return n, motion(n)
    return n, y


class M21(brake.M20):
    """Same M20 alarms, separate reference from which all returns are timed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.walk = self.selected = motion(12)

    def _choice(self, k):
        return choice(k)
