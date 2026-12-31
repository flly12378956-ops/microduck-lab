"""M20. Shorten an already requested M19 return by one two-step cycle.

All times are offline selection ticks. This module has no output interface.
"""

from functools import lru_cache

import numpy as np

from sim import (
    plant,
    stride_opening as opening,
    stride_plans as plans,
    stride_routes as routes,
)

START = 567
LAST_ALERT = START - 2
SHIFT = 131
SPLICE = 577


@lru_cache(maxsize=1)
def early_four():
    """Preserve the calibrated full walk until 5.67 s, then land a fourth time."""
    full = routes.plan("m18", 12)
    two = routes.plan("m18", 2)
    w = full.copy()
    w[SPLICE:] = two[SPLICE - SHIFT : -SHIFT]
    # Keep the order of these overlapping integer edits for bitwise replay.
    w[SPLICE : SPLICE + 7, 6] += plant.TICK * np.array([-2, -3, -5, -5, -5, -3, -2])
    w[START : START + 13, 6] += plant.TICK
    if plans.first(w, full) != (10 * START, 10 * START):
        raise ValueError("invalid four-step return prefix")
    return plans.check(w)


def choice(sample):
    n, table = opening.choice(sample)
    if n == 6 and sample <= LAST_ALERT:
        return 4, early_four()
    return n, table


class M20(opening.M19):
    """Leave the estimator and all trigger conditions unchanged."""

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
        early_four()

    def _choice(self, k):
        return choice(k)
