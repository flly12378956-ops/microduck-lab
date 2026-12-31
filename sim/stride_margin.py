"""Offline M17B routes and causal selector. No drive setting enters the policy."""

import numpy as np

from sim import plant, stride_plans as plans, stride_routes as routes
from sim import stride_local as local


def m17b(n):
    """Rebuild one fixed return using integer offsets on simulated axes."""
    y = routes.plan("s41", n).copy()
    t = plant.TICK
    # This shared correction is earlier than the two-step return.
    y[418:420, 8] -= t
    y[425:432, 8] += np.array([1, 1, 2, 2, 2, 1, 1]) * t
    if n >= 3:
        y[450:456, 2] -= t
        y[490, 3] += t
    if n >= 6:
        y[[513, 514, 515, 518, 519, 520, 523, 524, 614, 617, 618, 621, 628], 3] += t
        y[516:521, 5] -= t
        y[516:519, 7] += t
        y[551:554, 5] -= t
        y[557:563, 8] += np.array([1, 2, 2, 2, 2, 1]) * t
        y[576, 7] += t
        y[578, 7] -= t
    if n >= 8:
        y[648:651, 3] += np.array([1, 2, 1]) * t
        y[706:708, 5] += t
        y[752, 3] += t
    if n >= 10:
        y[883, 3] += t
    if n >= 11:
        y[1014, 3] += t
        y[1035, 1] += t
    return plans.check(y)


class M17B(local.S43):
    """Use the S43 predictor with M17B-specific gyro calibrations and returns."""

    route = "m17b"
