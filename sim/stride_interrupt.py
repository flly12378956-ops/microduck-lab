"""Additional cuts of the fixed M20 motion, for synthetic observations only.

These are precomputed, never learned from the world state at the trigger.
Do not use as an emergency stop or as instructions for real hardware.
"""

from functools import lru_cache
import numpy as np
from sim import plant, stride_brake as brake, stride_routes as routes
from sim import stride_plans as plans, stride_stops as stops

FORK = {5: 673, 6: 698, 7: 804, 8: 829, 9: 935, 10: 960, 11: 1066}


def full():
    return routes.plan("m18", 12)


@lru_cache(maxsize=1)
def rear_hold():
    """Double support. Requires a separate, explicit simulated rear-space assumption."""
    y = plans.hold(full(), 252).copy()
    phase = np.minimum(1.0, np.arange(len(y) - 252) / 160.0)
    ramp = phase**3 * (10.0 - 15.0 * phase + 6.0 * phase**2)
    y[252:] += np.rint(ramp[:, None] * np.array([0, 0, -8, 63, 115] * 2)) * plant.TICK
    return plans.check(y)


@lru_cache(maxsize=7, typed=True)
def ending(n):
    if type(n) is not int or n not in FORK:
        raise ValueError("unsupported simulated landing")
    k = FORK[n]
    if n % 2:
        # Reuse a verified two-ramp recentering form, shifted by full cycles.
        first, last, *shape = stops.PARAMS[542]
        delta = k - 542 - int(n == 11)
        y = stops.recenter(full(), k, (first + delta, last + delta, *shape))
    else:
        y = full().copy()
        y[k:] = brake.early_four()[brake.START : brake.START + len(y) - k]
    if plans.first(y, full()) != (10 * k, 10 * k):
        raise ValueError("bad shared prefix")
    return plans.check(y)


def choice(sample, *, rear=False):
    """Only the receiver tick is used. A missed cut stays missed."""
    if type(rear) is not bool:
        raise ValueError("expected explicit rear clearance option")
    baseline = brake.choice(sample)
    if 51 <= sample <= 250 and rear:
        return 0, rear_hold()
    if sample <= brake.LAST_ALERT or 959 <= sample <= 1043:
        return baseline
    for n, k in FORK.items():
        if sample + 2 <= k:
            return n, ending(n)
    return baseline
