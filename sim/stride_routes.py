"""Finite, offline alternatives. Counts refer only to simulated joint coordinates."""

from functools import lru_cache
import math
import numpy as np
from sim import stride_plans as plans, stride_stops as stops, plant

PROFILES = ("e3", "p16", "s38", "s40", "s41", "s42", "s43", "m17b", "m18")
PATCH = (
    (3, 517, (1, 2, 1)),
    (2, 517, (1, 1, 1)),
    (5, 586, (1, 1, 1)),
    (1, 527, (1,) * 8),
)
SHARED = PATCH[:3] + (
    (2, 519, (1, 1, 1, 1)),
    (1, 524, (-1,) * 4),
)
S38 = SHARED + (
    (6, 522, (1,)),
    (5, 533, (1, 1, -1, -1)),
    (7, 572, (1,)),
)
S40 = SHARED + (
    # The two additions at 519 overlap. Do not merge before floating-point addition.
    (2, 519, (1, 1, -1, -1)),
    (7, 574, (-1,)),
    (5, 572, (-1,)),
    (5, 597, (-1,) * 3),
    (5, 524, (1, 1, -1, -1)),
    (6, 526, (1, -1)),
    (7, 537, (-1,) * 5),
)
S41_PREFIX = S40[:-1] + ((9, 535, (-1, -1)),)
S41 = S41_PREFIX + ((9, 702, (-1,)),)
DEADLINES = (
    (50, 0),
    (250, 0),
    (433, 2),
    (493, 3),
    (624, 6),
    (755, 8),
    (886, 10),
    (1043, 11),
)


@lru_cache(maxsize=96, typed=True)
def plan(profile, n):
    if (
        profile not in PROFILES
        or type(n) is not int
        or n not in (2, 3, 6, 8, 10, 11, 12)
    ):
        raise ValueError("unknown route")
    if profile == "m18":
        from sim import stride_active

        return stride_active.motion(n)
    if profile == "m17b":
        from sim import stride_margin

        return stride_margin.m17b(n)
    if profile == "s43":
        y = plan("s42", n).copy()
        if n >= 6:
            y[560, 5] += plant.TICK
            y[587, 6] -= plant.TICK
            y[587, 7] += plant.TICK
            y[574, 9] -= plant.TICK
        if n == 6:
            y[654, 4] += plant.TICK
        if n == 11:
            y[1053, 6] += plant.TICK
        return plans.check(y)
    if profile == "s42":
        y = plan("s41", n).copy()
        if n == 2:
            y[440:445, 6] -= plant.TICK
            y[451, 2] += plant.TICK
        if n == 3:
            y[536, 7] -= plant.TICK
        if n == 6:
            y[719, 4] += plant.TICK
        if n == 11:
            y[1088:1094, 4] += plant.TICK
        return plans.check(y)
    if n == 2:
        return plans.short(plans.reference("s1"))
    if n == 3:
        return stops.settle(523)
    if n == 11:
        y = plan(profile, 12).copy()
        # Four repeated two-step intervals have shifted the last opportunity.
        shift = 4 * 131
        y[521 + shift :] = stops.settle(523)[521 : len(y) - shift]
    else:
        y = plans.length(n, "e3").copy()
        changes = {
            "p16": PATCH,
            "s38": S38,
            "s40": S40,
            "e3": (),
            "s41": S41 if n > 6 else S41_PREFIX,
        }
        for axis, start, values in changes[profile]:
            y[start : start + len(values), axis] += np.asarray(values) * plant.TICK
    return plans.check(y)


@lru_cache(maxsize=96)
def _alternative(profile, deadline, count):
    y = plan(profile, 12)
    x = plan(profile, count) if count else plans.hold(y, deadline + 2)
    diff, sent = plans.first(x, y)
    if diff != (deadline + 2) * 10 or sent is None or sent < diff:
        raise ValueError("prefix mismatch")
    return x


def choose(profile, sample):
    if profile not in PROFILES or type(sample) is not int or not 0 <= sample < 1400:
        raise ValueError("invalid selection")
    for deadline, n in DEADLINES:
        if sample <= deadline:
            return n, _alternative(profile, deadline, n)
    return 12, None


def exact_errors(distances, slip, n):
    rejected = []
    if len(distances) != n or any(not math.isfinite(v) or v < 20 for v in distances):
        rejected.append("step_length")
    if slip is None or not math.isfinite(slip) or not 0 <= slip <= 2:
        rejected.append("slip")
    return rejected
