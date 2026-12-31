"""Offline fixed-command experiments in the R2 model. No device backend."""

from functools import lru_cache

import numpy as np

from . import plant, stride_plans, stride_routes


def _edge(start, end):
    fraction = np.clip((np.arange(plant.SAMPLES) - start) / (end - start), 0, 1)
    return fraction * fraction * (3 - 2 * fraction)


def _local(steps):
    # Round the shifted 12-step reference to even. Preserve all source floats
    # (including the unquantized key pose) when applying the same signed deltas.
    ref = np.rint(stride_routes.plan("m18", 12) / plant.TICK)
    gain = _edge(265, 345) - _edge(570, 665)
    counts = np.array([-1, -3, 35, 0, 0, -2, 0, 35, 0, 0])
    delta = np.rint(ref + gain[:, None] * counts) - ref
    # The quantized transition must respect the original second-difference cap.
    delta[593, 7] -= 1
    delta[594, 7] += 1
    delta[599, 2] += 1
    delta[642, [2, 7]] += 1
    delta[649, 2] -= 1
    table = stride_routes.plan("m18", steps) + delta * plant.TICK
    # These sparse corrections affect support. Keep the addition order fixed.
    table[472:474, 3] += plant.TICK
    table[522:525, 5] -= plant.TICK
    table[580:585, 5] -= 2 * plant.TICK
    table[712:715, 4] += plant.TICK
    if steps == 2:
        table[455:458, 2] -= plant.TICK
    elif steps == 3:
        table[529:540, 0] -= np.array([1, 4] + [5] * 7 + [4, 1]) * plant.TICK
        table[507:525, 5] -= np.array([2, 2] + [3] * 15 + [1]) * plant.TICK
    elif steps == 6:
        table[653, 2] -= plant.TICK
        table[637:646, 3] -= 2 * plant.TICK
    return table


@lru_cache(maxsize=16, typed=True)
def plan(profile, steps):
    """Return a read-only offline reference with the original fork times."""
    if (
        profile != "l6"
        or type(steps) is not int
        or steps not in (2, 3, 6, 8, 10, 11, 12)
    ):
        raise ValueError("unvalidated effort table")
    return stride_plans.check(_local(steps))
