"""Offline low-effort variant of the fixed M18 simulation tables."""

from functools import lru_cache

import numpy as np

from . import plant, stride_plans as plans, stride_routes as routes


def _edge(start, end):
    t = np.clip((np.arange(plant.SAMPLES) - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def _pulse(table, start, axis, ticks, width, ease):
    a = _edge(start, start + ease)
    b = _edge(start + width, start + width + ease)
    table[:, axis] += plant.TICK * np.rint(ticks * (a - b))


@lru_cache(maxsize=1)
def reference():
    """The full 12-step table. Fixed ticks only, without observations."""
    base = routes.plan("m18", 12)
    initial = np.array([-2, -3, 65, 0, 0, -3, 0, 65, 0, 0])
    mid = np.array([-1, -4, 62, -6, -6, -1, 1, 62, -6, -6])
    q = np.rint(base / plant.TICK)
    shifted = (
        q
        + _edge(265, 345)[:, None] * initial
        + _edge(400, 442)[:, None] * (mid - initial)
        - _edge(1032, 1124)[:, None] * mid
    )
    table = base + (np.rint(shifted) - q) * plant.TICK
    table[516:521, 3] += plant.TICK
    table[514:517, 8] += 2 * plant.TICK
    table[524:526, 0] -= plant.TICK
    _pulse(table, 579, 4, 2, 11, 3)
    _pulse(table, 614, 0, -2, 31, 5)
    _pulse(table, 613, 0, 5, 22, 5)
    for cycle in range(3):
        _pulse(table, 680 + 131 * cycle, 5, 4, 19, 5)
    for cycle in range(2):
        table[772 + 131 * cycle : 777 + 131 * cycle, 4] += 2 * plant.TICK
    _pulse(table, 1099, 9, -4, 7, 3)
    _pulse(table, 1097, 9, -3, 9, 3)
    table[1102, 8] -= plant.TICK
    return plans.check(table)


# Inclusive last alert ticks. Earliest command change is two 100 Hz ticks later.
DEADLINES = (
    (50, 0),
    (250, 0),
    (374, 2),
    (433, 2),
    (493, 3),
    (565, 4),
    (624, 6),
    (755, 8),
    (886, 10),
    (1043, 11),
    (1067, 11),
)


@lru_cache(maxsize=11)
def _return(deadline, steps):
    from . import stride_brake, stride_stops

    full = reference()
    fork = deadline + 2
    if steps == 0:
        return plans.hold(full, fork)
    base = routes.plan("m18", 12)
    if deadline == 1067:
        a, b, *shape = stride_stops.PARAMS[542]
        source = stride_stops.recenter(base, fork, (a + 524, b + 524, *shape))
    else:
        count, source = stride_brake.choice(deadline)
        if count != steps or source is None:
            raise ValueError("different source fork")
    shift = np.rint((full - base) / plant.TICK)
    table = source.copy()
    if steps in (6, 8, 10):
        offset = (12 - steps) // 2 * 131
        if steps == 6:
            table[fork:-offset] += shift[fork + offset :] * plant.TICK
            table[fork:650, 0] += shift[fork:650, 0] * plant.TICK + plant.TICK
            _pulse(table, 635, 2, 3, 8, 3)
            table[643, 2] -= plant.TICK
            table[728:731, 4] -= plant.TICK
        else:
            table[fork:-offset] = full[fork + offset :]
    else:
        mid = np.array([-1, -4, 62, -6, -6, -1, 1, 62, -6, -6])
        if steps == 11:
            delta = np.rint(mid * (1 - _edge(1032, 1124))[:, None])
            table += delta * plant.TICK
            if deadline == 1067:
                _pulse(table, 1076, 5, 11, 8, 5)
            else:
                table[1063, 8] -= plant.TICK
                _pulse(table, 1070, 5, -2, 7, 6)
        else:
            table += mid * plant.TICK
            if steps == 2:
                table[fork:443] = source[fork:443] + shift[fork:443] * plant.TICK
                if deadline == 374:
                    _pulse(table, 448, 7, -3, 4, 3)
                else:
                    _pulse(table, 445, 7, -3, 9, 3)
            elif steps == 3:
                table[515:518, 2] -= plant.TICK
                table[519:522, 5] += plant.TICK
            else:
                _pulse(table, 577, 2, 7, 5, 5)
                table[:, 5] += plant.TICK * np.rint(3 * _edge(600, 620))
    table[:fork] = full[:fork]
    changed, sent = plans.first(table, full)
    if changed != fork * 10 or sent is None or sent < changed:
        raise ValueError("changed offline return prefix")
    return plans.check(table)


def choice(sample):
    """Pick a fixed return using an already available alert tick only.

    (12, None) means no timely response. A hold never completes a step.
    """
    if type(sample) is not int or not 0 <= sample < plant.SAMPLES:
        raise ValueError("invalid alert tick")
    for deadline, n in DEADLINES:
        if sample <= deadline:
            return n, _return(deadline, n)
    return 12, None
