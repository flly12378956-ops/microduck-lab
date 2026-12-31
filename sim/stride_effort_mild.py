"""Alternative fixed twelve-step experiments. No sensor inputs or actuation."""

from functools import lru_cache

import numpy as np

from . import plant, stride_effort_full as e8, stride_plans as plans, stride_routes


def _d0():
    table = e8.reference().copy()
    e8._pulse(table, 370, 5, 4, 13, 9)
    e8._pulse(table, 430, 5, 4, 6, 4)
    table[503:508, 0] += plant.TICK
    table[586, 3] += plant.TICK
    table[1122:1124, 5] -= plant.TICK
    return table


def _h1():
    base = stride_routes.plan("m18", 12)
    first = np.array([-1, -3, 35, 0, 0, -2, 0, 35, 0, 0])
    middle = np.array([-1, -2, 36, -2, -1, -2, 0, 36, -2, -1])
    q = np.rint(base / plant.TICK)
    shifted = (
        q
        + e8._edge(265, 345)[:, None] * first
        + e8._edge(400, 442)[:, None] * (middle - first)
        - e8._edge(1020, 1136)[:, None] * middle
    )
    delta = np.rint(shifted) - q
    # Apply the discrete acceleration correction before the float conversion.
    delta[1035, [2, 7]] += 1
    table = base + delta * plant.TICK
    table[472:474, 3] += plant.TICK
    table[522:525, 5] -= plant.TICK
    table[1101:1103, 9] -= plant.TICK
    return table


# start tick, simulated axis, signed count change, number of 100 Hz samples.
PATCHES = {
    "h1": (),
    "h2": ((518, 9, 2, 3),),
    "h3": ((396, 5, -1, 5), (518, 9, 2, 3)),
    "h4": ((398, 7, -1, 5), (518, 9, 2, 3)),
    "h5": ((396, 5, -1, 5),),
    "h6": ((394, 4, -2, 3), (518, 9, 2, 3)),
    "h7": ((394, 4, -1, 5), (518, 9, 2, 5)),
    "h8": ((396, 5, -1, 5), (518, 9, 2, 3), (513, 6, -1, 5)),
    "h9": ((396, 5, -1, 5), (518, 9, 2, 3), (517, 1, -1, 3)),
}
PATCHES["h89"] = PATCHES["h8"] + ((517, 1, -1, 3),)

# Explicit opt-in only. The J family starts at the H9 table.
COMBINED = ("j1", "j2", "j3", "j4")
ALTERNATIVES = ("d0", *PATCHES, *COMBINED)


def _j1():
    table = reference("h9").copy()
    # Zero-based 100 Hz sample, simulated axis, signed counts, fall start offset.
    for start, axis, ticks, width in (
        (333, 7, 5, 4),
        (382, 3, 5, 8),
        (400, 4, 5, 8),
        (462, 3, -5, 8),
        (514, 3, 3, 12),
        (573, 7, -3, 8),
        (593, 2, 5, 8),
        (822, 5, 6, 15),
        (946, 5, 2, 15),
        (1062, 8, -5, 4),
    ):
        e8._pulse(table, start, axis, ticks, width, 4)
    for offset in (0, 131, 262):
        e8._pulse(table, 700 + offset, 8, -3, 4, 4)
        e8._pulse(table, 725 + offset, 3, -5, 4, 4)
    for offset in (0, 131):
        e8._pulse(table, 772 + offset, 3, 3, 12, 4)
    table[646:654, 3] += 2 * plant.TICK
    table[1040:1048, 3] += plant.TICK
    table[1103:1108, 8] += plant.TICK
    return table


def _j2():
    table = reference("j1").copy()
    table[467:471, 0] += 2 * plant.TICK
    e8._pulse(table, 470, 1, 3, 8, 4)
    table[967:973, 8] += 2 * plant.TICK
    return table


def _j3():
    table = reference("j2").copy()
    table[513:518, 6] -= plant.TICK
    table[697:700, 6] += plant.TICK
    table[698, 6] += plant.TICK
    return table


def _j4():
    table = reference("j3").copy()
    table[972:977, 8] += 2 * plant.TICK
    e8._pulse(table, 1091, 8, -3, 4, 4)
    return table


@lru_cache(maxsize=len(ALTERNATIVES))
def reference(profile):
    """Reconstruct a read-only offline reference. No shortened branch."""
    if profile == "d0":
        return plans.check(_d0())
    if profile == "j1":
        return plans.check(_j1())
    if profile == "j2":
        return plans.check(_j2())
    if profile == "j3":
        return plans.check(_j3())
    if profile == "j4":
        return plans.check(_j4())
    if profile not in PATCHES:
        raise ValueError("unknown offline twelve-step reference")
    table = _h1()
    for t, j, d, n in PATCHES[profile]:
        table[t : t + n, j] += d * plant.TICK
    return plans.check(table)
