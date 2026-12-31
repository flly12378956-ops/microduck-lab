"""M30 bounded pitch correction. Simulation coordinates only, no hardware I/O.

Keep M29's guards, their deadlines and every braking route. Add a preplanned
symmetric, whole-tick trim to moving paths only. Both ends are unchanged.
"""

from functools import lru_cache

import numpy as np

from sim import plant, stride_plans as plans, stride_takeoff as old


@lru_cache(maxsize=1)
def _offset():
    def ease(start, end):
        u = np.clip((np.arange(plant.SAMPLES) - start) / (end - start), 0, 1)
        return u * u * (3 - 2 * u)

    delta = np.zeros((plant.SAMPLES, 10))
    delta[:, 2] = delta[:, 7] = (
        np.rint(5 * (ease(292, 353) - ease(550, 652))) * plant.TICK
    )
    delta.flags.writeable = False
    return delta


@lru_cache(maxsize=1)
def full():
    parent = old.full()
    if (
        plans.digest(parent)
        != "9d48c17601996f1bbcece5176fbc220e6f7fe63a500be6fce6a2260803b0fa00"
    ):
        raise ValueError("unexpected M29 motion")
    return plans.check(parent + _offset())


@lru_cache(maxsize=1)
def _options():
    result = {}
    for k in range(plant.SAMPLES):
        n, path = old.choice(k)
        if path is None or id(path) in result:
            continue
        new = plans.check(path + _offset()) if n else path
        if plans.first(new, full()) != plans.first(path, old.full()):
            raise ValueError("changed return deadline")
        result[id(path)] = (path, new)
    return result


def choice(k):
    n, path = old.choice(k)
    if path is None:
        return n, None
    prior, target = _options()[id(path)]
    if prior is not path:
        raise ValueError("unexpected M29 branch")
    return n, target


class M30(old.M29):
    """M29 decisions on the M30 calibration, with no new sensor inputs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.walk = self.selected = full()
        _options()

    def _choice(self, k):
        return choice(k)
