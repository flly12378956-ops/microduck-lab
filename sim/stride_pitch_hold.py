"""M31 sustained pitch correction. Simulation coordinates only, no hardware I/O.

Keep all M29 braking routes and their exact deadlines. Add a preplanned
symmetric, whole-tick trim to moving paths only. Both ends are unchanged.
"""

from functools import lru_cache

import numpy as np

from sim import (
    plant,
    stride_plans as plans,
    stride_takeoff as old,
    stride_pitch_window as previous,
)


@lru_cache(maxsize=1)
def _offset():
    def ease(start, end):
        u = np.clip((np.arange(plant.SAMPLES) - start) / (end - start), 0, 1)
        return u * u * (3 - 2 * u)

    delta = np.zeros((plant.SAMPLES, 10))
    delta[:, 2] = delta[:, 7] = (
        np.rint(5 * ease(292, 353) + 3 * ease(442, 497) - 8 * ease(1084, 1190))
        * plant.TICK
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
    motion = plans.check(parent + _offset())
    if plans.first(motion, previous.full()) != (4570, 4570):
        raise ValueError("changed shared prefix")
    return motion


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


class M31(old.M29):
    """M29 decisions on the M31 calibration, with no new sensor inputs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.walk = self.selected = full()
        _options()

    def _choice(self, k):
        return choice(k)
