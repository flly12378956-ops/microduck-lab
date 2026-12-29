"""Single-direction transitions to precomputed offline finite motions."""

from functools import lru_cache

import numpy as np

from sim import stride_plans as p, plant

# Start and end poses are indexes into the *precomputed* trajectory, never
# later sensor readings. The two ramps must meet the old command envelopes.
PARAMS = {
    539: (
        540,
        525,
        38,
        7,
        4,
        (0, 0, 0, 0, 0, -2, 0, 0, 0, 0),
        (1, 0, 0, -2, 0, 4, 2, 0, 0, 0),
    ),
    542: (
        541,
        534,
        44,
        1,
        8,
        (2, -5, 1, 0, 0, -2, 0, 0, 4, -5),
        (0, 0, -1, 0, 0, 0, 0, 0, 0, 0),
    ),
}
EARLY = PARAMS[539]
FORKS = {
    "s1": ((52, 0), (252, 0), (435, 2), (523, 3), (539, 3), (542, 3)),
    "e2": ((52, 0), (252, 0), (435, 2), (495, 4), (626, 6), (757, 8), (888, 10)),
}
FORKS["e3"] = FORKS["e2"]


def recenter(w, fork, plan):
    a, b, duration, delay, bound, delta0, delta1 = plan
    counts = np.rint(w / plant.TICK).astype(np.int64)
    start = counts[a] + delta0
    finish = counts[b] + delta1
    t = np.clip((np.arange(plant.SAMPLES - fork) - delay) / duration, 0, 1)
    curve = (0.5 - 0.5 * np.cos(np.pi * t))[:, None]
    target = np.rint(start + (finish - start) * curve).astype(np.int64)
    # Limit initial rate and acceleration before joining the return curve.
    for i in range(fork, fork + 18):
        last = counts[i - 1]
        velocity = last - counts[i - 2]
        wanted = np.clip(target[i - fork] - last, -bound, bound)
        counts[i] = last + np.clip(wanted, velocity - 3, velocity + 3)
    counts[fork + 18 :] = target[18:]
    y = w.copy()
    y[fork:] = plant.TICK * counts[fork:]
    return y


@lru_cache(maxsize=3)
def settle(fork):
    w = p.reference("s1")
    if fork == 523:
        y = recenter(w, 539, EARLY)
        y[523:525] = p.g.late.third_plan(w)[523:525]
        p.g.gm.frozen.pulse(y, 528, 4, (0, 0, 0, -4, 0, 0, 0, 0, 0, 0))
    elif fork in PARAMS:
        y = recenter(w, fork, PARAMS[fork])
    else:
        raise ValueError("unknown settling slot")
    if p.first(y, w) != (fork * 10, 5250 if fork == 523 else fork * 10):
        raise ValueError("unexpected settling prefix")
    return p.check(y)


@lru_cache(maxsize=16)
def _at(name, n, fork):
    w = p.reference(name)
    if n == 0:
        v = p.hold(w, fork)
    elif n == 2:
        v = p.short(w)
    elif n == 3:
        v = settle(fork)
    else:
        v = p.length(n, name)
    if p.first(v, w)[0] != fork * 10:
        raise ValueError("changed motion prefix")
    return v


def choose(name, sample):
    """Require a minimum 20 ms before the first altered float, never use a past slot."""
    if type(sample) is not int or not 0 <= sample < plant.SAMPLES or name not in FORKS:
        raise ValueError("invalid decision")
    for fork, n in FORKS[name]:
        if sample + 2 <= fork:
            return n, _at(name, n, fork)
    return (4 if name == "s1" else 12), None
