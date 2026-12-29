"""Rebuild fixed offline candidates from the original H reference.

A pulse is (centre, half-width, simulated-axis amplitudes). Each cosine
contribution is rounded before accumulation. The order matters. No bus IDs,
physical calibration or actuating functions are present.
"""

from functools import lru_cache
from hashlib import sha256
import numpy as np

from sim import plant
from tools import gait_shape as g
from tools import landing_check as lc

PULSES = (
    # relief
    (365, 48, (-6, 0, 0, -1, 0, 0, 0, -2, -3, -3)),
    (380, 25, (0, 0, 0, 0, 3, 0, 0, 1, -5, -3)),
    (401, 22, (0, 0, 2, 4, 0, 0, 4, 0, -3, 0)),
    (339, 29, (0, 0, 0, 0, 0, 0, -1, -6, 0, 0)),
    # glide
    (486, 42, (-4, 0, 4, -3, 0, -4, 0, 2, -1, 6)),
    (475, 25, (0, 0, 0, 0, 0, 2, 0, 6, 3, 0)),
    (517, 22, (-1, -3, 3, 0, 0, -4, -3, 3, 0, 0)),
    (459, 23, (-3, 0, 0, 0, 0, 3, 0, 0, 0, 0)),
    # turn
    (562, 28, (0, -4, 6, 3, 0, -6, 0, 5, 0, 0)),
    (606, 39, (0, -6, 4, -2, 0, 0, 0, 0, 0, 0)),
    (541, 14, (-2, 0, 0, -5, 0, 0, 0, 0, 0, 2)),
    # grip1
    (410, 9, (0, 0, 0, 0, 0, 0, 4, 0, 0, 0)),
    (393, 17, (0, 0, 0, 0, 0, 0, -4, 0, 0, 1)),
    (372, 22, (0, 0, 0, 0, 0, 4, 0, -2, 1, 3)),
    # grip2
    (457, 18, (0, 0, -1, 0, 0, 0, 0, -1, 0, 0)),
    (481, 27, (-1, 0, 0, 0, 0, 0, 0, -2, 1, 0)),
    (505, 18, (0, 0, 1, 0, 0, 1, 2, 0, 0, 0)),
    (524, 6, (0, 1, 0, 4, 0, 0, 3, 0, 0, 0)),
    # grip4
    (574, 22, (0, 0, 0, 0, 0, 1, 2, 0, 0, 0)),
    (599, 26, (4, -4, 0, 1, 0, 4, -1, 0, -4, 4)),
    (630, 24, (0, -6, 0, 0, 0, 1, -1, -4, 2, 1)),
    (552, 18, (0, 0, 0, 0, 4, 0, 0, 0, 0, 0)),
    # ease
    (524, 14, (-2, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
    (541, 19, (0, 0, 0, 0, -1, 0, 0, 0, 0, 0)),
    (569, 20, (0, 0, 0, 0, 0, 0, 0, 0, 0, 1)),
    (597, 23, (0, 0, 0, 0, 0, 0, 1, 0, 0, 0)),
    (610, 31, (0, 0, 1, 0, 0, 0, -1, 0, 0, 0)),
)

S1_PULSES = (
    # four-step landing correction
    (524, 8, (0, 0, 0, 0, 0, 0, 0, 0, 0, 1)),
    (547, 19, (2, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
    (569, 20, (0, 0, 0, 0, 0, 0, 1, 0, 0, 0)),
    (597, 23, (0, 0, -1, 0, 0, 0, 0, 0, 0, 0)),
    (610, 31, (0, -1, 0, 0, -2, 0, 0, 0, 0, 0)),
)


def digest(x):
    return sha256(x.astype("<f8").tobytes()).hexdigest()


def first(table, normal):
    """First float difference and first whole-tick difference, in milliseconds."""
    return g.lab.exact_departure(table, normal), g.lab.first_difference(
        table, normal, 0
    )[0]


def check(t):
    if (
        t.shape != (plant.SAMPLES, 10)
        or t.dtype != np.float64
        or not np.isfinite(t).all()
    ):
        raise ValueError("invalid offline profile")
    q = np.rint(t / plant.TICK)
    v = np.diff(q, axis=0)
    if abs(q).max() > 512 or abs(v).max() > 8 or abs(np.diff(v, axis=0)).max() > 3:
        raise ValueError("command difference or range exceeded")
    t.flags.writeable = False
    return t


@lru_cache(maxsize=12)
def reference(name):
    if name == "h":
        w = g.gm.frozen.plans(plant.model())[0]
        g.shape(w, lc.EVENTS)
    elif name in ("ease", "s1"):
        w = reference("h").copy()
        g.shape(w, PULSES)
        if name == "s1":
            g.shape(w, S1_PULSES)
    elif name == "c3":
        w = extend(12)
    elif name in ("e2", "e3"):
        w = length(12, name)
    else:
        raise ValueError("unknown offline plan")
    return check(w)


def hold(w, slot):
    if slot not in (52, 252):
        raise ValueError("unknown hold slot")
    x = w.copy()
    x[slot:] = w[slot - 1]
    if first(x, w) != (slot * 10, slot * 10):
        raise ValueError("unexpected hold prefix")
    return check(x)


@lru_cache(maxsize=10)
def length(steps, version="e2"):
    """First complete-cycle termination. The 4-step endpoint is the common template."""
    if (
        type(steps) is not int
        or steps not in (4, 6, 8, 10, 12)
        or version not in ("e2", "e3")
    ):
        raise ValueError("unvalidated length")
    if steps == 4:
        return reference("ease")
    v = extend(steps).copy()
    if version == "e3":
        g.gm.frozen.pulse(v, 512, 14, (0, 0, 0, 0, 0, 0, 1, 0, 0, 0))
    g.gm.frozen.pulse(
        v, 511 + 131 * ((steps - 4) // 2), 10, (0, 0, 0, 0, -3, 0, 0, 0, 0, 0)
    )
    return check(v)


def short(w):
    x = g.gm.frozen.plans(plant.model())[1]
    x[:435] = w[:435]
    if first(x, w) != (4350, 4350):
        raise ValueError("unexpected braking prefix")
    return check(x)


def extend(steps):
    """Two-step overlap splice from the independently frozen ease profile."""
    if type(steps) is not int or steps not in (6, 8, 10, 12):
        raise ValueError("invalid two-step extension")
    base = reference("ease")
    pivot, period, overlap = 495, 131, 62
    repeats = (steps - 4) // 2
    loop = base[pivot - period : pivot].copy()
    u = np.linspace(0.0, 1.0, overlap)[:, None]
    w = 0.5 - 0.5 * np.cos(np.pi * u)
    blend = (1 - w) * base[pivot : pivot + overlap] + w * loop[:overlap]
    loop[:overlap] = plant.TICK * np.rint(blend / plant.TICK)
    out = np.vstack((base[:pivot], np.tile(loop, (repeats, 1)), base[pivot:]))[
        : len(base)
    ].copy()
    for i in range(repeats):
        at = pivot + i * period + 96
        g.gm.frozen.pulse(out, at, 17, (3, 0, 0, 0, 0, 0, 0, 0, 2, 0))
        g.gm.frozen.pulse(out, at, 16, (0, 0, 1, 0, 2, 0, 0, 1, 1, -1))
    g.gm.frozen.pulse(out, 532, 24, (0, 0, 0, 0, 0, 0, 0, 0, 0, -1))
    if not np.array_equal(out[:pivot], base[:pivot]):
        raise ValueError("altered splice")
    return check(out)
