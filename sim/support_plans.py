"""Two disjoint, offline-only R2 probes. No actuator backend."""

from functools import lru_cache
import numpy as np

from sim import (
    plant,
    stride_landing as m,
    stride_pitch_hold as base,
    stride_plans as plans,
)


def knee(n, table):
    """K. Quantized midpoint on the moving prefix. Never used for feedback."""
    if n == 0:
        return table
    y = table.copy()
    q = np.rint(table[:, 3] / plant.TICK)
    for k in (342, 384):
        change = np.rint((q[k - 1] + q[k + 1]) / 2) - q[k]
        if change != 1:
            raise ValueError("different knee prefix")
        y[k, 3] += change * plant.TICK
    return plans.check(y)


@lru_cache(maxsize=1)
def six():
    """T. Planned left hip yaw easing after the six-step decision only."""
    old = m.choice(600)[1]
    y = old.copy()

    def ease(a):
        u = np.clip((np.arange(plant.SAMPLES) - a) / 8, 0, 1)
        return u * u * (3 - 2 * u)

    y[:, 0] += np.rint(2 * (ease(640) - ease(654))) * plant.TICK
    y = plans.check(y)
    if plans.first(y, base.full()) != plans.first(old, base.full()):
        raise ValueError("different yaw commitment")
    return y


def choice(k):
    n, branch = m.choice(k)
    if n != 6:
        return n, branch
    if branch is not m.choice(600)[1]:
        raise ValueError("unrecognized six-step return")
    return n, six()


class T(m.M34):
    """Only the selected six-step table differs. All M34 gates remain live."""

    def _choice(self, k):
        return choice(k)


def paths():
    """Every distinct return, plus the full walk."""
    yield 12, base.full()
    seen = set()
    for k in range(plant.SAMPLES):
        n, path = m.choice(k)
        if path is not None and id(path) not in seen:
            seen.add(id(path))
            yield n, path


def controls():
    full = base.full()
    kfull = knee(12, full)
    rows = []
    for n, path in paths():
        original = plans.check(path)
        kp = knee(n, original)
        tp = six() if n == 6 else original
        fork = list(plans.first(original, full))
        kf = list(plans.first(kp, kfull))
        tf = list(plans.first(tp, full))
        if kf != fork or tf != fork:
            raise ValueError("control fork changed")
        rows.append(
            dict(
                n=n,
                A=plans.digest(path),
                K=plans.digest(kp),
                T=plans.digest(tp),
                fork=fork,
                K_fork=kf,
                T_fork=tf,
            )
        )
    if len(rows) != 13 or sum(r["T"] != r["A"] for r in rows) != 1:
        raise ValueError("incomplete branch review")
    return dict(paths=rows, calibrated=["direct", "T"], K_promotable=False)
