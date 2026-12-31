"""M26 simulation motion. Late corrections leave the trigger deadlines intact."""

from functools import lru_cache
import numpy as np
from sim import plant, stride_extension, stride_plans as plans, stride_trim as old


def _correction(w, n):
    if w is None or n <= 4:
        return w
    out = w.copy()
    if n == 6:
        # Replace an M25 return correction after it leaves the common prefix.
        out[680:682, 8] = stride_extension.choice(566)[1][680:682, 8]
        out[658, 5] += plant.TICK
        out[660, 5] -= plant.TICK
    else:
        out[699, 6] += plant.TICK
        if n >= 10:
            out[884:887, 3] += plant.TICK
    return plans.check(out)


@lru_cache(maxsize=1)
def full():
    return _correction(old.full(), 12)


@lru_cache(maxsize=1)
def _corrections():
    options = []
    for k in (566, 625, 756, 887, 1044):
        n, w = old.choice(k)
        out = _correction(w, n)
        if plans.first(out, full()) != plans.first(w, old.full()):
            raise ValueError("changed a return deadline")
        options.append((n, w, out))
    return tuple(options)


def choice(k):
    n, w = old.choice(k)
    if n <= 4 or w is None:
        return n, w
    for steps, prior, out in _corrections():
        if n == steps and (w is prior or np.array_equal(w, prior)):
            return n, out
    raise RuntimeError("unknown M25 return")


class M26(old.M25):
    """Reuse the same online detection code. Refit on separate motions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.walk = self.selected = full()
        _corrections()

    def _choice(self, k):
        return choice(k)
