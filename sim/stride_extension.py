"""M23, a single extra offline return for delayed alerts on the M22 motion.

The returned table remains identical to the unaltered motion up to and
excluding tick 1069. No trigger after 1067 gets credit for a response.
"""

from functools import lru_cache
from sim import stride_relief as old, stride_stops as stops, stride_plans as plans

FORK = 1069
FIRST = 1044
LAST = FORK - 2


@lru_cache(maxsize=1)
def recovery():
    w = old.motion(12)
    a, b, *shape = stops.PARAMS[542]
    shift = FORK - 542 - 3
    y = stops.recenter(w, FORK, (a + shift, b + shift, *shape))
    if plans.first(y, w) != (FORK * 10, FORK * 10):
        raise ValueError("wrong late brake prefix")
    return plans.check(y)


def choice(k):
    n, y = old.choice(k)
    if FIRST <= k <= LAST:
        if n != 12 or y is not None:
            raise RuntimeError("cannot override an earlier available return")
        return 11, recovery()
    return n, y


class M23(old.M21):
    """M21 motion and M22 fit, unmodified gates, one extra late branch."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        recovery()

    def _choice(self, k):
        return choice(k)
