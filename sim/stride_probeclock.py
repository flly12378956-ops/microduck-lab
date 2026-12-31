"""Offline clock selection from 100 pre-roll heartbeat receipt timestamps.

These are inert probes, sent before even the first preloaded target. The gate
cannot inspect command timing after arming, environment labels or plant data.
"""

COUNT = 100


class ProbeClock:
    """Make one irrevocable choice using only ordered, observed probe packets."""

    def __init__(self):
        self._next = -COUNT
        self._stamp = None
        self._gap = None
        self._uneven = None
        self._closed = False

    def observe(self, number, stamp):
        if self._closed:
            raise ValueError("closed probe clock")
        self._closed = True
        if (
            type(number) is not int
            or number != self._next
            or number >= 0
            or type(stamp) is not int
            or self._stamp is not None and stamp <= self._stamp
        ):
            raise ValueError("out-of-sequence or nonmonotonic probe")
        if self._stamp is not None:
            gap = stamp - self._stamp
            if self._gap is None:
                self._gap = gap
            elif self._uneven is None and gap != self._gap:
                self._uneven = number
        self._stamp = stamp
        self._next += 1
        self._closed = False

    def lock(self):
        if self._closed:
            raise ValueError("closed probe clock")
        self._closed = True
        if self._next:
            raise ValueError("insufficient probes")
        return "anchored" if self._uneven is None else "shaped", self._uneven
