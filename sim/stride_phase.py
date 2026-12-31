"""A fixed nine-frame phase adjustment on an offline receiver timer.

The existing feedback rule never receives a transport object. The receiver
observes only consecutive packet numbers and individual receipt timestamps.
"""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from sim import stride_playout as clock

MODES = ("direct", "anchored", "shaped")
FIRST = 245
HALF_STEPS = (1, 2, 2, 3, 3, 3, 2, 2, 1)


def offset(k):
    """Extra delay in half milliseconds. Zero outside the fixed transition."""
    if type(k) is not int or k < 0:
        raise ValueError("expected a nonnegative command number")
    i = k - FIRST
    return HALF_STEPS[i] if 0 <= i < len(HALF_STEPS) else 0


def digest(values):
    return sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


@dataclass(frozen=True)
class Transport:
    """Environment fixture. Delay k is attached to packet k, before buffering."""

    mode: str
    delays_ms: tuple

    def compile(self, count):
        if (
            self.mode not in MODES
            or type(count) is not int
            or not 1400 <= count <= 6116
            or type(self.delays_ms) is not tuple
            or len(self.delays_ms) != count
        ):
            raise ValueError("incomplete transport trace")
        lead = 0 if self.mode == "direct" else clock.LEAD
        receiver = clock.Receiver() if lead else None
        sent = clock.PERIOD * np.arange(count, dtype=np.int64) - lead
        seen = np.empty(count, dtype=np.int64)
        release = np.empty(count, dtype=np.int64)
        for k, delay in enumerate(self.delays_ms):
            if type(delay) is not int or not 0 <= delay <= clock.PERIOD:
                raise ValueError("unbounded packet delay")
            now = int(sent[k]) + delay
            if k and now <= seen[k - 1]:
                raise ValueError("out-of-order packet")
            seen[k] = now
            if receiver is None:
                release[k] = 2 * now
            else:
                due = receiver.receive(k, now)
                extra = offset(k) if self.mode == "shaped" else 0
                release[k] = 2 * due + extra
        if receiver is not None:
            receiver.finish(count)

        # Audit the final queue including the extra half-millisecond waits.
        # Equal timestamps release the previous target before the new enqueue.
        slots = 2 * (sent + lead)
        interval = np.diff(release)
        pending = np.arange(1, count + 1) - np.searchsorted(
            release, 2 * seen, side="right"
        )
        wait = release - 2 * seen
        if (
            (interval <= 0).any()
            or (wait < 0).any()
            or (release < slots).any()
            or (release > slots + 2 * clock.PERIOD).any()
            or int(pending.max()) > clock.DEPTH
        ):
            raise ValueError("invalid playout envelope or overflow")
        order = np.searchsorted(
            release, np.arange(20 * count), side="right"
        ).astype(np.int32)
        info = dict(
            mode=self.mode,
            targets=count,
            lead_ms=lead,
            first_delay_ms=self.delays_ms[0],
            last_release_ms=int(release[-1]) / 2,
            released_before_end=int(order[-1]),
            period_ms=[int(interval.min()) / 2, int(interval.max()) / 2],
            wait_ms=[int(wait.min()) / 2, int(wait.max()) / 2],
            peak_pending=int(pending.max()),
            send_sha=digest(sent),
            receipt_sha=digest(seen),
            release_half_sha=digest(release),
            order_sha=digest(order),
        )
        return order, info
