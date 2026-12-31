"""Simulation of a periodic receiver. No serial port or physical output.

Commit a target two ticks before its slot. Send it one tick before. A
10 ms reserve remains for the host to send an already decided target.
Neither simulated gyro nor plant labels enter the receiver clock.
"""

from collections import deque
from hashlib import sha256

import numpy as np

from sim import stride_dispatch as dispatch

PERIOD = 10
KINDS = ("direct", "anchored", "common4", "residual1")


def digest(array):
    return sha256(np.asarray(array, dtype="<i8").tobytes()).hexdigest()


class Receiver:
    """Accept one time-stamped arrival at a time. Never revise a past release."""

    def __init__(self, kind):
        if kind not in KINDS[1:]:
            raise ValueError("unrecognized timer")
        self.kind = kind
        self.base = self.previous = self.last_due = None
        self.next = self.peak = 0
        self.pending = deque()
        self.closed = False

    def receive(self, seq, now):
        if self.closed:
            raise ValueError("invalid stream")
        self.closed = True
        if (
            type(seq) is not int
            or self.next != seq
            or type(now) is not int
            or not (seq - 1) * PERIOD <= now <= seq * PERIOD
            or (self.previous is not None and now <= self.previous)
        ):
            raise ValueError("missing, reordered or out of range")
        if seq == 0:
            self.base = now
        expected = self.base + PERIOD * seq
        due = expected + PERIOD
        if self.kind == "common4":
            due = PERIOD * seq + 4
        elif self.kind == "residual1":
            due += max(-1, min(1, now - expected))
        while self.pending and self.pending[0] <= now:
            self.pending.popleft()
        if (
            now >= due
            or (self.last_due is not None and due <= self.last_due)
            or len(self.pending) >= 3
        ):
            raise ValueError("packet missed deadline or overflowed")
        self.pending.append(due)
        self.peak = max(self.peak, len(self.pending))
        self.previous = now
        self.last_due = due
        self.next += 1
        self.closed = False
        return due


def timeline(raw, kind):
    """Physics-side transport only. Reuse the identical per-packet delay series."""
    if (
        kind not in KINDS
        or not isinstance(raw, np.ndarray)
        or raw.ndim != 1
        or raw.dtype.kind not in "iu"
        or not 1 <= len(raw) <= 1400
    ):
        raise ValueError("invalid replay")
    slots = np.arange(len(raw), dtype=np.int64) * PERIOD
    if (
        (raw < slots).any()
        or (raw > slots + PERIOD).any()
        or (raw[1:] <= raw[:-1]).any()
    ):
        raise ValueError("expected ordered arrivals within one tick")
    raw = raw.astype(np.int64)
    lead = 0 if kind == "direct" else PERIOD
    received = raw - lead
    peak = 0
    if not lead:
        due = raw.copy()
    else:
        rx = Receiver(kind)
        due = np.array(
            [rx.receive(i, int(t)) for i, t in enumerate(received)], dtype=np.int64
        )
        peak = rx.peak
    if (due < slots).any() or (due > slots + PERIOD).any():
        raise ValueError("outside simulation window")
    return due, dict(
        kind=kind,
        slots=len(raw),
        lead_ms=lead,
        first_send_ms=-lead,
        min_wait_ms=int(np.min(due - received)),
        max_wait_ms=int(np.max(due - received)),
        peak_pending=peak,
        phase_ms=int(due[0]),
        changed=int(np.count_nonzero(due != raw)),
        last_release_ms=int(due[-1]),
        max_period_error_ms=int(np.max(np.abs(np.diff(due) - PERIOD), initial=0)),
        direct_sha=digest(raw),
        sent_sha=digest(slots - lead),
        received_sha=digest(received),
        released_sha=digest(due),
    )


class Committed(dispatch.Queue):
    """Give physics only a copy of the goal committed two decisions earlier.

    Goals zero and one come from the immutable route before simulation starts.
    Position k+2 is read from the current choice at k, not from a future decision.
    """

    def __init__(self, policy, channel):
        super().__init__(policy, channel)
        self._pending = deque(row.copy() for row in policy.walk[:2])

    def tick(self, k, gyro, nominal):
        prior = self._pending.popleft()
        result = super().tick(k, gyro, nominal)
        if not np.array_equal(prior, result):
            raise ValueError("cannot replace a transmitted goal")
        if k < 1399 and not np.array_equal(
            self._pending[0], self._policy.selected[k + 1]
        ):
            raise ValueError("cannot replace a prepared goal")
        if k < 1398:
            self._pending.append(self._policy.selected[k + 2].copy())
        return prior

    def finish(self):
        super().finish()
        if self._pending:
            raise ValueError("missing command slot")
