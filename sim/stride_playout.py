"""Offline target playout for the continuous 84-step experiment.

Packets carry a sequence number and one already committed model target. The
receiver schedules the number alone. It cannot inspect a gait, gyro or plant.
All times here are integer milliseconds. No device or serial interface exists.
"""

from collections import deque
from dataclasses import replace
from hashlib import sha256

import numpy as np

from sim import stride_distance as distance

PERIOD = 10
LEAD = 20
DEPTH = 4
KINDS = ("anchored", "common4", "residual1")


class Receiver:
    """Schedule each packet when it arrives, using a periodic local timer.

    anchored starts 20 ms after receipt zero. common4 instead assumes a shared
    epoch and releases at 10*k + 4. residual1 is a sensitivity test that lets
    up to one millisecond of the original arrival variation reach the plant.
    """

    def __init__(self, kind="anchored"):
        if kind not in KINDS:
            raise ValueError("unknown playout mode")
        self.kind = kind
        self._origin = None
        self._last = None
        self._next = 0
        self._deadlines = deque()
        self.peak = 0
        self._invalid = False

    def receive(self, number, now):
        """Issue an irrevocable deadline for this arrived target only."""
        if self._invalid:
            raise ValueError("invalid stream")
        self._invalid = True
        if type(number) is not int or number != self._next or type(now) is not int:
            raise ValueError("expected consecutive integer observations")
        if self._last is not None and now <= self._last:
            raise ValueError("receipts out of order")
        if number == 0:
            self._origin = now

        expected = self._origin + PERIOD * number
        if abs(now - expected) > PERIOD:
            raise ValueError("receipt outside one-period transport envelope")
        due = expected + LEAD
        if self.kind == "common4":
            due = PERIOD * number + 4
        elif self.kind == "residual1":
            due += max(-1, min(1, now - expected))

        # The timer drains its FIFO independently, including equality. Keep
        # the deadlines still pending at the instant this new packet arrives.
        while self._deadlines and self._deadlines[0] <= now:
            self._deadlines.popleft()
        if (
            now >= due
            or (self._deadlines and due <= self._deadlines[-1])
            or len(self._deadlines) >= DEPTH
        ):
            raise ValueError("late, nonmonotone or overflowing playout")
        self._deadlines.append(due)
        self.peak = max(self.peak, len(self._deadlines))
        self._next += 1
        self._last = now
        self._invalid = False
        return due

    def finish(self, count):
        if self._invalid:
            raise ValueError("invalid stream")
        self._invalid = True
        if type(count) is not int or count <= 0 or self._next != count:
            raise ValueError("incomplete target stream")


def _digest(x):
    return sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()


def _order(times):
    return np.searchsorted(2 * times, np.arange(20 * len(times)), side="right")


def timeline(order, kind):
    """Replay the existing transport delays by packet number, with pre-roll.

    Recover the original delivery time of each numbered target from the 0.5 ms
    plant schedule. A final target at exactly the horizon is not yet active.
    The receiver itself gets each current receipt and no schedule.
    """
    if (
        not isinstance(order, np.ndarray)
        or order.ndim != 1
        or order.dtype != np.int32
        or not order.size
        or order.size % 20
        or (np.diff(order) < 0).any()
    ):
        raise ValueError("invalid plant schedule")
    count = order.size // 20
    seq = np.arange(count, dtype=np.int64)
    raw = np.searchsorted(order, 1 + seq, side="left") // 2
    slots = PERIOD * seq
    if (
        (raw < slots).any()
        or (raw > slots + PERIOD).any()
        or not np.array_equal(_order(raw), order)
    ):
        raise ValueError("unrepresentable transport delays")
    sent = slots - LEAD
    receipts = raw - LEAD
    receiver = Receiver(kind)
    due = np.array(
        [receiver.receive(k, int(now)) for k, now in enumerate(receipts)],
        dtype=np.int64,
    )
    receiver.finish(count)
    if (due < slots).any() or (due > slots + PERIOD).any():
        raise ValueError("unsupported plant offsets")
    timing = dict(
        kind=kind,
        target_count=count,
        lead_ms=LEAD,
        phase_ms=int(due[0]),
        last_release_ms=int(due[-1]),
        released_before_end=int(np.searchsorted(due, PERIOD * count)),
        min_wait_ms=int((due - receipts).min()),
        max_wait_ms=int((due - receipts).max()),
        max_period_error_ms=int(abs(np.diff(due) - PERIOD).max(initial=0)),
        peak_pending=receiver.peak,
        changed_targets=int(np.count_nonzero(raw != due)),
        first_send_ms=int(sent[0]),
        send_sha=_digest(sent),
        received_sha=_digest(receipts),
        direct_sha=_digest(raw),
        released_sha=_digest(due),
    )
    return due, timing


def plant_input(job, size, kind):
    """Encode the already scheduled deadlines in the unmodified CPU engine.

    This adapter runs on the simulation side only. Reject any encoding whose
    applied target differs at even one substep. The primary job and the
    original noisy delivery trace remain in the audit record.
    """
    due, timing = timeline(distance.schedule(job, size), kind)
    phase = int(due[0])
    offsets = due - PERIOD * np.arange(size) - phase
    case = dict(job.run.case, delay_ms=phase)
    plant = replace(
        job,
        run=replace(job.run, case=case),
        jitter=int(abs(offsets).max()),
    )
    if not np.array_equal(distance.schedule(plant, size), _order(due)):
        raise ValueError("plant encoding does not reproduce received deadlines")
    return plant, timing


def command_margin(steps, mode, actions):
    """Check the actual float table for edits to already transmitted targets."""
    plan = distance.reference(steps, mode)
    margins = []
    for action in actions:
        tick = action["tick"]
        prior = plan.copy()
        distance.adjust(plan, tick, action["gain"])
        changed = np.flatnonzero((prior != plan).any(axis=1))
        if not changed.size:
            raise ValueError("empty feedback adjustment")
        margin = PERIOD * (int(changed[0]) - tick) - LEAD
        if margin <= 0:
            raise ValueError("feedback would revise a committed target")
        margins.append(margin)
    return min(margins, default=None)
