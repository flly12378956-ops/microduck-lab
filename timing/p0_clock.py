"""Monotonic, in-memory admission rules. No ports, targets, device IO or callbacks.

The host models two independent clocks of work (planner and publisher) in
one time domain. A release is metadata, never evidence a servo has moved.
"""

from dataclasses import dataclass
from math import isfinite

MS = 1_000_000
TICK = 10 * MS
SAMPLE = 5 * MS


class Latched(ValueError):
    """A new session, never a catch-up batch, is required after a fault."""


def _ns(*values):
    return all(type(v) is int and 0 <= v < 2**63 for v in values)


def _ordered(*values):
    return _ns(*values) and all(a <= b for a, b in zip(values, values[1:]))


@dataclass(frozen=True)
class Sample:
    seq: int
    capture: int | None
    read_done: int
    decoded: int
    published: int
    gyro: tuple
    fifo_interval: tuple | None = None
    domain: str = "monotonic"

    @property
    def lower(self):
        return self.capture if self.capture is not None else self.fifo_interval[0]

    def check(self):
        if self.domain != "monotonic" or not _ns(self.seq):
            raise ValueError("source_clock")
        if self.capture is None:
            if type(self.fifo_interval) is not tuple or len(self.fifo_interval) != 2:
                raise ValueError("unknown_time")
            bounds = self.fifo_interval
        else:
            if self.fifo_interval is not None:
                raise ValueError("ambiguous_time")
            bounds = (self.capture,)
        if not _ordered(*bounds, self.read_done, self.decoded, self.published):
            raise ValueError("source_order")
        if self.published - self.lower > TICK:
            raise ValueError("late_publish")
        if (
            type(self.gyro) is not tuple
            or len(self.gyro) != 3
            or not all(type(v) in (float, int) and isfinite(v) for v in self.gyro)
        ):
            raise ValueError("nonfinite_source")


def fifo(row, *, decoded, published):
    """Read-only S6 FIFO metadata. No time inference from read_done or tick16.

    Timestamps after the read must be provided separately. The interval
    brackets FIFO visibility, not the sensor's unknown physical capture.
    Raw counts aren't calibrated degrees/sec and are never sent to M34.
    """
    try:
        a, b, c, d, e = (
            row[k + "_ns"]
            for k in (
                "prev_query",
                "count_start",
                "count_done",
                "read_start",
                "read_done",
            )
        )
        n, i = row["batch_n"], row["batch_index"]
        if not (
            _ns(n, i) and i < n <= 128 and _ordered(a, b, c, d, e, decoded, published)
        ):
            raise ValueError("fifo_timing")
        s = Sample(
            row["seq"],
            None,
            e,
            decoded,
            published,
            tuple(row[k + "_raw"] for k in ("gx", "gy", "gz")),
            (a, c),
        )
        s.check()
        return s
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete_fifo_evidence") from exc


class _Latch:
    def __init__(self, origin):
        if not _ns(origin):
            raise ValueError("bad origin")
        self.origin = self.last = origin
        self.pending = []
        self.fault = None
        self.peak = 0

    def stop(self, reason):
        self.fault = self.fault or reason or "invalid"
        self.pending.clear()

    def _need(self, ok, reason):
        if not ok or self.fault:
            self.stop(reason)
            raise Latched(self.fault)

    def _advance(self, now):
        self._need(_ordered(self.last, now), "clock_rollback")
        self.last = now


class Visibility(_Latch):
    """One publication per source, once-only consumption at the planning boundary."""

    def __init__(self, origin):
        super().__init__(origin)
        self.source = self.slot = 0
        self.bound = None

    def put(self, s):
        self._need(type(s) is Sample, "bad_packet")
        try:
            s.check()
        except (ValueError, TypeError, OverflowError) as exc:
            self.stop(str(exc))
            raise Latched(self.fault) from exc
        self._advance(s.published)
        self._need(s.seq == self.source, "missing_or_duplicate")
        if s.capture is not None:
            self._need(s.capture == self.origin + s.seq * SAMPLE, "off_grid_source")
        self._need(
            self.bound is None
            or s.lower > self.bound
            or (s.capture is None and self.bound == s.lower),
            "source_clock",
        )
        self._need(len(self.pending) < 4, "overflow")
        self.source += 1
        self.bound = s.lower
        self.pending.append(s)
        self.peak = max(self.peak, len(self.pending))

    def begin(self, k, now):
        self._advance(now)
        self._need(_ns(k) and k == self.slot, "missing_slot")
        start = self.origin + k * TICK
        self._need(start <= now < start + TICK, "missed_plan")
        # Slot zero only primes the immutable initial pose.
        if k:
            self._need(bool(self.pending), "no_fresh_sample")
            self._need(now - self.bound <= TICK, "stale_imu")
        self.slot += 1
        batch = tuple(self.pending)
        self.pending.clear()
        return batch


@dataclass(frozen=True)
class Release:
    slot: int
    prepared_by: int | None
    due: int
    sent: int

    @property
    def late(self):
        return self.sent - self.due


class Host(_Latch):
    """Two-slot host queue. First two poses are immutable before time zero.

    Input is finite planning metadata, not assumed link latency. Commit
    describes start, finish and the actual queue insertion time. A missed
    plan or transmit window inhibits the next release even if precomputed.
    """

    def __init__(self, origin):
        super().__init__(origin)
        self.next_plan = self.next_send = 0
        self.phase = None
        self.pending = [None, None]
        self.peak = 2

    def watch(self, now):
        self._advance(now)
        self._need(now < self.origin + (self.next_plan + 1) * TICK, "planner_timeout")
        self._need(now < self.origin + (self.next_send + 1) * TICK, "publisher_timeout")

    def commit(self, k, start, end, queued):
        self._need(_ns(k) and k == self.next_plan, "missing_plan")
        base = self.origin + k * TICK
        self._need(
            _ordered(base, start, end, queued) and queued < base + TICK, "expired_plan"
        )
        self.watch(queued)
        if k == 0:
            self.phase = queued - base
        self.next_plan += 1
        self.pending.append(k)
        self.peak = max(self.peak, len(self.pending))

    def due(self, k):
        self._need(
            self.phase is not None and _ns(k) and k == self.next_send, "bad_slot"
        )
        return self.origin + k * TICK + self.phase

    def release(self, k, now):
        self.watch(now)
        due = self.due(k)
        self._need(now >= due, "early_send")
        self._need(bool(self.pending), "empty_queue")
        token = self.pending.pop(0)
        self._need(token == (k - 2 if k >= 2 else None), "wrong_target")
        self.next_send += 1
        return Release(k, token, due, now)


class FifoAdapter(_Latch):
    """Validate a synchronous read-only stream of S6 rows plus side timestamps."""

    def __init__(self):
        super().__init__(0)
        self.seq = self.index = 0
        self.batch = None
        self.closed = False

    def record(self, row, *, decoded, published):
        self._need(not self.closed, "closed_fifo")
        try:
            s = fifo(row, decoded=decoded, published=published)
        except ValueError as exc:
            self.stop(str(exc))
            raise Latched(self.fault) from exc
        self._need(s.seq == self.seq and row["batch_index"] == self.index, "fifo_gap")
        batch = tuple(
            row[k]
            for k in (
                "batch_n",
                "prev_query_ns",
                "count_start_ns",
                "count_done_ns",
                "read_start_ns",
                "read_done_ns",
            )
        )
        if not self.index:
            self._need(row["count_start_ns"] >= self.last, "fifo_clock")
            self.batch = batch
        self._need(self.batch == batch, "changed_batch")
        self._advance(decoded)
        self._advance(published)
        self.seq += 1
        self.index = (self.index + 1) % row["batch_n"]
        return s

    def finish(self):
        self._need(not self.closed and self.seq > 0 and not self.index, "short_fifo")
        self.closed = True
        return self.seq


class Pipeline:
    """Offline event replay. Input, planning and publisher faults are sticky together."""

    def __init__(self, origin):
        self.host = Host(origin)
        self.visibility = Visibility(origin)
        self.start = None

    def _fail(self, exc):
        self.visibility.stop(str(exc))
        self.host.stop(str(exc))
        raise exc

    def put(self, s):
        try:
            return self.visibility.put(s)
        except Latched as exc:
            self._fail(exc)

    def plan(self, k, at):
        try:
            self.host.watch(at)
            if self.start is not None:
                raise Latched("unfinished_plan")
            batch = self.visibility.begin(k, at)
            self.start = at
            return batch
        except Latched as exc:
            self._fail(exc)

    def cycle(self, k, end, queued, wake_lag):
        """Publish a previously committed token at the absolute host slot.

        Two streams can run concurrently. Process the observed plan completion
        and publisher wake events in chronological order. No link input.
        """
        try:
            if self.start is None or not _ns(k, end, queued, wake_lag):
                raise Latched("invalid_cycle")
            h = self.host
            if (
                not _ordered(self.start, end, queued)
                or queued >= h.origin + (k + 1) * TICK
            ):
                raise Latched("late_plan")
            if k == 0 or queued <= h.due(k) + wake_lag:
                h.commit(k, self.start, end, queued)
                release = h.release(k, h.due(k) + wake_lag)
            else:
                release = h.release(k, h.due(k) + wake_lag)
                h.commit(k, self.start, end, queued)
            self.start = None
            return release
        except Latched as exc:
            self._fail(exc)
