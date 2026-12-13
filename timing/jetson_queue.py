"""Pure local scheduling model. Metadata only, no I/O and no motor commands.

All times are integer microseconds on ONE trusted Jetson monotonic clock.
Sequence zero is issued 38 ms after origin. No PC wall clock is trusted.
An Issue means permission to model one bus transaction, not motor motion.
"""

from collections import Counter
from dataclasses import dataclass

PERIOD = 10_000
TARGET = 40_000
BUS = 2_000
WATCHDOG = 4_000
LEASE = 80_000
WINDOW = 4


@dataclass(frozen=True)
class Frame:
    session: int
    seq: int
    generated: int


class Executor:
    def __init__(self, session: int, origin: int, count: int):
        if not all(type(x) is int and x >= 0 for x in (session, origin, count)) or not count:
            raise ValueError("invalid schedule")
        self.session, self.origin, self.count = session, origin, count
        self.time = self.beat = origin
        self.next = 0
        self.queue = {}
        self.pending = None
        self.reason = None
        self.stopped_at = None
        self.drops = Counter()
        self.completed = 0
        self.peak_buffer = 0
        self.max_seq = -1
        self.reordered = 0

    @property
    def finished(self):
        return self.completed == self.count

    @property
    def due(self):
        return self.origin + self.next * PERIOD + TARGET - BUS

    def _stop(self, why):
        self.reason = why
        self.stopped_at = self.time
        # Outstanding physical transaction, if any, cannot be revoked by software.
        self.queue.clear()
        return False

    def _advance(self, now):
        if self.reason or self.finished:
            return False
        if type(now) is not int or now < self.time:
            return self._stop("clock_error")
        self.time = now
        if self.pending is not None and now >= self.pending[1] + WATCHDOG:
            return self._stop("bus_timeout")
        if now >= self.beat + LEASE:
            return self._stop("lease_expired")
        if self.next < self.count and now > self.due:
            return self._stop("missed_wakeup")
        return True

    def heartbeat(self, now, session, generated):
        if not self._advance(now):
            return False
        if (
            type(session) is not int
            or session != self.session
            or type(generated) is not int
            or not self.beat < generated <= now
            or now - generated > PERIOD
        ):
            self.drops["heartbeat"] += 1
            return False
        self.beat = generated
        return True

    def receive(self, now, frame):
        if not self._advance(now):
            return False
        if (
            not isinstance(frame, Frame)
            or type(frame.session) is not int
            or type(frame.seq) is not int
            or type(frame.generated) is not int
        ):
            why = "format"
        elif frame.session != self.session:
            why = "session"
        elif not 0 <= frame.seq < self.count:
            why = "range"
        elif frame.generated != self.origin + frame.seq * PERIOD:
            why = "timestamp"
        elif frame.generated > now:
            why = "future"
        elif frame.seq < self.next or now > frame.generated + TARGET - BUS:
            why = "stale"
        elif frame.seq >= self.next + WINDOW:
            why = "window"
        elif frame.seq in self.queue:
            why = "duplicate"
        else:
            self.reordered += int(frame.seq < self.max_seq)
            self.max_seq = max(frame.seq, self.max_seq)
            self.queue[frame.seq] = frame
            self.peak_buffer = max(self.peak_buffer, len(self.queue))
            return True
        self.drops[why] += 1
        return False

    def poll(self, now):
        """Call on each due time and at watchdog checks. Never drains a backlog."""
        if not self._advance(now) or self.next == self.count or self.due != now:
            return None
        if self.pending is not None:
            self._stop("bus_busy")
            return None
        frame = self.queue.pop(self.next, None)
        if frame is None:
            self._stop("missing_slot")
            return None
        self.pending = (self.next, now)
        self.next += 1
        return frame

    def acknowledge(self, now, session, seq):
        """Simulated completion of transaction, not actuator position confirmation."""
        if not self._advance(now):
            return False
        if (
            type(session) is not int
            or session != self.session
            or type(seq) is not int
            or self.pending is None
            or seq != self.pending[0]
        ):
            self.drops["wrong_ack"] += 1
            return False
        if now > self.pending[1] + BUS:
            return self._stop("late_bus")
        self.completed += 1
        self.pending = None
        return True
