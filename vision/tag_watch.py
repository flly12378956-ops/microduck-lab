"""Veto-only observer for one *offline* tagged encounter, no robot interface.

Not the edge task API. An observer can veto an in-memory trial. It cannot
produce a gait ticket, set motor targets or clear a hardware interlock.
"""

from collections import deque
from dataclasses import dataclass
import math

PREVIEW = 300
FRAME_MAX = 120
SCAN_MAX = 100
CLEARANCE_M = 0.30
APPROACH_M = 0.60
START_M = 0.80


@dataclass(frozen=True)
class Frame:
    captured: int
    target: str | None
    x: float | None
    z: float | None
    error: float | None
    y: float | None = None


@dataclass(frozen=True)
class Scan:
    captured: int
    distances: tuple
    error: float


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


class Watch:
    hardware_output = False

    def __init__(self, target, *, closing=False):
        if type(target) is not int or not 0 <= target < 50:
            raise ValueError("expected a 4x4/50 marker id")
        if type(closing) is not bool:
            raise ValueError("explicit closing check required")
        self.closing = closing
        self.initial_floor = None
        self.target = f"tag:{target}"
        self.frames = deque(maxlen=3)
        self.scans = deque(maxlen=3)
        self.now = -10
        self.when = self.fault = None
        self.observing = False

    def _latch(self, reason):
        self.when, self.fault = self.now, reason
        self.observing = False
        return reason

    def _time(self, obj, history, window):
        t = obj.captured
        return (
            type(t) is int
            and 0 <= t <= self.now
            and self.now - t <= window
            and (not history or history[-1].captured < t)
        )

    def _preview(self):
        if len(self.frames) < 3 or len(self.scans) < 3:
            return False
        if any(self.now - h[0].captured > 250 for h in (self.frames, self.scans)):
            return False
        if (
            self.now - self.frames[-1].captured > FRAME_MAX
            or self.now - self.scans[-1].captured > SCAN_MAX
        ):
            return False
        values = [x.z for x in self.frames]
        lower = [x.z - x.error for x in self.frames]
        return (
            min(lower) > START_M
            and max(values) - min(values) <= 0.045
            and max(lower) <= min(x.z + x.error for x in self.frames)
        )

    def deny_alignment(self, now):
        """Consume this tick without accepting a camera frame when fusion fails."""
        if self.fault:
            return self.fault
        if type(now) is not int or now != self.now + 10:
            return self._latch("clock")
        self.now = now
        return self._latch("alignment")

    def tick(self, now, frame=None, scan=None):
        """One 10 ms receiver tick. None means no arrival, never a clear reading."""
        if self.fault:
            return self.fault
        if type(now) is not int or now != self.now + 10:
            return self._latch("clock")
        self.now = now
        # Detect a gap even if a new packet arrives on the first overdue tick.
        if self.observing:
            if now - self.scans[-1].captured > SCAN_MAX:
                return self._latch("scan_stale")
            if now - self.frames[-1].captured > FRAME_MAX:
                return self._latch("frame_stale")
        if scan is not None:
            if type(scan) is not Scan or not self._time(scan, self.scans, SCAN_MAX):
                return self._latch("scan_clock")
            if (
                type(scan.distances) is not tuple
                or len(scan.distances) != 3
                or not all(number(x) and 0 < x <= 5 for x in scan.distances)
                or not number(scan.error)
                or not 0 < scan.error <= 0.035
            ):
                return self._latch("scan_invalid")
            if min(scan.distances) - scan.error <= CLEARANCE_M:
                return self._latch("clearance")
            self.scans.append(scan)
        if frame is not None:
            if type(frame) is not Frame or not self._time(
                frame, self.frames, FRAME_MAX
            ):
                return self._latch("frame_clock")
            if type(frame.target) is not str or frame.target != self.target:
                return self._latch("identity")
            if not number(frame.x) or abs(frame.x) > 0.10:
                return self._latch("off_axis")
            if (
                not number(frame.z)
                or not number(frame.error)
                or not 0 < frame.z <= 5
                or not 0 < frame.error <= 0.035
            ):
                return self._latch("range_unknown")
            if frame.z - frame.error <= APPROACH_M:
                return self._latch("near")
            if self.frames:
                prev = self.frames[-1]
                # Simulated slow scene, reject disjoint depth intervals even
                # allowing 0.35 m/s along the optical axis between exposures.
                allowance = (
                    prev.error
                    + frame.error
                    + 0.00035 * (frame.captured - prev.captured)
                )
                if abs(prev.z - frame.z) > allowance:
                    return self._latch("depth_jump")
            self.frames.append(frame)
            # A contracting optical depth before the first step can be
            # detected without an estimate of the target's true velocity.
            if (
                self.closing
                and self.observing
                and 510 <= now - PREVIEW <= 2500
                and max(f.z + f.error for f in self.frames) < self.initial_floor
            ):
                return self._latch("closing")
        if now == PREVIEW:
            if not self._preview():
                return self._latch("preflight")
            self.observing = True
            self.initial_floor = min(f.z - f.error for f in self.frames)
        return None
