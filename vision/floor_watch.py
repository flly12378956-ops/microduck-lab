"""Extra veto for a synthetic floor scanner. No motion or hardware interface.

A missing or suspect echo never stands for open space. Each frame is one
simultaneous exposure. Unknown tilt, blind rays or lack of a positive floor
reference invalidate this hypothetical sensor model.
"""

from dataclasses import dataclass
from math import hypot, radians, sin

FRONT_MM = 160
HALF_MM = 100
REACH_MM = 300
WIDTH_MM = 200  # each side of the monitored corridor
ORIGIN = (130, 0, 120)
PLANE_MM = 15
# Retain the original 1,739 returns in order, then add three rows that
# look back under the projection of the nose. No truncated scan is valid.
X = tuple(range(FRONT_MM - 30, FRONT_MM + REACH_MM + 31, 10)) + (100, 110, 120)
Y = range(-WIDTH_MM - 30, WIDTH_MM + 31, 10)
PERIOD_MS = 20
DELAY_MS = 40
LAG_MS = PERIOD_MS + DELAY_MS
RANGE_ERROR = 3  # inclusive, including integer rounding
MOUNT_ERROR = 1  # max norm in mm
ANGULAR_ERROR = 0.25  # degrees between specified and actual ray
CHORD = 2 * sin(radians(ANGULAR_ERROR / 2))

# AIM_MM is the nominal distance to each point 15 mm above a level floor.
# The unit vertical component of a perturbed beam can change by at most CHORD.
DROP = ORIGIN[2] - PLANE_MM
AIM_MM = tuple(hypot(x - ORIGIN[0], y, DROP) for x in X for y in Y)
BANDS = tuple(
    (
        (ORIGIN[2] - MOUNT_ERROR) / (DROP / t + CHORD) - RANGE_ERROR,
        (ORIGIN[2] + MOUNT_ERROR) / (DROP / t - CHORD) + RANGE_ERROR,
    )
    for t in AIM_MM
)


@dataclass(frozen=True)
class Echo:
    captured: int
    ranges_mm: tuple


def check(packet):
    values = packet.ranges_mm
    if type(values) is not tuple or len(values) != len(BANDS):
        return "floor_invalid"
    fault = None
    for r, t, (lo, hi) in zip(values, AIM_MM, BANDS):
        if type(r) is not int or not 0 < r <= 600:
            return "floor_invalid"
        if r - RANGE_ERROR <= t:
            fault = "floor_close"
        elif fault is None and not lo <= r <= hi:
            fault = "floor_mismatch"
    return fault


class FloorWatch:
    """Observe 10 ms receiver ticks, latching the first veto for the entire run."""

    hardware_output = False
    authorizes_motion = False

    def __init__(self):
        self.now = -10
        self.expected = 0
        self.fault = self.when = None

    def _latch(self, why):
        self.fault, self.when = why, self.now
        return why

    def tick(self, now, packet=None):
        if self.fault:
            return self.fault
        if type(now) is not int or now != self.now + 10:
            return self._latch("floor_clock")
        self.now = now
        if packet is None:
            if now >= self.expected + DELAY_MS:
                return self._latch("floor_timeout")
            return None
        if type(packet) is not Echo:
            return self._latch("floor_invalid")
        t = packet.captured
        if type(t) is not int or t != self.expected or not 0 < now - t <= DELAY_MS:
            return self._latch("floor_clock")
        fault = check(packet)
        if fault:
            return self._latch(fault)
        self.expected += PERIOD_MS
        return None
