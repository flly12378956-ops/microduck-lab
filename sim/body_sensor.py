"""Environment side of the rigid range experiment. No hardware interface."""

import numpy as np

from sim import floor_probe
from sim.sightline import transform
from vision import body_ranges as obs
from vision.floor_watch import ANGULAR_ERROR, MOUNT_ERROR, PERIOD_MS, Echo
from vision.tag_watch import PREVIEW

MODES = ("level1880", "level165", "rigid0", "rigid6")


class Sensor:
    """Pencil beams and positive floor returns on one simultaneous exposure.

    Mount error is shared by all beams and constant through the trial. This
    property is necessary for a planar fit. Independent beam miscalibration,
    motion during a scan, deflection and specular loss are not modelled.
    """

    def __init__(self, pitch_offset, seed, *, level=False):
        if type(level) is not bool or type(seed) is not int or seed < 0:
            raise ValueError("invalid synthetic sensor condition")
        self.level, self.seed = level, seed
        rng = np.random.default_rng([seed, 117])
        off, axis = rng.normal(size=(2, 3))
        off *= MOUNT_ERROR / np.linalg.norm(off)
        axis /= np.linalg.norm(axis)
        x, y, z = axis
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        a = np.deg2rad(ANGULAR_ERROR)
        rot = np.eye(3) + np.sin(a) * skew + (1 - np.cos(a)) * (skew @ skew)
        self.rays = obs.directions(pitch_offset) @ rot.T
        self.point = np.array([100, 0, 120] if level else obs.ORIGIN_MM) + off

    def world(self, pose):
        if self.level:
            p, basis = floor_probe.horizontal(pose)
        else:
            position, rot = transform(pose)
            p, basis = 1000 * position, rot.T
        return p + self.point @ basis, self.rays @ basis

    def sample(self, captured, pose, boxes=()):
        origin, rays = self.world(pose)
        d = origin[2] / np.maximum(-rays[:, 2], 1e-15)
        for box in boxes:
            d = np.minimum(d, floor_probe.hit(box, origin, rays))
        rng = np.random.default_rng([self.seed, captured, 118])
        readings = np.rint(d + rng.uniform(-2.5, 2.5, len(d)))
        readings[(d < 40) | (d > 600)] = 0
        return Echo(captured, tuple(map(int, readings)))


class Stream:
    """The simulation side of one clock. Cache only unoccluded packets."""

    def __init__(self, initial, poses, mode, seed, delay):
        if mode not in MODES or type(delay) is not int or delay not in (10, 20, 30, 40):
            raise ValueError("unknown sensor configuration")
        if poses.shape != (1400, 17):
            raise ValueError("expected a full 100 Hz reference")
        self.mode, self.seed, self.delay = mode, seed, delay
        self.initial, self.poses = initial, poses
        self.sensor = Sensor(6 if mode == "rigid6" else 0, seed, level=mode == "level165")
        self.empty = {}

    def _sample(self, t, box):
        if box is None and t in self.empty:
            return self.empty[t]
        ms = t - PREVIEW
        q = self.initial if ms < 0 else self.poses[ms // 10]
        if self.mode == "level1880":
            pkt = floor_probe.echo(t, q, box, seed=self.seed)
        else:
            pkt = self.sensor.sample(t, q, () if box is None else (box,))
        if box is None:
            self.empty[t] = pkt
        return pkt

    def at(self, now, onset, box, fault):
        """Deliver only the sample due now. Onset is on the post-preview clock."""
        t = now - self.delay
        if t < 0 or t % PERIOD_MS:
            return None
        if t - PREVIEW < onset or fault == "transparent":
            return self._sample(t, None)
        if fault == "drop":
            return None
        pkt = self._sample(t, box)
        if fault is None:
            return pkt
        if fault == "repeat":
            return Echo(t - PERIOD_MS, pkt.ranges_mm)
        if fault == "future":
            return Echo(now + 10, pkt.ranges_mm)
        if fault == "frozen":
            first = PERIOD_MS * ((PREVIEW + onset + PERIOD_MS - 1) // PERIOD_MS)
            return Echo(t, self._sample(first - PERIOD_MS, None).ranges_mm)
        values = list(pkt.ranges_mm)
        if fault == "zero":
            values[0] = 0
        elif fault == "partial":
            values.pop()
        elif fault == "short":
            values[len(values) // 2] -= 70
        else:
            raise ValueError("unknown synthetic fault")
        return Echo(t, tuple(values))
