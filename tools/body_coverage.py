"""Independent static coverage check, not a motion or recognition interface."""

import json
import numpy as np

from sim import floor_probe
from sim.body_sensor import Sensor
from sim.sightline import Box
from vision.body_ranges import JointWatch, analyze, directions
from vision.floor_watch import CHORD, check


def corner():
    """One opaque, in-lane blind spot even with a perfectly horizontal body."""
    pose = np.array([0, 0, 0.2, 1.0, 0, 0, 0])
    box = Box(0.200, 0.099, 0.015, 0.040, 0.020)
    rays = directions(6)
    slope = (np.abs(rays[:, 1]) + CHORD) / (rays[:, 0] - CHORD)
    sensor = Sensor(6, 0)
    occupied = sensor.sample(0, pose, (box,))
    watch = JointWatch()
    watch.tick(0)
    return dict(
        ray_side_limit_mm=float(1 + 121 * slope.max()),
        front_gap_mm=box.envelope(pose)[0] * 1000,
        unchanged=occupied == sensor.sample(0, pose),
        rigid_veto=analyze(occupied, 6).fault,
        joint_veto=watch.tick(10, floor_probe.echo(0, pose, box, 0), occupied),
    )


def coverage(count=512, *, varied=False, seed=31122026):
    """Match floor_replay.coverage by default. Optionally add height and tilt."""
    if type(count) is not int or count <= 0:
        raise ValueError("expected a positive sample count")
    rng = np.random.default_rng(seed)
    heights = [20, 40, 100]
    old, rigid, same, compatible = [0] * 3, [0] * 3, [0] * 3, [0] * 3
    empty = false_stop = 0
    for j in range(count):
        a = rng.uniform(-0.15, 0.15)
        pose = (0, 0, 0.2, np.cos(a / 2), 0, 0, np.sin(a / 2))
        x, y = rng.uniform([0.160, -0.100], [0.460, 0.100])
        x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
        t = j * 20
        if varied:
            # ZYX Euler convention, with angles in radians.
            roll, pitch = np.deg2rad(rng.uniform(-3, 3, 2))
            cr, cp, cy = np.cos(np.array([roll, pitch, a]) / 2)
            sr, sp, sy = np.sin(np.array([roll, pitch, a]) / 2)
            pose = (
                0, 0, rng.uniform(0.196, 0.204),
                cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            )
        empty += int(check(floor_probe.echo(t, pose, None)) is not None)
        sensor = Sensor(6, (seed if varied else 33122) + j)
        baseline = sensor.sample(t, pose)
        false_stop += int(analyze(baseline, 6).fault is not None)
        # Used only for scoring after the receiver processes each packet.
        origin, rays = sensor.world(pose)
        empty_floor = -origin[2] / rays[:, 2]
        for i, h in enumerate(heights):
            box = Box(x - 0.015, y + 0.015, 0.030, h / 1000)
            old[i] += int(check(floor_probe.echo(t, pose, box)) is None)
            pkt = sensor.sample(t, pose, (box,))
            rigid[i] += int(analyze(pkt, 6).fault is None)
            same[i] += int(pkt == baseline)
            compatible[i] += int(np.all(np.abs(pkt.ranges_mm - empty_floor) < 3))
    return dict(
        per_height=count, heights_mm=heights, floor_misses=old, clear_vetoes=empty,
        rigid_misses=rigid, identical_to_clear=same, rigid_clear_vetoes=false_stop,
        compatible=compatible,
    )


if __name__ == "__main__":
    print(json.dumps(dict(
        corner=corner(), coverage=coverage(), varied=coverage(varied=True, seed=48101799),
    ), sort_keys=True))
