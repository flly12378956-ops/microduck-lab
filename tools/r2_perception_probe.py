"""Joint blind spots and observation freshness. Synthetic offline scenes only.

An unobserved obstacle and a clear floor can yield identical data. Never use a
negative result here to authorize motion. No device backend or model weights.
"""

from itertools import product
from edge.task_control import TaskController
from edge.decision_replay import TAG, frame

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np

from sim import floor_probe
from sim.body_sensor import Sensor
from sim.sightline import Box, Camera, Scene, FOCAL, OFFSET, transform
from vision.body_ranges import analyze
from vision.floor_watch import check


@dataclass(frozen=True)
class Occupied(Scene):
    box: Box

    def obstacle(self, ms):
        return self.box


def compare_images(pose, box, t):
    """Only for boxes in front of the camera projection plane."""
    clear, full = Scene("approach", 0), Occupied("approach", 0, box)
    result = {}
    for portrait in (False, True):
        camera = Camera(portrait)
        a, b = (camera.expose(pose, scene, t) for scene in (clear, full))
        result[f"{camera.w}x{camera.h}"] = int(np.count_nonzero(a != b))
    return result


def corner():
    pose = np.array([0, 0, 0.2, 1, 0, 0, 0])
    box = Box(0.200, 0.099, 0.015, 0.040, 0.020)
    fan = Sensor(6, 0)
    measurement = fan.sample(0, pose, (box,))
    return dict(
        gap_mm=1000 * box.envelope(pose)[0],
        changed_pixels=compare_images(pose, box, 0),
        same_as_empty_165=measurement == fan.sample(0, pose),
        fan_fault=analyze(measurement, 6).fault,
        floor_fault=check(floor_probe.echo(0, pose, box, 0)),
    )


def poses(seed):
    """Match tools.body_coverage.coverage(varied=True, seed=48101799)."""
    rng = np.random.default_rng(seed)
    for j in range(512):
        a = rng.uniform(-0.15, 0.15)
        x, y = rng.uniform([0.160, -0.100], [0.460, 0.100])
        x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
        roll, pitch = np.deg2rad(rng.uniform(-3, 3, 2))
        cr, cp, cy = np.cos(np.array([roll, pitch, a]) / 2)
        sr, sp, sy = np.sin(np.array([roll, pitch, a]) / 2)
        pose = (
            0,
            0,
            rng.uniform(0.196, 0.204),
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )
        yield j, x, y, pose


def paired(seed=48101799):
    cameras = [Camera(False), Camera(True)]
    counts = {h: Counter() for h in (20, 40, 100)}
    for j, x, y, pose in poses(seed):
        t = 20 * j
        q, R = transform(pose)
        fan = Sensor(6, seed + j)
        empty = fan.sample(t, pose)
        origin, rays = fan.world(pose)
        floor = origin[2] / np.maximum(-rays[:, 2], 1e-15)
        for h, row in counts.items():
            box = Box(x - 0.015, y + 0.015, 0.030, h / 1000)
            sample = fan.sample(t, pose, (box,))
            row["trials"] += 1
            row["no_fan_veto"] += int(analyze(sample, 6).fault is None)
            row["fan_identical"] += int(sample == empty)
            # A linear half-space test on all eight vertices also covers
            # points behind the pinhole. Occlusion and blur are not needed.
            local = (box.points() - q) @ R - OFFSET
            outside = [
                bool(np.all(-FOCAL * local[:, 2] > (c.h - c.c[1]) * local[:, 0]))
                for c in cameras
            ]
            gap, lo, hi = box.envelope(pose)
            row["below_landscape"] += int(outside[0])
            row["below_portrait"] += int(outside[1])
            row["positive_gap"] += int(gap > 0)
            row["positive_gap_inside_width"] += int(
                gap > 0 and lo >= -0.1 and hi <= 0.1
            )
            direct = bool(np.all(local[:, 0] > 1e-6))
            inside = bool(gap > 0 and lo >= -0.1 and hi <= 0.1)
            row["inside_in_front_of_camera"] += int(inside and direct)
            if sample == empty and all(outside):
                row["blind_combined"] += 1
                if gap > 0:
                    row["blind_positive_gap"] += 1
                    row["blind_inside_width"] += int(inside)
                    unobstructed = bool(
                        np.all(floor_probe.hit(box, origin, rays) >= floor)
                    )
                    row["blind_inside_no_ray_hit"] += int(inside and unobstructed)
                    if direct:
                        if any(compare_images(pose, box, t).values()):
                            raise ValueError(
                                "projection and pixel measurements disagree"
                            )
                        row["positive_blind_pixel_verified"] += 1
                        row["inside_blind_pixel_verified_no_ray_hit"] += int(
                            inside and unobstructed
                        )
    return counts


# 25 ms frames, two follow-ups after independent synthetic confirmations.
# The observation times in this sweep are strictly monotone and never skipped.
def observe(camera, clear, variable=False):
    ctl = TaskController(allow_bursts=True).start("approach_tag", TAG)
    tickets = []
    confirmations = []
    in_motion = False
    evidence = []
    for ms in range(1000, 9501, 25):
        if variable and confirmations:
            # Delay changes at different times on each stream. Both stamps remain monotone.
            elapsed = ms - confirmations[-1]
            camera = max(0, camera - (3 if elapsed % 50 else 0))
            clear = max(0, clear - (4 if elapsed % 75 else 0))
        source = [ms - camera, ms - clear]
        obs = frame(
            ms / 1000,
            gait_t=(ms - 10) / 1000,
            range_m=round(0.85 - 0.10 * len(confirmations), 2),
        )
        obs.update(t=source[0] / 1000, clear_t=source[1] / 1000)
        if in_motion:
            obs.update(gait_ticket=len(tickets))
            if ms < tickets[-1] + 3025:
                obs.update(gait_state="busy", support="swing")
        elif confirmations:
            evidence.append(min(source) - confirmations[-1])
        result = ctl.tick(ms / 1000, obs)
        if not result["intent_only"] or result["action"] == "stop":
            raise ValueError("unexpected intent at simulated time %d" % ms)
        if result["action"] == "forward4":
            if in_motion or result["ticket"] != len(tickets) + 1:
                raise ValueError("unexpected simulated ticket")
            tickets.append(ms)
            in_motion = True
            if confirmations:
                yield (ms - confirmations[-1], tuple(evidence[-5:]))
            if len(tickets) == 3:
                break
        elif result["reason"] == "burst_complete_reobserve":
            if not in_motion:
                raise ValueError("completion without a synthetic request")
            confirmations.append(ms)
            evidence = []
            in_motion = False
    if len(tickets) != 3 or len(confirmations) != 2 or confirmations[0] != 4125:
        raise ValueError("incomplete synthetic sequence")


def sweep(variable):
    ages = [0, 1, *[x + v for x in range(25, 176, 25) for v in (-1, 0, 1)]]
    stats = dict(followups=0, old_in_five=0, old_in_last_three=0)
    for cam, clear in product(ages, repeat=2):
        for _, window in observe(cam, clear, variable):
            if len(window) != 5:
                raise ValueError("insufficient observation window")
            stats["followups"] += 1
            stats["old_in_five"] += int(min(window) <= 0)
            stats["old_in_last_three"] += int(min(window[-3:]) <= 0)
    return stats


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                corner=corner(),
                by_height_mm=paired(),
                fixed=sweep(False),
                varying=sweep(True),
                authorizes_motion=False,
                hardware_output=False,
                real_motion_data=False,
            ),
            allow_nan=False,
            indent=2,
        )
    )
