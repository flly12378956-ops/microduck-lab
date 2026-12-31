"""Synthetic environment only. Positive floor echoes and separate pencil rays.

The range observers receive only time and returns. Geometry, masks and poses
stay on this side of the simulation. The virtual scanner is levelled and has
no installation, power, mass or safety claim.
"""

from dataclasses import dataclass

import numpy as np

from sim.sightline import Box, Camera, FOCAL, OFFSET, Scene, transform
from vision import floor_watch as fw
from vision.inertial_view import Alignment
from vision.tag_watch import PREVIEW, Scan, Watch

LAST_WINDOW_MS = 10430  # checked against stride_brake.choice during the replay
SITES = np.asarray([(x, y, fw.PLANE_MM) for x in fw.X for y in fw.Y])
RAYS = (SITES - fw.ORIGIN) / np.asarray(fw.AIM_MM)[:, None]


def horizontal(pose):
    pos, R = transform(pose)
    front = R[:2, 0]
    length = np.linalg.norm(front)
    if length < 0.9:
        raise ValueError("outside the assumed levelled scan domain")
    u, v = front / length
    return np.array([pos[0] * 1000, pos[1] * 1000, 0.0]), np.array(
        [[u, v, 0.0], [-v, u, 0.0], [0.0, 0.0, 1.0]]
    )


def hit(box, origin, rays):
    """Finite AABB, no negative distances and no implicit hit on parallel rays."""
    if box is None:
        return np.full(len(rays), np.inf)
    corners = 1000 * box.points()
    low, high = corners.min(0) - origin, corners.max(0) - origin
    parallel = abs(rays) < 1e-12
    outside = (parallel & ((low > 0) | (high < 0))).any(1)
    divisor = np.where(parallel, 1, rays)
    a, b = low / divisor, high / divisor
    entry = np.maximum(np.where(parallel, -np.inf, np.minimum(a, b)).max(1), 0)
    exit_ = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
    return np.where(outside | (entry > exit_), np.inf, entry)


def echo(captured, pose, box, seed=33122):
    """Simultaneous first returns from a level floor and one opaque box."""
    rng = np.random.default_rng([seed, captured, 71])
    p, axes = horizontal(pose)
    offset, axis = rng.normal(size=(2, 3))
    offset *= fw.MOUNT_ERROR / np.linalg.norm(offset)
    axis /= np.linalg.norm(axis)
    skew = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    angle = np.deg2rad(fw.ANGULAR_ERROR)
    twist = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
    origin = p + (fw.ORIGIN + offset) @ axes
    rays = RAYS @ (twist @ axes)
    floor = -origin[2] / rays[:, 2]
    raw = np.minimum(floor, hit(box, origin, rays))
    # Rounding plus bounded simulated noise is at most 3 mm in total.
    measured = np.rint(raw + rng.uniform(-2.5, 2.5, len(raw)))
    measured[(raw < 40) | (raw > 600)] = 0
    return fw.Echo(captured, tuple(measured.astype(int).tolist()))


def triple(captured, pose, box):
    """Three 80 mm-high rays. A positive backdrop at world x=1200 mm."""
    p, axes = horizontal(pose)
    emitters = np.array([[160, y, 80] for y in (-100, 0, 100)])
    origins = p + emitters @ axes
    rays = np.tile(axes[0], (3, 1))
    if axes[0, 0] < 0.5:
        raise ValueError("backdrop is outside the test lane")
    wall = (1200 - origins[:, 0]) / rays[:, 0]
    raw = np.minimum(wall, hit(box, origins, rays))
    rng = np.random.default_rng([33122, captured, 17])
    values = np.where(raw >= 30, raw + rng.uniform(-10, 10, 3), 0)
    return Scan(captured, tuple((values / 1000).tolist()), 0.020)


@dataclass(frozen=True)
class Case:
    name: str
    block: Box | None = None
    onset: int = -PREVIEW
    delay: int = 20
    drop: str | None = None

    def __post_init__(self):
        if (
            type(self.delay) is not int
            or self.delay not in (10, 20, 30, 40)
            or type(self.onset) is not int
            or self.onset < -PREVIEW
            or self.drop not in (None, "image", "three", "floor", "transparent")
        ):
            raise ValueError("unsupported synthetic sensor schedule")


@dataclass(frozen=True)
class Source(Scene):
    case: Case

    def obstacle(self, ms):
        return self.case.block if ms >= self.case.onset else None


class NearCamera(Camera):
    """Cull only boxes strictly below the entire field before projection."""

    def in_image(self, pose, box):
        pos, R = transform(pose)
        xyz = (box.points() - pos) @ R - OFFSET
        # This half-space test remains valid even if a box straddles the lens.
        if np.all(FOCAL * xyz[:, 2] + (self.h + 1) * 0.5 * xyz[:, 0] < 0):
            return False
        return super().in_image(pose, box)


def _result(watch):
    t = watch.when
    started = t is None or t > PREVIEW
    return dict(
        started=started,
        fault=watch.fault,
        request_ms=(t - PREVIEW if started and t is not None else None),
    )


def observe(case, initial, poses, portrait, *, inertial=None):
    """Pair the ideal lane model with finite beams and an extra veto.

    All histories follow the same unmodified motion until their own
    first veto. Future returns after a veto never enter that observer.
    """
    if not 1 <= len(poses) <= 1400:
        raise ValueError("need a simulated prefix of 1..1400 ticks")
    camera = NearCamera(portrait)
    scene = Source("approach", 33122, case)
    aligned = None
    if inertial is not None:
        readings, channel, bias = inertial
        aligned = Alignment(camera.calibration, OFFSET, bias)
    ideal, raw, three, floor = Watch(12), Watch(12), Watch(12), fw.FloorWatch()
    frames, pending = {}, {}
    timer = None
    for now in range(0, PREVIEW + len(poses) * 10, 10):
        ms = now - PREVIEW
        pose = initial if ms < 0 else poses[ms // 10]
        fault = case.drop if ms >= case.onset else None
        if now % 50 == 0 and fault != "image":
            frames[now + 40] = camera.read(now, camera.expose(pose, scene, ms), 12)
        if now % fw.PERIOD_MS == 0:
            box = None if fault == "transparent" else scene.obstacle(ms)
            a = scene.scan(now, pose, ms) if not ideal.fault else None
            b = None
            if (not three.fault or not raw.fault) and fault != "three":
                b = triple(now, pose, box)
            c = None
            if not three.fault and not floor.fault and fault != "floor":
                c = echo(now, pose, box)
            pending[now + case.delay] = a, b, c
        frame = frames.pop(now, None)
        a, b, c = pending.pop(now, (None, None, None))
        if not raw.fault:
            raw.tick(now, frame, b)
        if aligned is not None and not (ideal.fault and three.fault):
            try:
                if frame is not None:
                    for i in range(aligned.used, (frame.captured - PREVIEW) // 5):
                        ready = channel.ready(i)
                        if ready > ms or i >= len(readings):
                            raise ValueError("unavailable gyro")
                        aligned.push(i, ready, ms, readings[i])
                    frame = aligned.apply(frame, now)
                if now == PREVIEW:
                    aligned.lock()
            except ValueError:
                ideal.deny_alignment(now)
                three.deny_alignment(now)
        if not ideal.fault:
            ideal.tick(now, frame, a)
        if not three.fault:
            three.tick(now, frame, b)
            if not floor.fault:
                floor.tick(now, c)
        if ms == LAST_WINDOW_MS and three.fault is None and floor.fault is None:
            timer = dict(started=True, fault="deadline", request_ms=ms)
        if ideal.fault and three.fault and raw.fault:
            break
    winner = three
    if floor.when is not None and (three.when is None or floor.when < three.when):
        winner = floor
    return dict(
        ideal=_result(ideal),
        three=_result(three),
        joint=_result(winner),
        timed=timer if timer is not None else _result(winner),
        raw=_result(raw),
        inertial=aligned is not None,
        hardware_output=False,
        authorizes_motion=False,
    )
