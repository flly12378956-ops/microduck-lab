"""Synthetic camera, sparse co-registered range image and two near-field sensors.

Geometry and anonymous owner labels belong only to this simulated world. The
observer receives delivered raster values and range/gyro samples, never a
correct bounding box, target position, instance label, event or future date.
"""

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from sim import floor_probe
from sim.sightline import Box, FOCAL, OFFSET, transform
from vision.candidate_watch import Angular, CELL, H, PAIR_MS, Raster, W
from vision.floor_watch import Echo, PERIOD_MS
from vision.tag_watch import PREVIEW, Scan

F = FOCAL / 2
CALIBRATION = dict(
    resolution_px=[W, H],
    K=[[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]],
    dist=[0.0] * 5,
)
CASES = (
    "follow",
    "parcel",
    "stop_go",
    "close_parcel",
    "faster",
    "closing",
    "incoming",
    "brisk",
    "crossing",
    "occlusion",
    "replacement",
    "escape",
    "swap",
    "two_start",
    "low_box",
    "early_box",
    "late_box",
    "inside",
    "image_gap",
    "depth_gap",
    "scan_gap",
    "floor_gap",
    "frozen",
    "wrong_pair",
    "bad_depth",
    "dark",
    "off_center",
    "wait",
    "wrong_start",
    "wrong_parcel",
    "high_box",
    "partial",
    "gyro_gap",
)
PERSON = np.array(
    [
        [-0.19, 0.50],
        [0.19, 0.50],
        [0.19, 0.31],
        [0.50, 0.22],
        [0.50, -0.10],
        [0.34, -0.10],
        [0.31, -0.50],
        [0.085, -0.50],
        [0.0, -0.10],
        [-0.085, -0.50],
        [-0.31, -0.50],
        [-0.34, -0.10],
        [-0.50, -0.10],
        [-0.50, 0.22],
        [-0.19, 0.31],
    ]
)
PARCEL = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0.5, -0.5]])
# A coarse independent ToF raster. Rays through each cell center.
_U, _V = np.meshgrid(
    (np.arange(W // CELL) + 0.5) * CELL, (np.arange(H // CELL) + 0.5) * CELL
)
_RAYS = np.stack((np.ones_like(_U), (W / 2 - _U) / F, (H / 2 - _V) / F), axis=-1)
_BACKGROUND = np.broadcast_to(np.linspace(42, 112, W, dtype=np.uint8), (H, W))


@dataclass(frozen=True)
class Cutout:
    x: float
    y: float
    shape: str
    owner: int

    def box(self):
        w = 0.19 if self.shape == "person" else 0.205
        return Box(self.x, self.y + w / 2, w, 0.50)

    def face(self):
        # A painted silhouette on a narrow upright stand, not a human model.
        yz = PERSON * [0.19, 0.29] if self.shape == "person" else PARCEL * [0.205, 0.18]
        return np.column_stack((np.full(len(yz), self.x), yz + [self.y, 0.335]))


@dataclass(frozen=True)
class Case:
    name: str
    seed: int
    target: str
    onset: int
    start_x: float
    speed: float
    phase: float
    image_ms: int
    depth_ms: int
    scan_ms: int
    floor_ms: int

    def path(self, ms):
        t = np.maximum(0.0, np.asarray(ms) / 1000)
        elapsed = np.maximum(0.0, t - self.onset / 1000)
        x = self.start_x + self.speed * t
        # Separate an initially centered selection from the deliberate bad aim.
        y = 0.005 * np.sin(2 * t + self.phase) * np.minimum(1.0, t)
        if self.name == "off_center":
            y = y - 0.031
        if self.name == "wait":
            x = self.start_x + self.speed * (t - elapsed)
        if self.name == "stop_go":
            x = x - self.speed * np.minimum(elapsed, 2.5)
        if self.name == "faster":
            x = x + 0.21 * elapsed
        if self.name == "closing":
            x = self.start_x - 0.045 * t
        if self.name == "incoming":
            x = x - 0.121 * np.minimum(elapsed, 3.50)
        if self.name == "brisk":
            # Advances slowly, turns back, then waits. The simulator cannot
            # reverse or guarantee standoff against an oncoming subject.
            x = (
                self.start_x
                + self.speed * (t - elapsed)
                - 0.16 * np.minimum(elapsed, 3.25)
            )
        if self.name == "escape":
            y = y + 0.24 * np.minimum(elapsed, 2.0)
        return x, y

    def objects(self, ms):
        x, y = self.path(ms)
        event = ms >= self.onset
        shape = "parcel" if event and self.name == "replacement" else self.target
        owner = 2 if event and self.name in ("swap", "replacement") else 1
        items = [Cutout(float(x), float(y), shape, owner)]
        if self.name == "two_start" or (event and self.name == "crossing"):
            offset = 0.34 - 0.40 * max(0.0, (ms - self.onset) / 1000)
            items.append(Cutout(float(x) + 0.04, max(-0.45, offset), "person", 2))
        return items

    def obstacle(self, ms):
        if ms < self.onset:
            return None
        x = dict(
            low_box=0.410, high_box=0.410, early_box=0.580, late_box=0.580, inside=0.190
        ).get(self.name)
        if x is not None:
            return Box(x, 0.050, 0.100, 0.100 if self.name == "high_box" else 0.040)
        return None


def case(name, seed):
    if name not in CASES or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("unknown synthetic trial")
    rng = np.random.default_rng([seed, 157])
    onset = int(rng.integers(101, 111)) * 50
    onset = dict(
        dark=-PREVIEW,
        two_start=-PREVIEW,
        off_center=-PREVIEW,
        closing=0,
        early_box=10600,
        late_box=10650,
    ).get(name, onset)
    target = "parcel" if name in ("parcel", "close_parcel", "wrong_start") else "person"
    x = dict(
        parcel=1.075,
        close_parcel=0.985,
        closing=1.165,
        incoming=1.160,
        brisk=1.170,
        wait=1.010,
    ).get(name, 1.150)
    speed = 0.012 + rng.uniform(-0.002, 0.002) if target == "person" else 0.0
    return Case(
        name,
        seed,
        target,
        onset,
        x + rng.uniform(-0.004, 0.004),
        speed,
        rng.uniform(-np.pi, np.pi),
        *(int(v) * 10 for v in rng.integers(1, 5, size=4)),
    )


def expose(src, pose, ms):
    """Project silhouettes; generate independent first returns at coarse cell centers."""
    q, R = transform(pose)
    origin = q + R @ OFFSET
    rays = _RAYS @ R.T
    depth = np.full(_U.shape, np.inf)
    img = _BACKGROUND.copy()
    boxes = src.objects(ms)
    gray_rng = np.random.default_rng([src.seed, ms + PREVIEW, 1])
    # All front faces lie in world planes x=constant. Painter order is exact.
    for cutout in sorted(boxes, key=lambda b: -b.x):
        local = (cutout.face() - origin) @ R
        if np.min(local[:, 0]) <= 0:
            raise ValueError("silhouette beyond projection domain")
        xy = [(W - 1) / 2, (H - 1) / 2] - F * local[:, 1:] / local[:, :1]
        poly = np.rint(xy).astype(np.int32)
        cv2.fillPoly(img, [poly], int(gray_rng.integers(209, 236)))
        # The depth grid uses the support plane independently of the outline.
        # It is not a class- or instance-segmented depth channel.
        z = (cutout.x - origin[0]) / rays[:, :, 0]
        y = origin[1] + z * rays[:, :, 1]
        h = origin[2] + z * rays[:, :, 2]
        hit = (
            (np.abs(y - cutout.y) <= cutout.box().width / 2)
            & (h >= 0)
            & (h <= 0.50)
            & (z > 0)
        )
        depth = np.where(hit, np.minimum(depth, z), depth)
    if src.name == "occlusion" and src.onset <= ms < src.onset + 250:
        img[:] = _BACKGROUND
    if src.name == "partial" and src.onset <= ms < src.onset + 250:
        left = int(np.median(np.flatnonzero((img > 160).any(axis=0))))
        img[:, :left] = _BACKGROUND[:, :left]
    if src.name == "dark":
        img //= 8
    # Uniformly textured backdrop. Brightness and blur change by exposure.
    img = cv2.GaussianBlur(img, (3, 3), float(gray_rng.uniform(0.3, 1.1)))
    depth_rng = np.random.default_rng([src.seed, ms + PREVIEW, 2])
    values = np.rint(1000 * depth + depth_rng.uniform(-3, 3, depth.shape))
    grid = np.where(values <= 2200, values, 0).astype(np.uint16)
    if src.name == "bad_depth" and ms >= src.onset:
        grid.fill(0)
    return img, grid


def clearances(src, pose, ms):
    """First returns of all stands and low boxes. No omniscient lane flag."""
    boxes = [o.box() for o in src.objects(ms)]
    obstacle = src.obstacle(ms)
    if obstacle is not None:
        boxes.append(obstacle)
    t = ms + PREVIEW
    scans = [floor_probe.triple(t, pose, b) for b in boxes]
    echoes = [floor_probe.echo(t, pose, b, seed=src.seed) for b in boxes]
    scan = Scan(t, tuple(map(min, zip(*(v.distances for v in scans)))), 0.020)
    floor = Echo(t, tuple(map(min, zip(*(v.ranges_mm for v in echoes)))))
    return scan, floor


def delivered(src, initial, poses, readings, channel):
    """Independent delivery schedules measured on one receiver clock."""
    if readings.shape != (2 * len(poses), 3) or not 1 <= len(poses) <= 1400:
        raise ValueError("bad motion trace")
    queue = defaultdict(dict)
    previous = None
    for now in range(0, PREVIEW + 10 * len(poses), 10):
        t = now - PREVIEW
        pose = initial if t < 0 else poses[t // 10]
        event = t >= src.onset
        if now % PAIR_MS == 0:
            image, grid = expose(src, pose, t)
            if not (event and src.name == "image_gap"):
                if not (event and src.name == "frozen"):
                    previous = Raster(now, image)
                queue[now + src.image_ms]["picture"] = previous
            if not (event and src.name == "depth_gap"):
                stamp = now - 2 * PAIR_MS if event and src.name == "wrong_pair" else now
                queue[now + src.depth_ms]["depth"] = Raster(stamp, grid)
        if now % PERIOD_MS == 0:
            scan, echo = clearances(src, pose, t)
            if not (event and src.name == "scan_gap"):
                queue[now + src.scan_ms]["scan"] = scan
            if not (event and src.name == "floor_gap"):
                queue[now + src.floor_ms]["floor"] = echo
        if t >= 0:
            for i in (t // 5, t // 5 + 1):
                if event and src.name == "gyro_gap" and i == src.onset // 5:
                    continue
                ready = channel.ready(i)
                batch = queue[PREVIEW + ((ready + 9) // 10) * 10]
                p = Angular(i, ready, tuple(map(float, readings[i])))
                batch["gyro"] = batch.get("gyro", ()) + (p,)
        yield now, queue.pop(now, {})
