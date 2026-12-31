"""Environment side only. Render synthetic pixels and independent lane returns.

No simulator pose or scene labels cross into vision.tag_watch. The camera
origin is a physical lens-front proxy, not a measured entrance pupil.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import cv2
import numpy as np

from vision.marker import DICTIONARY, read_tag
from vision.tag_watch import Frame, Scan

OFFSET = (0.1522, -0.000118791, 0.13077797656)
FOCAL = math.hypot(480, 270) / math.tan(math.radians(48))
SIZE = 0.16
FRONT = 0.16
HALF_WIDTH = 0.10
FAULT_MS = 5300
SCENES = (
    "approach",
    "follow",
    "low_box",
    "crossing",
    "lost",
    "duplicate",
    "substitution",
    "halted_range",
    "frozen_image",
    "camera_only",
    "side_exit",
    "late",
    "blind_corner",
    "near",
    "missed_scan",
)
CORNERS = np.array(list(product((0.0, 1.0), repeat=3)))


def transform(pose):
    q = np.asarray(pose, dtype=float)
    if (
        q.ndim != 1
        or len(q) < 7
        or not np.isfinite(q[:7]).all()
        or abs(q[3:7] @ q[3:7] - 1) > 1e-6
    ):
        raise ValueError("need one finite pose with normalized wxyz")
    w, x, y, z = q[3:7]
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return q[:3], R


@dataclass(frozen=True)
class Box:
    near: float
    left: float
    width: float
    height: float
    depth: float = 0.03

    def points(self):
        return np.array([self.near, self.left - self.width, 0.0]) + CORNERS * np.array(
            [self.depth, self.width, self.height]
        )

    def envelope(self, pose):
        q, R = transform(pose)
        direction = R[:2, 0] / np.linalg.norm(R[:2, 0])
        horizontal = np.column_stack((direction, [-direction[1], direction[0]]))
        xy = (self.points()[:, :2] - q[:2]) @ horizontal
        return (
            float(xy[:, 0].min() - FRONT),
            float(xy[:, 1].min()),
            float(xy[:, 1].max()),
        )


@dataclass(frozen=True)
class Scene:
    name: str
    seed: int

    def __post_init__(self):
        if self.name not in SCENES or type(self.seed) is not int or self.seed < 0:
            raise ValueError("unsupported synthetic scene or seed")

    @property
    def target(self):
        return 7 if self.name == "follow" else 12

    def tag(self, ms):
        t = max(0, ms) / 1000.0
        x, y = 1.14, 0.0
        if self.name == "follow":
            x += 0.012 * t
            y = 0.008 * math.sin(t)
        elif self.name == "side_exit" and ms >= FAULT_MS:
            y = 0.22
        elif self.name == "near":
            x -= 0.04 * t
        return np.array([x, y, 0.33])

    def obstacle(self, ms):
        if self.name == "low_box":
            return Box(0.30, 0.065, 0.13, 0.1)
        if self.name == "crossing" and FAULT_MS <= ms < 6400:
            return Box(0.425, 0.07, 0.14, 0.10)
        if self.name == "late" and 10600 <= ms < 11900:
            return Box(0.55, 0.055, 0.11, 0.10)
        if self.name == "blind_corner" and FAULT_MS <= ms < 6700:
            return Box(0.435, -0.066, 0.055, 0.10)
        return None

    def clearance(self, pose, ms):
        box = self.obstacle(ms)
        if box is None:
            return None
        x, lo, hi = box.envelope(pose)
        return x if lo <= HALF_WIDTH and hi >= -HALF_WIDTH else None

    def scan(self, captured, pose, ms):
        # Three independent idealized rectangular lanes relative to the
        # moving body. Noise bounded by 10 mm, declared uncertainty 20 mm.
        if (
            self.name == "camera_only"
            or (self.name == "halted_range" and ms >= FAULT_MS)
            or (self.name == "missed_scan" and FAULT_MS <= ms < FAULT_MS + 40)
        ):
            return None
        values = [2.0, 2.0, 2.0]
        box = self.obstacle(ms)
        if box is not None:
            x, lo, hi = box.envelope(pose)
            for k, (a, b) in enumerate(((-0.16, -0.05), (-0.05, 0.05), (0.05, 0.16))):
                if lo <= b and hi >= a:
                    values[k] = max(0.001, x)
        rand = np.random.default_rng([self.seed, captured, 17])
        readings = tuple(float(v + rand.uniform(-0.010, 0.010)) for v in values)
        return Scan(captured, readings, 0.020)


@lru_cache(maxsize=4)
def tile(tag):
    return cv2.aruco.generateImageMarker(DICTIONARY, tag, 240)


class Camera:
    def __init__(self, portrait):
        if type(portrait) is not bool:
            raise ValueError("expected portrait flag")
        self.w, self.h = (540, 960) if portrait else (960, 540)
        self.c = np.array([self.w - 1, self.h - 1]) / 2
        self.calibration = dict(
            resolution_px=[self.w, self.h],
            K=[
                [FOCAL, 0.0, float(self.c[0])],
                [0.0, FOCAL, float(self.c[1])],
                [0.0, 0.0, 1.0],
            ],
            dist=[0.0] * 5,
            tag_black_width_m=SIZE,
            validated_z_interval_m=[0.35, 1.6],
            validated_error_m=0.035,
        )

    def project(self, pose, pts):
        q, R = transform(pose)
        data = np.asarray(pts, dtype=float)
        if data.ndim != 2 or data.shape[1] != 3 or not np.isfinite(data).all():
            raise ValueError("expected finite 3-D points")
        local = (data - q) @ R - OFFSET
        z = local[:, 0]
        if (z <= 1e-6).any():
            raise ValueError("projection behind camera")
        return np.column_stack((self.c - FOCAL * local[:, 1:] / z[:, None], z))

    def _hull(self, pose, box):
        xy = self.project(pose, box.points())[:, :2]
        return cv2.convexHull(xy.astype(np.float32))

    def in_image(self, pose, box):
        corners = np.array(
            [[0.0, 0.0], [self.w, 0.0], [self.w, self.h], [0.0, self.h]],
            dtype=np.float32,
        )
        return cv2.intersectConvexConvex(self._hull(pose, box), corners)[0] > 0

    def _paint(self, canvas, pose, center, tag):
        d = SIZE / 2
        xyz = center + np.array([[0, d, d], [0, -d, d], [0, -d, -d], [0, d, -d]])
        dst = self.project(pose, xyz)[:, :2]
        a, b = np.maximum(np.floor(dst.min(0) - 2).astype(int), 0)
        c, e = np.minimum(np.ceil(dst.max(0) + 3).astype(int), [self.w, self.h])
        if a >= c or b >= e:
            return
        source = np.array(
            [[-0.5, -0.5], [239.5, -0.5], [239.5, 239.5], [-0.5, 239.5]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(source, (dst - [a, b]).astype(np.float32))
        patch = cv2.warpPerspective(
            tile(tag), matrix, (int(c - a), int(e - b)), borderValue=255
        )
        canvas[b:e, a:c] = np.minimum(canvas[b:e, a:c], patch)

    def expose(self, pose, scene, ms):
        image = np.full((self.h, self.w), 246, dtype=np.uint8)
        tag = scene.target
        now = ms >= FAULT_MS
        center = scene.tag(ms)
        if now and scene.name == "substitution":
            tag = 19
        if now and scene.name == "duplicate":
            for y in (-0.155, 0.155):
                self._paint(image, pose, center + [0.0, y, 0.0], tag)
        elif not (now and scene.name == "lost"):
            self._paint(image, pose, center, tag)
        box = scene.obstacle(ms)
        if box is not None and self.in_image(pose, box):
            cv2.fillConvexPoly(
                image, np.rint(self._hull(pose, box)).astype(np.int32), 124
            )
        sigma = 0.48 + 0.04 * ((scene.seed + ms // 50) % 7)
        return cv2.GaussianBlur(image, (5, 5), sigma)

    def read(self, captured, image, target):
        v = read_tag(image, target, self.calibration, include_y=True)
        if v is None:
            return Frame(captured, None, None, None, None)
        return Frame(
            captured, v["target_id"], v["x"], v["range_m"], v["range_error_m"], v["y"]
        )
