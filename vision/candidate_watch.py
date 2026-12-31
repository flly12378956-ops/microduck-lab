"""One-shot, veto-only observer for anonymous synthetic cutouts.

No scene, simulator, contact signals, estimated world pose, motor commands
or operator identities enter this module. A track name is local to one run.
"""

from collections import deque
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from edge.task_control import TaskController
from vision.floor_watch import FloorWatch
from vision.inertial_view import Alignment
from vision.observe import Session
from vision.tag_watch import (
    APPROACH_M,
    CLEARANCE_M,
    FRAME_MAX,
    PREVIEW,
    SCAN_MAX,
    START_M,
    Frame,
    Scan,
    number,
)

W, H, CELL = 480, 270, 6
DEPTH_ERROR = 0.020
PAIR_MS = 50


@dataclass(frozen=True)
class Raster:
    captured: int
    data: np.ndarray


@dataclass(frozen=True)
class Angular:
    index: int
    ready_ms: int
    rate: tuple


class _Gray:
    """Small image adapter for the regular Session quality check."""

    size = (W, H)

    def __init__(self, img):
        self.gray = img

    def convert(self, mode):
        if mode != "L":
            raise ValueError("mono images only")
        return self

    def resize(self, size):
        return cv2.resize(self.gray, size, interpolation=cv2.INTER_AREA)


def proposals(gray):
    """Segment a high-contrast exercise. The score is a shape heuristic."""
    if (
        not isinstance(gray, np.ndarray)
        or gray.dtype != np.uint8
        or gray.shape != (H, W)
    ):
        raise ValueError("bad mono exposure")
    _, binary = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for outline in contours:
        x, y, w, h = cv2.boundingRect(outline)
        a, b = sorted(cv2.minAreaRect(outline)[1])
        label, score = "unknown", 0.0
        # Count even weak and clipped components. Filtering the second box
        # before association can silently change who holds a track.
        if a >= 12 and x > 0 and y > 0 and x + w < W and y + h < H:
            fill = cv2.contourArea(outline) / (a * b)
            if 0.42 <= fill <= 0.81 and 0.46 <= a / b <= 0.85:
                label, score = "person", 1 - abs(fill - 0.63)
            elif 0.90 <= fill <= 1.05 and 0.72 <= a / b <= 1:
                label, score = "parcel", 1 - abs(1 - fill)
        boxes.append(
            dict(label=label, confidence=float(score), xyxy=[x, y, x + w, y + h])
        )
    return boxes


def sample_depth(grid, x, y):
    """Median of nine registered first returns. Never fill a missed beam."""
    if (
        type(grid) is not np.ndarray
        or grid.shape != (H // CELL, W // CELL)
        or grid.dtype != np.uint16
        or not all(number(k) and abs(k) <= 1 for k in (x, y))
    ):
        raise ValueError("depth_invalid")
    i = int((x + 1) * W / (2 * CELL))
    j = int((y + 1) * H / (2 * CELL))
    r = grid[j - 1 : j + 2, i - 1 : i + 2]
    if r.shape != (3, 3) or r.min() < 350 or r.max() > 1600 or np.ptp(r) > 40:
        raise ValueError("depth_invalid")
    return float(np.median(r)) / 1000


class CandidateWatch:
    """Receive a 100 Hz clock and packets that have already arrived."""

    hardware_output = False
    authorizes_motion = False

    def __init__(self, target, aligned, calibration, offset, bias, *, trend=True):
        self.trend = trend
        if (
            target not in ("person", "parcel")
            or type(aligned) is not bool
            or type(trend) is not bool
        ):
            raise ValueError("unknown exercise")
        self.target, self.aligned = target, aligned
        self.view = Alignment(calibration, offset, bias)
        if (self.view.w, self.view.h) != (W, H):
            raise ValueError("unexpected intrinsics")
        self.session = Session()
        self.static = None
        if target == "person":
            self.static = TaskController().start("frame_person", "person:1")
        self.floor = FloorWatch()
        self.now = -10
        self.started = False
        self.fault = self.when = None
        self.times = {}
        self.frames = deque(maxlen=17)
        self.scans = deque(maxlen=3)
        self.angular = deque()
        self.image = self.depth = self.previous = None
        self.initial_floor = None
        self.paired = self.received_gyro = 0
        self.raw_peak = self.used_peak = 0.0
        self.samples = []

    def _clock(self, key, value, age):
        if not (
            type(value) is int
            and 0 <= value < self.now
            and self.now - value <= age
            and value > self.times.get(key, -1)
        ):
            raise ValueError(key + "_clock")
        self.times[key] = value

    def _scan(self, scan):
        if type(scan) is not Scan:
            raise ValueError("scan_invalid")
        self._clock("scan", scan.captured, SCAN_MAX)
        if (
            type(scan.distances) is not tuple
            or len(scan.distances) != 3
            or not all(number(d) and 0 < d <= 5 for d in scan.distances)
            or not number(scan.error)
            or not 0 < scan.error <= 0.035
        ):
            raise ValueError("scan_invalid")
        if min(scan.distances) - scan.error <= CLEARANCE_M:
            raise ValueError("clearance")
        self.scans.append(scan)

    def _picture(self, packet):
        boxes = proposals(packet.data)
        result = self.session.process(_Gray(packet.data), packet.captured / 1000, boxes)
        if not result["quality_ok"]:
            raise ValueError("low_quality")
        if len(boxes) > 1:
            raise ValueError("ambiguous")
        if not boxes:
            raise ValueError("lost")
        candidate = boxes[0]
        if candidate["label"] != self.target or candidate["confidence"] < 0.70:
            raise ValueError("changed")
        if result["needs_reselect"]:
            raise ValueError("reselect")
        left, top, right, bottom = candidate["xyxy"]
        x, y = (left + right) / W - 1, (top + bottom) / H - 1
        width, height = right - left, bottom - top
        if self.previous:
            px, py, pw, ph = self.previous
            if (
                hypot(x - px, y - py) >= 0.40
                or not 0.70 <= width / pw <= 1.40
                or not 0.70 <= height / ph <= 1.40
            ):
                raise ValueError("association")
        self.previous = (x, y, width, height)
        if self.static is not None:
            selected = result["target"]
            if not selected or selected["target_id"] != "person:1":
                raise ValueError("reselect")
            if self.now <= PREVIEW:
                # Before virtual time zero only. The simulated stand is
                # independently declared stationary. Never fake gait support
                # during a run or turn this framing advice into a gait request.
                now = self.now / 1000
                obs = dict(
                    selected,
                    t=result["t"],
                    imu_t=now,
                    head_t=now,
                    gait_t=now,
                    quality_ok=result["quality_ok"],
                    needs_reselect=result["needs_reselect"],
                    estop=False,
                    fault=False,
                    tilt_deg=0.0,
                    head_yaw_deg=0.0,
                    support="double",
                    gait_state="idle",
                )
                if self.static.tick(now, obs)["action"] != "hold":
                    raise ValueError("static_framing")
        elif self.started and result["inventory"].get("parcel") != 1:
            raise ValueError("inventory")
        return packet.captured, x, y

    def _pair(self):
        t, x, y = self.image
        if self.depth.captured != t:
            raise ValueError("unpaired")
        z = sample_depth(self.depth.data, x, y)
        frame = Frame(t, self.target + ":1", x, z, DEPTH_ERROR, y)
        self.image = self.depth = None
        while self.view.used * 5 < t - PREVIEW:
            if not self.angular:
                raise ValueError("gyro_missing")
            packet = self.angular.popleft()
            self.view.push(
                packet.index, packet.ready_ms, self.now - PREVIEW, packet.rate
            )
        stabilized = self.view.apply(frame, self.now)
        selected = stabilized if self.aligned else frame
        self.samples.append((t - PREVIEW, self.now - PREVIEW, x, selected.x, z))
        self.paired += 1
        self.raw_peak = max(self.raw_peak, abs(x))
        self.used_peak = max(self.used_peak, abs(selected.x))
        if not number(selected.x) or abs(selected.x) > 0.10:
            raise ValueError("off_axis")
        if z - DEPTH_ERROR <= APPROACH_M:
            raise ValueError("near")
        if self.frames:
            prior = self.frames[-1]
            dt = t - prior.captured
            if dt != PAIR_MS:
                raise ValueError("pair_gap")
            if abs(z - prior.z) > 2 * DEPTH_ERROR + 0.00035 * dt:
                raise ValueError("depth_jump")
        self.frames.append(selected)
        if self.started:
            if (
                510 <= self.now - PREVIEW <= 2500
                and max(a.z + a.error for a in list(self.frames)[-3:])
                < self.initial_floor
            ):
                raise ValueError("closing")
            # Extra veto only. This is observed relative optical depth, not
            # target speed estimated from a known camera trajectory.
            if self.trend and self.target == "person" and z - DEPTH_ERROR <= 0.75:
                raise ValueError("follow_margin")
            if self.trend and len(self.frames) == 17:
                change = z - self.frames[0].z
                if change > 0.10 + 2 * DEPTH_ERROR:
                    raise ValueError("receding")
                if -change > 0.06 + 2 * DEPTH_ERROR:
                    raise ValueError("fast_close")

    def _start(self):
        last = list(self.frames)[-3:]
        if (
            len(last) != 3
            or len(self.scans) != 3
            or self.now - self.scans[-1].captured > SCAN_MAX
            or self.now - last[-1].captured > FRAME_MAX
            or max(self.now - last[0].captured, self.now - self.scans[0].captured) > 250
            or self.image is not None
            or self.depth is not None
            or (self.static is not None and not self.static.locked)
        ):
            raise ValueError("preflight")
        z = [f.z for f in last]
        self.initial_floor = min(z) - DEPTH_ERROR
        if self.initial_floor <= START_M or max(z) - min(z) > min(
            0.045, 2 * DEPTH_ERROR
        ):
            raise ValueError("preflight_range")
        self.view.lock()
        self.started = True

    def _receive(self, picture, depth, scan, floor, gyro):
        reason = self.floor.tick(self.now, floor)
        if reason:
            raise ValueError(reason)
        if self.started:
            if self.now - self.scans[-1].captured > SCAN_MAX:
                raise ValueError("scan_stale")
            if self.now - self.frames[-1].captured > FRAME_MAX:
                raise ValueError("frame_stale")
        if scan is not None:
            self._scan(scan)
        if type(gyro) is not tuple:
            raise ValueError("gyro_invalid")
        for g in gyro:
            if (
                type(g) is not Angular
                or type(g.index) is not int
                or g.index != self.received_gyro
                or type(g.ready_ms) is not int
                or not 5 * g.index
                <= g.ready_ms
                <= min(self.now - PREVIEW, 5 * g.index + 10)
                or type(g.rate) is not tuple
                or len(g.rate) != 3
                or not all(number(w) for w in g.rate)
            ):
                raise ValueError("gyro_invalid")
            self.angular.append(g)
            self.received_gyro += 1
        for key, packet in (("image", picture), ("depth", depth)):
            if packet is not None:
                if type(packet) is not Raster:
                    raise ValueError(key + "_invalid")
                self._clock(key, packet.captured, FRAME_MAX)
                if packet.captured % PAIR_MS:
                    raise ValueError(key + "_clock")
        if picture is not None:
            if self.image is not None:
                raise ValueError("depth_missing")
            self.image = self._picture(picture)
        if depth is not None:
            if self.depth is not None:
                raise ValueError("image_missing")
            self.depth = depth
        if self.image is not None and self.depth is not None:
            self._pair()
        if self.now == PREVIEW:
            self._start()

    def tick(self, now, *, picture=None, depth=None, scan=None, floor=None, gyro=()):
        if self.fault is not None:
            return self.fault
        if type(now) is not int or now != self.now + 10:
            self.fault, self.when = "clock", self.now
            return self.fault
        self.now = now
        try:
            self._receive(picture, depth, scan, floor, gyro)
        except ValueError as exc:
            self.fault, self.when = str(exc) or "invalid", now
        return self.fault
