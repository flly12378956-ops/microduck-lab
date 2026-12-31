"""Short, fixed-head, rectified pinhole bearing replay. No device access.

Angular velocity is body XYZ in degrees per second. Integrate only completed
5 ms intervals strictly before an exposure. No translation estimate, visual
pose solve, world orientation, obstacle map or future packet is used here.
"""

from collections import deque
from dataclasses import replace
from math import atan, isfinite, radians

import cv2
import numpy as np

from vision.tag_watch import Frame, PREVIEW, FRAME_MAX, number


def vector(v):
    a = np.asarray(v, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("finite XYZ triple required")
    return a.copy()


class Alignment:
    """One heading lock for the entire simulated encounter. Errors veto the trial."""

    hardware_output = False

    def __init__(self, calibration, offset_m, bias_dps):
        w, h = calibration["resolution_px"]
        K = np.asarray(calibration["K"], float)
        if (
            any(type(x) is not int or x <= 0 for x in (w, h))
            or K.shape != (3, 3)
            or not np.isfinite(K).all()
            or K[0, 0] <= 0
            or K[1, 1] <= 0
            or K[0, 1] != 0
            or K[1, 0] != 0
            or not np.array_equal(K[2], [0, 0, 1])
            or not np.array_equal(K[:2, 2], [(w - 1) / 2, (h - 1) / 2])
            or np.any(np.asarray(calibration["dist"], float) != 0)
        ):
            raise ValueError("rectified, centered pinhole model required")
        self.fx, self.fy = K[0, 0], K[1, 1]
        self.w, self.h = w, h
        self.offset = vector(offset_m)
        self.bias = vector(bias_dps)
        self.R = np.eye(3)
        self.locked = None
        self.prior = deque(maxlen=3)
        self.used = 0
        self.last = -1
        self.visible = 0
        self.peak_rotation = 0.0

    def push(self, i, ready_ms, now_ms, rate_dps):
        """Clock arguments are relative to start, not to the start of preview."""
        if (
            self.locked is None
            or any(type(n) is not int for n in (i, ready_ms, now_ms))
            or not (
                i == self.used and 0 <= i < 2800 and 5 * i <= ready_ms <= 5 * i + 10
            )
            or not self.visible <= ready_ms <= now_ms
            or now_ms < self.last - PREVIEW
        ):
            raise ValueError("missing, stale or future gyro packet")
        rate = vector(rate_dps) - self.bias
        if np.linalg.norm(rate) > 360:
            raise ValueError("rate outside replay envelope")
        self.R = self.R @ cv2.Rodrigues(rate * radians(0.005))[0]
        angle = np.arccos(np.clip((np.trace(self.R) - 1) * 0.5, -1, 1))
        self.peak_rotation = max(self.peak_rotation, float(angle))
        self.visible = ready_ms
        self.used += 1

    def lock(self):
        if (
            self.locked is not None
            or len(self.prior) != 3
            or self.last >= PREVIEW
            or self.last < PREVIEW - FRAME_MAX
        ):
            raise ValueError("need three received preflight frames")
        bearing = float(np.median(self.prior))
        self.aim = atan(bearing)
        if abs(self.aim) > radians(2):
            raise ValueError("initial bearing outside alignment envelope")
        self.locked = cv2.Rodrigues(np.array([0.0, 0.0, self.aim]))[0]

    def apply(self, frame, now):
        """Use detected center and optical Z at exposure. Retain raw Z and error."""
        if (
            type(frame) is not Frame
            or type(now) is not int
            or type(frame.captured) is not int
            or not self.last < frame.captured <= now
            or now - frame.captured > FRAME_MAX
        ):
            raise ValueError("bad camera timestamp")
        t = frame.captured - PREVIEW
        if t >= 0 and (
            self.locked is None
            or self.used * 5 != t
            or self.visible > now - PREVIEW
            or self.peak_rotation > 0.22
            or t >= 14000
        ):
            raise ValueError("incomplete gyro interval or excessive drift")
        self.last = frame.captured
        if frame.target is None or frame.z is None or frame.error is None:
            return frame
        if (
            not all(number(x) for x in (frame.x, frame.y, frame.z, frame.error))
            or max(abs(frame.x), abs(frame.y)) > 1
            or not 0 < frame.error <= 0.035
            or not 0.35 <= frame.z <= 1.6
        ):
            raise ValueError("invalid image or range")
        rx = (frame.x * self.w * 0.5 + 0.5) / self.fx
        ry = (frame.y * self.h * 0.5 + 0.5) / self.fy
        if t < 0:
            if self.locked is not None or now > PREVIEW or abs(frame.x) > 0.1:
                raise ValueError("invalid preflight center")
            self.prior.append(rx)
            return frame
        # Rotate the optical ray about the body origin including the fixed lever.
        ray = np.array([1.0, -rx, -ry]) * frame.z
        compensated = self.locked @ (self.R @ (ray + self.offset) - self.offset)
        if compensated[0] <= 0 or not np.isfinite(compensated).all():
            raise ValueError("invalid reprojected ray")
        x = float(2 * (-self.fx * compensated[1] / compensated[0] - 0.5) / self.w)
        if not isfinite(x):
            raise ValueError("bad bearing")
        return replace(frame, x=x)
