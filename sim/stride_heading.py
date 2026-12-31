"""Bounded yaw correction from a time-stamped 200 Hz gyro stream. Offline only.

The first estimate integrates the prefix. Each following estimate incorporates
exactly one completed 1.31 s interval. A fitted model sees the shape of that
interval and the two earlier commanded gains, never the true motion or terrain.
"""

from dataclasses import dataclass
from math import atan2, pi
from typing import NamedTuple

import mujoco as mj
import numpy as np


START = 757  # 10 ms targets
CYCLE = 131
WINDOW = 2 * CYCLE
PREFIX = 2 * START - 1
WAIT_MS = 10


def cycles(n):
    if type(n) is not int or n not in range(12, 85, 2):
        raise ValueError("need an even request from 12 through 84")
    return (n - 8) // 2


def features(samples, previous, current):
    z = samples - samples.mean(-2, keepdims=True)
    identity = 6.0 * np.eye(4)
    return np.concatenate(
        (z.reshape(*z.shape[:-2], 3 * WINDOW), identity[previous], identity[current]),
        axis=-1,
    )


@dataclass(frozen=True)
class CycleMean:
    center: np.ndarray
    intercept: np.ndarray
    weights: np.ndarray

    def predict(self, samples, previous, current):
        x = features(samples, previous, current)
        return self.intercept + (x - self.center) @ self.weights


def fit(samples, gains):
    """Fit only to offline simulated sensor readings. Each row is a separate walk."""
    samples, gains = np.asarray(samples), np.asarray(gains)
    if (
        gains.ndim != 2
        or gains.size < 2
        or gains.dtype.kind not in "iu"
        or np.any((gains < 1) | (gains > 3))
        or samples.shape != (*gains.shape, WINDOW, 3)
        or samples.dtype != np.float64
        or not np.isfinite(samples).all()
    ):
        raise ValueError("invalid calibration")
    prev = np.concatenate((np.zeros_like(gains[:, :1]), gains[:, :-1]), axis=1)
    x = features(samples, prev, gains).reshape(gains.size, -1)
    y = samples.mean(2).reshape(gains.size, 3)
    center = x.mean(0)
    intercept = y.mean(0)
    z = x - center
    gram = z.T @ z
    gram[np.diag_indices_from(gram)] += 0.15**2 * len(x)
    weights = np.linalg.solve(gram, z.T @ (y - intercept))
    for array in (weights, center, intercept):
        if not np.isfinite(array).all():
            raise ValueError("invalid fit")
        array.flags.writeable = False
    return CycleMean(center, intercept, weights)


class Adjustment(NamedTuple):
    tick: int
    yaw: float
    gain: int
    bias: tuple


class Heading:
    """Accept only consecutive samples already released by the decision deadline.

    Timing violations invalidate the trial. There is no on-robot fallback here.
    Input is in degrees/s in simulated body coordinates, stationary bias removed.
    """

    def __init__(self, n, model=None):
        self.count = cycles(n)
        self.model = model
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.actions = []
        self._rows = np.empty((WINDOW, 3))
        self._next = 0
        self._ready = -1
        self._err = 0.0
        self._failed = False

    def push(self, stamp_ms, gyro, ready_ms):
        if self._failed:
            raise ValueError("invalid stream")
        self._failed = True
        z = np.asarray(gyro)
        if (
            type(stamp_ms) is not int
            or stamp_ms != self._next * 5
            or type(ready_ms) is not int
            or not stamp_ms <= ready_ms <= stamp_ms + WAIT_MS
            or ready_ms <= self._ready
            or z.shape != (3,)
            or z.dtype.kind not in "fiu"
            or not np.isfinite(z).all()
            or np.any(np.abs(z) > 2000.0)
        ):
            raise ValueError("missing, late or invalid gyro sample")
        self._ready = ready_ms
        self._next += 1
        action = None
        if len(self.actions) < self.count:
            action = self._consume(z)
        self._failed = False
        return action

    def _consume(self, z):
        bias = np.zeros(3)
        if self._next <= PREFIX or self.model is None:
            mj.mju_quatIntegrate(self.q, np.deg2rad(z), 0.005)
            if self._next < PREFIX or (self._next - PREFIX) % WINDOW:
                return None
        else:
            j = (self._next - PREFIX - 1) % WINDOW
            self._rows[j] = z
            if j != WINDOW - 1:
                return None
            prev = self.actions[-2].gain if len(self.actions) > 1 else 0
            predicted = self.model.predict(self._rows, prev, self.actions[-1].gain)
            bias = self._rows.mean(0) - predicted
            if not np.isfinite(bias).all():
                raise ValueError("invalid cycle prediction")
            for vec in np.deg2rad(self._rows - bias):
                mj.mju_quatIntegrate(self.q, vec, 0.005)
        w, x, y, r = self.q
        yaw = atan2(2 * (w * r + x * y), 1 - 2 * (y * y + r * r)) * 180 / pi
        self._err = 0.65 * (yaw - 5.50) + 0.35 * self._err
        gain = max(1, min(3, round(2 + 2 * self._err)))
        tick = START + len(self.actions) * CYCLE
        if tick * 10 != (self._next - 1) * 5 + WAIT_MS:
            raise RuntimeError("phase mismatch")
        action = Adjustment(tick, yaw, gain, tuple(map(float, bias)))
        self.actions.append(action)
        return action
