"""Offline IMU-only selector for the fixed S1 and extended E3 motion profiles.

One fresh, bias-corrected triaxial gyro sample every 5 ms. A command is
selected only on even sensor ticks. All decisions are irreversible within a
trial. There is no bus, no enable pin and no connection to a physical robot.
"""

from dataclasses import dataclass
import numpy as np

from sim import phase_kernel as kernel
from sim import stride_plans as plans
from sim import stride_stops as stops
from sim.innovation import match_excess

WINDOW = 80
RIDGE = 0.30
QUADRATIC = 0.60
STREAK = 5
TRIP = 1.2


@dataclass(frozen=True)
class Library:
    fitted: kernel.Predictor
    basic: np.ndarray
    opening: np.ndarray


def library(curves, *, window=WINDOW, ridge=RIDGE, quadratic=QUADRATIC, device="cpu"):
    a = np.asarray(curves)
    if a.ndim != 3 or a.shape[1:] != (2800, 3):
        raise ValueError(
            "expected independent 14 s stationary-aligned calibration motions"
        )
    predictor = kernel.train(
        a, window=window, ridge=ridge, quadratic=quadratic, device=device
    )
    flat = a[0, ::2].copy()
    # Keep only distinct pre-walk histories. No dynamic branch label is retained.
    opening = np.unique(a[:, :500:2], axis=0)
    flat.flags.writeable = opening.flags.writeable = False
    return Library(predictor, flat, opening)


def _excess(r, sigma):
    return float(np.sqrt(max(0.0, np.mean(r * r) - min(float(sigma), 0.4) ** 2)))


class Guard:
    def __init__(self, profile, fitted, bias, sigma):
        if profile not in stops.FORKS:
            raise ValueError("unknown policy")
        self.profile = profile
        self.fitted = fitted
        self.predict = fitted.fitted.observer()
        self.bias = np.array(bias, dtype=np.float64)
        if (
            self.bias.shape != (3,)
            or not np.isfinite(self.bias).all()
            or not np.isfinite(sigma)
            or sigma < 0
        ):
            raise ValueError("invalid stationary calibration")
        self.sigma = float(sigma)
        self.walk = plans.reference(profile)
        self.selected = self.walk
        self.planned = 4 if profile == "s1" else 12
        self.observed = np.zeros((1400, 3))
        self.residual = np.zeros((1400, 3))
        self.base_count = self.count = 0
        self.trigger = self.advisory = self.fork = self.sent = None
        self.reason = None
        self.audit = []
        self.late = False
        self.veto = False
        self.recovery = False
        # Resolve motion profiles up front, outside the decision path.
        for slot, _ in stops.FORKS[profile]:
            stops.choose(profile, slot - 2)

    def observe_half(self, sample, gyro):
        if type(sample) is not int or sample < 0:
            raise ValueError("invalid half tick")
        y = np.asarray(gyro, dtype=np.float64)
        if y.shape != (3,):
            raise ValueError("expected gyro triple")
        self.predict.step(2 * sample + 1, y - self.bias)

    def _gates(self, k):
        # All non-streak checks end BEFORE the current triaxial sample.
        if k in (50, 250):
            start = 0 if k == 50 else 170
            x = match_excess(
                self.observed[start:k], self.fitted.opening[:, start:k], self.sigma
            )
            self.audit.append(dict(at=k, source="support", dps=x, threshold=0.25))
            if x > 0.25:
                return "opening"
        if self.advisory is not None and self.advisory < 10 * k:
            tests = []
            if k in (433, 521):
                tests = [(80, 0.25)]
            elif k == 540:
                # The historical 80-tick test plus a second, shorter check
                # against the same threshold for a fresh contact disturbance.
                tests = [(80, 0.40), (40, 0.40)]
            elif self.profile != "s1" and k in (493, 624, 755, 886):
                tests = [(80, 0.40)]
            for width, limit in tests:
                x = _excess(self.residual[k - width : k], self.sigma)
                self.audit.append(
                    dict(at=k, source=f"prior_{width}", dps=x, threshold=limit)
                )
                if x > limit:
                    return "history"
        return None

    def _trip(self, k, cause):
        self.trigger = 10 * k
        self.reason = cause
        self.veto = cause == "history"
        self.planned, new = stops.choose(self.profile, k)
        if new is None:
            self.late = True
            return
        self.fork, self.sent = plans.first(new, self.walk)
        if self.fork is None or self.trigger + 20 > self.fork or self.sent is None:
            raise RuntimeError("invalid notice or transition")
        self.selected = new
        self.recovery = self.planned == 3 and k > 521

    def tick(self, sample, gyro, nominal):
        if type(sample) is not int or sample < 0:
            raise ValueError("invalid tick")
        value = np.asarray(gyro, dtype=np.float64)
        if value.shape != (3,):
            raise ValueError("expected gyro triple")
        reading = value - self.bias
        estimate = self.predict.step(2 * sample, reading)
        if self.trigger is None:
            residual = reading - estimate
            self.count = self.count + 1 if np.linalg.norm(residual) > TRIP else 0
            self.base_count = (
                self.base_count + 1
                if np.linalg.norm(reading - self.fitted.basic[sample]) > TRIP
                else 0
            )
            cause = "streak" if self.count >= STREAK else self._gates(sample)
            self.observed[sample] = reading
            self.residual[sample] = residual
            if self.base_count >= STREAK and self.advisory is None:
                self.advisory = sample * 10
            if cause is not None:
                self._trip(sample, cause)
        return self.selected[sample].copy()

    def status(self):
        return dict(
            planned_steps=self.planned,
            trigger_ms=self.trigger,
            baseline_first_ms=self.advisory,
            switched=self.fork is not None,
            fork_ms=self.fork,
            tick_fork_ms=self.sent,
            too_late=self.late,
            reason=self.reason,
            late_recovery=self.recovery,
            missed_earlier_window=self.recovery,
            used_veto=self.veto,
            history_checks=self.audit.copy(),
        )
