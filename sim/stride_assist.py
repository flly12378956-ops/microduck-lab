"""Stationary support extrapolation screen and late third-contact return.

Targets, features and limits are offline R2 hypotheses. This does not measure
mass or replace a physical clearance check. After fitting, only gyro history
enters the prediction. No bus or physical output is associated with this module.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sim import stride_dispatch as dispatch, stride_routes as routes
from sim import stride_plans as plans, stride_stops as stops
from sim import stride_controller as ctrl

N = 498
BOUNDS = (60.0, 1.0)


@dataclass(frozen=True)
class Support:
    center: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray

    def estimate(self, history):
        x = np.asarray(history, dtype=float)
        if x.shape != (N, 3) or not np.isfinite(x).all():
            raise ValueError("need the complete prior support interval")
        out = (x.ravel() - self.center) @ self.weights + self.intercept
        if not np.isfinite(out).all():
            raise ValueError("nonfinite support estimate")
        return tuple(map(float, out))


def fit(histories, labels):
    """Ridge fit of two synthetic offsets on a separate calibration grid."""
    a = np.asarray(histories, dtype=float)
    y = np.asarray(labels, dtype=float)
    if (
        a.ndim != 3
        or a.shape[1:] != (N, 3)
        or len(a) < 2
        or y.shape != (len(a), 2)
        or not np.isfinite(a).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("unexpected support calibration")
    return Support(*ridge_parameters(a, y))


def ridge_parameters(a, y):
    """Fit a centered ridge map after validating each task's own input shape."""
    a = a.reshape(len(a), -1)
    mu, offset = a.mean(0), y.mean(0)
    x = a - mu
    gram = x @ x.T
    gram[np.diag_indices(len(a))] += len(a) * ctrl.RIDGE**2
    coef = np.linalg.solve(gram, y - offset)
    if not np.max(np.abs(gram @ coef + offset - y)) < 1.0e-7:
        raise ValueError("fit error")
    w = x.T @ coef
    for item in (mu, offset, w):
        item.flags.writeable = False
    return mu, w, offset


@lru_cache(maxsize=1)
def late():
    w = plans.reference("e3")
    route = plans.check(stops.recenter(w, 541, stops.EARLY))
    if plans.first(route, w) != (5410, 5410):
        raise ValueError("unexpected brake timing")
    return route


def choice(k):
    if type(k) is not int or not 0 <= k < 1400:
        raise ValueError("invalid decision")
    if 522 <= k <= 539:
        return 3, late()
    return routes.choose("e3", k)


class _Supported(dispatch.Policy):
    def __init__(self, mode, fit, stats, *, second, assessor, prefix):
        super().__init__(mode, fit, stats, second=second, prefix=prefix)
        self.assessor = assessor
        self.support = np.zeros((N, 3))
        self.estimated = None

    def ingest(self, i, gyro, ready_ms):
        super().ingest(i, gyro, ready_ms)
        if i < N:
            self.support[i] = np.asarray(gyro) - self.bias

    def evaluate_support(self):
        if self.seen < N:
            raise ValueError("premature support decision")
        return self.assessor.estimate(self.support)

    def _gates(self, k):
        cause = super()._gates(k)
        if k == 250 and cause is None:
            self.estimated = self.evaluate_support()
            if any(abs(a) > b for a, b in zip(self.estimated, BOUNDS, strict=True)):
                return "support_fit"
        return cause

    def _trip(self, k, cause):
        if cause == "support_fit":
            self.evidence = 5 * (N - 1)
        super()._trip(k, cause)

    def status(self):
        return dict(super().status(), support_estimate=self.estimated)


class S40(_Supported):
    """Use a separate calibration and profile for every S40 route."""

    route = "s40"

    def __init__(self, fit, stats, *, second, assessor, prefix=None):
        super().__init__(
            "bridge" if second is None else "pair",
            fit,
            stats,
            second=second,
            assessor=assessor,
            prefix=prefix,
        )
        self.profile = self.route
        self.walk = self.selected = routes.plan(self.profile, 12)
        for k, _ in routes.DEADLINES:
            self._choice(k)

    def _choice(self, k):
        return routes.choose(self.profile, k)


class Monitor(_Supported):
    """Historical E3 comparison only. Includes the rejected late return."""

    def __init__(self, fit, stats, *, second, assessor, prefix=None):
        super().__init__(
            "pair", fit, stats, second=second, assessor=assessor, prefix=prefix
        )
        self.raw_streak = 0
        self.base_estimate = None
        late()

    def _combine(self, k, estimate, other):
        self.base_estimate = estimate
        # Use the original fit at the boundary between launch and the first cycle.
        if 433 <= k < 540:
            return estimate
        return super()._combine(k, estimate, other)

    def ingest(self, i, gyro, ready_ms):
        super().ingest(i, gyro, ready_ms)
        # Keep the uncorrected consecutive check active in the braking window.
        if i % 2 == 0 and self.trigger is None and 2 * 522 <= i <= 2 * 539:
            raw = self.observed[i // 2] - self.base_estimate
            self.raw_streak = (
                self.raw_streak + 1 if np.linalg.norm(raw) > ctrl.TRIP else 0
            )
            if self.raw_streak >= ctrl.STREAK and self.pending is None:
                self.pending = i * 5

    def _choice(self, k):
        self.recovery = 522 <= k <= 539
        return choice(k)
