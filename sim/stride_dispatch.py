"""Causal, offline decision and timestamped packet delivery for R2.

Policy sees no simulation object. Queue alone emulates transport. It retains
unavailable packets even when the simulator has already generated them.
"""

from collections import deque
import numpy as np

from sim import stride_controller as ctrl
from sim import stride_plans as plans
from sim import stride_routes as routes
from sim.innovation import match_excess

MODES = ("base", "bridge", "pair")


def entry(fit):
    bank = fit.fitted
    k = len(bank.basis) - len(bank.mean)
    # Reconstruct only the 200 ms calibration prefix, at both sample phases.
    return np.unique(bank.basis[k : k + 40].transpose(1, 0, 2) + bank.mean[:40], axis=0)


class Policy(ctrl.Guard):
    """Consume ordered gyro triples. A separate call selects each 100 Hz command."""

    def __init__(self, mode, fit, stats, *, second=None, prefix=None):
        if mode not in MODES or (mode == "pair") != (second is not None):
            raise ValueError("policy and independent fits do not match")
        if (
            type(stats.lag_ticks) is not int
            or stats.lag_ticks not in (1, 2)
            or not -1 <= stats.correlation <= 1
        ):
            raise ValueError("invalid calibration")
        super().__init__("e3", fit, stats.bias, stats.sigma)
        self.mode = mode
        self.prefix = entry(fit) if prefix is None else prefix
        self.early = np.zeros((40, 3))
        self.secondary = None if second is None else second.observer()
        self.rho = (
            0.0
            if mode == "base"
            else min(0.60, max(0.0, stats.correlation)) ** (2 // stats.lag_ticks)
        )
        self.previous = np.zeros(3)
        self.seen = self.issued = 0
        self.ready = -1
        self.max_age = 0
        self.evidence = self.pending = None
        if mode != "base":
            for k, _ in routes.DEADLINES:
                routes.choose("e3", k)

    def ingest(self, i, gyro, ready_ms):
        if (
            type(i) is not int
            or self.seen != i
            or i >= 2800
            or type(ready_ms) is not int
            or not 5 * i <= ready_ms <= 5 * i + 10
            or ready_ms <= self.ready
        ):
            raise ValueError("invalid, missing, late or reordered reading")
        raw = np.asarray(gyro, dtype=float)
        if raw.shape != (3,) or not np.isfinite(raw).all():
            raise ValueError("expected finite gyro triple")
        self.ready = ready_ms
        self.seen += 1
        reading = raw - self.bias
        if i < len(self.early):
            self.early[i] = reading
        estimate = self.predict.step(i, reading)
        other = self.secondary.step(i, reading) if self.secondary is not None else None
        if i % 2 or self.trigger is not None:
            return
        k = i // 2
        estimate = self._combine(k, estimate, other)
        err = reading - estimate
        delta = np.clip(self.previous * self.rho, -0.35, 0.35)
        residual = err - delta
        self.previous = np.clip(err, -0.80, 0.80)
        self.observed[k] = reading
        self.residual[k] = residual
        self.count = self.count + 1 if np.linalg.norm(residual) > ctrl.TRIP else 0
        self.base_count = (
            self.base_count + 1
            if np.linalg.norm(reading - self.fitted.basic[k]) > ctrl.TRIP
            else 0
        )
        if self.base_count >= ctrl.STREAK and self.advisory is None:
            self.advisory = k * 10
        if self.count >= ctrl.STREAK and self.pending is None:
            self.pending = k * 10

    def _combine(self, k, estimate, other):
        if other is not None and 250 <= k < 1019:
            return (estimate + other) * 0.5
        return estimate

    def _choice(self, k):
        return routes.choose("e3", k)

    def _trip(self, k, cause):
        if self.mode == "base":
            super()._trip(k, cause)
            return
        self.trigger = 10 * k
        self.reason = cause
        self.veto = cause == "history"
        self.planned, new = self._choice(k)
        if new is None:
            self.late = True
            return
        self.fork, self.sent = plans.first(new, self.walk)
        if self.fork is None or self.trigger + 20 > self.fork or self.sent is None:
            raise RuntimeError("invalid route timing")
        self.selected = new

    def decide(self, k):
        if (
            type(k) is not int
            or k != self.issued
            or not 0 <= k < 1400
            or self.ready > k * 10
            or not max(0, 2 * k - 1) <= self.seen <= 2 * k + 1
        ):
            raise ValueError("bad decision order or missing gyro")
        self.issued += 1
        if self.seen:
            self.max_age = max(self.max_age, k * 10 - (self.seen - 1) * 5)
        if self.trigger is None:
            cause = "streak" if self.pending is not None else self._gates(k)
            if self.mode != "base" and k == 50 and cause is None:
                excess = match_excess(self.early, self.prefix, self.sigma)
                self.audit.append(
                    dict(at=k, source="early_support", dps=excess, threshold=0.25)
                )
                if excess > 0.25:
                    cause = "opening"
            if cause is not None:
                self.evidence = (
                    self.pending
                    if cause == "streak"
                    else (
                        195
                        if self.audit[-1]["source"] == "early_support"
                        else (k - 1) * 10
                    )
                )
                self._trip(k, cause)
        return self.selected[k].copy()

    def finish(self):
        if self.issued != 1400 or self.seen < 2799:
            raise ValueError("missing last even observation")
        if self.trigger is None and self.pending is not None:
            self.trigger, self.evidence = 14000, self.pending
            self.reason = "streak"
            self.late = True

    def status(self):
        return dict(
            super().status(),
            evidence_ms=self.evidence,
            consumed_samples=self.seen,
            issued=self.issued,
            max_sample_age_ms=self.max_age,
        )


class Queue:
    """Emulated ordered sensor link. Future values are never passed to Policy."""

    def __init__(self, policy, channel):
        self._policy = policy
        self._link = channel
        self._queue = deque()
        self._peak = self._next = 0
        self._closed = False

    def _put(self, i, gyro):
        y = np.asarray(gyro, dtype=float)
        if (
            self._closed
            or i != self._next
            or y.shape != (3,)
            or not np.isfinite(y).all()
            or len(self._queue) >= 3
        ):
            raise ValueError("invalid packet or transport overflow")
        self._queue.append((i, y.copy(), self._link.ready(i)))
        self._peak = max(self._peak, len(self._queue))
        self._next += 1
        # Release every 5 ms, including the sampling instants without decisions.
        while self._queue and self._queue[0][2] <= 5 * i:
            self._policy.ingest(*self._queue.popleft())

    def observe_half(self, k, gyro):
        if type(k) is not int:
            raise ValueError("invalid tick")
        self._put(2 * k + 1, gyro)

    def tick(self, k, gyro, nominal):
        if type(k) is not int:
            raise ValueError("invalid tick")
        self._put(2 * k, gyro)
        return self._policy.decide(k)

    def finish(self):
        """Drain through 14 s for a final audit without emitting any further target."""
        if self._closed or self._next != 2800:
            raise ValueError("missing final sample or already closed")
        while self._queue and self._queue[0][2] <= 14000:
            self._policy.ingest(*self._queue.popleft())
        self._closed = True
        self._policy.finish()

    def status(self):
        return dict(
            self._policy.status(), generated_samples=self._next, queue_depth=self._peak
        )
