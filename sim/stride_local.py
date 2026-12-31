"""S42. Offline 200 Hz gyro history, separate calibration and no plant handle.

Use an exponentially weighted distance to earlier calibration windows. Each
estimate is made before consuming its target sample. A second independent
check can request an early return on a longitudinal extrapolation.
"""

from dataclasses import dataclass
import numpy as np
from sim import stride_assist as assist

FORWARD_N = 864
FORWARD_LIMIT = 1.0
FORGET = 0.60
FLOOR = 0.01


@dataclass(frozen=True)
class Forward:
    center: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray

    def estimate(self, history):
        x = np.asarray(history, dtype=float)
        if x.shape != (FORWARD_N, 3) or not np.isfinite(x).all():
            raise ValueError("need the complete earlier sensor window")
        y = (x.ravel() - self.center) @ self.weights + self.intercept
        if not np.isfinite(y).all():
            raise ValueError("nonfinite estimate")
        return float(y[0])


def fit_forward(histories, labels):
    """Only calibration labels (millimetres), never test-case parameters."""
    x, y = np.asarray(histories, dtype=float), np.asarray(labels, dtype=float)
    if (
        x.ndim != 3
        or x.shape[1:] != (FORWARD_N, 3)
        or len(x) < 2
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid longitudinal calibration")
    return Forward(*assist.ridge_parameters(x, y[:, None]))


@dataclass(frozen=True)
class Templates:
    curves: np.ndarray
    center: np.ndarray
    norm: np.ndarray

    def observer(self, sigma):
        return History(self, sigma)


def templates(curves):
    a = np.asarray(curves, dtype=float)
    if (
        a.ndim != 3
        or a.shape[1:] != (2800, 3)
        or len(a) < 2
        or not np.isfinite(a).all()
    ):
        raise ValueError("only complete calibration trajectories")
    mean = a.mean(0)
    data = np.ascontiguousarray((a - mean).reshape(len(a), 1400, 6).transpose(1, 0, 2))
    norm = np.einsum("ijk,ijk->ij", data, data)
    if not np.isfinite(norm).all():
        raise ValueError("template overflow")
    for arr in (data, mean, norm):
        arr.flags.writeable = False
    return Templates(data, mean, norm)


class History:
    def __init__(self, bank, sigma):
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("invalid noise")
        self.coeff = -0.5 / (sigma * sigma + FLOOR)
        self.loss = np.zeros(bank.curves.shape[1])
        self.bank = bank
        self.next = 0

    def _check(self, k):
        if type(k) is not int or k != self.next or not 0 <= k < 1400:
            raise ValueError("history not ready or out of order")

    def estimate(self, k):
        self._check(k)
        logits = self.coeff * self.loss
        weights = np.exp(logits - logits.max())
        p = weights @ self.bank.curves[k, :, :3] / weights.sum()
        return self.bank.center[2 * k] + p

    def observe(self, k, pair):
        self._check(k)
        x = np.asarray(pair, dtype=float)
        if x.shape != (2, 3) or not np.isfinite(x).all():
            raise ValueError("expected two ordered gyro samples")
        delta = (x - self.bank.center[2 * k : 2 * k + 2]).ravel()
        # A common squared norm cancels in the normalization.
        self.loss *= FORGET
        self.loss += self.bank.norm[k] - 2 * (self.bank.curves[k] @ delta)
        if not np.isfinite(self.loss).all():
            raise ValueError("invalid distance")
        self.next += 1


class S42(assist.S40):
    """Same guard thresholds and notice as S40. Infer only from arrived gyro."""

    route = "s42"
    forward_limit = FORWARD_LIMIT
    fusion_end = 1019
    companion_weight = 0.75
    local_weight = 0.4

    def __init__(self, fit, stats, *, second, assessor, prior, forward, prefix=None):
        if second is None or assessor is None or forward is None or prior is None:
            raise ValueError("all four fits are required")
        super().__init__(fit, stats, second=second, assessor=assessor, prefix=prefix)
        self.pattern = prior.observer(self.sigma)
        self.incoming = np.empty((2, 3))
        self.forward = forward
        self.prefix_samples = np.empty((FORWARD_N, 3))
        self.longitudinal = None

    def _combine(self, k, estimate, other):
        if 250 <= k < self.fusion_end:
            mixed = estimate + self.companion_weight * (other - estimate)
            return mixed + self.local_weight * (self.pattern.estimate(k) - mixed)
        return estimate

    def ingest(self, i, gyro, ready_ms):
        # Only ingest on a complete, validated packet. The parent calls _combine
        # for even samples before the corresponding pair can affect the weights.
        super().ingest(i, gyro, ready_ms)
        if self.trigger is None and i < 2 * self.fusion_end:
            self.incoming[i % 2] = np.asarray(gyro) - self.bias
            if i < FORWARD_N:
                self.prefix_samples[i] = self.incoming[i % 2]
            if i % 2:
                self.pattern.observe(i // 2, self.incoming)

    def _gates(self, k):
        cause = super()._gates(k)
        if k == 433 and cause is None:
            if self.seen < FORWARD_N:
                raise ValueError("premature estimate")
            self.longitudinal = self.forward.estimate(self.prefix_samples)
            if abs(self.longitudinal) > self.forward_limit:
                return "longitudinal_fit"
        return cause

    def _trip(self, k, cause):
        if cause == "longitudinal_fit":
            self.evidence = (FORWARD_N - 1) * 5
        super()._trip(k, cause)

    def status(self):
        return dict(super().status(), longitudinal_mm=self.longitudinal)


class S43(S42):
    """Keep the veto closer to the calibration span in either direction."""

    route = "s43"
    forward_limit = 0.80
    fusion_end = 1400
    companion_weight = 0.80
    local_weight = 0.30
