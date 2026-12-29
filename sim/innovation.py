"""Offline phase-specific prediction from a gyro stream.

Fit on *separate* synthetic motions, with no deployment-time case labels. The
observation at time t is appended only after the prediction at t is complete.
"""

import numpy as np


def fit(curves, *, window, ridge, device="cpu"):
    """Ridge regression on strictly preceding, mean-centered gyro triples."""
    a = np.asarray(curves, dtype=np.float64)
    if (
        a.ndim != 3
        or a.shape[-1] != 3
        or len(a) < 2
        or type(window) is not int
        or not 1 <= window < a.shape[1]
        or not np.isfinite(a).all()
        or not np.isfinite(ridge)
        or ridge <= 0
        or device not in ("cpu", "cuda")
    ):
        raise ValueError("bad calibration parameters")
    mean = a.mean(axis=0)
    n, steps, _ = a.shape
    weights = np.zeros((steps, window * 3, 3), dtype=np.float64)
    centered = a - mean
    # Bounded batches make the optional fp64 GPU solver usable on a laptop.
    # Left padding encodes absent observations; no end-of-record wraparound.
    padded = np.pad(centered, ((0, 0), (window, 0), (0, 0)))
    x = np.lib.stride_tricks.sliding_window_view(padded, window, axis=1)
    x = x.transpose(1, 0, 3, 2)[:steps]
    for i in range(1, steps, 24):
        j = min(i + 24, steps)
        p = np.ascontiguousarray(x[i:j].reshape(j - i, n, -1))
        y = np.ascontiguousarray(centered[:, i:j].transpose(1, 0, 2))
        if device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable. Select CPU explicitly.")
            with torch.inference_mode():
                data = torch.from_numpy(p).to(device)
                rhs = torch.from_numpy(y).to(device)
                tr = data.transpose(1, 2)
                matrix = tr @ data
                matrix.diagonal(dim1=1, dim2=2).add_(n * ridge**2)
                weights[i:j] = torch.linalg.solve(matrix, tr @ rhs).cpu().numpy()
        else:
            tr = p.transpose(0, 2, 1)
            matrix = tr @ p
            d = np.arange(matrix.shape[-1])
            matrix[:, d, d] += n * ridge**2
            weights[i:j] = np.linalg.solve(matrix, tr @ y)
    if not np.isfinite(weights).all():
        raise ValueError("invalid fit")
    return mean, weights


class Innovation:
    """Predict only from elapsed time and observations through the previous tick."""

    def __init__(self, mean, weights):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        if (
            self.mean.ndim != 2
            or self.mean.shape[1] != 3
            or self.weights.ndim != 3
            or self.weights.shape[0] != len(self.mean)
            or self.weights.shape[2] != 3
            or self.weights.shape[1] % 3
            or not 0 < self.weights.shape[1] // 3 < len(self.mean)
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError("invalid coefficient bank")
        self.history = np.zeros((self.weights.shape[1] // 3, 3))
        self.index = 0

    def step(self, sample, value):
        y = np.asarray(value, dtype=np.float64)
        if (
            type(sample) is not int
            or sample != self.index
            or sample >= len(self.mean)
            or y.shape != (3,)
            or not np.isfinite(y).all()
        ):
            raise ValueError("invalid or nonsequential gyro sample")
        predicted = self.mean[sample] + self.history.ravel() @ self.weights[sample]
        self.history[:-1] = self.history[1:]
        self.history[-1] = y - self.mean[sample]
        self.index += 1
        return predicted


def match_excess(observed, bank, sigma):
    """Mismatch to the closest fixed calibration over an already observed interval."""
    x = np.asarray(observed, dtype=np.float64)
    b = np.asarray(bank, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or len(x) == 0
        or b.ndim != 3
        or b.shape[1:] != x.shape
        or len(b) == 0
        or not np.isfinite(sigma)
        or sigma < 0
        or not np.isfinite(x).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("invalid double support observation")
    error = float(np.mean((b - x) ** 2, axis=(1, 2)).min())
    return float(np.sqrt(max(0.0, error - min(0.4, sigma) ** 2)))
