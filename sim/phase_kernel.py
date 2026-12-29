"""Phase-specific gyro predictor for offline comparisons.

The fitted reference comes only from separate calibration simulations. Runtime
takes sequential, bias-corrected readings in degrees per second. No floor,
mass, sensor errors, case number, delay or model state is accepted as input.
"""

from dataclasses import dataclass
import numpy as np

TOLERANCE = 1.0e-7


@dataclass(frozen=True)
class Predictor:
    mean: np.ndarray
    basis: np.ndarray
    weights: np.ndarray
    scale: np.ndarray
    residual: float

    def observer(self):
        return Past(self)


class Past:
    """Predict on each even tick, *then* append the current gyro measurement."""

    def __init__(self, bank):
        self.bank = bank
        self.index = 0
        self.history = np.zeros((len(bank.basis) - len(bank.mean), 3), dtype=np.float64)

    def step(self, i, reading):
        y = np.asarray(reading, dtype=np.float64)
        b = self.bank
        if (
            type(i) is not int
            or i != self.index
            or i >= len(b.mean)
            or y.shape != (3,)
            or not np.isfinite(y).all()
        ):
            raise ValueError("invalid or stale interleaved gyro")
        estimate = None
        if i % 2 == 0:
            k = i // 2
            dots = np.einsum(
                "tnc,tc->n", b.basis[i : i + len(self.history)], self.history
            )
            estimate = b.mean[i] + (dots + b.scale[k] * dots * dots) @ b.weights[k]
            if not np.isfinite(estimate).all():
                raise ValueError("invalid prediction")
        self.history[:-1] = self.history[1:]
        self.history[-1] = y - b.mean[i]
        self.index += 1
        return estimate


def _gpu_solve(x, y, damping, scale):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select CPU explicitly.")
    with torch.inference_mode():
        a = torch.from_numpy(x).to("cuda")
        b = torch.from_numpy(y).to("cuda")
        q = torch.from_numpy(scale[:, None, None]).to("cuda")
        gram = a @ a.transpose(1, 2)
        gram.add_(q * gram.square())
        gram.diagonal(dim1=1, dim2=2).add_(damping)
        lower, info = torch.linalg.cholesky_ex(gram)
        if int(info.abs().max().item()) != 0:
            raise RuntimeError("factorization failed")
        sol = torch.cholesky_solve(b, lower)
        residual = float((gram @ sol - b).abs().max().item())
        return sol.cpu().numpy(), residual


def train(curves, *, window, ridge, quadratic, device="cpu"):
    """Solve (K+n*ridge^2 I)w=y. Verify every batch, including accelerated fits."""
    a = np.asarray(curves, dtype=np.float64)
    if (
        a.ndim != 3
        or a.shape[-1] != 3
        or len(a) < 2
        or a.shape[1] % 2
        or type(window) is not int
        or not 1 <= window < a.shape[1]
        or not np.isfinite(a).all()
        or not np.isfinite(ridge)
        or ridge <= 0
        or not np.isfinite(quadratic)
        or quadratic < 0
        or device not in ("cpu", "cuda")
    ):
        raise ValueError("invalid interleaved calibration")
    n, steps, _ = a.shape
    m = a.mean(axis=0)
    pad = np.zeros((steps + window, n, 3))
    pad[window:] = (a - m).transpose(1, 0, 2)
    coeff = np.zeros((steps // 2, n, 3))
    damping = n * ridge**2
    scale = np.zeros(steps // 2)
    err = 0.0
    # Bound batch memory independently of the number of timesteps.
    block = max(1, min(24, 8_000_000 // (n * n)))
    x = np.lib.stride_tricks.sliding_window_view(pad, window, axis=0)[:-1:2]
    for k in range(0, len(coeff), block):
        j = min(k + block, len(coeff))
        v = np.ascontiguousarray(
            x[k:j].transpose(0, 1, 3, 2).reshape(j - k, n, 3 * window)
        )
        y = np.ascontiguousarray(pad[window + 2 * k : window + 2 * j : 2])
        scale[k:j] = quadratic / np.maximum(10.0, np.sum(v * v, axis=(1, 2)) / n)
        if device == "cuda":
            z, r = _gpu_solve(v, y, damping, scale[k:j])
        else:
            gram = v @ v.transpose(0, 2, 1)
            gram += scale[k:j, None, None] * np.square(gram)
            idx = np.arange(n)
            gram[:, idx, idx] += damping
            z = np.linalg.solve(gram, y)
            r = float(np.max(abs(gram @ z - y)))
        if not np.isfinite(r) or not np.isfinite(z).all() or r > TOLERANCE:
            raise RuntimeError("calibration solve residual exceeds tolerance")
        coeff[k:j] = z
        err = max(err, r)
    for arr in (m, pad, coeff, scale):
        arr.flags.writeable = False
    return Predictor(m, pad, coeff, scale, err)
