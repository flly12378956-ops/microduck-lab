"""One offline rollout per process at a time. No physical controller or I/O.

Preserve the original dynamics and scoring. The simulator supplies gyro readings
at 0 and 5 ms of every 10 ms command period. Contact/COM and labels never enter
the policy. Use process isolation: sim.plant globals are scoped to one run.
"""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from unittest.mock import patch
import numpy as np

from sim import footprint, plant, r2_inertia
from sim.stride_cases import noise
from tools import forecast_scenarios as fs
from tools import gait_shape as g
from tools import last_window as h
from tools import landing_check as lc
from tools import step_review

H_SHA = "09ebeadbf0571984b885323f565370d3a226a283595a7ba06021735acb08a1c1"


@lru_cache(maxsize=1)
def h_bank(path):
    """Archive H is fixed, including its original independent reference."""
    if sha256(path.read_bytes()).hexdigest() != H_SHA:
        raise ValueError("unexpected frozen H bank. Check versions and regenerate.")
    a = np.load(path, allow_pickle=False, mmap_mode="r")
    if (
        a.shape != (153, plant.SAMPLES, 3)
        or a.dtype != np.float64
        or not np.isfinite(a).all()
    ):
        raise ValueError("invalid H bank")
    return a


class Telemetry:
    """Collect simulated gyro samples after mj_forward. Return the same force limit."""

    def __init__(self, drive, half_noise, listener):
        if (
            np.shape(half_noise) != (plant.SAMPLES, 3)
            or not np.isfinite(half_noise).all()
        ):
            raise ValueError("invalid interleaved noise")
        self.drive = drive
        self.noise = half_noise
        self.listener = listener
        self.index = 0
        self.seen = 0
        self.half = np.empty_like(half_noise, dtype=np.float64)
        self.saturated = 0
        self.first_sat_ms = None

    def __call__(self, m, d, goal):
        i = self.index
        self.index += 1
        if i % 20 == 10:
            k = i // 20
            self.half[k] = np.rad2deg(d.sensordata[:3]) + self.noise[k]
            self.seen += 1
            if self.listener is not None:
                self.listener(k, self.half[k].copy())
        active = self.drive.force_limit(m, d, goal, i)
        if active:
            if not self.saturated:
                self.first_sat_ms = i / 2
            self.saturated += 1
        return active


@dataclass
class Evaluation:
    sim: plant.Rollout
    model: object
    audit: dict
    sensor: Telemetry
    delay: int

    def readings(self):
        n = len(self.sim.gyro)
        if self.sensor.seen != n:
            raise ValueError("interrupted trial has no complete paired stream")
        out = np.empty((2 * n, 3), dtype=np.float64)
        out[::2] = self.sim.gyro
        out[1::2] = self.sensor.half[:n]
        return out

    def score(self, policy, walk):
        """Reuse the published strict two, three, four and late-recovery gates."""
        stats = g.lab.score(self.sim, self.model, policy, walk, self.audit, self.delay)
        summary = step_review.condensed(stats, self.delay)
        return stats, summary

    def extra(self):
        body = self.model.body("trunk")
        return dict(
            first_sat_ms=self.sensor.first_sat_ms,
            mass_g=self.sim.mass * 1000,
            trunk_mm=(body.ipos * 1000).tolist(),
            com0_mm=(self.sim.com[0] * 1000).tolist(),
            commands_sha=sha256(self.sim.controls.astype("<f8").tobytes()).hexdigest(),
            gyro_sha=sha256(self.sim.gyro.astype("<f8").tobytes()).hexdigest(),
            half_sha=sha256(
                self.sensor.half[: self.sensor.seen].astype("<f8").tobytes()
            ).hexdigest(),
        )


def rollout(run, policy, trace, half, variant):
    r = run.case
    m = r2_inertia.model(
        variant, r.get("delta_g", 0), r.get("trunk_shift_mm", (0, 0, 0))
    )
    audit = {}
    tap = Telemetry(run.drive, half, getattr(policy, "observe_half", None))

    def measure(feet, loads):
        audit.update(
            previous=g.gm.frozen.strict_yaw(feet, loads),
            filled=g.lab.joined_support(feet, loads),
        )
        return footprint.measure(feet, loads)

    with (
        patch.object(plant, "model", lambda: m),
        patch.object(plant, "measure", measure),
        patch.object(plant, "force_limit", tap),
    ):
        sim = plant.run(feedback=policy, gyro_trace=trace, **fs.physical(r))
    if sim.saturated != tap.saturated:
        raise RuntimeError("inconsistent force-limit counters")
    return Evaluation(sim, m, audit, tap, r["delay_ms"])


def historical(run, variant, path):
    b, s, x, z = noise(run)
    control = h.LastWindow(g.LateRecovery(g.alternative(h_bank(path), b, s, lc.EVENTS)))
    walk = control.inner.matched.first.walk
    trial = rollout(run, control, x, z, variant)
    stats, summary = trial.score(control, walk)
    return stats, summary, trial.extra()
