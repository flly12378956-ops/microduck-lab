"""Hypothetical drive limits for offline F00 dynamics only. See docs/drive-margin.md."""

from dataclasses import dataclass
from itertools import count

import numpy as np

from .plant import SECONDS, force_limit as _nominal


@dataclass(frozen=True)
class DriveMargin:
    """Reduce all ten actuators during [start_ms, end_ms) in a simulated trial."""

    torque_scale: float = 1.0
    voltage_scale: float = 1.0
    start_ms: int = 0
    end_ms: int = SECONDS * 1000

    def __post_init__(self):
        for scale in (self.torque_scale, self.voltage_scale):
            if type(scale) not in (int, float) or not 0 < scale <= 1:
                raise ValueError("expected a dimensionless drive scale in (0, 1]")
        if self.torque_scale * self.voltage_scale == 0:
            raise ValueError("combined scale is too small")
        if (
            type(self.start_ms) is not int
            or type(self.end_ms) is not int
            or not 0 <= self.start_ms < self.end_ms <= SECONDS * 1000
        ):
            raise ValueError("invalid drive window in whole milliseconds")

    def envelope(self) -> tuple[float, float, float]:
        """Return active cap (N m), torque intercept (N m), zero-drive speed (rad/s)."""
        k = self.torque_scale * self.voltage_scale
        return 1.43825 * k, 4.0425 * k, 6.5633333333 * self.voltage_scale

    def force_limit(self, m, d, goal, i: int) -> bool:
        """Set the force ranges before mj_step, given a zero-based 0.5 ms index."""
        if type(i) is not int or i < 0:
            raise ValueError("expected a nonnegative integer substep")
        if (
            self.torque_scale == self.voltage_scale == 1
            or not 2 * self.start_ms <= i < 2 * self.end_ms
        ):
            return _nominal(m, d, goal)
        limit, intercept, speed = self.envelope()
        velocity = d.qvel[6:]
        demand = 40.0 * (goal - d.qpos[7:]) - 0.6 * velocity
        drive = np.minimum(limit, intercept * np.maximum(0.0, 1 - np.abs(velocity) / speed))
        cap = np.where(demand * velocity > 0, drive, limit)
        m.actuator_forcerange[:, 0] = -cap
        m.actuator_forcerange[:, 1] = cap
        return bool(np.any(np.abs(demand) > cap + 1e-6))

    def bind(self):
        """Make a plant.force_limit callback for one rollout. Bind anew for each run."""
        steps = count()

        def apply(m, d, goal):
            return self.force_limit(m, d, goal, next(steps))

        return apply
