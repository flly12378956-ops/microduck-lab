"""Offline M20 gyro fusion during first contact, keeping the same return tables."""

from sim.stride_brake import M20

# Zero-based 100 Hz ticks. The previous-sample correction ends at tick 397.
FIRST = 389
END = 397
# Gyro channels in their existing x, y, z order.
COMPANION = (0.8, 0.2, 0.2)
LOCAL = (0.3, 0.0, 0.5)


class M20F(M20):
    """Reweight the three prior estimates without changing the M20 alarm tests."""

    def _combine(self, k, estimate, other):
        if FIRST <= k < END:
            mixed = estimate + COMPANION * (other - estimate)
            return mixed + LOCAL * (self.pattern.estimate(k) - mixed)
        return super()._combine(k, estimate, other)
