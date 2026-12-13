"""Experimental gyro-residual supervisor over precomputed motion branches.

It receives a clock, a three-axis gyro sample and a nominal command. It cannot
read terrain labels, contact forces, the simulation quaternion or future gyro.
Branching is restricted to shared prefixes of the archived actions.
"""

import numpy as np

from .plant import SAMPLES, TICK, targets


class BranchGuard:
    def __init__(self, m, nominal_gyro, threshold=1.2, dwell=5, *, trim=False):
        self.reference = np.array(nominal_gyro, copy=True)
        if self.reference.shape != (SAMPLES, 3) or not np.isfinite(self.reference).all():
            raise ValueError("expected a complete nominal gyro reference")
        if not 0 < threshold <= 100 or type(dwell) is not int or not 1 <= dwell <= 100:
            raise ValueError("invalid residual test")
        self.threshold = threshold
        self.dwell = dwell
        self.streak = 0
        nominal = targets(m, "level")
        self.branches = {}
        candidates = {"strip": targets(m, "strip")}
        if trim:
            # Fixed test hypothesis, selected on W28. Never use the measured
            # contact state or the terrain in the branch decision.
            alt = nominal.copy()
            phase = np.arange(28) / 28.0
            pulse = 0.5 - 0.5 * np.cos(2 * np.pi * phase)
            for axis, amplitude in (
                (0, 9),
                (1, -7),
                (2, 1),
                (3, -2),
                (4, -3),
                (6, -1),
                (7, -1),
                (9, 2),
            ):
                alt[503:531, axis] += np.rint(amplitude * pulse) * TICK
            candidates["trim"] = alt
        candidates["pulse"] = targets(m, "pulse")
        for name, alt in candidates.items():
            diverges = np.flatnonzero(np.any(alt != nominal, axis=1))
            if not len(diverges) or diverges[0] == 0:
                raise ValueError("branch must share an initial segment")
            self.branches[name] = (int(diverges[0]), alt)
        self.branch = None
        self.trigger = None
        self.next = 0

    def tick(self, sample, gyro_dps, nominal):
        g = np.asarray(gyro_dps)
        if sample != self.next or sample >= SAMPLES or g.shape != (3,) or not np.isfinite(g).all():
            raise ValueError("stale, non-finite or missing feedback")
        self.next += 1
        residual = float(np.linalg.norm(g - self.reference[sample]))
        if self.trigger is None:
            self.streak = self.streak + 1 if residual > self.threshold else 0
            if self.streak >= self.dwell:
                self.trigger = sample
                # Leave at least 20 ms before a branch diverges. Never splice
                # a trajectory whose command history has already diverged.
                for name, (fork, _) in self.branches.items():
                    if sample + 2 <= fork:
                        self.branch = name
                        break
        if self.branch is None:
            return nominal
        return self.branches[self.branch][1][sample].copy()

    def status(self):
        return {
            "trigger_ms": None if self.trigger is None else self.trigger * 10,
            "branch": self.branch,
            "fork_ms": None if self.branch is None else self.branches[self.branch][0] * 10,
            "too_late": self.trigger is not None and self.branch is None,
            "dwell": self.dwell,
            "threshold_dps": self.threshold,
        }
