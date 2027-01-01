"""Offline control-table invariants, with no physical rollout."""

from importlib.util import find_spec
import unittest

READY = all(find_spec(k) for k in ("numpy", "mujoco"))


@unittest.skipUnless(READY, "offline simulator")
class Changes(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("sim.support_plans"))
        import numpy as np
        from sim import support_plans as s

        self.s = s
        self.np = np

    def test_k_changes_only_two_knee_samples_and_preserves_holds(self):
        s, np = self.s, self.np
        self.assertEqual(
            s.plans.digest(s.knee(12, s.base.full())),
            "5bf232249b5568a9e0e2f6888bc6d826dc8f79a974ea67a3154c88fa3eaf915a",
        )
        for n, path in s.paths():
            out = s.knee(n, path)
            self.assertFalse(out.flags.writeable)
            if n == 0:
                self.assertIs(out, path)
            else:
                x = np.rint(path / s.plant.TICK)
                y = np.rint(out / s.plant.TICK)
                self.assertEqual(np.argwhere(y != x).tolist(), [[342, 3], [384, 3]])
                for k in (342, 384):

                    def energy(profile):
                        return np.sum(np.diff(profile[k - 2 : k + 3, 3], n=2) ** 2)

                    self.assertLess(energy(y), energy(x))
                    self.assertEqual(y[k, 3], x[k, 3] + 1)

    def test_t_changes_only_one_return_after_commitment(self):
        s, np = self.s, self.np
        self.assertEqual(
            s.plans.digest(s.six()),
            "f958e88fd1dc84cfab4bf243b8f1ca52e9682258d7d5d1a187ddcd2e7a6cf3f8",
        )
        for k in range(1400):
            n, path = s.m.choice(k)
            nn, out = s.choice(k)
            self.assertEqual(n, nn)
            if n == 6:
                self.assertIs(out, s.six())
            else:
                self.assertIs(out, path)
        y = np.rint((s.six() - s.m.choice(600)[1]) / s.plant.TICK)
        self.assertFalse(y[:, 1:].any())
        self.assertEqual(y[643:660, 0].tolist(), [1] * 3 + [2] * 11 + [1] * 3)
        self.assertEqual(np.count_nonzero(y), 17)

    def test_every_fork_and_m31_eligibility(self):
        s = self.s
        cert = s.controls()
        self.assertEqual(len(cert["paths"]), 13)
        self.assertEqual(cert["calibrated"], ["direct", "T"])
        self.assertFalse(cert["K_promotable"])
        self.assertEqual(sum(p["T"] != p["A"] for p in cert["paths"]), 1)
        for row in cert["paths"]:
            self.assertEqual(row["fork"], row["K_fork"])
            self.assertEqual(row["fork"], row["T_fork"])
        self.assertIs(s.T.decide, s.m.M34.decide)
        self.assertIs(s.T._gates, s.m.M34._gates)
