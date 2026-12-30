"""The support check is learned offline. No job data can be supplied at inference."""

from importlib.util import find_spec
import unittest
import inspect


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class Support(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from sim import (
            stride_assist as a,
            stride_controller as ctrl,
            stride_stream as s,
        )

        self.m, self.np, self.s = a, np, s
        self.lib = ctrl.library(np.zeros((2, 2800, 3)), window=3)
        self.g = lambda: a.Monitor(
            self.lib,
            self.s.Stationary((0.0,) * 3, 0.3, 0.2, 1),
            second=self.lib.fitted,
            assessor=self.tiny_fit(),
        )

    def tiny_fit(self):
        t = self.np.array([-1.0, -0.5, 0.5, 1.0])
        z = self.np.column_stack([40 * t, 0.55 * self.np.array([1.0, -1.0, -1.0, 1.0])])
        a = self.np.zeros((4, 498, 3))
        a[:, 110] = self.np.column_stack([z[:, 0], z[:, 1] * 10, t])
        return self.m.fit(a, z)

    def test_only_past_gyro_is_accepted(self):
        g = self.tiny_fit()
        self.assertEqual(tuple(inspect.signature(g.estimate).parameters), ("history",))
        x = self.np.zeros((498, 3))
        self.np.testing.assert_allclose(g.estimate(x), [0, 0], atol=1e-7)
        x[110] = [80, -20, 2]
        mass, lateral = g.estimate(x)
        self.assertGreater(mass, 60)
        self.assertLess(lateral, -1.0)
        for bad in [x[:-1], x[:, :1], self.np.full_like(x, self.np.nan)]:
            with self.assertRaises(ValueError):
                g.estimate(bad)

    def test_veto_cannot_use_hidden_parameters(self):
        d = self.g()
        v = self.np.zeros(3)
        for i in range(501):
            y = [85, 0, 0] if i == 110 else v
            d.ingest(i, y, 5 * i)
            if i % 2 == 0:
                d.decide(i // 2)
        status = d.status()
        self.assertEqual(
            (status["trigger_ms"], status["planned_steps"], status["reason"]),
            (2500, 0, "support_fit"),
        )
        self.assertEqual(status["evidence_ms"], 2485)
        self.assertGreater(status["support_estimate"][0], 60)
        self.assertFalse(d.selected.flags.writeable)

    def test_late_catch_has_notice_and_must_not_add_landings(self):
        for k, n in ((493, 3), (494, 6), (521, 6), (522, 3), (539, 3), (540, 6)):
            number, route = self.m.choice(k)
            self.assertEqual(number, n)
            self.assertFalse(route.flags.writeable)
            first, goal = self.m.plans.first(route, self.m.plans.reference("e3"))
            self.assertGreaterEqual(first, 10 * k + 20)
            if 522 <= k <= 539:
                self.assertEqual((first, goal), (5410, 5410))
        d = self.g()
        for i in range(2 * 539 + 1):
            d.ingest(i, [3 if i % 2 == 0 and i >= 2 * 535 else 0, 0, 0], i * 5)
            if i % 2 == 0:
                d.decide(i // 2)
        self.assertEqual(d.status()["trigger_ms"], 5390)
        self.assertTrue(d.status()["late_recovery"])

    def test_delayed_final_detection_counts_as_late(self):
        d = self.g()
        q = self.m.dispatch.Queue(d, self.s.Channel(8, 2))
        for k in range(1400):
            q.tick(k, [3 if k >= 1395 else 0, 0, 0], None)
            q.observe_half(k, [0] * 3)
        self.assertIsNone(q.status()["trigger_ms"])
        q.finish()
        self.assertEqual(q.status()["trigger_ms"], 14000)
        self.assertTrue(q.status()["too_late"])
        self.assertEqual(q.status()["evidence_ms"], 13990)
        self.assertEqual(q.status()["issued"], 1400)
        self.assertEqual(q.status()["consumed_samples"], 2799)

    def test_s40_does_not_use_the_rejected_recovery(self):
        d = self.m.S40(
            self.lib,
            self.s.Stationary((0.0,) * 3, 0.3, 0.0, 1),
            second=None,
            assessor=self.tiny_fit(),
        )
        for i in range(2 * 540 + 1):
            d.ingest(i, [3 if i % 2 == 0 and i >= 2 * 530 else 0, 0, 0], 5 * i)
            if i % 2 == 0:
                d.decide(i // 2)
        s = d.status()
        self.assertEqual((s["planned_steps"], s["trigger_ms"]), (6, 5340))
        self.assertFalse(s["late_recovery"])
        self.np.testing.assert_array_equal(d.selected, self.m.routes.plan("s40", 6))
        self.np.testing.assert_array_equal(d.walk, self.m.routes.plan("s40", 12))
        self.assertEqual(s["fork_ms"], 6260)

    def test_inference_does_not_look_ahead(self):
        g = self.g()
        self.assertIsNone(g.status()["support_estimate"])
        with self.assertRaises(ValueError):
            g.evaluate_support()
        with self.assertRaises(ValueError):
            self.m.choice(-1)
        with self.assertRaises(ValueError):
            self.m.choice(True)
        with self.assertRaises(ValueError):
            self.m.fit(self.np.zeros((2, 498, 3)), self.np.zeros((3, 2)))


if __name__ == "__main__":
    unittest.main()
