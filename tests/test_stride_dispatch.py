"""Arrival tests use no plant state. Clock units are integer milliseconds."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class Receiver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from sim import stride_controller as ctrl, stride_stream as stream

        cls.z = np.zeros(3)
        cls.np = np
        cls.lib = ctrl.library(np.zeros((2, 2800, 3)), window=3)
        cls.s = stream

    def fresh(self, mode="bridge", channel=None, lag=1):
        from sim import stride_dispatch as d

        self.d = d
        st = self.s.Stationary((0.0,) * 3, 0.0, 0.5, lag)
        self.guard = d.Policy(mode, self.lib, st)
        self.rx = d.Queue(self.guard, channel or self.s.Channel())
        return self.rx

    def send(self, k, y=None, h=None):
        p = self.rx.tick(k, self.z if y is None else y, None)
        self.rx.observe_half(k, self.z if h is None else h)
        return p

    def test_delayed_trigger_cannot_take_a_departed_route(self):
        self.fresh(channel=self.s.Channel(8, 2))
        for k in range(434):
            self.send(k, self.z + 3.0 if k >= 429 else None)
        self.assertIsNone(self.rx.status()["trigger_ms"])
        self.send(434)
        a = self.rx.status()
        self.assertEqual(a["trigger_ms"], 4340)
        self.assertEqual(a["evidence_ms"], 4330)
        self.assertEqual(a["planned_steps"], 3)
        self.assertEqual(a["fork_ms"], 4950)
        self.assertGreaterEqual(a["fork_ms"] - a["trigger_ms"], 20)

    def test_synchronous_matches_old_fork_while_extension_covers_later_alerts(self):
        for mode, count in (("base", 4), ("bridge", 3)):
            self.fresh(mode)
            for k in range(441):
                self.send(k, self.z + 2 if k >= 436 else None)
            self.assertEqual(self.rx.status()["planned_steps"], count)
            self.assertEqual(self.rx.status()["trigger_ms"], 4400)
        for k, n, late in ((1043, 11, False), (1044, 12, True)):
            self.fresh()
            for i in range(k + 1):
                self.send(i, self.z + 2 if i >= k - 4 else None)
            a = self.rx.status()
            self.assertEqual((a["planned_steps"], a["too_late"]), (n, late))

    def test_missing_reordered_future_or_nonfinite_samples_abort(self):
        for bad in (
            lambda s: s.tick(1, self.z, None),
            lambda s: s.observe_half(0, self.z),
            lambda s: s.tick(0, [1, 2, float("nan")], None),
            lambda s: s.tick(0, [0, 1], None),
            lambda s: (s.tick(0, self.z, None), s.tick(1, self.z, None)),
        ):
            with self.assertRaises(ValueError):
                bad(self.fresh())
        self.fresh()
        with self.assertRaises(ValueError):
            self.guard.ingest(1, self.z, 5)
        with self.assertRaises(ValueError):
            self.guard.ingest(0, self.z, 11)
        with self.assertRaises(ValueError):
            self.guard.ingest(0, self.z, -1)
        with self.assertRaises(ValueError):
            self.guard.decide(1)
        with self.assertRaises(ValueError):
            self.fresh("pair")

    def test_keyboard_size_gyro_only_interface(self):
        import inspect

        self.fresh()
        self.assertEqual(
            tuple(inspect.signature(self.guard.ingest).parameters),
            ("i", "gyro", "ready_ms"),
        )
        self.assertEqual(tuple(inspect.signature(self.guard.decide).parameters), ("k",))
        self.guard.ingest(0, self.z + 1, 4)
        with self.assertRaises(ValueError):
            self.guard.decide(0)

    def test_compensation_uses_only_the_previous_even_residual(self):
        for lag, expected in ((1, 0.125), (2, 0.25)):
            self.fresh(lag=lag)
            self.send(0, self.z + 0.5)
            self.send(1, self.z)
            self.np.testing.assert_allclose(self.guard.residual[0], 0.5)
            self.np.testing.assert_allclose(self.guard.residual[1], -expected)
        self.fresh("base")
        self.send(0, self.z + 0.5)
        self.send(1)
        self.np.testing.assert_array_equal(self.guard.residual[1], self.z)

    def test_200hz_support_evidence_can_block_before_swing(self):
        for ch in (self.s.Channel(8, 2), self.s.Channel()):
            self.fresh(channel=ch)
            for k in range(51):
                self.send(k, h=self.z + 2.0 if k < 20 else self.z)
            a = self.rx.status()
            self.assertEqual(a["planned_steps"], 0)
            self.assertTrue(a["switched"])
            self.assertEqual(a["trigger_ms"], 500)
            self.assertEqual(a["history_checks"][-1]["source"], "early_support")
            self.assertEqual(a["history_checks"][-1]["threshold"], 0.25)

    def test_untouched_prefix_and_no_loss_during_jitter(self):
        self.fresh(channel=self.s.Channel(4, 1, 2))
        for k in range(1400):
            out = self.send(k)
            self.np.testing.assert_array_equal(out, self.guard.walk[k])
        self.assertIsNone(self.rx.status()["trigger_ms"])
        self.assertEqual(self.rx.status()["planned_steps"], 12)
        self.assertEqual(self.rx.status()["generated_samples"], 2800)
        self.assertLessEqual(self.rx.status()["max_sample_age_ms"], 10)
        self.assertLessEqual(self.rx.status()["queue_depth"], 3)


if __name__ == "__main__":
    unittest.main()
