"""Causal S42 template and support tests, no equipment."""

from importlib.util import find_spec
import unittest
import inspect


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class Templates(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from sim import stride_local as local

        self.m, self.np = local, np
        self.x = np.random.default_rng(1801).normal(size=(4, 2800, 3))

    def test_previous_only_and_direct_metric_equivalence(self):
        np = self.np
        bank = self.m.templates(self.x)
        self.assertFalse(bank.center.flags.writeable)
        self.assertFalse(bank.curves.flags.writeable)
        stream = bank.observer(0.25)
        inputs = self.x[1] * 0.2 + 0.1
        lost = np.zeros(len(self.x))
        for k in range(80):
            scores = -0.5 * lost / (0.25**2 + 0.01)
            weights = np.exp(scores - scores.max())
            expected = weights @ self.x[:, k * 2] / weights.sum()
            np.testing.assert_allclose(stream.estimate(k), expected, atol=1e-10)
            window = slice(2 * k, 2 * k + 2)
            stream.observe(k, inputs[window])
            lost = 0.60 * lost + np.square(self.x[:, window] - inputs[window]).sum(
                axis=(1, 2)
            )
        with self.assertRaises(ValueError):
            stream.estimate(79)
        with self.assertRaises(ValueError):
            stream.observe(81, np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            stream.observe(80, np.full((2, 3), np.nan))
        with self.assertRaises(ValueError):
            bank.observer(-0.1)
        with self.assertRaises(ValueError):
            self.m.templates(self.x[:, :1500])
        with self.assertRaises(ValueError):
            self.m.templates(self.x * float("nan"))

    def test_prior_has_no_current_sample_or_job(self):
        stream = self.m.templates(self.x).observer(0.4)
        self.assertEqual(tuple(inspect.signature(stream.estimate).parameters), ("k",))
        actual = stream.estimate(0)
        stream.observe(0, self.x[2, :2])
        np = self.np
        np.testing.assert_allclose(actual, self.x[:, 0].mean(0))
        np.testing.assert_allclose(stream.estimate(1), stream.estimate(1))

    def test_earlier_x_screen_and_duplicate_rejected(self):
        from sim import (
            stride_controller as ctrl,
            stride_assist as assist,
            stride_stream as s,
        )

        np = self.np
        curves = np.zeros_like(self.x)
        estim = self.m.fit_forward(curves[:, :864], np.full(4, 1.2))
        self.assertEqual(
            tuple(inspect.signature(estim.estimate).parameters), ("history",)
        )
        with self.assertRaises(ValueError):
            estim.estimate(curves[0, :863])
        with self.assertRaises(ValueError):
            self.m.fit_forward(curves, np.ones(4))
        with self.assertRaises(ValueError):
            self.m.fit_forward(curves[:, :864], np.zeros((4, 2)))
        lib = ctrl.library(curves, window=3)

        def prepare():
            return self.m.S42(
                lib,
                s.Stationary((0.1, 0.0, 0.0), 0.3, 0.1, 1),
                second=lib.fitted,
                assessor=assist.fit(curves[:, :498], np.zeros((4, 2))),
                prior=self.m.templates(curves),
                forward=estim,
            )

        for delay in (0, 10):
            ctl = prepare()
            q = self.m.assist.dispatch.Queue(
                ctl, s.Channel(min(delay, 8), max(delay - 8, 0))
            )
            for k in range(434):
                v = [0.1, 0.0, 0.0]
                q.tick(k, v, None)
                if k < 433:
                    self.assertIsNone(ctl.status()["trigger_ms"])
                q.observe_half(k, v)
            z = ctl.status()
            self.assertAlmostEqual(z["longitudinal_mm"], 1.2)
            self.assertEqual(
                (z["trigger_ms"], z["evidence_ms"], z["reason"], z["planned_steps"]),
                (4330, 4315, "longitudinal_fit", 2),
            )
            self.assertEqual(z["fork_ms"], 4350)
            self.assertEqual(ctl.profile, "s42")
            self.assertFalse(z["late_recovery"])
            with self.assertRaises(ValueError):
                ctl.ingest(1, [0, 0, 0], 5)
        with self.assertRaises(ValueError):
            self.m.S42(
                lib,
                s.Stationary((0,) * 3, 0.3, 0.1, 1),
                second=None,
                assessor=None,
                prior=None,
                forward=None,
            )

    def test_mandatory_forward_audit_with_no_truth_label(self):
        from tools import stream_review as review

        check = review.forward_check
        base = dict(
            trigger_ms=4330,
            evidence_ms=4315,
            reason="longitudinal_fit",
            longitudinal_mm=-1.001,
        )
        check(base, 1400)
        quiet = dict(
            trigger_ms=None, evidence_ms=None, reason=None, longitudinal_mm=1.0
        )
        check(quiet, 1400)
        check(dict(quiet, longitudinal_mm=None), 433)
        check(dict(base, reason="streak", longitudinal_mm=None), 1400)
        for case in (
            dict(base, evidence_ms=4320),
            dict(base, trigger_ms=4340),
            dict(base, reason="history"),
            dict(base, longitudinal_mm=-1.0),
            dict(base, longitudinal_mm="2"),
            dict(base, longitudinal_mm=float("nan")),
            dict(quiet, longitudinal_mm=None),
            dict(quiet, longitudinal_mm=1.000001),
        ):
            with self.assertRaises(ValueError):
                check(case, 1400)

    def test_policy_and_reference_manifest_separation(self):
        from tools import stream_trial as t

        m = t.manifest("s42", ["frames"], 1, 1)
        self.assertIn("sim/stride_local.py", m["sources"])
        self.assertEqual(m["reference"], t.plans.digest(t.routes.plan("s41", 12)))
        self.assertEqual(
            m["primary"],
            "2aeffb514bf2706a1786845913f7cf27da1f68e91720b74a1e84f10568e2b217",
        )
        self.assertEqual(
            m["secondary"],
            "caf1ce4306d76f94da7413aac47a5c836ecf0940649121774735db1bf6e82e37",
        )
        self.assertEqual(t.profile("s42"), "s42")
        self.assertNotIn("sim/stride_local.py", t.sources("s40d"))
        self.assertFalse(m["authorizes_motion"])
        with self.assertRaises(ValueError):
            t.controller("s42", "wrong", None, None)
