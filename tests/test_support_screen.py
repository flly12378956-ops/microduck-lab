"""No simulator integrations here. Check isolation, provenance and stop rules."""

from importlib.util import find_spec
import unittest

READY = all(find_spec(k) for k in ("numpy", "mujoco"))


@unittest.skipUnless(READY, "offline simulator")
class Panel(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("tools.support_screen"))
        from tools import support_screen as z

        self.z = z

    def test_screen_retains_hard_examples_and_late_request(self):
        z = self.z
        b = z.panel()
        self.assertEqual(len(b), 96)
        self.assertEqual([r.row for r in b[:3]], [530, 533, 94])
        self.assertEqual(
            {r.row for r in b if r.source == "fresh"}, set(range(529, 541))
        )
        self.assertEqual((b[18].source, b[18].row, b[18].block), ("p0", 70, 2))
        self.assertEqual((b[23].source, b[23].row), ("reserve", 728))
        self.assertTrue(all(z.reference(r) for r in b[:24]))

    def test_each_block_has_full_factorial_and_a_matched_friction_control(self):
        z = self.z
        panel = z.panel()
        for b, start in ((1, 24), (2, 60)):
            block = panel[start : start + 36]
            self.assertTrue(all(x.block == b for x in block))
            for i in range(3):
                part = block[12 * i : 12 * i + 12]
                self.assertEqual(len({z.c.x.noise(x.job) for x in part}), 1)
                self.assertEqual(
                    {
                        (
                            v.job.run.case["terrain"],
                            v.job.run.drive.torque_scale,
                            v.job.run.drive.voltage_scale,
                        )
                        for v in part
                    },
                    {
                        (a, t, u)
                        for a in ("level", "pulse", "strip")
                        for t in (1, 0.95)
                        for u in (1, 0.94)
                    },
                )
            for lo, hi in zip(block[:12], block[12:24], strict=True):
                self.assertNotEqual(lo.job.run.case["mu"], hi.job.run.case["mu"])
                a = dict(
                    lo.job.run.case,
                    mu=hi.job.run.case["mu"],
                    cluster=hi.job.run.case["cluster"],
                )
                self.assertEqual(a, hi.job.run.case)
                self.assertEqual(lo.job.run.drive, hi.job.run.drive)
                self.assertEqual(z.c.x.clocks(lo).proof, z.c.x.clocks(hi).proof)

    def test_frozen_inputs_and_closure_denominator(self):
        z = self.z
        self.assertEqual(z.c.fingerprint(z.panel()), z.FINGERPRINT)
        cert = z.Support.controls()
        self.assertEqual(cert["history"][18], 70)
        self.assertEqual(cert["history"][-1], "reserve-728")
        self.assertEqual(z.Support.arms, ("direct", "T", "K"))
        self.assertFalse(z.Support.summary([])["expand"])
        self.assertFalse(z.Support.summary([])["fixed_diagnostic"]["expand"])

    def test_k_cannot_select_or_infer_a_return(self):
        z = self.z
        with self.assertRaises(ValueError):
            z.fixed_input("unknown")
        for n, path in z.s.paths():
            steps, table = z.fixed_input(z.t.plans.digest(path))
            self.assertEqual(steps, n)
            self.assertEqual(
                z.t.plans.digest(table), z.t.plans.digest(z.s.knee(n, path))
            )

    def test_freeze_has_separate_reasons_even_on_an_old_failure(self):
        z = self.z
        a = dict(errors=["saturation"], outcome="failed", sat=3, first_sat=3900)
        bad = z.c.failures(
            {
                "direct": dict(result=a),
                "T": dict(result=dict(a)),
                "K": dict(
                    result=dict(
                        a, errors=["saturation", "twist"], sat=4, first_sat=3899.5
                    )
                ),
            }
        )
        self.assertEqual(bad, {"K": ["more_saturation", "earlier_saturation", "twist"]})

    def test_k_does_not_receive_model_or_sensors_from_direct(self):
        z = self.z
        calls = []
        digest = z.t.plans.digest(z.t.pitch.full())

        def inspect_map(fn, tasks):
            calls.append((fn, tasks))
            return [
                dict(result=dict(arm_sha=digest, physical=dict(samples=1400)))
                for _ in tasks
            ]

        z.Support.evaluate(inspect_map, "sample", ["direct", "T", "K"], "calibration")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], (z.replay, [("sample", digest)]))
        calls.clear()
        z.Support.evaluate(inspect_map, "sample", ["direct", "T"], "calibration")
        self.assertEqual(len(calls), 1)
