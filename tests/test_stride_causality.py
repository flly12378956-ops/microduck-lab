"""No post-saturation difference may be called an early warning."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab extras")
class Causality(unittest.TestCase):
    def setUp(self):
        from tools import drive_pair_review as p
        from sim import stride_stream as s
        import numpy as np

        self.p = p
        self.channel = s.Channel(4, 2, 0)
        self.signal = np.zeros((2800, 3))
        self.target = np.zeros((1400, 10))

    def test_ingestion_and_decision_use_separate_clocks(self):
        x = self.signal.copy()
        x[124] = 2.0
        z = self.target.copy()
        z[63] = 0.1
        stats = self.p.prefix(self.channel, 618.0, self.signal, x, self.target, z)
        self.assertEqual(
            [
                stats[k]
                for k in (
                    "sample_ms",
                    "ready_ms",
                    "ingest_ms",
                    "decision_ms",
                    "first_command_ms",
                )
            ],
            [620, 626, 630, 630, 630],
        )
        z[62] = 0.1
        with self.assertRaises(ValueError):
            self.p.prefix(self.channel, 618.0, self.signal, x, self.target, z)

    def test_refuse_mismatch_even_on_limit_or_after_accepted_deadline(self):
        x = self.signal.copy()
        x[123] = -2.0
        for t in (615.0, 616.0, None):
            with self.assertRaises(ValueError):
                self.p.prefix(self.channel, t, self.signal, x, self.target, self.target)
        with self.assertRaises(ValueError):
            self.p.prefix(
                self.channel, 614.5, self.signal, x[:-1], self.target, self.target
            )

    def test_unobservable_and_unreleased_differences_are_explicit(self):
        x = self.signal.copy()
        a = self.p.prefix(self.channel, None, self.signal, x, self.target, self.target)
        self.assertIsNone(a["decision_ms"])
        x[-1] = 2.0
        a = self.p.prefix(
            self.channel, 13994.0, self.signal, x, self.target, self.target
        )
        self.assertEqual(a["sample_ms"], 13995)
        self.assertIsNone(a["ingest_ms"])
        self.assertIsNone(a["decision_ms"])
