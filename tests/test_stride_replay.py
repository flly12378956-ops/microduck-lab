"""Decision and physical time are not interchangeable."""

from importlib.util import find_spec
from pathlib import Path
import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch


@unittest.skipUnless(
    all(find_spec(m) for m in ("numpy", "mujoco")), "install lab dependencies"
)
class Replay(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from sim import stride_stream as streams
        from tools import stream_trial as trial

        self.np, self.st, self.api = np, streams, trial

    def test_deliveries_preceding_early_cutoff_only(self):
        t = self.api
        a = self.np.arange(1400) * 10 + 3
        a[10] = 105
        self.assertEqual(t.arrived(100, a, 106), 105)
        self.assertIsNone(t.arrived(100, a, 105))
        self.assertIsNone(t.arrived(None, a, 105))
        for x in (True, -10, 102, 10.0, 14000):
            with self.assertRaises(ValueError):
                t.arrived(x, a, 501)

    def test_recompute_transitions_until_whole_tick_target_arrives(self):
        t = self.api
        self.assertEqual(t.label(12, [], True), "complete")
        self.assertEqual(t.label(12, [], False), "reference")
        self.assertEqual(t.label(0, [], True), "hold")
        self.assertEqual(t.label(11, [], True), "short")
        self.assertEqual(t.label(12, ["unhandled_request"], True), "failed")
        a = self.np.arange(1400) * 10 + 4
        a[495] = 4957
        a[499] = 4991
        w = dict(
            trigger_ms=4340,
            planned_steps=3,
            fork_ms=4950,
            tick_fork_ms=4990,
            switched=True,
            too_late=False,
        )
        d = self.api.timing(w, 4950, 4990, a, 14000, None)
        self.assertEqual(d, ([], 4957, 4991))
        self.assertEqual(t.timing(w, 4950, 4990, a, 4991, None)[0], ["transition"])
        self.assertEqual(
            t.timing(dict(w, trigger_ms=4940), 4950, 4990, a, 14000, None)[0],
            ["transition"],
        )
        self.assertEqual(
            t.timing(
                dict(w, switched=False, too_late=True), None, None, a, 14000, None
            )[0],
            ["unhandled_request"],
        )
        h = dict(w, planned_steps=0, trigger_ms=500, fork_ms=520, tick_fork_ms=520)
        self.assertEqual(t.timing(h, 520, 520, a, 14000, 1.0)[0], ["hold_load"])
        self.assertEqual(t.timing(h, 520, 520, a, 14000, 1.001)[0], [])

    def test_capped_groups_cannot_masquerade_as_full_suite(self):
        t = self.api
        for tags, n in [
            (["fresh"], False),
            (["past"], 0),
            (["frames"], 5),
            ([], 1),
            (["bench", "bench"], 2),
        ]:
            with self.assertRaises(ValueError):
                t.select(tags, n)
        self.assertEqual(len(t.select(["frames", "timing"], 2)), 12)
        h = t.manifest("bridge", ["bench"], 1, 2)
        self.assertEqual(h["expected"], 3)
        self.assertEqual(h["groups"], 1)
        self.assertFalse(h["authorizes_motion"])
        self.assertFalse(h["hardware_output"])
        self.assertEqual(
            h["sources"].get("sim/stride_window.c"),
            t.sources().get("sim/stride_window.c"),
        )
        self.assertIn("sim/stride_stream.py", h["sources"])
        self.assertNotEqual(t.manifest("base", ["bench"], 1, 2)["policy"], h["policy"])

    def test_assist_reference_and_dependencies(self):
        t = self.api
        h = t.manifest("assist", ["bench"], 1, 3)
        self.assertIn("sim/stride_assist.py", h["sources"])
        self.assertEqual(h["secondary"], t.AUGMENT)
        s = t.manifest("s40", ["past"], 1, 2)
        self.assertNotEqual(s["reference"], h["reference"])
        self.assertIsNone(s["secondary"])
        self.assertNotEqual(s["primary"], h["primary"])
        self.assertEqual(t.manifest("s40d", ["past"], 1, 2)["primary"], s["primary"])
        self.assertEqual(
            t.manifest("s40d", ["past"], 1, 2)["reference"], s["reference"]
        )
        self.assertNotEqual(t.manifest("s40d", ["past"], 1, 2)["secondary"], t.AUGMENT)
        self.assertEqual(
            t.manifest("s40_open", ["past"], 1, 2)["reference"], s["reference"]
        )
        self.assertIsNone(t.manifest("s40_open", ["past"], 1, 2)["primary"])
        self.assertEqual(
            h["reference"], t.manifest("base", ["bench"], 1, 3)["reference"]
        )
        self.assertNotIn(
            "sim/stride_assist.py", t.manifest("base", ["bench"], 1, 3)["sources"]
        )

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "native opt in"
    )
    def test_grounding_review_detects_even_resigned_tampering(self):
        from tools import stream_review as review, stride_trial as p

        api = self.api
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows = [
                api.process(i, policy="open", bank=None, augment=None)
                for i in api.select(["bench"], 1)
            ]
            h = api.manifest("open", ["bench"], 1, 1)

            def write(folder):
                with p.Log(folder, h) as log:
                    for row in rows:
                        log.append(row)

            write(path / "good")
            self.assertEqual(
                review.report(path / "good")["counts"]["bench"]["reference"], 3
            )
            for idx, (block, k, v) in enumerate(
                (
                    ("metrics", "full_clean", True),
                    ("metrics", "intervals_ms", [11] * 11),
                    ("telemetry", "commands_sha", "00" * 32),
                    ("summary", "outcome", "complete"),
                    ("telemetry", "delivery_sha", "00" * 32),
                    ("metrics", "landing_exact_mm", [19.999999] * 12),
                    ("metrics", "slip_exact_mm", 2.00000001),
                )
            ):
                with patch.dict(rows[1][block], {k: v}):
                    bad = path / str(idx)
                    write(bad)
                    with self.assertRaises(ValueError):
                        review.report(bad)
            with self.assertRaises(ValueError):
                review.report(path / "good", path / "good")


if __name__ == "__main__":
    unittest.main()
