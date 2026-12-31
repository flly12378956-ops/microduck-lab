"""Reproduce the fixed low-effort references without a hardware backend."""

import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from unittest.mock import patch

from tools import effort_scan

import numpy as np

from sim import plant, stride_effort_mild as mild, stride_plans as plans, stride_routes


class MildReferences(unittest.TestCase):
    def test_digest_and_discrete_limits(self):
        expected = {
            "d0": "b48a1e14d1fa83883aacd4885eaf91b30290ab6c12bc418eb152bed5b4015f08",
            "h1": "5ebb08447e7b0c6c8aa66c52c274c3f21b83adc8fd81101c4f024bd6ad081e9a",
            "h2": "84c4f4a7066a2136bd09917ce710577abbc987d092336b9628cf7cc52aa9f33b",
            "h3": "9d90fea936641bed5666db5f12899f6594ac79aa0a004f049526298ea53cbf4d",
            "h4": "60ec326b00eead2ca375622b6dd9fc466a09fcc3f220fd11f61b1a7753d4c50c",
            "h5": "0132241758f9793cd45de306dac2c7c94001ecbc9ee64d8e981b23bd33c6b964",
            "h6": "cc969965e229646732d4ef6e2cb47635283b3600a5807bfbda0888bee95ae2c1",
            "h7": "7ffa8f4eae8853966fc82c58bae74de33ae015f7f609f4d6a29a3c123c5b7088",
            "h8": "eb5190ac6e454a09cb92bd345e53f3098175355b76bf82127baedd8fe894ad9c",
            "h9": "7cc16820f650fe749aff71d29d4d6122209cd380f13b203f72d702bb70e1f958",
        }
        original = stride_routes.plan("m18", 12)
        for profile, digest in expected.items():
            table = mild.reference(profile)
            self.assertIs(plans.check(table), table)
            self.assertFalse(table.flags.writeable)
            self.assertEqual(plans.digest(table), digest)
            np.testing.assert_array_equal(table[:265], original[:265])
            np.testing.assert_array_equal(table[1136:], original[1136:])
            counts = (table - original) / plant.TICK
            np.testing.assert_allclose(counts, np.rint(counts), atol=1e-12, rtol=0)
        for profile in ("m18", "e8", "unknown", False, 1.0):
            with self.assertRaises(ValueError):
                mild.reference(profile)

    def test_h1_endpoints(self):
        x = mild.reference("h1")
        m = stride_routes.plan("m18", 12)
        changed = np.flatnonzero((x != m).any(axis=1))
        self.assertEqual((changed[0], changed[-1]), (271, 1127))
        np.testing.assert_array_equal(
            np.rint((x[600] - m[600]) / plant.TICK),
            [-1, -2, 36, -2, -1, -2, 0, 36, -2, -1],
        )

    def test_original_default_and_no_shortcuts(self):
        self.assertEqual(effort_scan.PROFILES, ("m18", "l6", "e8"))
        for name in mild.ALTERNATIVES:
            table = effort_scan.reference(name, 12)
            np.testing.assert_array_equal(table, mild.reference(name))
            with self.assertRaises(ValueError):
                effort_scan.reference(name, 6)
            with self.assertRaises(ValueError):
                effort_scan.reference(name, 12, 624)

    def test_capacity_pairs(self):
        rows = list(effort_scan.jobs("capacity"))
        self.assertEqual(len(rows), 72)
        pairs = Counter(
            (job.run.drive.torque_scale, job.run.drive.voltage_scale) for job in rows
        )
        limits = [(1, 0.85), (0.85, 1), (1, 0.86), (0.86, 1), (0.8, 1), (0.9, 0.9)]
        self.assertEqual(pairs, Counter({s: 12 for s in limits}))
        self.assertEqual(len({r.run.row for r in rows}), 12)
        for r in rows:
            self.assertEqual((r.run.drive.start_ms, r.run.drive.end_ms), (0, 14000))
            self.assertEqual(r.jitter, 0)
        out = io.StringIO()
        with (
            patch.object(effort_scan, "run", return_value={"motion_complete": False}),
            redirect_stdout(out),
        ):
            effort_scan.main(["--group", "capacity", "--profile", "h5"])
        parsed = [json.loads(s) for s in out.getvalue().splitlines()]
        self.assertEqual(len({r["job_id"] for r in parsed}), 72)
        self.assertFalse(
            any(r["authorizes_motion"] or r["hardware_output"] for r in parsed)
        )
        self.assertEqual(sum(r["slot"] is None for r in parsed), 48)
        self.assertEqual(
            Counter((r["torque_scale"], r["voltage_scale"]) for r in parsed), pairs
        )

    def test_no_slots_or_short_branches_on_capacity_pairs(self):
        for args in (
            ["--profile", "l6", "--steps", "6"],
            ["--profile", "h1", "--steps", "6"],
            ["--slots", "0"],
            ["--returns"],
            ["--bounds"],
        ):
            with self.subTest(args=args):
                with (
                    redirect_stderr(io.StringIO()),
                    patch.object(effort_scan, "jobs", return_value=[]),
                    self.assertRaises(SystemExit) as caught,
                ):
                    effort_scan.main(["--group", "capacity", *args])
                self.assertEqual(caught.exception.code, 2)
