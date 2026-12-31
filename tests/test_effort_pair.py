"""Offline equal-drive envelopes and their counterexamples."""

from contextlib import redirect_stderr
import io
import unittest
from unittest.mock import patch

import numpy as np

from sim import drive_boundary, drive_margin
from tools import effort_pair as pair


CAP, INTERCEPT, SPEED = drive_margin.DriveMargin().envelope()


class EqualDrive(unittest.TestCase):
    def setUp(self):
        self.d = np.zeros((3, 10))
        self.v = np.zeros_like(self.d)

    def test_flat_cap_and_braking(self):
        self.d[2, 4] = -CAP * 0.9**2
        self.v[2, 4] = 3 * SPEED
        bound = pair.limits(self.d, self.v)
        peak = bound["unclipped"]
        self.assertAlmostEqual(peak["required_scale"], 0.9)
        self.assertEqual(
            (peak["binding"], peak["time_ms"], peak["axis"]), ("cap", 1, 4)
        )
        self.assertLess(bound["counted"]["required_scale"], 0.9)

    def test_same_direction_requires_the_speed_line(self):
        for sign in (-1, 1):
            self.v[1, 7] = sign * 0.75 * SPEED
            self.d[1, 7] = sign * INTERCEPT * 0.9 * (0.9 - 0.75)
            peak = pair.limits(self.d, self.v)["unclipped"]
            self.assertAlmostEqual(peak["required_scale"], 0.9)
            self.assertEqual(peak["binding"], "speed")
            self.assertEqual((peak["axis"], peak["time_ms"]), (7, 0.5))
            for scale in (0.8999, 0.9001):
                drive = drive_margin.DriveMargin(scale, scale)
                cap, intercept, speed = drive.envelope()
                line = intercept * (1 - abs(self.v[1, 7]) / speed)
                self.assertEqual(abs(self.d[1, 7]) > min(cap, line), scale < 0.9)

    def test_zero_and_sub_tolerance_are_different(self):
        self.v[0, 1] = 0.8 * SPEED
        self.assertIsNone(pair.limits(self.d, self.v)["unclipped"]["axis"])
        self.d[0, 1] = 5e-7
        result = pair.limits(self.d, self.v)
        self.assertGreater(result["unclipped"]["required_scale"], 0.8)
        self.assertEqual(result["counted"]["required_scale"], 0.0)
        self.assertIsNone(result["counted"]["binding"])

    def test_invalid_or_clipped_nominal_inputs_are_rejected(self):
        for bad in (np.nan, np.inf, CAP + 1e-9):
            self.d[0, 0] = bad
            with self.assertRaises(ValueError):
                pair.limits(self.d, self.v)
        self.d[0, 0] = 0.1
        self.v[0, 0] = SPEED
        with self.assertRaises(ValueError):
            pair.limits(self.d, self.v)
        for d in (self.d[:0], self.d[:, :9], self.d[:1], self.d.astype(bool)):
            with self.assertRaises(ValueError):
                pair.limits(d, self.v)

    def test_pair_reruns_preserve_failed_gates(self):
        job = drive_boundary.rails()[0]
        failed = {"twelve_complete": False, "reasons": ["twist"]}
        with patch.object(pair.effort_scan, "run", return_value=failed) as run:
            result = pair.replay(job, "j3", 0.9)
        changed, profile = run.call_args.args
        self.assertEqual(profile, "j3")
        self.assertEqual(job.run.drive, drive_margin.DriveMargin())
        self.assertEqual(changed.run.drive, drive_margin.DriveMargin(0.9, 0.9))
        self.assertEqual(result["reasons"], ["twist"])
        self.assertFalse(result["twelve_complete"])
        self.assertFalse(result["hardware_output"] or result["authorizes_motion"])

    def test_cli_rejects_other_groups(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            pair.main(["--group", "other"])
        self.assertEqual(error.exception.code, 2)
