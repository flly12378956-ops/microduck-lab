"""Boundary and handoff tests. All sensor responses in this file are virtual."""

import argparse
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest import mock
import contextlib

import duck as d
import back as b
from test_duck import Clock, Sensor, fixture, run, board


class Handoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        cls.file, cls.html = fixture(cls.folder)
        cls.data = b.readzip(cls.file)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_source(self):
        self.assertRaises(d.Stop, b.validation, self.data)
        h, t = b.validation(self.data, True)
        self.assertEqual(t, self.data["imu_estimated.csv"])
        self.assertEqual(h["source"], "fixture")

    def test_changed_statistics(self):
        v = self.data.copy()
        s = json.loads(v["report.json"])
        s["imu"]["gyro_dps"]["z"]["mean"] += 0.001
        v["report.json"] = d.dump(s).encode()
        self.assertRaises(d.Stop, b.validation, v, True)

    def test_changed_raw(self):
        v = self.data.copy()
        values = v["imu_raw.csv"].splitlines()
        c = values[3000].split(b",")
        c[-1] = b"8192"
        values[3000] = b",".join(c)
        v["imu_raw.csv"] = b"\n".join(values)
        self.assertRaises(d.Stop, b.validation, v, True)

    def test_changed_copy(self):
        z = self.folder / "changed.zip"
        with zipfile.ZipFile(self.file) as x, zipfile.ZipFile(z, "x") as wrong:
            for s in x.namelist():
                wrong.writestr(s, x.read(s) + (b"!" if s == "report.json" else b""))
        self.assertRaises(d.Stop, b.readzip, z)

    def test_reject_extra(self):
        z = self.folder / "extra.zip"
        with zipfile.ZipFile(z, "x") as wrong:
            wrong.writestr("../not_a_log.txt", b"test")
        self.assertRaises(d.Stop, b.readzip, z)

    def test_direct(self):
        z, _ = fixture(self.folder, "direct")
        s, t = b.validation(b.readzip(z), True)
        self.assertIsNone(t)
        self.assertEqual(s["mode"], "direct")

    def test_motion(self):
        z, _ = fixture(self.folder, motion=True)
        s, t = b.validation(b.readzip(z), True)
        self.assertIsNone(t)
        self.assertTrue(s["imu"]["blocked"])

    def test_bad_timing(self):
        rows = b.csvrows(self.data["clock_idle.csv"], d.TICKS)
        self.assertRaises(d.Stop, b.tickscheck, rows[1:], 30)
        self.assertRaises(d.Stop, b.tickscheck, rows[:-1], 30)
        self.assertRaises(d.Stop, b.tickscheck, rows[0:21] + rows[22:], 30)

    def test_axes(self):
        valid = 0
        for p in itertools.permutations("xyz"):
            for signs in itertools.product(("", "-"), repeat=3):
                key = ",".join(k + x for k, x in zip(signs, p))
                try:
                    b.axes(key)
                    valid += 1
                except argparse.ArgumentTypeError:
                    pass
        self.assertEqual(valid, 24)
        self.assertEqual(b.rotate([1, 2, 3], b.axes("y,-x,z")), [2, -1, 3])
        for a in ("z,z,z", "-x,y,z", "x,z,y", "Y,1,z", ""):
            self.assertRaises(argparse.ArgumentTypeError, b.axes, a)

    def test_stationary_orientation(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with mock.patch("back.model_test") as launch:
                self.assertEqual(
                    b.main(
                        [
                            str(self.file),
                            "--out",
                            str(self.folder / "tilt"),
                            "--test-fixture",
                            "--simulate",
                            "--model",
                            str(self.folder),
                            "--axes=x,-y,-z",
                        ]
                    ),
                    2,
                )
                launch.assert_not_called()

    def test_precondition(self):
        q = board()
        q["board"] = "NVIDIA Jetson Orin Nano Developer Kit Super"
        s = Sensor(Clock())
        config = {"__enter__.return_value": s}
        quiet = mock.MagicMock()
        quiet.configure_mock(**config)
        with (
            mock.patch("duck.Adapter", return_value=quiet),
            mock.patch("duck.system_info", return_value=q),
            mock.patch("builtins.input", return_value="q"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(d.main(["--out", str(self.folder)]), 0)
            self.assertFalse(s.records)
            self.assertEqual(d.main(["--probe", "--out", str(self.folder)]), 0)
            self.assertFalse(s.records)

    def test_missing_hardware(self):
        info = dict(board(), arch="x86_64")
        err = self.folder / "errors"
        with (
            mock.patch("duck.system_info", return_value=info),
            mock.patch("duck.Adapter") as dev,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(d.main(["--static", "--out", str(err)]), 2)
            dev.assert_not_called()
        z = next(err.glob("S6_ERROR_*.zip"))
        r = b.readzip(z)
        self.assertNotIn("imu_estimated.csv", r)
        self.assertRaises(d.Stop, b.validation, r, False)

    def test_cli_limits(self):
        for args in (
            ["--seconds", "1"],
            ["--seconds", "61"],
            ["--mass-g", "nan"],
            ["--addr", "0x50"],
            ["--probe", "--list"],
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertRaises(SystemExit, d.options, args)

    def test_restore_error(self):
        s = Sensor(Clock())
        d.identify(s)
        m = {}
        with self.assertRaises(d.Stop):
            with d.configured(s, m, "fifo", s.clock):
                s.blockwrite = d.PWR
        self.assertFalse(m["restored"])
        self.assertTrue(m["restore_issue"])

    def test_bad_clock_and_saturation(self):
        s = Sensor(Clock())
        rep, raw, ticks, trace = run(s)
        r = list(raw[200])
        r[-1] = -32768
        raw[200] = tuple(r)
        a, content = d.analyse(raw, "fifo", 35)
        self.assertIsNone(content)
        self.assertTrue(a["blocked"])
        r[5] = 1
        raw[200] = tuple(r)
        self.assertRaises(d.Stop, d.analyse, raw, "fifo", 35)

    def test_read_clock_precision(self):
        r = b.csvrows(self.data["imu_raw.csv"], d.RAW)
        estimated, arrival, meta = d.alignment(r)
        self.assertTrue(all(abs((a - b) - 5) < 0.75 for a, b in zip(estimated[1:], estimated)))
        for i, x in enumerate(r):
            self.assertLess(abs(arrival[i] - (x[5] - r[0][1]) / 1e6), 1e-8)

    def test_repro_variants(self):
        for seed, duration, p in [(1, 35, 4990000), (2, 60, 5002500), (3, 45, 5007500)]:
            s = Sensor(Clock(), (105,), seed=seed, period=p)
            rep, raw, ticks, trace = run(s, duration=duration)
            self.assertIsNotNone(trace)
            self.assertEqual(rep["device"]["address"], "0x69")
            self.assertAlmostEqual(rep["imu"]["rate_hz"], 1e9 / p, delta=0.3)
            self.assertEqual(len(trace.splitlines()), 1 + len(raw))


if __name__ == "__main__":
    unittest.main()
