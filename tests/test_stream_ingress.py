"""Synthetic S6 boundary tests. Never access a device, weights, or a real capture."""

import csv
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from tools import field_trial as field
from test_duck import fixture

back, duck = field.back, field.duck


def metadata(data, **updates):
    report = json.loads(data["report.json"])
    report.update(updates)
    return dict(data, **{"report.json": duck.dump(report).encode()})


def package(path, data, manifest=None):
    hashes = duck.dump({k: duck.digest(v) for k, v in data.items()}).encode()
    with zipfile.ZipFile(path, "x") as z:
        for name, content in data.items():
            z.writestr(name, content)
        z.writestr("sha256.json", hashes if manifest is None else manifest(hashes))


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as folder:
            sample, _ = fixture(Path(folder), duration=35)
            cls.raw = back.readzip(sample)

    def reject(self, data, fixture_only=True):
        with self.assertRaises((duck.Stop, ValueError)):
            back.validation(data, allow_fixture=fixture_only)

    def test_fixture_source_cannot_be_promoted_by_relabeling(self):
        self.reject(self.raw, False)
        changed = metadata(self.raw, source="jetson-i2c")
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            path, out = folder / "changed.zip", folder / "report"
            package(path, changed)
            with redirect_stdout(io.StringIO()):
                status = back.main([str(path), "--out", str(out)])
            self.assertEqual(status, 2)
            self.assertFalse(out.exists())

    def test_inconsistent_or_missing_origin(self):
        changed = metadata(self.raw, source="jetson-i2c")
        changed["README.txt"] = changed["README.txt"].replace(b"fixture", b"jetson-i2c")
        with self.subTest("emulation"):
            self.reject(changed, False)
        for key in ("README.txt", "report.html", "imu_units.csv"):
            with self.subTest(key):
                self.reject({k: v for k, v in self.raw.items() if k != key})
        with self.subTest("readme"):
            self.reject({**self.raw, "README.txt": b"unknown"})

    def test_duplicate_keys_and_false_failure_are_not_valid_evidence(self):
        changed = self.raw.copy()
        changed["report.json"] = changed["report.json"].replace(
            b"{", b'{"source":"jetson-i2c",', 1
        )
        with self.subTest("source"):
            self.reject(changed)
        with self.subTest("failure"):
            self.reject(metadata(self.raw, failure=False))
        with self.subTest("manifest"), TemporaryDirectory() as folder:
            p = Path(folder) / "ambiguous.zip"
            package(p, self.raw, lambda h: h.replace(b"{", b'{"report.json":"",', 1))
            with self.assertRaises((duck.Stop, ValueError)):
                back.readzip(p)

    def test_each_sample_table_must_be_complete(self):
        for name in ("imu_raw.csv", "imu_units.csv", "imu_estimated.csv", "clock_with_imu.csv"):
            rows = self.raw[name].splitlines(keepends=True)
            del rows[700]
            with self.subTest(table=name):
                self.reject({**self.raw, name: b"".join(rows)})

    def test_immediate_start_deadline_must_match_recorded_wake(self):
        first_due = back.csvrows(self.raw["clock_with_imu.csv"], duck.TICKS)[0][1]
        device = json.loads(self.raw["report.json"])["device"]
        for entry in (
            dict(fifo_start="immediate"),
            dict(first_tick_deadline_ns=first_due),
            dict(fifo_start="immediate", first_tick_deadline_ns=first_due + 1),
        ):
            with self.subTest(entry=entry):
                self.reject(metadata(self.raw, device={**device, **entry}))

    def test_renamed_and_repacked_copy_do_not_establish_independence(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / field.NAMES[0]).write_bytes(b"synthetic")
            a, b = (folder / k for k in field.NAMES[1:])
            package(a, self.raw)
            b.write_bytes(a.read_bytes())
            with self.assertRaisesRegex(ValueError, "完全相同"):
                field.source_hashes(folder)
            package(folder / "copy.zip", dict(reversed(self.raw.items())))
            b.write_bytes((folder / "copy.zip").read_bytes())
            self.assertNotEqual(field.source_hashes(folder)[a.name], field.source_hashes(folder)[b.name])
            for p in (a, b):
                self.reject(back.readzip(p), False)

    def test_faulty_mass_sheet(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "mass01.csv"
            for values in (("2850", "", "2850"), ("2.85",) * 3, ("2850", "2860", "2850")):
                sheet = field.weigh_in.template("single")
                for row in sheet[2:-2]:
                    row[1] = "确认"
                sheet[-2][1] = "1"
                sheet[-1][1:4] = values
                with p.open("w", encoding="utf8", newline="") as out:
                    csv.writer(out).writerows(sheet)
                with self.subTest(values=values), self.assertRaises(ValueError):
                    field.mass_input(p)


@unittest.skipUnless(all(find_spec(k) for k in ("mujoco", "numpy")), "lab packages")
class CheckOnly(unittest.TestCase):
    """Exercise the CLI and scheduler without building a bank or starting physics."""

    def setUp(self):
        from tools import stream_field as sf

        self.sf = sf
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.base = self.root / "private"
        self.base.mkdir()
        self.out = self.base / "checked"
        self.real_args = ["--root", str(self.base), "--axes=x,y,z", "--scale-error-g", "2"]

    def cli(self, args, expected):
        argv = ["stream_field.py", *args, "--out", str(self.out)]
        msg = io.StringIO()
        with (
            patch.object(sys, "argv", argv),
            patch.object(field, "ROOT", self.root),
            patch.object(self.sf.trial, "learn") as fit,
            patch.object(self.sf.engine, "build") as build,
            patch.object(self.sf, "single") as step,
            patch.object(duck, "Adapter", side_effect=AssertionError("no device")),
            redirect_stdout(msg),
            redirect_stderr(msg),
        ):
            try:
                status = self.sf.main()
            except SystemExit as result:
                status = result.code
            for call in (fit, build, step):
                call.assert_not_called()
        self.message = msg.getvalue()
        self.assertEqual(status, expected, self.message)
        if expected == 2:
            self.assertFalse(self.out.exists())
            return
        self.assertEqual([p.name for p in self.out.iterdir()], ["report.json"])
        report = json.loads((self.out / "report.json").read_text(encoding="ascii"))
        self.assertEqual(report["expected"], 0)
        for key in ("hardware_output", "authorizes_motion", "real_motion_data"):
            self.assertIs(report[key], False)
        return report

    def controlled(self, fault=None):
        # Feed generated results at the inputs boundary. Never label a ZIP as genuine.
        f = self.sf
        t = f.timing
        z = f.np.arange(21000).reshape(-1, 3) * 1e-6
        series = {"A": z, "B": -z}
        samples = [
            t.Sample(i, 5 * i * t.MS, (5 * i + 1) * t.MS, tuple(map(float, row)))
            for i, row in enumerate(z)
        ]
        ticks = [t.Tick(i, (10 * i + 2) * t.MS, 0, 0) for i in range(3500)]
        a = t.replay(samples, ticks)
        self.assertEqual(a["status"], "OBSERVED", a)
        if fault == "wake_late":
            ticks[123] = t.Tick(123, ticks[123].when_ns + 2000001, 0, 2000001)
        elif fault == "sequence_gap":
            del samples[51]
        elif fault == "receive_delay":
            s = samples[44]
            samples[44] = t.Sample(44, s.sample_ns, s.sample_ns + 8000001, s.gyro_dps)
        b = t.replay(samples, ticks)
        details = dict(source="stationary_archives", timeline={"A": a, "B": b})
        weight = field.weigh_in.measure("single", [1], [(2850,), (2851,), (2850,)])
        return weight, series, details

    def test_check_only_with_actual_synthetic_archives(self):
        self.out = self.root / "runs" / "demo"
        report = self.cli(["--demo", "--check-only"], 1)
        self.assertEqual(report["source_kind"], "synthetic_demo")
        self.assertEqual(report["status"], "RECHECK")
        for timeline in report["timeline"].values():
            self.assertEqual(timeline["fault"]["reason"], "receive_delay")

    def test_two_file_cli_rejects_copies_and_fake_origin_before_lookup(self):
        # No mocks on the file readers, source checks or mass sheet.
        sheet = field.weigh_in.template("single")
        for row in sheet[2:-2]:
            row[1] = "确认"
        sheet[-2][1] = "1"
        sheet[-1][1:4] = ["2850", "2851", "2850"]
        with (self.base / field.NAMES[0]).open("w", encoding="utf8", newline="") as out:
            csv.writer(out).writerows(sheet)
        source, _ = fixture(self.root / "synthetic", duration=35)
        a, b = (self.base / k for k in field.NAMES[1:])
        a.write_bytes(source.read_bytes())
        b.write_bytes(a.read_bytes())
        self.cli([*self.real_args, "--check-only"], 2)
        self.assertIn("完全相同", self.message)
        raw = back.readzip(source)
        path = self.root / "repacked.zip"
        package(path, dict(reversed(raw.items())))
        b.write_bytes(path.read_bytes())
        self.cli([*self.real_args, "--check-only"], 2)
        self.assertIn("合成", self.message)
        path = self.root / "mislabeled.zip"
        package(path, metadata(raw, source="jetson-i2c"))
        a.write_bytes(path.read_bytes())
        for args in (["--check-only"], ["--policy", "s40", "--bank", "unused"]):
            self.cli([*self.real_args, *args], 2)
            self.assertIn("来源", self.message)
        self.assertEqual(a.read_bytes(), path.read_bytes())

    def test_demo_sheet_cannot_replace_the_manual_one(self):
        weight, series, details = self.controlled()
        weight.update(source="synthetic_demo", status="DEMO_ONLY")
        with patch.object(self.sf, "inputs", return_value=(weight, series, details)):
            self.cli([*self.real_args, "--check-only"], 2)

    def test_only_report_on_clean_generated_schedule(self):
        with patch.object(self.sf, "inputs", return_value=self.controlled()):
            report = self.cli([*self.real_args, "--check-only"], 0)
        self.assertEqual(report["status"], "INPUTS_CHECKED")
        self.assertEqual(report["source_kind"], "unverified_stationary_inputs")
        self.assertEqual(report["masses_g"]["max"], 2853.5)
        self.assertIs(report["check_only"], True)

    def test_timeout_or_missing_sample_never_reaches_physics(self):
        for fault in ("wake_late", "sequence_gap", "receive_delay"):
            for only in (True, False):
                self.out = self.base / f"{fault}-{int(only)}"
                flags = ["--check-only"] if only else ["--policy", "s40", "--bank", "unused"]
                with self.subTest(fault=fault, only=only), patch.object(
                    self.sf, "inputs", return_value=self.controlled(fault)
                ):
                    report = self.cli([*self.real_args, *flags], 1)
                    self.assertEqual(report["status"], "RECHECK")
                    self.assertEqual(report["timeline"]["B"]["fault"]["reason"], fault)

    def test_invalid_options_scale_and_duplicate_samples_make_no_report(self):
        with patch.object(self.sf, "inputs", return_value=self.controlled()):
            for extra in ([], ["--bank", "bank"], ["--check-only", "--bank", "bank"],
                          ["--check-only", "--policy", "s40"], ["--check-only", "--augment", "unused"]):
                with self.subTest(extra=extra):
                    self.cli([*self.real_args, *extra], 2)
            for err in ("0", "-1", "nan", "inf", "500"):
                with self.subTest(err=err):
                    self.cli([*self.real_args[:-1], err, "--check-only"], 2)
        weight, series, details = self.controlled()
        series["B"] = series["A"].copy()
        with patch.object(self.sf, "inputs", return_value=(weight, series, details)):
            self.cli([*self.real_args, "--check-only"], 2)


if __name__ == "__main__":
    unittest.main()
