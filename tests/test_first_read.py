"""The commissioning entry point must be offline by default."""

import contextlib
import csv
import io
import json
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from tools import first_read as fr


class FirstRead(TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_wch_filename_and_alias_never_open_a_device(self):
        import fnmatch

        devices = {
            "/dev/ttyCH343USB7": "/dev/ttyCH343USB7",
            "/dev/ttyCH343USB7.bad": "/dev/ttyCH343USB7.bad",
            "/dev/ttyUSB0": "/dev/ttyUSB0",
            "/dev/ttyACM1": "/dev/ttyACM1",
            "/dev/serial/by-id/link": "/dev/ttyCH343USB7",
            "/dev/serial/by-id/elsewhere": "/tmp/ttyCH343USB0",
            "/dev/ttyCH343USB8": "/dev/ttyCH343USB8",
        }

        def path(k, v):
            name, real = mock.MagicMock(), mock.MagicMock()
            name.__str__.return_value = k
            real.__str__.return_value = v
            real.is_char_device.return_value = not v.endswith("8")
            name.resolve.return_value = real
            return name

        files = {k: path(k, v) for k, v in devices.items()}
        with mock.patch.object(fr, "Path") as cls:
            cls.return_value.glob.side_effect = lambda pat: [
                f for key, f in files.items() if fnmatch.fnmatchcase(key, "/dev/" + pat)
            ]
            self.assertEqual(
                fr.list_ports(),
                {
                    k: devices[k]
                    for k in (
                        "/dev/ttyCH343USB7",
                        "/dev/ttyUSB0",
                        "/dev/ttyACM1",
                        "/dev/serial/by-id/link",
                    )
                },
            )
        for f in files.values():
            f.open.assert_not_called()
            f.resolve.return_value.open.assert_not_called()

    def test_offline_and_enumeration(self):
        with (
            mock.patch.object(fr, "list_ports", return_value={}) as ports,
            mock.patch.object(fr.subprocess, "run") as runner,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with mock.patch("sys.argv", ["first_read.py"]):
                self.assertEqual(fr.main(), 0)
            ports.assert_not_called()
            with mock.patch("sys.argv", ["first_read.py", "--list"]):
                self.assertEqual(fr.main(), 0)
            ports.assert_called_once()
            runner.assert_not_called()

    def test_no_pipe(self):
        with (
            mock.patch.object(fr.sys.stdin, "isatty", return_value=False),
            mock.patch.object(fr, "self_test") as test,
        ):
            with self.assertRaises(ValueError):
                fr.live()
            test.assert_not_called()

    def test_wrong_id_voltage_or_bus(self):
        baseline = ["L1", "STS3250", 11, 1000000, 9.0, {"P": "Q"}, "P"]
        self.assertEqual(fr.validate(*baseline), "LEG")
        for idx, value in (
            (0, "L5"),
            (1, "XL330-M288"),
            (2, 254),
            (2, True),
            (3, 4000000),
            (4, 12.1),
            (4, float("nan")),
            (5, {}),
            (6, "Q"),
        ):
            args = baseline.copy()
            args[idx] = value
            with self.assertRaises(ValueError):
                fr.validate(*args)
        baseline[0:2] = ["N0", "XL430-W250"]
        self.assertEqual(fr.validate(*baseline), "NECK")
        baseline[0:2] = ["H2", "XL330-M288"]
        with self.assertRaises(ValueError):
            fr.validate(*baseline)
        baseline[4] = 5.0
        self.assertEqual(fr.validate(*baseline), "HEAD")
        for axis, model, low, high in (
            ("L1", "STS3250", 6, 12),
            ("H2", "XL330-M288", 3.7, 6),
            ("N0", "XL430-W250", 6.5, 12),
        ):
            for v in (low, high):
                with self.subTest(axis=axis, v=v), self.assertRaises(ValueError):
                    fr.validate(axis, model, 11, 57600, v, {"P": "Q"}, "P")
            if axis[0] in "HN":
                with self.assertRaises(ValueError):
                    fr.validate(
                        axis, model, 11, 4500000, (low + high) / 2, {"P": "Q"}, "P"
                    )
                self.assertIn(
                    fr.validate(
                        axis, model, 11, 4000000, (low + high) / 2, {"P": "Q"}, "P"
                    ),
                    ("HEAD", "NECK"),
                )
        baseline[2] = 253
        with self.assertRaises(ValueError):
            fr.validate(*baseline)

    def test_query_choices(self):
        for kind in ("HEAD", "NECK", "LEG"):
            args = fr.read_args(kind, 11, 57600, "P", self.root)
            self.assertIn("--stationary" if kind == "LEG" else "--servo", args)
            self.assertNotIn("--write", args)
            self.assertEqual(args.count("P"), 1)

    def test_malformed_dependency_never_accepted(self):
        target = self.root / "wheels"
        self.assertEqual(fr.runtime(target)[0][-1], "-B")
        target.mkdir()
        with self.assertRaises(ValueError):
            fr.runtime(target)
        for name in fr.WHEELS:
            (target / name).write_text("example")
        with self.assertRaises(ValueError):
            fr.runtime(target)

    def test_snapshot_requires_clean_result(self):
        row = dict(
            id=22,
            expected="XL330-M288",
            issues=[],
            torque_enable_raw=0,
            homing_offset_raw=-5,
            homing_offset_hex="fbffffff",
            model_number=1200,
            id_readback=22,
            baud_readback=57600,
            protocol_type=2,
            registered_instruction=0,
            hardware_error_raw=0,
            moving_raw=0,
            velocity_raw=0,
            bus_watchdog_raw=0,
            torque_end_raw=0,
            configured_position_range=[0, 4095],
            transactions_ms=[1],
            position_ticks=123,
            voltage_V=5.0,
        )
        path = self.root / "dxl.json"

        def write():
            path.write_text(
                json.dumps(
                    dict(
                        servos=[row],
                        baud=57600,
                        snapshot_only=True,
                        authorizes_motion=False,
                    )
                ),
                encoding="utf8",
            )

        write()
        self.assertEqual(fr.summarize("HEAD", self.root, 22), ([1], [123], [5.0]))
        with self.assertRaises(ValueError):
            fr.summarize("NECK", self.root, 22)
        for key, value in (
            ("id_readback", 3),
            ("torque_enable_raw", False),
            ("issues", ""),
            ("homing_offset_raw", 5),
            ("homing_offset_hex", "ffffffff"),
            ("homing_offset_hex", None),
            ("configured_position_range", [False, 4095]),
            ("model_number", 1060),
            ("baud_readback", 0),
            ("registered_instruction", 1),
            ("hardware_error_raw", 1),
            ("velocity_raw", 1),
            ("moving_raw", 1),
            ("bus_watchdog_raw", 255),
            ("torque_end_raw", 1),
            ("protocol_type", 22),
            ("configured_position_range", [124, 4000]),
            ("voltage_V", 7),
            ("transactions_ms", []),
        ):
            old = row[key]
            row[key] = value
            write()
            with self.subTest(key=key), self.assertRaises(ValueError):
                fr.summarize("HEAD", self.root, 22)
            row[key] = old
        row["issues"] = ["torque_on_goal"]
        write()
        with self.assertRaises(ValueError):
            fr.summarize("HEAD", self.root, 22)

    def test_sts_metadata_rows(self):
        meta = dict(
            stationary_screen=True,
            authorizes_motion=False,
            ids=[13],
            errors=0,
            records=2,
            baud=1000000,
            config={
                "13": dict(
                    id=13,
                    baud_readback=1000000,
                    phase=0,
                    raw_hex="00" * 40,
                    position_offset_raw=0,
                    reply_error_raw=0,
                    mode=0,
                    resolution=1,
                    lower_count=0,
                    upper_count=4095,
                )
            },
        )
        path = self.root / "leg.metadata.json"
        path.write_text(json.dumps(meta))
        with (self.root / "leg.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                (
                    "id,error,issues,torque_enable_raw,transaction_ms,position_raw,voltage_V,"
                    "torque_error_raw,torque_end_raw,torque_end_error_raw,pending_write_raw,"
                    "moving_raw,status_raw,reply_error_raw,velocity_raw"
                ).split(",")
            )
            writer.writerows(
                [[13, "", "", 0, 1.0, 123, 9.0, 0, 0, 0, 0, 0, 0, 0, 0]] * 2
            )
        self.assertEqual(fr.summarize("LEG", self.root, 13)[0], [1, 1])
        for k, v in (
            ("interrupted", True),
            ("records", 4),
            ("stop_reason", "error"),
            ("errors", 1),
            ("errors", False),
            ("config", {"13": {**meta["config"]["13"], "position_offset_raw": 8192}}),
            ("config", {"13": {**meta["config"]["13"], "mode": False}}),
            ("baud", 57600),
            ("config", {}),
        ):
            path.write_text(json.dumps({**meta, k: v}))
            with self.assertRaises(ValueError):
                fr.summarize("LEG", self.root, 13)

    def test_review_never_means_power_or_motion_permission(self):
        self.assertEqual(fr.review_flags([123, 123], [9.0, 9.0], 9.0), [])
        self.assertIn(
            "position_drift_review", fr.review_flags([123, 124], [9.0, 9.0], 9.0)
        )
        self.assertIn(
            "voltage_change_review", fr.review_flags([123, 123], [9.0, 8.8], 9.0)
        )
        self.assertIn("meter_discrepancy_review", fr.review_flags([123], [6.2], 9.0))
        self.assertEqual(fr.review_flags([123], [8.9], 9.0), [])
        self.assertIn("meter_discrepancy_review", fr.review_flags([123], [8.9], 9.01))

    def test_motion_review_does_not_hide_torque_or_hardware_errors(self):
        path = self.root / "dxl.json"
        for issues, expected in [
            (["velocity_review"], True),
            (["motion_review", "velocity_review"], True),
            (["motion_review", "torque_enabled"], False),
            (["hardware_error"], False),
            ([], False),
        ]:
            path.write_text(json.dumps({"servos": [{"issues": issues}]}))
            self.assertEqual(fr.review_only("HEAD", self.root), expected)
        path = self.root / "leg.metadata.json"
        for why, expected in [
            ("velocity_review", True),
            ("velocity_review,device_error", False),
            ("torque_not_confirmed_off", False),
            ("", False),
        ]:
            path.write_text(json.dumps({"stop_reason": why}))
            self.assertEqual(fr.review_only("LEG", self.root), expected)
