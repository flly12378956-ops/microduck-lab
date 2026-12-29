"""Synthetic, temporary local dossiers. No ports, no output to actual private data."""

import contextlib
import csv
import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from bench import check_axes
from tools import crosscheck as cc
from tools import two_point


def put(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf8", newline="\n")


def csv_table(path, fields, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def capture(original, key, ident, model, rate, n):
    """An isolated fixture reads a position deliberately far from the assembled q0."""
    folder = original / f"{key}_20261218_165501_{n:06d}"
    folder.mkdir(parents=True)
    leg = key[0] in "LR"
    voltage = 9.0 if leg else (5.0 if key[0] == "H" else 11.1)
    pos = 1020
    if leg:
        mem = bytearray(40)
        mem[:7] = bytes([1, 2, 0, 3, 4, ident, 0])
        mem[9:13] = bytes.fromhex("f401ac0d")  # [500, 3500]
        mem[13:16] = bytes([70, 120, 60])
        mem[30] = 1
        mem[31:33] = bytes.fromhex("3412")
        conf = dict(
            firmware=[1, 2],
            model_word=1027,
            servo_revision=[3, 4],
            model_confirmed=False,
            baud_index=0,
            baud_readback=1000000,
            baud_requested=1000000,
            id=ident,
            phase=0,
            p_register=0,
            d_register=0,
            i_register=0,
            position_offset_raw=0x1234,
            resolution=1,
            mode=0,
            lower_count=500,
            upper_count=3500,
            temp_limit_C=70,
            max_voltage_V=12.0,
            min_voltage_V=6.0,
            raw_hex=mem.hex(),
            gain_units="register values, NOT MuJoCo Nm/rad",
            model_angle_calibrated=False,
            reply_error_raw=0,
            transaction_ms=1.0,
        )
        put(
            folder / "leg.metadata.json",
            dict(
                authorizes_motion=False,
                commanded_motion=False,
                stationary_screen=True,
                port="/dev/ttyUSB999",
                baud=rate,
                ids=[ident],
                requested_hz=5.0,
                config={str(ident): conf},
                records=15,
                errors=0,
                elapsed_s=3.001,
            ),
        )
        rows = []
        for i in range(15):
            t = i * 0.2 + 0.02
            rows.append(
                dict(
                    host_received_monotonic_s=1000 * n + t,
                    elapsed_s=t,
                    id=ident,
                    transaction_ms=1.0,
                    reply_error_raw=0,
                    position_raw=pos,
                    encoder_degrees=89.6484375,
                    velocity_raw=0,
                    velocity_rpm=0.0,
                    load_raw=0,
                    voltage_V=9.0,
                    temperature_C=30,
                    status_raw=0,
                    moving_raw=0,
                    goal_raw=0,
                    current_raw=0,
                    current_mA=0.0,
                    feedback_hex="fc03000000005a1e00000000000000",
                    error="",
                    torque_enable_raw=0,
                    torque_error_raw=0,
                    torque_ms=0.2,
                    pending_write_raw=0,
                    torque_end_raw=0,
                    torque_end_error_raw=0,
                    torque_end_ms=0.3,
                    issues="",
                )
            )
        csv_table(folder / "leg.csv", list(rows[0]), rows)
    else:
        head = key[0] == "H"
        dxl = dict(
            id=ident,
            expected=model,
            issues=[],
            transactions_ms=[1.0] * 14,
            homing_offset_raw=-5,
            homing_offset_hex="fbffffff",
            model_number=1200 if head else 1060,
            torque_enable_raw=0,
            baud_index=1,
            baud_readback=57600,
            protocol_type=2,
            firmware=46 if head else 45,
            id_readback=ident,
            drive_mode_raw=0,
            operating_mode=3,
            secondary_id=255,
            startup_configuration=0,
            configured_position_range=[500, 3500],
            registered_instruction=0,
            bus_watchdog_raw=0,
            moving_raw=0,
            velocity_raw=0,
            temp_C=30,
            voltage_V=voltage,
            configured_voltage_range_V=[3.5, 7.0] if head else [6.0, 14.0],
            configured_temp_limit_C=70,
            position_ticks=pos,
            hardware_error_raw=0,
            torque_end_raw=0,
        )
        put(
            folder / "dxl.json",
            dict(
                time_monotonic=1000.0 * n,
                snapshot_only=True,
                baud=rate,
                authorizes_motion=False,
                servos=[dxl],
            ),
        )
    put(
        folder / "review.json",
        dict(
            axis=key,
            model_entered=model,
            id_entered=ident,
            baud=rate,
            status="READ_ONLY",
            review_flags=[],
            identity_scope="STS revision only, SKU unverified"
            if leg
            else "DXL model number",
            voltage_scope="0.1 V display increment only. No transient or brownout test.",
            no_load_V=voltage,
            readback_minmax_V=[voltage, voltage],
            raw_position_range=[pos, pos],
            requests=15 if leg else 14,
            host_rtt_ms=dict(p50=1.0, p95=1.0, max=1.0),
            timing_scope="STS feedback only" if leg else "one mixed DXL snapshot",
            authorizes_motion=False,
        ),
    )
    return folder


class CrosscheckTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "private"
        self.output = self.root / "review01"
        self.argv = ["--root", str(self.root), "--out", str(self.output)]
        self.copies = {}

    def tables(self):
        csv_table(self.root / "axes.csv", check_axes.HEADER, list(self.axes.values()))
        csv_table(self.root / "two.csv", two_point.FIELDS, list(self.two.values()))

    def complete(self):
        self.axes, self.two = {}, {}
        for n, (key, label, family, bus) in enumerate(check_axes.AXES, 1):
            ident = n if bus == "LEG" else n - 10  # Reuse between buses only.
            rate = 1000000 if bus == "LEG" else 57600
            model = {
                "STS3250": "STS3250",
                "XL430": "XL430-W250",
                "XL330": "XL330-M288",
            }[family]
            original = capture(self.root / "first_read", key, ident, model, rate, n)
            self.copies[key] = self.root / "selected" / original.name
            shutil.copytree(original, self.copies[key])
            direction = 1 if n % 2 else -1
            self.axes[key] = dict(
                zip(
                    check_axes.HEADER,
                    [
                        key,
                        label,
                        family,
                        bus,
                        ident,
                        rate,
                        2100,
                        direction,
                        1300,
                        2900,
                        4096,
                        "privatePhoto" + key,
                        "proofB" + key,
                        model if bus == "LEG" else model + "-T",
                        "ref=PY",
                    ],
                )
            )
            second = 1828 if direction == 1 else 1572
            self.two[key] = dict(
                position=key,
                source="LAB",
                mode="DIRECT_SINGLE",
                cpr=4096,
                positive_ref="PY",
                a_deg=8,
                a_u_deg=0.05,
                a_raw=1700,
                a_repeat=1700,
                b_deg=19.25,
                b_u_deg=0.05,
                b_raw=second,
                b_repeat=second,
                count_u=1,
                path="CLEAR",
                proof_a="proofA" + key,
                proof_b="proofB" + key,
                proof_path="proofPath" + key,
            )
        self.tables()

    def modify(self, key, name, fn, original=True):
        dest = self.copies[key]
        data = json.loads((dest / name).read_text(encoding="utf8"))
        fn(data)
        put(dest / name, data)
        if original:
            put(self.root / "first_read" / dest.name / name, data)

    def report(self, expected=1):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch("subprocess.run", side_effect=AssertionError),
        ):
            self.assertEqual(cc.main(self.argv), expected)
        data = json.loads((self.output / "report.json").read_text(encoding="utf8"))
        self.assertIs(data["authorizes_motion"], False)
        self.assertIs(data["hardware_access"], False)
        self.assertEqual(len(data["rows"]), 15)
        html = (self.output / "index.html").read_text(encoding="utf8")
        for token in (
            "privatePhoto",
            "proofB",
            "ttyUSB",
            "<script",
            "20261218",
            "2098",
        ):
            self.assertNotIn(token, html + str(data))
        return {r["position"]: r for r in data["rows"]}

    def test_empty_tree_produces_fifteen_actionable_rows_without_hardware(self):
        rows = self.report()
        self.assertTrue(all(r["state"] == "INCOMPLETE" for r in rows.values()))
        self.assertIn("axes.csv", str(rows["L0"]))
        self.assertIn("two.csv", str(rows["L0"]))
        self.assertIn("selected", str(rows["L0"]))
        self.assertEqual(set(self.root.iterdir()), {self.output})

    def test_wch_and_names_remain_compatible_with_first_read(self):
        self.complete()
        self.modify(
            "L0", "leg.metadata.json", lambda m: m.update(port="/dev/ttyCH343USB0")
        )
        self.modify(
            "R1",
            "leg.metadata.json",
            lambda m: m.update(port="/dev/serial/by-path/usb-3:2.0"),
        )
        self.modify(
            "L2", "leg.metadata.json", lambda m: m.update(port="/dev/ttyUSB0.bak")
        )
        self.modify(
            "R3",
            "leg.metadata.json",
            lambda m: m.update(port="/dev/serial/by-id/../else"),
        )
        rows = self.report()
        for k in ("L0", "R1"):
            self.assertEqual(rows[k]["state"], "CONSISTENT")
        for k in ("L2", "R3"):
            self.assertNotEqual(rows[k]["state"], "CONSISTENT")

    def test_all_consistent_without_equating_q0_to_fixture_or_second_mark(self):
        self.complete()
        rows = self.report(0)
        self.assertTrue(all(r["state"] == "CONSISTENT" for r in rows.values()))
        self.assertIn("不能", (self.output / "index.html").read_text(encoding="utf8"))

    def test_detects_stale_or_modified_summary_even_if_recomputed_from_matching_copies(
        self,
    ):
        self.complete()
        self.modify("L0", "review.json", lambda d: d.update(no_load_V=9.01), False)
        self.modify("L1", "review.json", lambda d: d.update(requests=2))
        self.modify("H0", "review.json", lambda d: d["host_rtt_ms"].update(p95=0.5))
        self.modify(
            "H2", "review.json", lambda d: d.update(raw_position_range=[2100, 2100])
        )
        self.modify("N1", "review.json", lambda d: d.update(authorizes_motion=True))
        rows = self.report()
        for k in ("L0", "L1", "H0", "H2", "N1"):
            self.assertEqual(rows[k]["state"], "HOLD", k)

    def test_raw_flags_and_brownout_discrepancy_dominate_clean_summary(self):
        self.complete()
        self.modify("L0", "review.json", lambda d: d.update(no_load_V=11.9))
        self.modify(
            "L1", "leg.metadata.json", lambda d: d["config"]["2"].update(phase=16)
        )
        self.modify("R0", "leg.metadata.json", lambda d: d.update(interrupted=True))
        self.modify(
            "N0", "dxl.json", lambda d: d["servos"][0].update(registered_instruction=1)
        )
        self.modify(
            "N1", "dxl.json", lambda d: d["servos"][0].update(startup_configuration=2)
        )
        self.modify("H0", "dxl.json", lambda d: d["servos"][0].update(secondary_id=2))
        self.modify("H1", "dxl.json", lambda d: d["servos"][0].update(operating_mode=4))
        self.modify("H2", "dxl.json", lambda d: d["servos"][0].update(torque_end_raw=1))
        rows = self.report()
        for k in ("L0", "L1", "R0", "N0", "N1", "H0", "H1", "H2"):
            self.assertEqual(rows[k]["state"], "HOLD", k)

    def test_count_direction_basis_model_id_rate_reference_must_match(self):
        self.complete()
        for k, attr, val in (
            ("L0", "正向符号", -1),
            ("L1", "备注", "ref=NZ"),
            ("L2", "ID", 98),
            ("L3", "下限计数", 100),
            ("L4", "上限计数", 3600),
            ("N0", "型号全称", "XL430-W250"),
            ("N1", "第二点日志编号", "other"),
            ("H0", "波特率", 9600),
            ("H1", "零点q0", 1300),
            ("H2", "每圈计数", 2048),
        ):
            self.axes[k][attr] = val
        self.two["R0"]["source"] = "DEMO"
        self.two["R1"]["path"] = "REVIEW"
        self.two["R2"]["a_repeat"] = "1702"
        self.tables()
        rows = self.report()
        for k in (
            "L0",
            "L1",
            "L2",
            "L3",
            "L4",
            "N0",
            "N1",
            "H0",
            "H1",
            "H2",
            "R0",
            "R1",
            "R2",
        ):
            self.assertEqual(rows[k]["state"], "HOLD", k)

    def test_duplicate_axis_ambiguous_origin_and_read_reuse(self):
        self.complete()
        current = self.copies["L0"]
        shutil.copytree(current, current.with_name("L0_20261218_165502_000001"))
        current = self.copies["L1"]
        for d in (current, self.root / "first_read" / current.name):
            shutil.copyfile(self.copies["L2"] / "leg.csv", d / "leg.csv")
        self.modify("N1", "dxl.json", lambda d: d.update(time_monotonic=11000.0))
        rows = self.report()
        for k in ("L0", "L1", "L2", "N0", "N1"):
            self.assertEqual(rows[k]["state"], "HOLD", k)

    def test_missing_original_and_partial_folders_are_not_verified(self):
        self.complete()
        folder = self.copies["L0"]
        (self.root / "first_read" / folder.name).rename(self.root / "archive")
        (self.copies["H1"] / "review.json").unlink()
        self.axes["R1"]["ID"] = ""
        self.two["R2"]["a_deg"] = ""
        self.tables()
        rows = self.report()
        for key in ("L0", "H1", "R1", "R2"):
            self.assertNotEqual(rows[key]["state"], "CONSISTENT")
        self.assertIn("ID", str(rows["R1"]))
        self.assertIn("a_deg", str(rows["R2"]))

    def test_malformed_or_unknown_files_never_export_user_text(self):
        self.complete()
        self.axes["L0"]["位置代号"] = "<script>privatePhoto</script>"
        self.tables()
        (self.root / "selected" / "opaque").mkdir()
        self.assertTrue(all(r["state"] != "CONSISTENT" for r in self.report().values()))

    def test_rejects_reused_destination_and_input_directory_as_output(self):
        self.complete()
        self.output.mkdir()
        for dst in (
            self.output,
            self.root / "selected" / "review01",
            self.root / "first_read" / "review01",
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cc.main([*self.argv[:-1], str(dst)]), 2)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_symlink_does_not_serve_as_a_second_copy(self):
        self.complete()
        path = self.copies["R0"] / "review.json"
        original = self.root / "first_read" / path.parent.name / path.name
        path.unlink()
        try:
            os.symlink(original, path)
        except OSError:
            self.skipTest("Symbolic links are not available here")
        self.assertEqual(self.report()["R0"]["state"], "HOLD")

    def test_missing_or_conflicting_basis_and_reused_assembled_reference(self):
        self.complete()
        self.axes["L0"]["备注"] = "未测"
        self.axes["L1"]["备注"] = "ref=PY ref=PX"
        self.axes["L2"]["基准照片编号"] = "proofAL2"
        self.two["N0"]["positive_ref"] = "NY"
        self.tables()
        rows = self.report()
        self.assertEqual(rows["L0"]["state"], "INCOMPLETE")
        for key in ("L1", "L2", "N0"):
            self.assertEqual(rows[key]["state"], "HOLD", key)

    def test_explicitly_synthetic_or_pty_sources_do_not_count_as_ordinary_archives(
        self,
    ):
        self.complete()
        self.modify("H1", "dxl.json", lambda d: d.update(source="synthetic_pty"))
        self.modify("R2", "leg.metadata.json", lambda d: d.update(source="DEMO"))
        self.modify("R4", "leg.metadata.json", lambda d: d.update(port="/dev/pts/9"))
        rows = self.report()
        for key in ("H1", "R2", "R4"):
            self.assertEqual(rows[key]["state"], "HOLD", key)

    def test_mixed_bus_rates_block_every_member_even_before_manual_entry(self):
        self.complete()
        self.modify("N1", "review.json", lambda d: d.update(baud=115200))

        def alter(d):
            d["baud"] = 115200
            d["servos"][0].update(baud_index=2, baud_readback=115200)

        self.modify("N1", "dxl.json", alter)
        for rate in ("", 115200):
            self.axes["N1"]["波特率"] = rate
            self.tables()
            rows = {r["position"]: r for r in cc.inspect(self.root)["rows"]}
            for key in self.axes:
                self.assertEqual(
                    rows[key]["state"], "CONSISTENT" if key[0] in "LR" else "HOLD", key
                )
                if key[0] in "HN":
                    self.assertIn("波特率", str(rows[key]["notes"]["single"]))

    def test_fixture_checks_hardware_limits_not_assembled_limits(self):
        self.complete()
        # Device limits 500..3500. Fixture readings may differ from assembled limits.
        for key, a, b in [
            ("L0", 200, 328),
            ("L1", 628, 500),
            ("L2", 3372, 3500),
            ("L3", 629, 501),
            ("L4", 3371, 3499),
            ("N0", 400, 528),
            ("H0", 3400, 3528),
        ]:
            self.two[key].update(a_raw=a, a_repeat=a, b_raw=b, b_repeat=b)
        self.tables()
        rows = self.report()
        for key in ("L0", "L1", "L2", "N0", "H0"):
            self.assertEqual(rows[key]["state"], "HOLD", key)
            self.assertIn("夹具", str(rows[key]["notes"]["join"]))
        for key in ("L3", "L4"):
            self.assertEqual(rows[key]["state"], "CONSISTENT", key)

    def test_fixture_checks_even_with_missing_axes_table(self):
        self.complete()
        self.two["N0"].update(a_raw=200, a_repeat=200, b_raw=328, b_repeat=328)
        self.tables()
        (self.root / "axes.csv").unlink()
        rows = self.report()
        self.assertEqual(rows["N0"]["state"], "HOLD")
        self.assertEqual(rows["N1"]["state"], "INCOMPLETE")

    def test_cross_axis_assembled_reference_must_not_be_fixture_evidence(self):
        self.complete()
        for n, key in enumerate(("L0", "L1", "L2")):
            self.axes[key]["基准照片编号"] = self.two["R1"][
                ("proof_a", "proof_b", "proof_path")[n]
            ].upper()
        self.axes["H0"]["基准照片编号"] = self.axes["H1"]["基准照片编号"]
        self.tables()
        rows = self.report()
        for key in ("L0", "L1", "L2"):
            self.assertEqual(rows[key]["state"], "HOLD", key)
        self.assertEqual(rows["H0"]["state"], "CONSISTENT")

    def test_strict_snapshot_types_do_not_treat_false_as_zero(self):
        self.complete()
        changes = {
            "H0": {"torque_enable_raw": False},
            "H1": {"issues": ""},
            "H2": {"startup_configuration": False},
            "N0": {"drive_mode_raw": False},
            "N1": {"baud_index": True},
        }
        for key, patch in changes.items():
            self.modify(key, "dxl.json", lambda m: m["servos"][0].update(patch))
        self.modify(
            "L0", "leg.metadata.json", lambda m: m["config"]["1"].update(phase=False)
        )
        self.modify(
            "L1",
            "leg.metadata.json",
            lambda m: m["config"]["2"].update(firmware=[True, 2]),
        )
        self.modify("L2", "leg.metadata.json", lambda m: m.update(errors=False))
        rows = self.report()
        for key in (*changes, "L0", "L1", "L2"):
            self.assertEqual(rows[key]["state"], "HOLD", key)

    def test_offset_raw_bytes_and_position_mode_review(self):
        self.complete()
        self.modify("N0", "dxl.json", lambda m: m["servos"][0].pop("homing_offset_hex"))
        self.modify(
            "N1", "dxl.json", lambda m: m["servos"][0].update(homing_offset_raw=5)
        )
        self.modify(
            "H0",
            "dxl.json",
            lambda m: m["servos"][0].update(
                homing_offset_raw=-1025, homing_offset_hex="fffbffff"
            ),
        )
        self.modify(
            "H1",
            "dxl.json",
            lambda m: m["servos"][0].update(
                homing_offset_raw=-1024, homing_offset_hex="00fcffff"
            ),
        )
        self.modify(
            "H2",
            "dxl.json",
            lambda m: m["servos"][0].update(
                homing_offset_raw=1024, homing_offset_hex="00040000"
            ),
        )
        self.modify(
            "L0",
            "leg.metadata.json",
            lambda m: m["config"]["1"].update(position_offset_raw=0),
        )

        def alter(m):
            conf = m["config"]["2"]
            raw = bytearray.fromhex(conf["raw_hex"])
            raw[31:33] = bytes.fromhex("0020")
            conf.update(raw_hex=raw.hex(), position_offset_raw=8192)

        self.modify("L1", "leg.metadata.json", alter)
        rows = self.report()
        for key in ("L0", "L1", "N0", "N1", "H0"):
            self.assertEqual(rows[key]["state"], "HOLD", key)
        for key in ("L2", "H1", "H2"):
            self.assertEqual(rows[key]["state"], "CONSISTENT", key)

    def test_prior_sts_dump_and_legacy_xl_firmware_with_real_offset_bytes(self):
        self.complete()
        # STS 31..32 can be reconstructed from the unmodified 40-byte dump.
        self.modify(
            "L0",
            "leg.metadata.json",
            lambda m: m["config"]["1"].pop("position_offset_raw"),
        )
        for key, firmware in (("N0", 44), ("H2", 45)):
            self.modify(
                key,
                "dxl.json",
                lambda m: m["servos"][0].update(
                    firmware=firmware,
                    startup_configuration=None,
                    transactions_ms=[1.0] * 13,
                ),
            )
            self.modify(key, "review.json", lambda m: m.update(requests=13))
        # Truncate a first-read record even though the edited summary agrees.
        self.modify(
            "H0",
            "dxl.json",
            lambda m: m["servos"][0].update(transactions_ms=[1.0] * 13),
        )
        self.modify("H0", "review.json", lambda m: m.update(requests=13))
        rows = self.report()
        self.assertEqual(rows["H0"]["state"], "HOLD")
        for key in ("L0", "N0", "H2"):
            self.assertEqual(rows[key]["state"], "CONSISTENT", key)
