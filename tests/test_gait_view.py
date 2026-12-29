"""Synthetic local fixtures, independent of MuJoCo and browser installation."""

from pathlib import Path
import csv
from hashlib import sha256
import json
import tempfile
import unittest
from tools import gait_view as view


def fixture(dest, *, early=False, terrain="level"):
    dest.mkdir(parents=True)
    n = 4 if early else 1400
    motion = dest / "motion.csv"
    with motion.open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(view.COLUMNS)
        for k in range(n):
            writer.writerow(
                [
                    k * 10 + 0.5,
                    k * 10,
                    k * 0.01,
                    -2,
                    204,
                    31 if early else 6,
                    12,
                    15,
                    0,
                    0,
                    0,
                    1.38,
                    5,
                    5,
                    170,
                ]
            )
    times = [] if early else [1000, 1600, 2250, 2880]
    events = [dict(ms=t, side="RL"[k % 2], length_mm=21.1) for k, t in enumerate(times)]
    checks = [not early] * 7
    data = dict(
        source="offline_simulation",
        hardware_output=False,
        terrain=terrain,
        mode="nominal",
        mujoco="3.10.0",
        mu=0.8,
        seed=7,
        noise_dps=0,
        delay_ms=0,
        reference_delay_ms=0,
        trace_sha256=sha256(motion.read_bytes()).hexdigest(),
        outcome=dict(
            samples=n,
            mass_kg=2.8,
            stop_s=0.0305 if early else None,
            warnings=0,
            saturation_substeps=35 if early else 0,
            peak_abs_motor_Nm=1.38,
            peak_tilt_deg=31 if early else 6,
            dx_mm=(n - 1) * 0.01,
            dy_mm=0,
            peak_twist_deg=None if early else 0.39,
            peak_slip_mm=None if early else 0.68,
            first_twist_over_ms=None,
            twist_screen="unscored" if early else "within",
            landings=events,
            intervals_ms=[] if early else [600, 650, 630],
            screen=dict(zip(view.CHECKS, checks)),
            all_listed_checks=not early,
        ),
    )
    save(dest, data)
    return data


def save(dest, data):
    (dest / "result.json").write_text(json.dumps(data), encoding="utf8")


class GaitViewTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.src = self.root / "trial"
        self.out = self.root / "report.html"

    def test_compare_three_terrains_early_exit_and_real_timestamps(self):
        for t in view.TERRAINS:
            fixture(self.src / t, terrain=t, early=t == "strip")
        self.assertEqual(view.make([self.src], self.out), 3)
        raw = self.out.read_text(encoding="utf8")
        payload = raw.split('<script id="data" type="application/json">')[1].split(
            "</script>"
        )[0]
        records = json.loads(payload)
        self.assertEqual([q["terrain"] for q in records], list(view.TERRAINS))
        self.assertEqual(len(records[0]["frames"]), 1400)
        self.assertEqual(records[0]["events"][1], [1600, "L", 21.1])
        self.assertAlmostEqual(records[0]["frames"][-1][0], 13.99)
        self.assertEqual(records[0]["frames"][0][0], 0)
        self.assertTrue(all(records[0]["checks"]))
        self.assertEqual(records[-1]["events"], [])
        self.assertEqual(records[-1]["stop_s"], 0.0305)
        self.assertIsNone(records[-1]["peak_slip_mm"])
        self.assertFalse(any(records[-1]["checks"]))
        self.assertNotIn("__CASES__", raw)
        self.assertNotIn("fetch(", raw)
        self.assertNotIn(str(self.root), raw)
        self.assertNotIn("<script src=", raw)

    def test_protected_request_must_not_claim_arbitrary_fork(self):
        sample = fixture(self.src)
        sample.update(
            mode="third",
            request_ms=4820,
            switch={
                "trigger_ms": 4820,
                "switched": True,
                "too_late": False,
                "fork_ms": 5230,
                "planned_steps": 3,
            },
        )
        save(self.src, sample)
        item = view.read_case(self.src)
        self.assertEqual(
            (item["trigger"], item["fork"], item["branch"]), (4820, 5230, "third")
        )
        for patch in (
            {"fork_ms": 4000},
            {"planned_steps": 2},
            {"switched": False},
            {"too_late": True},
            {"trigger_ms": 4821},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                save(self.src, dict(sample, switch={**sample["switch"], **patch}))
                view.read_case(self.src)
        sample.update(
            mode="protected",
            switch={
                "trigger_ms": 4820,
                "switched": False,
                "too_late": True,
                "fork_ms": None,
            },
        )
        save(self.src, sample)
        self.assertTrue(view.read_case(self.src)["too_late"])
        self.assertIsNone(view.read_case(self.src)["fork"])

    def test_single_leaf_no_overwrite(self):
        fixture(self.src, early=True)
        self.assertEqual(view.make([self.src], self.out), 1)
        before = self.out.read_bytes()
        with self.assertRaises(FileExistsError):
            view.make([self.src], self.out)
        self.assertEqual(self.out.read_bytes(), before)
        with self.assertRaises(ValueError):
            view.make([self.src], self.root / "wrong.csv")

    def test_corrupt_trace_rejected(self):
        data = fixture(self.src, early=True)
        f = self.src / "motion.csv"
        f.write_bytes(f.read_bytes().replace(b"10.5,10,", b"11.5,10,"))
        with self.assertRaisesRegex(ValueError, "校验"):
            view.make([self.src], self.out)
        data["trace_sha256"] = sha256(f.read_bytes()).hexdigest()
        save(self.src, data)
        with self.assertRaisesRegex(ValueError, "时标"):
            view.make([self.src], self.out)
        self.assertFalse(self.out.exists())

    def test_bad_input_or_private_data_excluded(self):
        data = fixture(self.src, early=True)
        data["notes"] = "</script><script>alert(123)</script>"
        save(self.src, data)
        self.assertEqual(view.make([self.src], self.out), 1)
        self.assertNotIn("alert(123)", self.out.read_text(encoding="utf8"))
        for patch in (
            dict(hardware_output=True),
            dict(source="device"),
            dict(mujoco="</script>"),
            dict(seed=True),
            dict(mu=float("nan")),
            dict(mode="freeform"),
        ):
            save(self.src, {**data, **patch})
            with self.assertRaises(ValueError):
                view.collect([self.src])

    def test_inconsistent_summary_or_claim_rejected(self):
        data = fixture(self.src)
        for patch in (
            dict(samples=1399),
            dict(stop_s=0.123),
            dict(peak_abs_motor_Nm=0.1),
            dict(all_listed_checks=False),
            dict(intervals_ms=[1, 2, 3]),
            dict(peak_twist_deg=0.9),
            dict(saturation_substeps=8),
            dict(peak_slip_mm=3),
        ):
            save(self.src, {**data, "outcome": {**data["outcome"], **patch}})
            with self.assertRaises(ValueError):
                view.collect([self.src])
        self.assertFalse(self.out.exists())

    def test_no_partial_failed_bundle(self):
        fixture(self.src / "pulse", terrain="level", early=True)
        with self.assertRaises(ValueError):
            view.make([self.src], self.out)
        with self.assertRaises(ValueError):
            view.make([self.root / "empty"], self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
