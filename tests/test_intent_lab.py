"""Offline-only text intent tests using the repository task controller."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools import intent_lab as lab


class TestIntentLab(unittest.TestCase):
    def test_twenty_runs_and_no_actuator_payload(self):
        clips = lab.catalog()["clips"]
        self.assertEqual(sum(len(v) for v in clips.values()), 20)
        for cmd, cases in clips.items():
            for case, rows in cases.items():
                with self.subTest(command=cmd, case=case):
                    self.assertEqual([r["ms"] for r in rows], list(range(0, 700, 50)))
                    for row in rows:
                        self.assertIn(
                            row["action"], ("hold", "head_yaw", "capture", "stop")
                        )
                        self.assertEqual(
                            set(row),
                            {
                                "ms",
                                "age",
                                "event",
                                "x",
                                "seen",
                                "range",
                                "marked",
                                "action",
                                "reason",
                            },
                        )
                    if case == "正常":
                        self.assertNotIn("stop", [r["action"] for r in rows])
                    else:
                        first = next(
                            i for i, r in enumerate(rows) if r["action"] == "stop"
                        )
                        self.assertTrue(
                            all(r["action"] == "stop" for r in rows[first:])
                        )
                        self.assertFalse(any(r["marked"] for r in rows))

    def test_inspection_marks_exactly_one_synthetic_frame(self):
        for command, target in (("检查七号", "07"), ("检查十二号", "12")):
            rows = lab.play(command)
            captures = [r for r in rows if r["action"] == "capture"]
            self.assertEqual(len(captures), 1)
            self.assertEqual(captures[0]["seen"], target)
            self.assertGreaterEqual(captures[0]["ms"], 500)
            self.assertTrue(rows[-1]["marked"])
        person = lab.play("看向人")
        self.assertTrue(any(r["action"] == "head_yaw" for r in person))
        self.assertFalse(any(r["marked"] for r in person))

    def test_reappearance_is_not_restart(self):
        rows = lab.play("看向人", "遮挡再出现")
        self.assertEqual(rows[4]["reason"], "target_missing_or_changed")
        self.assertFalse(rows[4]["seen"])
        self.assertEqual(rows[7]["seen"], "人")
        self.assertEqual(rows[7]["action"], "stop")
        rows = lab.play("检查十二号", "标签换号")
        self.assertEqual((rows[4]["seen"], rows[-1]["seen"]), ("07", "12"))
        self.assertEqual(rows[-1]["action"], "stop")

    def test_stale_and_frozen(self):
        rows = lab.play("看向人", "旧帧")
        self.assertEqual((rows[4]["age"], rows[4]["reason"]), (350, "camera_stale"))
        frozen = lab.play("检查七号", "画面冻结")
        self.assertEqual(frozen[8]["age"], 250)
        self.assertEqual(frozen[8]["reason"], "await_new_image")
        self.assertEqual((frozen[9]["age"], frozen[9]["reason"]), (300, "camera_stale"))
        self.assertEqual((frozen[-1]["age"], frozen[-1]["action"]), (0, "stop"))

    def test_approach_blocked_with_or_without_range(self):
        a = lab.play("接近七号")
        self.assertTrue(all(r["action"] == "hold" for r in a))
        self.assertEqual(a[-1]["reason"], "forward_not_enabled")
        b = lab.play("接近七号", "缺测距")
        self.assertIsNone(b[2]["range"])
        self.assertEqual(
            (b[2]["action"], b[2]["reason"]), ("stop", "metric_range_or_error_missing")
        )

    def test_stop_and_disallowed_commands(self):
        self.assertEqual(lab.play(" 停止 ")[0]["reason"], "operator")
        for bad in (
            None,
            True,
            {},
            "",
            "7",
            "检查7号",
            "七号还是十二号",
            "检查七号。",
            "不停止",
            "停止并继续",
            "看向人然后前进",
            "检查七号\n接近七号",
            "跑过去",
            "解锁",
            "forward4",
            "constructor",
            "__proto__",
            "<script>alert(1)</script>",
            "看向\u200b人",
        ):
            with self.subTest(bad=bad):
                r = lab.play(bad)
                self.assertEqual(len(r), 1)
                self.assertEqual(
                    (r[0]["action"], r[0]["reason"]), ("stop", "not_allowed")
                )
        self.assertEqual(lab.play("看向人", "标签换号")[0]["reason"], "not_allowed")
        self.assertEqual(lab.play("检查十二号", "缺测距")[0]["reason"], "not_allowed")

    def test_unexpected_output_fails_closed(self):
        ctrl = lab.TaskController(allow_bursts=False)
        for unexpected in (
            dict(intent_only=False, action="hold", reason="target_centered"),
            dict(intent_only=True, action="forward4", reason="center_target"),
            dict(intent_only=True, action="hold", reason="target_centered", ticket=0),
            dict(intent_only=True, action="hold", reason="unknown"),
        ):
            with self.assertRaises(ValueError):
                lab.frame(unexpected, ctrl, {})
        ctrl.allow_bursts = True
        with self.assertRaises(ValueError):
            lab.frame(
                dict(intent_only=True, action="hold", reason="target_centered"),
                ctrl,
                {},
            )

    def test_page_contains_only_local_replay(self):
        page = lab.render()
        payload = page.split("const D=", 1)[1].split(";\n", 1)[0]
        self.assertEqual(json.loads(payload)["clips"], lab.catalog()["clips"])
        self.assertIn("connect-src 'none'", page)
        for banned in (
            "<script src=",
            "http://",
            "https://",
            "fetch(",
            "WebSocket",
            "getUserMedia",
            "navigator.serial",
            "innerHTML",
            "eval(",
            "forward4",
            "head_yaw_deg",
            "__PAYLOAD__",
        ):
            self.assertNotIn(banned, page)

    def test_cli_creates_one_file_and_no_overwrite(self):
        with (
            tempfile.TemporaryDirectory() as base,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(base) / "demo"
            args = ["--out", str(out)]
            self.assertEqual(lab.main(args), 0)
            self.assertEqual([p.name for p in out.iterdir()], ["index.html"])
            path = out / "index.html"
            self.assertEqual(path.read_text(encoding="utf8"), lab.render())
            path.write_text("prior", encoding="utf8")
            self.assertEqual(lab.main(args), 2)
            self.assertEqual(path.read_text(encoding="utf8"), "prior")


if __name__ == "__main__":
    unittest.main()
