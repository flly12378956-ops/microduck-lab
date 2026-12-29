"""Offline permission and node changes during a single-axis handoff."""

import contextlib
import io
import stat
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

from tools import first_read as fr

NODE = "/dev/ttyUSB123"
ALIAS = "/dev/serial/by-id/virtual-panel"
KEY = (23, 41, 99, 716)
PORTS = {ALIAS: NODE}


class PortPreflight(TestCase):
    def test_no_open_and_no_subprocess_in_listing(self):
        out = io.StringIO()
        with (
            mock.patch.object(fr, "list_ports", return_value=PORTS),
            mock.patch.object(fr, "Path") as path,
            mock.patch.object(fr.os, "access", return_value=False) as access,
            mock.patch.object(fr.subprocess, "run") as run,
            mock.patch("sys.argv", ["first_read.py", "--list"]),
            contextlib.redirect_stdout(out),
        ):
            leaf = path.return_value.resolve.return_value
            leaf.__str__.return_value = NODE
            leaf.stat.return_value = SimpleNamespace(
                st_mode=stat.S_IFCHR, st_dev=23, st_ino=41, st_rdev=99, st_ctime_ns=716
            )
            self.assertEqual(fr.main(), 0)
            self.assertIn("无读写权限", out.getvalue())
            access.assert_called_once_with(ALIAS, fr.os.R_OK | fr.os.W_OK)
            access.return_value = True
            self.assertEqual(fr.port_token(ALIAS, NODE), KEY)
            run.assert_not_called()
            path.return_value.open.assert_not_called()
            leaf.open.assert_not_called()

    def test_only_character_nodes_with_original_target(self):
        with (
            mock.patch.object(fr, "Path") as path,
            mock.patch.object(fr.os, "access", return_value=True) as access,
        ):
            leaf = path.return_value.resolve.return_value
            leaf.__str__.return_value = NODE
            leaf.stat.return_value = SimpleNamespace(st_mode=stat.S_IFREG)
            with self.assertRaises(ValueError):
                fr.port_token(ALIAS, NODE)
            for target in ("/tmp/fake", "/dev/ttyUSB124"):
                leaf.__str__.return_value = target
                with self.assertRaises(ValueError):
                    fr.port_token(ALIAS, NODE)
            access.assert_not_called()

    def exercise(self, tokens, all_ports, responses):
        out = io.StringIO()
        prompts = []
        answers = iter(responses)

        def respond(msg):
            prompts.append(msg)
            return next(answers)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(fr, "ROOT", Path(tmp)),
            mock.patch.object(fr.sys, "platform", "linux"),
            mock.patch.object(fr.sys.stdin, "isatty", return_value=True),
            mock.patch.object(fr, "self_test"),
            mock.patch.object(fr, "runtime", return_value=(["python"], {})),
            mock.patch.object(fr, "port_token", side_effect=tokens),
            mock.patch.object(fr, "list_ports", side_effect=all_ports),
            mock.patch.object(fr.subprocess, "run") as runner,
            mock.patch("builtins.input", side_effect=respond),
            mock.patch("sys.argv", ["first_read.py", "--single"]),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
        ):
            self.assertEqual(fr.main(), 2)
            runner.assert_not_called()
            self.assertIn("STOP", out.getvalue())
            return prompts, out.getvalue()

    def test_denied_before_prompting_for_motor_power(self):
        for cause in (PermissionError("access denied"), ValueError("无读写权限")):
            prompts, _ = self.exercise([cause], [PORTS], ["ONE"])
            self.assertEqual(len(prompts), 1)

    def test_alias_changes_before_prompt_or_during_confirmation(self):
        answers = ["ONE", ALIAS, "L1", "STS3250", "11", "1000000", "9", "READ"]
        changed = (23, 42, 99, 720)
        for when in (1, 2):
            for alt in [changed, PermissionError("denied"), None]:
                tokens = [KEY] * when
                ports = [PORTS] * when
                if alt is None:
                    ports.append({ALIAS: "/dev/ttyUSB124"})
                else:
                    ports.append(PORTS)
                    tokens.append(alt)
                prompts, _ = self.exercise(tokens, ports, answers)
                self.assertEqual(len(prompts), 6 + when)
                self.assertEqual(any("READ" in p for p in prompts), when == 2)

    def test_explicit_decline_never_launches_reader(self):
        answers = ["ONE", ALIAS, "H1", "XL330-M288", "11", "57600", "5", ""]
        prompts, msg = self.exercise([KEY, KEY], [PORTS, PORTS], answers)
        self.assertEqual(len(prompts), 8)
        self.assertIn("已取消", msg)
