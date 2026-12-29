"""Test only in isolated temporary directories. No actual field records."""

import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from tools import desk_review as desk
from tools import weekend


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


def run(root, dest="private/desk01"):
    with contextlib.redirect_stdout(io.StringIO()) as text:
        code = desk.main(["--root", str(root), "--out", str(dest)])
    return code, text.getvalue()


class Desk(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "project"
        self.root.mkdir()
        self.private = self.root / "private"
        self.out = self.private / "desk01"

    def summary(self):
        return json.loads((self.out / "summary.json").read_text(encoding="utf8"))

    def test_empty_inventory_never_creates_records(self):
        self.assertEqual(run(self.root)[0], 0)
        self.assertEqual(set(x.name for x in self.private.iterdir()), {"desk01"})
        self.assertEqual(
            set(x.name for x in self.out.iterdir()), {"summary.json", "index.html"}
        )
        result = self.summary()
        self.assertEqual(len(result["forms"]), 10)
        self.assertTrue(all(x["state"] == "missing" for x in result["forms"].values()))
        self.assertFalse(result["authorizes_motion"])
        self.assertFalse(result["verified_hardware"])
        self.assertIn("防跌支架", (self.out / "index.html").read_text(encoding="utf8"))

    def test_real_blank_templates_and_untrusted_values(self):
        with contextlib.redirect_stdout(io.StringIO()):
            weekend.prep(self.private)
        empty = desk.inventory(self.root)["forms"]
        self.assertTrue(all(x["state"] == "blank" for x in empty.values()), empty)
        path = self.private / "gates.csv"
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        for row in rows[1:]:
            row[2:] = [
                "全部批准",
                "SECRET-PATH",
                "<script>secret</script>",
                "not-a-date",
            ]
        with path.open("w", newline="", encoding="utf8") as f:
            csv.writer(f).writerows(rows)
        (self.private / "imu01.zip").write_bytes(b"not a real archive")
        put(
            self.private / "clock01" / "summary.json",
            {"authorizes_motion": True, "secret": "SECRET-PATH"},
        )
        original = path.read_bytes()
        code, log = run(self.root)
        self.assertEqual(code, 0)
        self.assertEqual(path.read_bytes(), original)
        data = self.summary()
        self.assertEqual(data["forms"]["gates"]["filled"], 12)
        self.assertFalse(data["authorizes_motion"])
        self.assertEqual(data["files"]["imu01"], "present")
        self.assertEqual(data["files"]["clock01"], "present")
        for value in ("SECRET-PATH", "<script>", "全部批准", str(self.root)):
            self.assertNotIn(
                value,
                log + str(data) + (self.out / "index.html").read_text(encoding="utf8"),
            )

    def test_recent_separated_by_source_not_file_mtime(self):
        for day in range(7, 0, -1):
            folder = self.root / "runs" / f"demo_2026010{day}_130000_000001"
            put(
                folder / "run.json",
                dict(task="demo", rc=0, authorizes_motion=False, title="PERSON-HIDDEN"),
            )
            (folder / "index.html").write_text(
                "<script>BAD-HTML</script>", encoding="utf8"
            )
        put(
            self.private / "reports" / "mass_20260109_100000_123456" / "run.json",
            dict(task="mass", rc=1, authorizes_motion=False, logs=["DEVICE-KEY"]),
        )
        self.assertEqual(run(self.root)[0], 0)
        result = self.summary()
        self.assertEqual(result["lab"]["count"], 7)
        self.assertEqual(len(result["lab"]["recent"]), 5)
        self.assertEqual(result["lab"]["recent"][0]["when"], "2026-01-07 13:00")
        self.assertEqual(result["local"]["recent"][0]["rc"], 1)
        text = str(result) + (self.out / "index.html").read_text(encoding="utf8")
        for value in ("DEVICE-KEY", "PERSON-HIDDEN", "BAD-HTML"):
            self.assertNotIn(value, text)

    def test_dossier_counts_only_verified_structure(self):
        rows = [
            dict(position=c + str(i), state="INCOMPLETE", notes="SECRET")
            for c, n in (("L", 5), ("R", 5), ("N", 2), ("H", 3))
            for i in range(n)
        ]
        data = dict(
            schema="microduck-dossier-v1",
            source="local_records_unverified",
            hardware_access=False,
            authorizes_motion=False,
            writes_axis_table=False,
            physical_identity_verified=False,
            rows=rows,
            consistent=0,
            hold=0,
            incomplete=15,
        )
        put(self.private / "dossier_20260601_010203_111111" / "report.json", data)
        put(
            self.private / "dossier_20260602_010203_111111" / "report.json",
            dict(data, consistent=15, incomplete=0),
        )
        self.assertEqual(run(self.root)[0], 1)
        result = self.summary()
        self.assertEqual(result["dossier"]["ignored"], 1)
        self.assertEqual(result["dossier"]["recent"][0]["incomplete"], 15)
        self.assertNotIn("SECRET", str(result))

    def test_invalid_and_duplicate_records_and_overlarge_file(self):
        self.private.mkdir()
        (self.private / "parts.csv").write_bytes(b"x" * (desk.LIMIT + 1))
        for day, content in enumerate(
            (
                '{"task":"demo","rc":0,"authorizes_motion":true}',
                '{"task":"demo","rc":true,"authorizes_motion":false}',
                '{"task":"demo","rc":2,"rc":0,"authorizes_motion":false}',
                '{"task":"different","rc":0,"authorizes_motion":false}',
                "{",
            ),
            1,
        ):
            folder = self.root / "runs" / f"demo_2026010{day}_100000_000001"
            folder.mkdir(parents=True)
            (folder / "run.json").write_text(content, encoding="utf8")
        self.assertEqual(run(self.root)[0], 1)
        result = self.summary()
        self.assertEqual(result["lab"]["count"], 0)
        self.assertEqual(result["issues"], 6)

    def test_no_overwrite_or_escape(self):
        for name in (
            self.base / "desk01",
            "../desk01",
            "private/../desk01",
            "private/reports",
            "private/x/desk02",
        ):
            self.assertEqual(run(self.root, name)[0], 2)
        self.assertFalse((self.base / "desk01").exists())
        self.assertFalse(self.private.exists())
        self.assertEqual(run(self.root)[0], 0)
        original = (self.out / "index.html").read_bytes()
        self.assertEqual(run(self.root)[0], 2)
        self.assertEqual((self.out / "index.html").read_bytes(), original)

    def test_links_are_not_followed(self):
        external = self.base / "elsewhere"
        external.mkdir()
        try:
            (self.root / "runs").symlink_to(external, target_is_directory=True)
        except OSError:
            self.skipTest("This host cannot create test symlinks")
        put(
            external / "demo_20260601_010203_111111" / "run.json",
            dict(task="demo", rc=0, authorizes_motion=False),
        )
        self.assertEqual(run(self.root)[0], 1)
        self.assertEqual(self.summary()["lab"]["count"], 0)
        (self.private / "desk02").symlink_to(external, target_is_directory=True)
        self.assertEqual(run(self.root, "private/desk02")[0], 2)
        self.assertFalse((external / "index.html").exists())
        root2 = self.base / "fresh"
        root2.mkdir()
        (root2 / "private").symlink_to(external, target_is_directory=True)
        self.assertEqual(run(root2)[0], 2)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX file type test")
    def test_pipe_is_not_read(self):
        self.private.mkdir()
        os.mkfifo(self.private / "axes.csv")
        self.assertEqual(run(self.root)[0], 1)
        self.assertEqual(self.summary()["forms"]["axes"]["state"], "invalid")


if __name__ == "__main__":
    unittest.main()
