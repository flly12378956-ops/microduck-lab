"""No camera access. Buffer-only tests use the optional OpenCV lab environment."""

import contextlib
import errno
import io
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from tools import camera_check as cam


def cli(path, *args):
    with (
        contextlib.redirect_stdout(io.StringIO()) as log,
        contextlib.redirect_stderr(io.StringIO()),
    ):
        try:
            result = cam.main([*args, "--out", str(path)])
        except SystemExit as exc:
            result = exc.code
    return result, log.getvalue()


class CameraBoundaries(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / "run"

    def test_missing_or_invalid_consent_never_enters_runtime(self):
        with patch.object(cam, "stack", side_effect=AssertionError) as load:
            for args in (
                [],
                ["--demo", "--allow-capture"],
                ["--device", "/dev/video0"],
                ["--device", "/dev/video0", "--allow"],
                ["--demo", "--device", "/dev/video1", "--allow-capture"],
            ):
                self.assertEqual(cli(self.dest, *args)[0], 2)
            load.assert_not_called()
            self.assertFalse(self.dest.exists())

    def test_only_exact_video_path(self):
        with patch.object(cam.sys, "platform", "linux"):
            for invalid in (
                "/dev/videoN",
                "/dev/video03",
                "video2",
                "/dev/video0/../video1",
                "/dev/video*",
                "rtsp://example.invalid/0",
                "/dev/ttyS0",
                "/dev/video1\n",
            ):
                with self.assertRaises(cam.CheckError):
                    cam.authorize(
                        SimpleNamespace(device=invalid, allow_capture=True, demo=False)
                    )
            self.assertEqual(
                cam.authorize(
                    SimpleNamespace(
                        device="/dev/video2", allow_capture=True, demo=False
                    )
                ),
                2,
            )

    def test_no_overwrite_even_before_load(self):
        self.dest.mkdir()
        item = self.dest / "quality.json"
        item.write_text("existing", encoding="utf8")
        with patch.object(cam, "stack", side_effect=AssertionError) as load:
            self.assertEqual(cli(self.dest, "--demo")[0], 2)
            load.assert_not_called()
            self.assertEqual(item.read_text(encoding="utf8"), "existing")

    def test_native_fault_does_not_leak_path(self):
        with (
            patch.object(cam.sys, "platform", "linux"),
            patch.object(cam, "stack", return_value=None),
            patch.object(
                cam,
                "device_sample",
                side_effect=OSError(errno.EIO, "sensitive", "device-path"),
            ),
        ):
            code, msg = cli(self.dest, "--device", "/dev/video2", "--allow-capture")
            self.assertEqual(code, 2)
            self.assertNotIn("sensitive", msg)
            self.assertNotIn("device-path", msg)
            self.assertFalse(list(self.dest.iterdir()))

    def test_on_time_and_recheck_math_without_a_camera(self):
        def check(*, skip=0, age=0.031, period=0.034, found=True):
            stamps = [1 + i * period for i in range(cam.N)]
            frames = (
                (
                    None,
                    dict(
                        source_t=t,
                        dequeue_t=t + 0.01,
                        width=960,
                        height=540,
                        capture_point="end_of_frame",
                        skipped_driver_buffers=skip if i == 9 else 0,
                    ),
                )
                for i, t in enumerate(stamps)
            )
            marker = SimpleNamespace(
                read_tag=lambda *_: {"target_id": "tag:7"} if found else None
            )
            with patch.object(
                cam.time, "monotonic", side_effect=[t + age for t in stamps]
            ):
                return cam.evaluate(frames, marker, demo=False)

        good = check()
        self.assertEqual(good["status"], "SAMPLE_ONLY")
        self.assertEqual(good["source_to_result_ms"]["maximum"], 31.0)
        for kwargs in (
            dict(skip=2),
            dict(age=0.300),
            dict(period=0.300),
            dict(found=False),
        ):
            self.assertEqual(check(**kwargs)["status"], "RECHECK")

    def test_fake_device_session_is_bounded_and_exports_no_frames(self):
        class DummyDevice:
            def __init__(self, index):
                self.index = index
                self.calls = 0
                self.closed = False

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.closed = True

            def read(self):
                self.calls += 1
                t = 1 + self.calls / 30
                self.last_meta = dict(
                    source_t=t,
                    dequeue_t=t + 0.01,
                    width=960,
                    height=540,
                    capture_point="end_of_frame",
                    skipped_driver_buffers=0,
                )
                return b"private-pixels-never-save", t

        dummy = DummyDevice(2)
        source = SimpleNamespace(
            library_path=lambda: Path(__file__), StampedCamera=lambda n: dummy
        )
        marker = SimpleNamespace(read_tag=lambda *_: {"target_id": "tag:7"})
        clock = [1 + k / 30 + 0.04 for k in range(1, 25)]
        with (
            patch.object(cam.sys, "platform", "linux"),
            patch.object(cam, "stack", return_value=(None, None, source, marker)),
            patch.object(
                Path, "lstat", return_value=SimpleNamespace(st_mode=cam.stat.S_IFCHR)
            ),
            patch.object(cam.time, "monotonic", side_effect=clock),
        ):
            code, msg = cli(self.dest, "--device", "/dev/video2", "--allow-capture")
        self.assertEqual(code, 0, msg)
        self.assertTrue(dummy.closed)
        self.assertEqual(dummy.calls, 24)
        self.assertEqual([p.name for p in self.dest.iterdir()], ["quality.json"])
        summary = (self.dest / "quality.json").read_text(encoding="utf8")
        self.assertEqual(json.loads(summary)["status"], "SAMPLE_ONLY")
        for key in (
            "private-pixels-never-save",
            "video2",
            "source_sequence",
            'source_t"',
            "dequeue_t",
            "digest",
        ):
            self.assertNotIn(key, summary + msg)

    def test_unusable_frames_abort(self):
        with self.assertRaises(cam.CheckError):
            cam.evaluate([], None, demo=True)
        bad = dict(
            source_t=3,
            dequeue_t=3.4,
            width=640,
            height=480,
            capture_point="end_of_frame",
        )
        with self.assertRaises(cam.CheckError):
            cam.evaluate([(None, bad)], None, demo=True)


@unittest.skipUnless(
    find_spec("cv2") and find_spec("numpy"),
    "Use the OpenCV lab environment for MJPG tests",
)
class CameraSynthetic(unittest.TestCase):
    def setUp(self):
        try:
            self.api = cam.stack()
        except cam.CheckError as exc:
            self.skipTest(str(exc))

    def test_demo_decodes_24_mjpg_buffers_and_exports_only_card_and_aggregate(self):
        source = self.api[2]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                source.StampedCamera, "__enter__", side_effect=AssertionError
            ) as entered,
            patch.object(
                source.StampedCamera, "read", side_effect=AssertionError
            ) as attempted,
        ):
            dest = Path(folder) / "demo"
            code, msg = cli(dest, "--demo")
            self.assertEqual(code, 0, msg)
            entered.assert_not_called()
            attempted.assert_not_called()
            self.assertEqual(
                {p.name for p in dest.iterdir()}, {"quality.json", "tag07_A4.svg"}
            )
            report = json.loads((dest / "quality.json").read_text(encoding="utf8"))
            self.assertEqual(report["status"], "DEMO_OK")
            self.assertEqual(
                (report["frames"], report["tag07_hits"], report["tag07_misses"]),
                (24, 18, 6),
            )
            self.assertEqual(report["skipped_driver_buffers"], 2)
            self.assertEqual(report["source_interval_ms"]["maximum"], 100.0)
            self.assertEqual(report["source_to_dequeue_ms"]["p99"], 12)
            self.assertIsNone(report["source_to_result_ms"])
            self.assertFalse(report["calibrated_distance"])
            self.assertFalse(report["saves_camera_images"])

    def test_a4_black_cell_bounds(self):
        xml = ET.fromstring(cam.target_svg(self.api))
        self.assertEqual((xml.get("width"), xml.get("height")), ("210mm", "297mm"))
        cells = xml.findall(".//{*}g/{*}rect")
        for k, dimension in (("x", "width"), ("y", "height")):
            lo = min(float(r.get(k)) for r in cells)
            hi = max(float(r.get(k)) + float(r.get(dimension)) for r in cells)
            self.assertAlmostEqual(hi - lo, 80, places=4)

    def test_wrong_tag_blank_and_duplicate_are_not_unique_tag07(self):
        frames = list(cam.synthetic(self.api))
        marker = self.api[3]
        self.assertIsNotNone(marker.read_tag(frames[8][0], 12))
        for i in range(8, 14):
            self.assertIsNone(marker.read_tag(frames[i][0], 7))
        frames[9] = (frames[0][0], frames[9][1])
        with self.assertRaises(cam.CheckError):
            cam.evaluate(frames, marker, demo=True)


if __name__ == "__main__":
    unittest.main()
