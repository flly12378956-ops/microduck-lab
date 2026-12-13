"""Controlled metadata, sensor-buffer, file-descriptor failure and native V4L2 reader regression."""

import argparse
import errno
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from camera_source import Meta, StampedCamera, check_metadata, MJPG, YUYV, MONOTONIC, SOE


def meta(t=2.0, seq=9, flags=MONOTONIC, fmt=MJPG, n=0, w=32, h=16, stride=0):
    usec = int(round(t * 1_000_000))
    return Meta(w, h, fmt, stride, seq, flags, n, usec // 1_000_000, usec % 1_000_000)


def switches():
    tests = {}
    img = np.zeros((16, 32, 3), np.uint8)
    img[:, 8:] = [32, 120, 74]
    jpg = cv2.imencode(".jpg", img)[1].tobytes()

    def reject(name, action):
        try:
            action()
        except (RuntimeError, OSError):
            tests[name] = True
            return
        raise AssertionError(name)

    def frame(**kw):
        return meta(n=len(jpg), **kw)

    c = StampedCamera()
    buf, t = c.consume(frame(), jpg, 2.03)
    assert t == 2.0 and buf.shape == img.shape and c.last_meta["dequeue_t"] == 2.03
    tests["mjpegbuffer_source_and_dequeue_separate"] = True
    previous = dict(c.last_meta)
    for k, m, t in [
        ("missing_timestamp", frame(t=0), 2.03),
        ("timestamp_realtime", frame(t=1_800_000_000.0), 2.03),
        ("timestamp_future", frame(t=2.04), 2.03),
        ("timestamp_aged", frame(), 2.251),
        ("timestamp_flags_unknown", frame(flags=0), 2.03),
        ("timestamp_flags_copy", frame(flags=0x4000), 2.03),
        ("capture_event_unknown", frame(flags=MONOTONIC | 0x20000), 2.03),
        ("capture_buffer_error_flag", frame(flags=MONOTONIC | 0x40), 2.03),
        ("repeated_sequence", frame(seq=9, t=2.01), 2.03),
        ("repeated_stamp", frame(seq=10), 2.03),
        ("regressed_sequence", frame(seq=8, t=2.01), 2.03),
        ("regressed_stamp", frame(seq=10, t=1.999), 2.03),
    ]:
        reject(k, lambda m=m, t=t: check_metadata(m, previous, t))
    gap = check_metadata(frame(seq=12, t=2.03), previous, 2.05)
    assert gap["skipped_driver_buffers"] == 2
    assert (
        check_metadata(
            frame(seq=0, t=2.02, flags=MONOTONIC | SOE),
            dict(previous, source_sequence=0xFFFFFFFF),
            2.04,
        )["capture_point"]
        == "start_of_exposure"
    )
    tests.update(reported_sequence_gap=True, uint32_wrap=True, EOF_SOE_labels=True)
    reject(
        "identical_decoded_buffer_new_seq_stamp", lambda: c.consume(frame(t=2.04, seq=10), jpg, 2.05)
    )
    reject("cannot_resume_after_fault", lambda: c.consume(frame(t=2.08, seq=11), jpg, 2.10))
    reject("truncated_jpeg", lambda: StampedCamera().consume(meta(n=len(jpg) - 1), jpg[:-1], 2.02))
    payload = bytes([50, 128, 120, 128, 0, 0, 180, 128, 90, 128, 0, 0])
    my = meta(fmt=YUYV, w=2, h=2, stride=6, n=len(payload), flags=MONOTONIC | SOE)
    img, _ = StampedCamera().consume(my, payload, 2.03)
    assert img.shape == (2, 2, 3) and img[1, 0, 0] > img[0, 0, 0]
    tests["YUYV_driver_stride_and_padding"] = True
    reject("damaged_yuyv_payload", lambda: StampedCamera().consume(my, payload[:-3], 2.03))
    if sys.platform.startswith("linux"):
        try:
            with StampedCamera(2147483647):
                raise AssertionError("Unexpected device")
        except OSError as exc:
            assert exc.errno == errno.ENOENT, (exc.errno, exc)
            tests["compiled_library_missing_video_node_fails_closed"] = True
    return tests


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    result = dict(
        host=sys.platform,
        opencv=cv2.__version__,
        simulated_buffer_cases=switches(),
        physical_OV2735_tested=False,
    )
    if a.out:
        a.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
