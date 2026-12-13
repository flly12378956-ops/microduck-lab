"""Read V4L2 kernel-stamped frames on Linux. Requires a single-plane MJPG or YUYV streaming node."""

import argparse
import ctypes as ct
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "uvc_capture.c"
MAX_AGE_S = 0.250
MJPG = int.from_bytes(b"MJPG", "little")
YUYV = int.from_bytes(b"YUYV", "little")
TS_MASK = 0xE000
MONOTONIC = 0x2000
SRC_MASK = 0x70000
SOE = 0x10000


class Meta(ct.Structure):
    _fields_ = [
        ("width", ct.c_uint32),
        ("height", ct.c_uint32),
        ("fourcc", ct.c_uint32),
        ("stride", ct.c_uint32),
        ("sequence", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("used", ct.c_uint32),
        ("seconds", ct.c_int64),
        ("microseconds", ct.c_int64),
    ]


def library_path():
    return HERE / ("uvc_capture_" + hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16] + ".so")


def build():
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Build on the Linux host that owns the camera")
    path = library_path()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        dest = Path(tmp) / "camera.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                str(SOURCE),
                "-o",
                str(dest),
            ],
            check=True,
        )
        os.replace(dest, path)
    return path


def check_metadata(meta, previous, now):
    if meta.flags & TS_MASK != MONOTONIC or meta.flags & SRC_MASK not in (0, SOE):
        raise RuntimeError("Unverified V4L2 timestamp clock or capture point")
    if meta.flags & 0x0040 or not 0 <= meta.microseconds < 1_000_000 or meta.seconds < 0:
        raise RuntimeError("V4L2 flagged invalid input")
    stamp = meta.seconds + meta.microseconds / 1_000_000
    if not math.isfinite(now) or stamp <= 0 or not 0 <= now - stamp <= MAX_AGE_S:
        raise RuntimeError("Future or stale V4L2 capture timestamp")
    if previous:
        step = (meta.sequence - previous["source_sequence"]) & 0xFFFFFFFF
        if not 0 < step < 0x80000000 or stamp <= previous["source_t"]:
            raise RuntimeError("Duplicate or regressing V4L2 sequence or capture timestamp")
    return dict(
        source_sequence=meta.sequence,
        timestamp_kind="v4l2_monotonic",
        source_t=stamp,
        dequeue_t=now,
        capture_point="start_of_exposure" if meta.flags & SRC_MASK == SOE else "end_of_frame",
        skipped_driver_buffers=step - 1 if previous else 0,
        width=meta.width,
        height=meta.height,
    )


def decode(meta, payload):
    import cv2
    import numpy as np

    if not 0 < meta.width <= 4096 or not 0 < meta.height <= 3072 or len(payload) != meta.used:
        raise RuntimeError("Invalid camera buffer dimensions or payload size")
    data = np.frombuffer(payload, np.uint8)
    if meta.fourcc == MJPG:
        if len(data) < 4 or bytes(data[:2]) != b"\xff\xd8" or bytes(data[-2:]) != b"\xff\xd9":
            raise RuntimeError("Incomplete MJPG frame")
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    elif (
        meta.fourcc == YUYV
        and meta.width % 2 == 0
        and meta.stride >= 2 * meta.width
        and len(data) >= meta.stride * meta.height
    ):
        view = data[: meta.height * meta.stride].reshape(meta.height, meta.stride)
        img = cv2.cvtColor(
            view[:, : 2 * meta.width].reshape(meta.height, meta.width, 2), cv2.COLOR_YUV2BGR_YUY2
        )
    else:
        raise RuntimeError("Unsupported or incomplete camera buffer format")
    if img is None or img.shape != (meta.height, meta.width, 3):
        raise RuntimeError("Mismatched image dimensions")
    return img


class StampedCamera:
    def __init__(self, index=0, *, width=960, height=540):
        if type(index) is not int or index < 0:
            raise ValueError("Expected a video device index")
        self.index = index
        self.width = width
        self.height = height
        self.last_meta = {}
        self.digest = None
        self.handle = None
        self.failed = False

    def __enter__(self):
        if self.handle or self.failed:
            raise RuntimeError("Use a new camera session")
        if not sys.platform.startswith("linux"):
            raise RuntimeError("V4L2 capture requires Linux")
        path = library_path()
        if not path.exists():
            raise RuntimeError("Build on this Jetson first: python3 vision/camera_source.py --build")
        lib = ct.CDLL(str(path), use_errno=True)
        self.lib = lib
        lib.cam_open.argtypes = [ct.c_char_p, ct.c_uint, ct.c_uint, ct.POINTER(ct.c_uint32)]
        lib.cam_open.restype = ct.c_void_p
        lib.cam_close.argtypes = [ct.c_void_p]
        lib.cam_close.restype = None
        lib.cam_next.argtypes = [ct.c_void_p, ct.POINTER(ct.c_ubyte), ct.c_uint32, ct.POINTER(Meta)]
        lib.cam_next.restype = ct.c_int
        cap = ct.c_uint32()
        self.handle = lib.cam_open(
            f"/dev/video{self.index}".encode(), self.width, self.height, ct.byref(cap)
        )
        if not self.handle:
            raise OSError(ct.get_errno(), os.strerror(ct.get_errno()), f"/dev/video{self.index}")
        try:
            self.buffer = (ct.c_ubyte * cap.value)()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def consume(self, meta, payload, now):
        if self.failed:
            raise RuntimeError("Camera fault latched; open a new task after checking the source")
        try:
            info = check_metadata(meta, self.last_meta, now)
            img = decode(meta, payload)
            digest = hashlib.blake2s(memoryview(img).cast("B"), digest_size=16).digest()
            if digest == self.digest:
                raise RuntimeError("Exactly repeated decoded image; exposure uniqueness uncertain")
            self.digest = digest
            self.last_meta = info
            return img, info["source_t"]
        except Exception:
            self.failed = True
            raise

    def read(self):
        if not self.handle or self.failed:
            raise RuntimeError("Camera is closed or faulted")
        meta = Meta()
        if self.lib.cam_next(self.handle, self.buffer, len(self.buffer), ct.byref(meta)) < 0:
            self.failed = True
            raise OSError(ct.get_errno(), os.strerror(ct.get_errno()))
        now = time.monotonic()
        return self.consume(meta, memoryview(self.buffer).cast("B")[: meta.used], now)

    def __exit__(self, *exc):
        if self.handle:
            self.lib.cam_close(self.handle)
            self.handle = None
        self.failed = True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true")
    p.add_argument("--camera", type=int)
    p.add_argument("--frames", type=int, default=30)
    a = p.parse_args()
    if a.build:
        print(build())
    if a.camera is not None:
        import json

        with StampedCamera(a.camera) as camera:
            for _ in range(a.frames):
                camera.read()
                print(json.dumps(camera.last_meta), flush=True)
    if not a.build and a.camera is None:
        p.error("Use --build or --camera INDEX")
