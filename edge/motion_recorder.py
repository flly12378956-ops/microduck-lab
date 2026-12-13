"""Record a short, local tilt incident with the caller's already captured JPEGs. Pure stdlib."""

import csv
import json
from collections import deque
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp


class IncidentRecorder:
    """One armed, one-shot recording. Caller supplies samples on a common monotonic clock."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.buffer = deque()
        self.latest = None
        self.tilt_since = None
        self.trigger = None
        self.saved = None

    def sample(self, now, imu_t, tilt_deg, *, frame_t=None, jpeg=None):
        if self.saved:
            return self.saved
        if not all(type(v) in (float, int) and isfinite(v) for v in (now, imu_t, tilt_deg)):
            raise ValueError("Clock and IMU values must be finite")
        if not 0 <= now - imu_t <= 0.12 or (self.latest is not None and imu_t <= self.latest):
            return (
                self.finish("imu_feed_interrupted")
                if self.trigger is not None
                else self._lose_lock()
            )
        valid_image = (
            type(frame_t) in (int, float)
            and isfinite(frame_t)
            and 0 <= now - frame_t <= 0.25
            and abs(imu_t - frame_t) <= 0.075
            and isinstance(jpeg, bytes)
            and len(jpeg) <= 256_000
            and jpeg[:2] == b"\xff\xd8"
            and jpeg[-2:] == b"\xff\xd9"
        )
        if self.latest is not None and imu_t - self.latest > 0.15:
            if self.trigger is not None:
                return self.finish("imu_sample_gap")
            self._lose_lock()
        self.latest = imu_t
        # Store at most 20 records/s; evaluate the tilt trigger at the full IMU sample rate.
        if self.trigger is None:
            while self.buffer and self.buffer[0][0] < imu_t - 2.0:
                self.buffer.popleft()
        if not self.buffer or imu_t - self.buffer[-1][0] >= 0.049:
            self.buffer.append(
                (imu_t, tilt_deg, frame_t if valid_image else None, jpeg if valid_image else None)
            )
        if abs(tilt_deg) > 8:
            if self.tilt_since is None:
                self.tilt_since = imu_t
            if self.trigger is None and (abs(tilt_deg) >= 20 or imu_t - self.tilt_since >= 0.12):
                self.trigger = imu_t
        else:
            self.tilt_since = None
        if self.trigger is not None and imu_t - self.trigger >= 2:
            return self.finish("complete")
        return None

    def _lose_lock(self):
        self.tilt_since = None
        self.buffer.clear()
        return None

    def finish(self, reason="recording_ended"):
        if self.saved is not None or self.trigger is None:
            return self.saved
        self.directory.mkdir(parents=True, exist_ok=True)
        path = Path(mkdtemp(prefix="tilt_", dir=self.directory))
        images = {}
        with (path / "imu.csv").open("w", encoding="utf8", newline="") as fp:
            out = csv.writer(fp)
            out.writerow(["imu_t_s", "tilt_deg", "jpeg_t_s", "jpeg"])
            for t, tilt, ft, jpg in self.buffer:
                if jpg is not None and ft not in images:
                    name = f"frame_{len(images):03d}.jpg"
                    (path / name).write_bytes(jpg)
                    images[ft] = name
                out.writerow([t, tilt, "" if ft is None else ft, images.get(ft, "")])
        summary = dict(
            trigger_s=self.trigger,
            begin_s=self.buffer[0][0],
            end_s=self.buffer[-1][0],
            reason=reason,
            imu_samples=len(self.buffer),
            unique_time_matched_images=len(images),
            peak_abs_tilt_deg=max(abs(row[1]) for row in self.buffer),
            scope="IMU tilt incident; camera frame associations limited to 75 ms",
        )
        (path / "event.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        self.saved = path
        self.buffer.clear()
        return path
