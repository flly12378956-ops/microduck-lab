"""Read IMU JSON lines and optional JPEG references; save one local tilt incident."""

import argparse
import json
import math
from pathlib import Path
from queue import Empty, Queue
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edge"))
from motion_recorder import IncidentRecorder


def image_bytes(base, ref):
    if base is None or not isinstance(ref, str):
        return None
    f = Path(ref)
    if f.is_absolute():
        return None
    try:
        f = (base / f).resolve()
        if not f.is_relative_to(base) or f.suffix.lower() not in (".jpg", ".jpeg"):
            return None
        with f.open("rb") as stream:
            data = stream.read(256_001)
        return data if len(data) <= 256_000 else None
    except (OSError, ValueError):
        return None


def events(stream, replay):
    if replay:
        yield from stream
        return
    q = Queue(maxsize=128)

    def read():
        try:
            for line in stream:
                q.put(line)
        finally:
            q.put(None)

    threading.Thread(target=read, daemon=True).start()
    while True:
        try:
            item = q.get(timeout=0.05)
        except Empty:
            yield ""
            continue
        if item is None:
            return
        yield item


def run(stream, output, *, replay=False, image_root=None):
    rec = IncidentRecorder(output)
    root = image_root.resolve() if image_root is not None else None
    counts = dict(rows=0, invalid=0, duplicates_or_reordered=0, stale=0)
    last_imu = None
    previous_now = None
    try:
        for line in events(stream, replay):
            now = time.monotonic()
            if not replay and rec.trigger is not None and now - rec.latest > 0.15:
                rec.finish("imu_watchdog_timeout")
                break
            if not line.strip():
                continue
            counts["rows"] += 1
            try:
                ob = json.loads(line)
                if replay:
                    now = ob["now"]
                imu = ob["imu_t"]
                tilt = ob["tilt_deg"]
                ft = ob.get("frame_t")
                if not all(type(x) in (int, float) and math.isfinite(x) for x in (imu, tilt, now)):
                    raise ValueError
                if previous_now is not None and now < previous_now:
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                counts["invalid"] += 1
                continue
            previous_now = now
            if last_imu is not None and imu <= last_imu:
                counts["duplicates_or_reordered"] += 1
                if rec.trigger is not None and now - last_imu > 0.15:
                    rec.finish("imu_watchdog_timeout")
                    break
                continue
            if not 0 <= now - imu <= 0.12:
                counts["stale"] += 1
                if rec.trigger is not None and now - rec.latest > 0.15:
                    rec.finish("imu_watchdog_timeout")
                    break
                continue
            last_imu = imu
            jpeg = None
            if (
                type(ft) in (int, float)
                and math.isfinite(ft)
                and 0 <= now - ft <= 0.25
                and abs(ft - imu) <= 0.075
            ):
                jpeg = image_bytes(root, ob.get("jpeg_rel"))
            if rec.sample(now, imu, tilt, frame_t=ft, jpeg=jpeg):
                break
    except KeyboardInterrupt:
        rec.finish("interrupted")
    finally:
        rec.finish()
    return {
        "saved": str(rec.saved) if rec.saved else None,
        **counts,
        "mode": "file_replay" if replay else "local_monotonic_imu",
        "hardware_writes": 0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="-", help="JSONL path or - for standard input")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--replay", action="store_true", help="Use each recorded now value in seconds")
    ap.add_argument("--image-root", type=Path, help="Directory of existing relative JPEG paths")
    a = ap.parse_args()
    if a.input == "-":
        result = run(sys.stdin, a.out, replay=a.replay, image_root=a.image_root)
    else:
        with Path(a.input).open(encoding="utf8") as f:
            result = run(f, a.out, replay=a.replay, image_root=a.image_root)
    print(json.dumps(result, ensure_ascii=False))
