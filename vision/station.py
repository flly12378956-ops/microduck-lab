"""Shadow-mode USB camera tasks. Writes local observations, suggested actions and inspection images."""

import argparse
import json
import sys
import time
from pathlib import Path
import cv2

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "edge"))
from task_control import TaskController, finite
from safety_guard import MotionGuard
from guard_watch import Watchdog
from camera_source import StampedCamera
from marker import read_tag


TELEMETRY_FIELDS = (
    "imu_t",
    "tilt_deg",
    "head_t",
    "head_yaw_deg",
    "gait_t",
    "support",
    "gait_state",
    "gait_ticket",
    "clear_t",
    "path_clear",
    "estop",
    "fault",
)


def _feedback(record):
    if not isinstance(record, dict):
        return {}
    return {k: record[k] for k in TELEMETRY_FIELDS if k in record}


def telemetry(path):
    if path is None:
        return {}
    try:
        return _feedback(json.loads(path.read_text(encoding="utf8")))
    except (OSError, ValueError, TypeError):
        return {}


def process(
    mode,
    controller,
    stamp,
    now,
    bgr,
    tag_id,
    calibration,
    sensor,
    detector=None,
    session=None,
    guard=None,
):
    if mode == "frame_person":
        from PIL import Image

        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        detections = detector.detect(image)
        try:
            det = session.process(image, stamp, detections)
        except ValueError:
            # Invalid or replayed exposure. Preserve the station's stop/lease path.
            det = dict(target=None, quality_ok=False, needs_reselect=True)
        obj = det["target"]
    else:
        obj = read_tag(bgr, tag_id, calibration)
        det = dict(marker=obj)
    obs = dict(_feedback(sensor), t=stamp, motion_ok=False)
    if obj:
        for key in ("target_id", "x", "confidence", "range_m", "range_error_m"):
            if key in obj:
                obs[key] = obj[key]
    if mode == "frame_person":
        obs.update(quality_ok=det.get("quality_ok"), needs_reselect=det.get("needs_reselect"))
    # Do not count inference time or disk I/O as additional observation freshness.
    decision_time = now() if callable(now) else now
    for clock, fields in [("head_t", ["head_yaw_deg"]), ("gait_t", ["support", "gait_state"])]:
        last = obs.get(clock)
        if (
            not finite(last)
            or not finite(decision_time)
            or not 0 <= decision_time - last <= 0.15
        ):
            for key in fields:
                obs.pop(key, None)
    intent = controller.tick(decision_time, obs)
    if guard is not None:
        verdict = guard.apply(decision_time, intent, obs, stamp)
        if intent["action"] == "capture" and verdict["action"] == "hold":
            controller.captured = False
        intent = verdict
    return dict(t=stamp, decision_t=decision_time, observations=det, intent=intent)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("frame_person", "inspect_tag", "approach_tag"))
    ap.add_argument("--tag", type=int, default=7)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument(
        "--telemetry",
        type=Path,
        help="Atomic current-state JSON from your robot; times are Jetson time.monotonic()",
    )
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cal = json.loads(a.calibration.read_text()) if a.calibration else None
    net = sess = None
    if a.command == "frame_person":
        from observe import Detector, Session

        net = Detector(a.device)
        sess = Session()
    ctl = TaskController().start(
        a.command, "person:1" if a.command == "frame_person" else f"tag:{a.tag}"
    )
    guard = MotionGuard()
    from timing_audit import host_info

    machine = host_info()
    a.out.mkdir(parents=True, exist_ok=False)
    outcome = "observation_window_ended"
    captures = 0
    stopped = False
    with StampedCamera(a.camera) as cap:
        with (
            Watchdog(a.out / "watch", guard.session) as watchdog,
            (a.out / "events.jsonl").open("x", encoding="utf8") as log,
        ):
            for _ in range(a.frames):
                try:
                    image, stamp = cap.read()
                except (RuntimeError, OSError, ValueError) as e:
                    stop = watchdog.send(guard.stop(time.monotonic(), str(e)))
                    stopped = True
                    outcome = stop["reason"]
                    log.write(json.dumps(stop) + "\n")
                    break
                row = process(
                    a.command,
                    ctl,
                    stamp,
                    time.monotonic,
                    image,
                    a.tag,
                    cal,
                    telemetry(a.telemetry),
                    net,
                    sess,
                    guard,
                )
                row["intent"] = watchdog.send(row["intent"])
                row.update(machine, source="usb", camera_index=a.camera, **cap.last_meta)
                if row["intent"]["action"] == "capture":
                    if row["intent"]["frame_t"] != stamp:
                        raise RuntimeError("Mismatched capture time")
                    dest = a.out / f"inspect_{a.tag}_{stamp:.6f}.jpg"
                    if not cv2.imwrite(str(dest), image):
                        raise OSError(dest)
                    row["saved"] = dest.name
                    captures += 1
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                print(row["intent"], flush=True)
                if row["intent"]["action"] == "stop":
                    stopped = True
                    outcome = row["intent"]["reason"]
                    break
    if a.command == "inspect_tag" and not stopped:
        outcome = "capture_saved" if captures else "no_verified_capture"
    (a.out / "summary.json").write_text(
        json.dumps(dict(outcome=outcome, captures=captures, motor_writes=0), ensure_ascii=False)
    )
    if stopped or outcome == "no_verified_capture":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
