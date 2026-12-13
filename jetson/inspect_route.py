"""Run a guarded stationary route using a USB camera or a labelled offline recording."""

import argparse
from collections import deque
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
from missions import HERE, InspectionRoute
from safety_guard import MotionGuard, LeaseReceiver
from guard_watch import Watchdog, publish

sys.path.insert(0, str(HERE.parent / "vision"))
from marker import read_tag


def recorded(path):
    with path.open(encoding="utf8") as fp:
        for line in fp:
            row = json.loads(line)
            rel = Path(row["image"])
            root = path.parent.resolve()
            file = (root / rel).resolve()
            if rel.is_absolute() or not file.is_relative_to(root):
                raise ValueError("Frame is outside the specified recording directory")
            frame = cv2.imread(str(file), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Unreadable recorded frame: " + row["image"])
            yield frame, row["t"], row["now"], row["telemetry"]


def live(cap, telemetry, duration):
    end = time.monotonic() + duration
    while time.monotonic() < end:
        image, t = cap.read()
        try:
            state = json.loads(telemetry.read_text(encoding="utf8"))
        except (ValueError, OSError):
            state = {}
        state = state.copy() if isinstance(state, dict) else {}
        state["camera_meta"] = dict(cap.last_meta)
        yield image, t, None, state


def save_image(out, name, img):
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise OSError("Failed to encode " + name)
    data = encoded.tobytes()
    # Unique run directory and exclusive create preserve the original acquisition.
    with (out / name).open("xb") as fp:
        fp.write(data)
    return dict(image=name, sha256=hashlib.sha256(data).hexdigest())


def run(frames, out, tags, source, stop_file=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    task = InspectionRoute(tags)
    guard = MotionGuard()
    receiver = LeaseReceiver(guard.session)
    context = deque(maxlen=25)
    visits = []
    clock = None
    publish(out / "session.json", dict(session=guard.session, source=source, tags=tags))
    try:
        live_timing = source in ("usb", "synthetic_watchdog_bench")
        manager = Watchdog(out / "watch", guard.session) if live_timing else nullcontext(None)
        with manager as watchdog, (out / "events.jsonl").open("x", encoding="utf8") as events:
            for img, t, now, state in frames:
                clock = now
                if stop_file and stop_file.exists():
                    task.abort("operator_stop_file")
                tag = task.tag
                marker = read_tag(img, tag) if tag is not None else None
                if live_timing:
                    clock = time.monotonic()
                intent = task.tick(clock, state, t, marker)
                if stop_file and stop_file.exists():
                    intent = task.abort("operator_stop_file")
                packet = guard.apply(clock, intent, state, t)
                if watchdog is None:
                    receiver.accept(clock, packet)
                    packet = receiver.poll(clock)
                else:
                    packet = watchdog.send(packet)
                if packet["action"] != "stop" and stop_file and stop_file.exists():
                    task.abort("operator_stop_file")
                    cancelled = guard.stop(
                        time.monotonic() if live_timing else clock, "operator_stop_file"
                    )
                    if watchdog is None:
                        receiver.accept(clock, cancelled)
                        packet = receiver.poll(clock)
                    else:
                        packet = watchdog.send(cancelled)
                event = dict(
                    t=t, decision_t=clock, tag=tag, state=task.state, intent=intent, guard=packet
                )
                if source == "usb":
                    event.update(
                        source=source,
                        guard_armed=guard.armed,
                        camera_meta=state.get("camera_meta", {}),
                        feedback_times={k: state.get(k) for k in ("imu_t", "head_t", "gait_t")},
                    )
                events.write(json.dumps(event, allow_nan=False) + "\n")
                if packet["action"] == "stop":
                    task.abort(packet["reason"])
                    break
                if intent["action"] == "capture" and packet["action"] == "hold":
                    task.defer(packet, t)
                # Only retain unique, settled observations for independent change corroboration.
                if (
                    marker
                    and abs(marker["x"]) <= 0.075
                    and abs(state.get("tilt_deg", 99)) <= 3
                    and packet["action"] in ("hold", "capture")
                    and guard.armed
                ):
                    if not context or t > context[-1][0]:
                        context.append((t, img.copy(), dict(state)))
                else:
                    context.clear()
                if packet["action"] == "capture":
                    if packet["frame_t"] != t:
                        raise ValueError("Capture is not for the current image")
                    capture = save_image(out, f"tag{tag:02d}.png", img)
                    sources = [v for v in context if 0.035 <= t - v[0] <= 0.30]
                    evidence = []
                    # Store two distinct earlier exposures plus the actual approved frame.
                    if len(sources) >= 2:
                        for k, (ts, pic, sensor) in enumerate([sources[0], sources[-1]]):
                            evidence.append(
                                dict(
                                    save_image(out, f"tag{tag:02d}_before{k + 1}.png", pic),
                                    t=ts,
                                    telemetry=sensor,
                                )
                            )
                    evidence.append(dict(capture, t=t, telemetry=state))
                    visits.append(
                        dict(tag=tag, capture=capture, t=t, telemetry=state, frames=evidence)
                    )
                    task.accept(packet, t, capture["image"])
                    context.clear()
                if task.state == "complete":
                    break
            if task.state not in ("complete", "aborted"):
                task.abort("input_ended_before_completion")
    except KeyboardInterrupt:
        task.abort("operator_interrupt")
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, cv2.error) as e:
        task.abort(f"{type(e).__name__}: {e}")
    report = dict(
        state=task.state,
        reason=task.reason,
        session=guard.session,
        source=source,
        visits=visits,
        tags=list(tags),
        complete=task.state == "complete",
        motor_writes=0,
        terminal_t=clock,
    )
    publish(out / "route.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int)
    src.add_argument("--replay", type=Path)
    p.add_argument("--telemetry", type=Path)
    p.add_argument("--tags", nargs="+", type=int, default=[7, 12])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--duration", type=float, default=50)
    p.add_argument("--stop-file", type=Path)
    a = p.parse_args()
    if a.replay:
        result = run(recorded(a.replay), a.out, a.tags, "recorded", a.stop_file)
    else:
        if not a.telemetry:
            p.error("Live runs require --telemetry from the local robot")
        from camera_source import StampedCamera

        with StampedCamera(a.camera) as cap:
            result = run(live(cap, a.telemetry, a.duration), a.out, a.tags, "usb", a.stop_file)
    print(
        json.dumps(
            {k: result[k] for k in ("state", "reason", "source", "session", "motor_writes")},
            ensure_ascii=False,
        )
    )
    if not result["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
