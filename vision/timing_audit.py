"""Audit camera freshness and optional same-host control deadlines from JSONL files."""

import argparse
import json
import math
import platform
from pathlib import Path

CAMERA_LIMIT_MS = 250.0


def host_info():
    def read(path):
        try:
            return Path(path).read_text().strip("\x00\n ")
        except (OSError, UnicodeError):
            return None

    return {
        "host": platform.node(),
        "boot_id": read("/proc/sys/kernel/random/boot_id"),
        "device_model": read("/proc/device-tree/model"),
    }


def records(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError:
                value = None
            yield value if isinstance(value, dict) else {}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def ms_stats(values):
    if not values:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    data = sorted(values)

    def percentile(frac):
        pos = (len(data) - 1) * frac
        j = int(pos)
        return round(data[j] + (pos - j) * (data[min(j + 1, len(data) - 1)] - data[j]), 4)

    return {
        "n": len(data),
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
        "max_ms": round(data[-1], 4),
    }


def camera(path):
    times, elapsed, latency, source_age, driver_buffer = [], [], [], [], []
    result = {
        "unknown_source": 0,
        "file_or_fixture": 0,
        "invalid_or_old": 0,
        "camera_read_failed": 0,
        "missing_decision_stamp": 0,
    }
    identity = None
    last = last_source = None
    for row in records(path):
        kind = row.get("timestamp_kind")
        if row.get("reason") == "camera_read_failed":
            result["camera_read_failed"] += 1
            continue
        if kind == "illustrative_10Hz":
            result["file_or_fixture"] += 1
            continue
        if row.get("source") != "usb" or kind not in ("host_dequeue", "v4l2_monotonic"):
            result["unknown_source"] += 1
            continue
        key = tuple(row.get(name) for name in ("host", "boot_id", "device_model", "camera_index"))
        if identity is None:
            identity = key
        if key != identity:
            raise ValueError("Mixed capture hosts, boots or cameras. Use one log per run.")
        stamp, decision, inf = row.get("t"), row.get("decision_t"), row.get("inference_ms")
        source_stamp = None
        if kind == "v4l2_monotonic":
            source_stamp = stamp
            stamp = row.get("dequeue_t")
            if (
                not finite(source_stamp)
                or row.get("source_t") != source_stamp
                or not finite(stamp)
                or stamp < source_stamp
                or (last_source is not None and source_stamp <= last_source)
            ):
                result["invalid_or_old"] += 1
                continue
        if (
            not finite(stamp)
            or last is not None
            and stamp <= last
            or decision is not None
            and (not finite(decision) or decision < stamp)
            or inf is not None
            and not finite(inf)
        ):
            result["invalid_or_old"] += 1
            continue
        if last is not None:
            times.append((stamp - last) * 1000.0)
        last = stamp
        if inf is not None:
            elapsed.append(inf)
        if decision is None:
            result["missing_decision_stamp"] += 1
        else:
            latency.append((decision - stamp) * 1000.0)
        if source_stamp is not None:
            last_source = source_stamp
            driver_buffer.append((stamp - source_stamp) * 1000.0)
            if decision is not None:
                source_age.append((decision - source_stamp) * 1000.0)
    result.update(
        usb_dequeued_frames=len(times) + int(last is not None),
        capture_machine=dict(zip(("host", "boot_id", "device_model", "camera_index"), identity))
        if identity
        else None,
        dequeue_gap=ms_stats(times),
        inference_and_postprocessing=ms_stats(elapsed),
        dequeue_to_decision=ms_stats(latency),
        kernel_frame_to_dequeue=ms_stats(driver_buffer),
        kernel_frame_to_decision=ms_stats(source_age),
        kernel_frame_decision_age_above_250ms=sum(v > CAMERA_LIMIT_MS + 1e-7 for v in source_age),
        kernel_frame_fresh_decisions=sum(v <= CAMERA_LIMIT_MS + 1e-7 for v in source_age),
        gaps_above_250ms=sum(v > CAMERA_LIMIT_MS + 1e-7 for v in times),
        decision_age_above_250ms=sum(v > CAMERA_LIMIT_MS + 1e-7 for v in latency),
        individually_fresh_decisions=sum(v <= CAMERA_LIMIT_MS + 1e-7 for v in latency),
    )
    return result


def controls(path, mode):
    jitter, duration, completion = [], [], []
    identity = None
    prev_seq = prev_due = prev_end = first_due = None
    dropped = missed = 0
    for num, row in enumerate(records(path), 1):
        if not (
            row.get("source") == "control_loop"
            and row.get("clock") == "monotonic_ns"
            and row.get("mode") == mode
            and row.get("host")
            and row.get("boot_id")
        ):
            raise ValueError(f"Invalid or mixed control provenance on line {num}")
        names = ("seq", "period_ns", "due_ns", "start_ns", "end_ns")
        if any(type(row.get(k)) is not int or row[k] < 0 for k in names):
            raise ValueError(f"Invalid cycle timestamp/sequence on line {num}")
        seq, period, due, start, end = [row[k] for k in names]
        key = (row["host"], row["boot_id"], period)
        if identity is None:
            identity = key
            first_due = due
        if key != identity or period == 0 or end < start or start < due:
            raise ValueError(f"Mixed host/cadence or invalid deadline on line {num}")
        if prev_seq is not None:
            if seq <= prev_seq or due - prev_due != (seq - prev_seq) * period or start < prev_end:
                raise ValueError(
                    f"Expected a fixed target clock and increasing cycle index, line {num}"
                )
            dropped += seq - prev_seq - 1
        prev_seq, prev_due, prev_end = seq, due, end
        jitter.append((start - due) / 1e6)
        duration.append((end - start) / 1e6)
        completion.append((end - due) / 1e6)
        missed += int(end > due + period)
    if not jitter:
        raise ValueError(f"Empty {mode} control log")
    return dict(
        host=identity[0],
        boot_id=identity[1],
        period_ns=identity[2],
        first_due_ns=first_due,
        last_end_ns=prev_end,
        sampled_cycles=len(duration),
        unobserved_schedule_slots=dropped,
        completed_after_deadline=missed,
        entry_late=ms_stats(jitter),
        cycle_work=ms_stats(duration),
        from_schedule_to_finish=ms_stats(completion),
    )


def audit(camera_path, idle=None, vision_on=None):
    report = {"camera": camera(camera_path), "control": None, "serial_one_way_delay_measured": False}
    if (idle is None) != (vision_on is None):
        raise ValueError("Provide both idle and vision-on control logs")
    if idle is not None:
        a, b = controls(idle, "idle"), controls(vision_on, "vision_on")
        if any(a[k] != b[k] for k in ("host", "boot_id", "period_ns")):
            raise ValueError("Control samples must share a host, boot and period")
        if not (a["last_end_ns"] <= b["first_due_ns"] or b["last_end_ns"] <= a["first_due_ns"]):
            raise ValueError("Control A/B time intervals overlap")
        cap = report["camera"]
        machine = cap["capture_machine"] or {}
        same = bool(
            cap["usb_dequeued_frames"]
            and machine.get("host") == b["host"]
            and machine.get("boot_id") == b["boot_id"]
        )
        # Compare the recorded intervals too. A genuine log from a different time is not evidence of concurrency.
        within_on = []
        within_idle = 0
        if same:
            last = last_source = -1.0
            for row in records(camera_path):
                kind = row.get("timestamp_kind")
                stamp = row.get("dequeue_t" if kind == "v4l2_monotonic" else "t")
                decision = row.get("decision_t")
                if (
                    row.get("source") != "usb"
                    or kind not in ("host_dequeue", "v4l2_monotonic")
                    or not finite(stamp)
                    or stamp <= last
                ):
                    continue
                if kind == "v4l2_monotonic" and (
                    not finite(row.get("source_t"))
                    or row.get("t") != row["source_t"]
                    or stamp < row["source_t"]
                    or row["source_t"] <= last_source
                ):
                    continue
                if decision is not None and (not finite(decision) or decision < stamp):
                    continue
                if row.get("inference_ms") is not None and not finite(row["inference_ms"]):
                    continue
                last = stamp
                if kind == "v4l2_monotonic":
                    last_source = row["source_t"]
                if b["first_due_ns"] <= stamp * 1e9 <= b["last_end_ns"]:
                    within_on.append(stamp)
                if a["first_due_ns"] <= stamp * 1e9 <= a["last_end_ns"]:
                    within_idle += 1
        span_s = (b["last_end_ns"] - b["first_due_ns"]) / 1e9
        covered = (
            (within_on[-1] - within_on[0]) / span_s if span_s > 0 and len(within_on) >= 2 else 0.0
        )
        report["control"] = dict(
            idle=a,
            vision_on=b,
            vision_p95_work_increase_ms=round(
                b["cycle_work"]["p95_ms"] - a["cycle_work"]["p95_ms"], 4
            ),
            same_camera_host_and_boot=same,
            usb_frames_in_vision_run=len(within_on),
            usb_frames_in_idle_run=within_idle,
            vision_run_span_covered_fraction=round(covered, 4),
            camera_concurrent_evidence=len(within_on) >= 2 and within_idle == 0,
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("camera", type=Path)
    p.add_argument("--idle", type=Path)
    p.add_argument("--vision-on", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    try:
        report = audit(a.camera, a.idle, a.vision_on)
    except (OSError, ValueError) as exc:
        p.exit(2, str(exc) + "\n")
    result = json.dumps(report, ensure_ascii=False, indent=2)
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            f.write(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
