"""Regression of log provenance, deadlines and fresh-frame accounting, no hardware."""

import json
import tempfile
from pathlib import Path
from timing_audit import audit, controls


def put(folder, name, rows):
    path = folder / name
    path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf8")
    return path


def expected_error(callback):
    try:
        callback()
    except ValueError:
        return
    raise AssertionError("expected invalid input to be rejected")


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        camera_meta = dict(
            host="test",
            boot_id="test-boot",
            device_model="fixture",
            camera_index=0,
            source="usb",
            timestamp_kind="host_dequeue",
        )
        cam = put(
            root,
            "cam",
            [
                dict(camera_meta, t=1.0, decision_t=1.250, inference_ms=210.0),
                dict(camera_meta, t=1.0),
                dict(camera_meta, t=0.99),
                dict(camera_meta, t=1.01, decision_t=1.34, inference_ms=320.0),
                dict(camera_meta, t=1.28, decision_t=1.55, inference_ms=260.0),
                dict(t=1.30, decision_t=1.31),
                dict(t=0.1, source="repeated.jpg", timestamp_kind="illustrative_10Hz"),
                dict(reason="camera_read_failed"),
            ],
        )
        cam_result = audit(cam)["camera"]
        assert (
            cam_result["usb_dequeued_frames"],
            cam_result["invalid_or_old"],
            cam_result["unknown_source"],
            cam_result["file_or_fixture"],
        ) == (3, 2, 1, 1)
        assert (
            cam_result["gaps_above_250ms"],
            cam_result["decision_age_above_250ms"],
            cam_result["individually_fresh_decisions"],
        ) == (1, 2, 1)
        assert (
            cam_result["camera_read_failed"] == 1
            and cam_result["dequeue_to_decision"]["p50_ms"] == 270.0
        )
        assert cam_result["dequeue_gap"] == dict(n=2, p50_ms=140.0, p95_ms=257.0, max_ms=270.0)
        source = dict(camera_meta, timestamp_kind="v4l2_monotonic")
        kernel = put(
            root,
            "kernel",
            [
                dict(source, t=t, source_t=t, dequeue_t=d, decision_t=e)
                for t, d, e in [
                    (1.0, 1.24, 1.26),
                    (1.3, 1.31, 1.32),
                    (1.30, 1.34, 1.35),
                    (1.4, 1.39, 1.41),
                ]
            ],
        )
        k = audit(kernel)["camera"]
        assert k["usb_dequeued_frames"] == 2 and k["invalid_or_old"] == 2
        assert (
            k["dequeue_to_decision"]["max_ms"] == 20.0
            and k["kernel_frame_to_decision"]["max_ms"] == 260.0
        )
        assert (
            k["kernel_frame_to_dequeue"]["max_ms"] == 240.0
            and k["kernel_frame_decision_age_above_250ms"] == 1
            and k["kernel_frame_fresh_decisions"] == 1
        )
        legacy = put(
            root,
            "legacy",
            [
                dict(source="usb", timestamp_kind="host_dequeue", t=8, inference_ms=30),
                dict(source="usb", timestamp_kind="host_dequeue", t=9, inference_ms=32),
            ],
        )
        assert audit(legacy)["camera"]["missing_decision_stamp"] == 2

        def cycles(mode, base, slots, end_lags):
            return [
                dict(
                    host="test",
                    boot_id="test-boot",
                    source="control_loop",
                    clock="monotonic_ns",
                    mode=mode,
                    seq=i,
                    period_ns=10_000_000,
                    due_ns=base + i * 10_000_000,
                    start_ns=base + i * 10_000_000 + 100_000,
                    end_ns=base + i * 10_000_000 + lag,
                )
                for i, lag in zip(slots, end_lags)
            ]

        idle = put(root, "idle", cycles("idle", 20_000_000, [0, 1, 2], [300_000] * 3))
        on = cycles("vision_on", 1_000_000_000, [0, 1, 3], [2_000_000, 14_000_000, 8_000_000])
        vision = put(root, "on", on)
        full = audit(cam, idle, vision)["control"]
        assert (
            full["vision_on"]["completed_after_deadline"] == 1
            and full["vision_on"]["unobserved_schedule_slots"] == 1
        )
        assert (
            full["vision_on"]["cycle_work"]["max_ms"] == 13.9 and full["camera_concurrent_evidence"]
        )
        assert not audit(legacy, idle, vision)["control"]["camera_concurrent_evidence"]
        overlap = put(root, "both", cycles("vision_on", 20_000_000, [0], [50_000_000]))
        expected_error(lambda: audit(cam, idle, overlap))
        reordered = put(root, "badseq", [on[1], on[0]])
        expected_error(lambda: controls(reordered, "vision_on"))
        mixed_host = put(root, "foreign", [dict(x, boot_id="different") for x in on])
        expected_error(lambda: audit(cam, idle, mixed_host))
        outside = put(
            root,
            "outside",
            [
                dict(camera_meta, t=100, decision_t=100.01),
                dict(camera_meta, t=100.03, decision_t=100.05),
            ],
        )
        assert not audit(outside, idle, vision)["control"]["camera_concurrent_evidence"]
        contaminated = put(
            root,
            "cam_in_idle",
            [dict(camera_meta, t=x, decision_t=x + 0.003) for x in (0.025, 1.005, 1.015)],
        )
        bad = audit(contaminated, idle, vision)["control"]
        assert bad["usb_frames_in_idle_run"] == 1 and not bad["camera_concurrent_evidence"]
        # Invalid capture sources may be stored and reported, never accepted as USB data.
        fixture = put(
            root, "fixture", [dict(source="x.jpg", timestamp_kind="illustrative_10Hz", t=0.1)] * 5
        )
        assert audit(fixture)["camera"]["usb_dequeued_frames"] == 0
        print(
            json.dumps(
                {
                    "synthetic": True,
                    "usb_format_accepted": 3,
                    "old_rejected": 2,
                    "stale_decisions": 2,
                    "file_frames_excluded": 5,
                    "one_deadline_miss": True,
                    "missing_slot_count": 1,
                    "mismatched_boot_and_overlapping_runs_rejected": True,
                    "all_pass": True,
                }
            )
        )


if __name__ == "__main__":
    run()
