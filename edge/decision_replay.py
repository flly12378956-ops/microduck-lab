"""Offline decisions on synthetic observations. No images, devices or output backend."""

import argparse
from dataclasses import dataclass
import json

if __package__:
    from .safety_guard import MotionGuard
    from .task_control import TaskController
else:
    from safety_guard import MotionGuard
    from task_control import TaskController

PERSON, TAG = "person:1", "tag:7"


def frame(t, target=TAG, **changes):
    """A simulated clear approach. Only test cases may opt in to burst proposals."""
    obs = dict(
        t=t,
        target_id=target,
        confidence=0.95,
        x=0.0,
        imu_t=t,
        head_t=t,
        gait_t=t,
        head_yaw_deg=0.0,
        tilt_deg=1.0,
        support="double",
        gait_state="idle",
        range_m=0.85,
        range_error_m=0.025,
        path_clear=True,
        clear_t=t,
        estop=False,
        fault=False,
        motion_ok=True,
    )
    return {**obs, **changes}


@dataclass(frozen=True)
class Case:
    name: str
    changes: dict
    action: str
    reason: str
    at: int = 4
    mode: str = "approach_tag"
    enabled: bool = True
    request_ms: tuple[int, ...] = ()


def cases():
    yield Case("default", {}, "hold", "forward_not_enabled", enabled=False)
    yield Case("synthetic_ticket", {}, "forward4", "one_calibrated_burst", request_ms=(200,))
    for name, change, reason in (
        ("lost", dict(target_id=None), "target_missing_or_changed"),
        ("other_tag", dict(target_id="tag:12"), "target_missing_or_changed"),
        ("stale_image", dict(t=0.85), "camera_stale"),
        ("no_depth", dict(range_m=None), "metric_range_or_error_missing"),
        ("depth_error", dict(range_error_m=0.04), "metric_range_or_error_missing"),
        ("clear_unknown", dict(path_clear=None), "path_blocked_or_unknown"),
        ("clear_clock", dict(clear_t=1.12), "clearance_clock"),
        ("old_gait", dict(gait_t=0.90), "gait_stale"),
        ("old_head", dict(head_t=0.90), "head_stale"),
        ("estop", dict(estop=True), "estop"),
        ("fault", dict(fault=True), "fault"),
        ("mixed", dict(t=0.85, target_id=None, estop=True, path_clear=False), "estop"),
    ):
        yield Case(name, {4: change}, "stop", reason)
    yield Case(
        "not_yet_clear",
        {i: dict(motion_ok=False, path_clear=None) for i in (2, 3)},
        "hold", "confirm_metric_range",
    )
    yield Case(
        "borderline",
        {2: dict(range_m=0.610), 3: dict(range_m=0.649), 4: dict(range_m=0.645)},
        "hold", "confirm_metric_range",
    )
    busy = dict(gait_state="busy", gait_ticket=1, support="swing")
    for name, change, reason in (
        ("waiting_close", dict(range_m=0.49), "approach_stop_margin"),
        ("false_ack", dict(busy, gait_ticket=True), "wrong_gait_ticket"),
        ("obstacle", dict(busy, path_clear=False), "path_blocked_or_unknown"),
        ("obstacle_estop", dict(busy, path_clear=False, estop=True), "estop"),
        ("permission_lost", dict(busy, motion_ok=False), "motion_permission_withdrawn"),
    ):
        yield Case(name, {5: change}, "stop", reason, at=5, request_ms=(200,))
    yield Case(
        "uncertain_progress",
        {5: busy, 6: dict(gait_ticket=1), **{i: dict(range_m=0.82) for i in range(7, 12)}},
        "stop", "implausible_or_insufficient_progress", at=11, request_ms=(200,),
    )
    yield Case("framing", {}, "head_yaw", "center_target", mode="frame_person")
    for name, change, reason in (
        ("other_person", dict(target_id="person:2"), "target_missing_or_changed"),
        ("jump", dict(x=-0.45), "person_track_jump"),
        ("reselect", dict(needs_reselect=True), "person_reselection_required"),
        ("weak_person", dict(confidence=0.68), "target_missing_or_changed"),
        ("poor_image", dict(quality_ok=False), "person_reselection_required"),
    ):
        yield Case(name, {4: change}, "stop", reason, mode="frame_person")


def run(case):
    person = case.mode == "frame_person"
    target = PERSON if person else TAG
    control = TaskController(allow_bursts=case.enabled).start(case.mode, target)
    guard = MotionGuard()
    rows = []
    for i in range(case.at + (4 if case.action == "stop" else 1)):
        now = 1 + (50 * i) / 1000
        obs = frame(now, target, x=0.45 if person else 0.0)
        obs.update(case.changes.get(i, {}))
        intent = control.tick(now, obs)
        # The stationary guard sees these proposals in parallel. No guard result
        # drives the next synthetic observation or authorizes a real action.
        packet = guard.apply(now, intent, obs, obs["t"])
        if intent.get("intent_only") is not True or packet.get("intent_only") is not True:
            raise RuntimeError("non-intent output")
        rows.append(dict(
            ms=50 * i, action=intent["action"], reason=intent["reason"],
            guard=packet["action"], guard_reason=packet["reason"],
        ))
    event = rows[case.at]
    passed = (event["action"], event["reason"]) == (case.action, case.reason)
    if case.action == "stop":
        passed &= all(
            row["action"] == "stop" and row["reason"] == case.reason for row in rows[case.at:]
        )
    requests = [r for r in rows if r["action"] == "forward4"]
    passed &= all(r["guard"] == "stop" for r in requests)
    passed &= tuple(r["ms"] for r in requests) == case.request_ms
    expected = dict(action=case.action, reason=case.reason, request_ms=list(case.request_ms))
    return dict(name=case.name, passed=passed, event=event, expected=expected, trace=rows)


def replay():
    results = [run(case) for case in cases()]
    return dict(
        source="synthetic_decisions", hardware_output=False, authorizes_motion=False,
        all_checks=all(row["passed"] for row in results),
        passed=sum(row["passed"] for row in results), total=len(results), results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include every synthetic tick")
    args = parser.parse_args()
    report = replay()
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print("仅合成输入，硬件输出禁用。表中为任务建议与独立静态检查结果。")
        for row in report["results"]:
            event = row["event"]
            print("OK" if row["passed"] else "DIFF", row["name"], event["ms"],
                  event["action"], event["reason"], "->", event["guard"])
        print(report["passed"], "/", report["total"])
    return int(not report["all_checks"])


if __name__ == "__main__":
    raise SystemExit(main())
