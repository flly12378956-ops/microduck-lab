"""Run offline observation/command regression tests and measured four-step replay."""

import argparse
import csv
import json
import math
from pathlib import Path

from task_control import TaskController

HERE = Path(__file__).resolve().parent
PERSON, TAG = "person:1", "tag:7"


def frame(t, target=TAG, **changes):
    obs = dict(
        t=t,
        target_id=target,
        confidence=0.95,
        x=0.0,
        imu_t=t,
        head_yaw_deg=0.0,
        tilt_deg=1.0,
        support="double",
        gait_state="idle",
        range_m=0.85,
        range_error_m=0.025,
        path_clear=True,
        clear_t=t,
        motion_ok=True,
    )
    return {**obs, **changes}


def acquire(mode="approach_tag", enabled=True):
    target = PERSON if mode == "frame_person" else TAG
    ctl = TaskController(allow_bursts=enabled).start(mode, target)
    actions = [ctl.tick(i * 0.05, frame(i * 0.05, target)) for i in range(5)]
    return ctl, actions


def replay():
    with (HERE / "four_steps.csv").open() as source:
        gait = [dict((k, float(v)) for k, v in row.items()) for row in csv.DictReader(source)]
    ctl = TaskController(allow_bursts=True).start("approach_tag", TAG)
    label_x = 0.85
    x = 0.0
    y = 0.0
    base_x = 0.0
    base_y = 0.0
    seq = None
    gait_i = None
    history = []
    tickets = []
    for i in range(1200):
        t = round(0.05 * i, 5)
        sample = {}
        if gait_i is not None:
            g = gait[gait_i]
            x = base_x + g["dx"]
            y = base_y + g["dy"]
            sample = dict(
                tilt_deg=g["tilt_deg"],
                head_yaw_deg=g["head_yaw_deg"],
                gait_ticket=seq,
                support="double" if min(g["left_N"], g["right_N"]) > 1 else "swing",
                gait_state="busy" if gait_i < len(gait) - 1 else "idle",
            )
            gait_i = gait_i + 1 if gait_i < len(gait) - 1 else None
        distance = label_x - x
        obs = frame(t, range_m=distance, x=y / (distance * math.tan(math.radians(35))), **sample)
        cmd = ctl.tick(t, obs)
        if cmd["action"] == "forward4":
            assert gait_i is None
            seq = cmd["ticket"]
            base_x = x
            base_y = y
            gait_i = 0
            tickets.append(seq)
        if not history or cmd["reason"] != history[-1]["reason"]:
            history.append(
                dict(t=t, action=cmd["action"], reason=cmd["reason"], range_m=round(distance, 4))
            )
        if cmd["action"] == "stop" or cmd["reason"] == "standoff_reached":
            break
    assert history[-1]["reason"] == "standoff_reached", history
    assert len(tickets) == len(set(tickets)) == 3 and 0.50 < distance < 0.63
    return {
        "independent_four_step_replays": len(tickets),
        "last_range_m": round(distance, 4),
        "start_range_m": label_x,
        "elapsed_s": t,
        "states": history,
        "scope": "Replayed trunk translation, tilt, head yaw and loads from one nominal run; fixed tag, ideal planar projection, simulated clear lane and approvals. No new multiburst contact integration.",
    }


def regressions():
    results = {}

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        results[name] = True

    ctl, prior = acquire()
    ticket = prior[-1]["ticket"]
    check("one_ticket_after_stable_frames", sum(x["action"] == "forward4" for x in prior) == 1)
    w = ctl.tick(0.25, frame(0.25))
    check("repeated_idle_never_reissues", w["action"] == "monitor")
    a = ctl.tick(0.30, frame(0.30, gait_state="busy", support="swing", gait_ticket=ticket))
    check("acknowledged_swing_monitored", a["reason"] == "executing")
    a = ctl.tick(
        0.35, frame(0.35, gait_state="busy", support="swing", gait_ticket=ticket, path_clear=False)
    )
    check(
        "obstacle_mid_swing_requests_supported_stop",
        a.get("stop_policy", "").startswith("request_supported_stop"),
    )
    check("clearance_restored_cannot_auto_restart", ctl.tick(0.40, frame(0.40))["action"] == "stop")
    ctl, actions = acquire(enabled=False)
    check("unarmed_never_walks", all(a["action"] != "forward4" for a in actions))
    for title, change in [
        ("lost_target", {"target_id": None}),
        ("identity_swap", {"target_id": "tag:17"}),
        ("stale_camera", {"t": 0.0}),
        ("stale_imu", {"imu_t": 0.0}),
        ("future_camera", {"t": 1.0}),
        ("stale_clearance", {"clear_t": 0.0}),
        ("unknown_clearance", {"path_clear": None}),
        ("unapproved_gait", {"motion_ok": False}),
        ("excess_tilt", {"tilt_deg": 9.0}),
        ("NaN_range", {"range_m": math.nan}),
        ("missing_range_error", {"range_error_m": None}),
        ("stale_or_wrong_ticket", {"gait_state": "busy", "gait_ticket": 788}),
        ("head_not_aligned_with_torso", {"head_yaw_deg": 4.0}),
        ("out_of_view_axis", {"x": 0.20}),
        ("too_close", {"range_m": 0.46}),
    ]:
        ctl, _ = acquire()
        check(title, ctl.tick(0.31, {**frame(0.31), **change})["action"] == "stop")
    ctl, _ = acquire()
    for now in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        cmd = ctl.tick(now, frame(now))
    check("missing_executor_ack_times_out", cmd["reason"] == "gait_ack_timeout")
    ctl, _ = acquire()
    check(
        "operator_stop_cancels_arm",
        ctl.stop()["action"] == "stop" and ctl.tick(0.26, frame(0.26))["action"] == "stop",
    )
    ctl, _ = acquire()
    check(
        "clock_regression_latches",
        ctl.tick(0.15, frame(0.15))["reason"] == "invalid_monotonic_clock",
    )
    ctl, _ = acquire()
    check(
        "out_of_order_camera_latches", ctl.tick(0.21, frame(0.10))["reason"] == "camera_out_of_order"
    )
    ctl = TaskController().start("frame_person", PERSON)
    requests = [ctl.tick(i * 0.04, frame(0, PERSON, x=0.6)) for i in range(6)]
    check("one_capture_cannot_build_track", all(x["action"] == "hold" for x in requests))
    ctl = TaskController().start("frame_person", PERSON)
    yaw = 0.0
    emitted = []
    for i in range(50):
        t = 0.05 * i
        # Optical-axis response for a static subject on the right of centre.
        x = 0.13 + (yaw / 27.0)
        a = ctl.tick(t, frame(t, PERSON, x=x, head_yaw_deg=yaw))
        if a["action"] == "head_yaw":
            new_yaw = a["head_yaw_deg"]
            check("head_limits_and_rate", abs(new_yaw) <= 6 and abs(new_yaw - yaw) <= 0.501)
            yaw = new_yaw
        emitted.append(a["action"])
    check(
        "framing_converges_legs_still",
        abs(x) <= 0.075 and "head_yaw" in emitted and "forward4" not in emitted,
    )
    ctl = TaskController().start("inspect_tag", TAG)
    calls = [ctl.tick(i * 0.05, frame(i * 0.05, tilt_deg=4 if i < 8 else 0.0)) for i in range(26)]
    marks = [c for c in calls if c["action"] == "capture"]
    check(
        "stationary_inspection_single_fresh_capture", len(marks) == 1 and marks[0]["frame_t"] >= 0.69
    )
    ctl = TaskController(allow_bursts=True).start("approach_tag", TAG)
    calls = [ctl.tick(i * 0.05, frame(i * 0.05, range_m=0.70 if i % 2 else 0.55)) for i in range(12)]
    check("jittering_metric_depth_cannot_walk", all(c["action"] != "forward4" for c in calls))
    ctl, _ = acquire()
    ticket = ctl.ticket
    ctl.tick(0.25, frame(0.25, gait_state="busy", gait_ticket=ticket))
    ctl.tick(0.30, frame(0.30, gait_state="idle", gait_ticket=ticket))
    calls = [ctl.tick(0.30 + i * 0.05, frame(0.30 + i * 0.05)) for i in range(1, 10)]
    check(
        "no_progress_blocks_second_request",
        calls[-1]["reason"] == "implausible_or_insufficient_progress",
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    opts = p.parse_args()
    results = regressions()
    report = {
        "test_cases": len(results),
        "passed": sum(results.values()),
        "checks": results,
        "approach_replay": replay(),
    }
    if opts.out:
        opts.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("test_cases", "passed")}, ensure_ascii=False))
    print(report["approach_replay"]["states"][-1])
