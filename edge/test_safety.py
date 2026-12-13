"""Fault injection and two-process wall-clock tests; all outputs are local and motor-free."""

import argparse, json, tempfile, time
from pathlib import Path
from guard_watch import Watchdog, read
from safety_guard import MotionGuard, LeaseReceiver, LEASE_S


def sample(t):
    return dict(
        imu_t=t,
        head_t=t,
        gait_t=t,
        head_yaw_deg=0.0,
        tilt_deg=1.0,
        gait_state="idle",
        support="double",
    )


def run():
    checks = {}

    def test(name, truth):
        assert truth, name
        checks[name] = True

    def armed():
        g = MotionGuard()
        g.apply(1.0, {"action": "hold"}, sample(1.0), 1.0)
        return g

    for key, val in [
        ("estop", True),
        ("fault", True),
        ("head_yaw_deg", 7.6),
        ("tilt_deg", 6.1),
        ("gait_state", "busy"),
        ("support", "swing"),
        ("imu_t", 0.80),
        ("gait_t", 0.80),
        ("head_t", 0.80),
        ("imu_t", float("nan")),
        ("gait_t", 1.06),
    ]:
        g = armed()
        s = sample(1.05)
        s[key] = val
        out = g.apply(1.05, {"action": "hold"}, s, 1.05)
        test(
            f"{key}_{val}_stops_and_latches",
            out["action"] == "stop"
            and g.apply(1.07, {"action": "hold"}, sample(1.07), 1.07)["action"] == "stop",
        )
    for action in ("forward4", "torque_off", "reset", "unrecognized"):
        test(
            "blocked_" + action,
            armed().apply(1.05, dict(action=action), sample(1.05), 1.05)["action"] == "stop",
        )
    test(
        "out_of_range_target",
        armed().apply(1.05, dict(action="head_yaw", head_yaw_deg=7), sample(1.05), 1.05)["action"]
        == "stop",
    )
    test(
        "stale_camera",
        armed().apply(1.05, dict(action="hold"), sample(1.05), 0.5)["action"] == "stop",
    )
    test(
        "producer_gap",
        armed().apply(1.11, dict(action="hold"), sample(1.11), 1.11)["action"] == "stop",
    )
    test(
        "clock_reversed",
        armed().apply(0.99, dict(action="hold"), sample(0.99), 0.99)["action"] == "stop",
    )
    test(
        "boot_missing_inputs_holds",
        MotionGuard().apply(0.01, dict(action="hold"), {}, None)["action"] == "hold",
    )
    g = armed()
    p = g.apply(1.05, dict(action="head_yaw", head_yaw_deg=4), sample(1.05), 1.05)
    test("bounded_angular_speed", abs(p["head_yaw_deg"] - 0.4) < 1e-10)
    test(
        "a_frame_cannot_move_twice",
        g.apply(1.06, dict(action="head_yaw", head_yaw_deg=4), sample(1.06), 1.05)["action"]
        == "hold",
    )
    test(
        "absolute_tracking_error_latches",
        any(
            g.apply(t, dict(action="head_yaw", head_yaw_deg=6), sample(t), t)["action"] == "stop"
            for t in [1.0 + 0.05 * k for k in range(2, 20)]
        ),
    )
    g = armed()
    p = g.apply(1.05, dict(action="capture", frame_t=1.05, target_id="tag:7"), sample(1.05), 1.05)
    r = LeaseReceiver(g.session)
    r.accept(1.06, p)
    test(
        "capture_delivered_once",
        r.poll(1.06)["action"] == "capture" and r.poll(1.061)["action"] == "hold",
    )
    test(
        "mismatched_capture",
        g.apply(1.08, dict(action="capture", frame_t=1.01, target_id="tag:7"), sample(1.08), 1.08)[
            "action"
        ]
        == "stop",
    )
    test(
        "repeat_does_not_renew", not r.accept(1.13, p) and r.poll(1.151)["reason"] == "lease_expired"
    )
    test(
        "expired_session_never_resumes",
        not r.accept(1.17, dict(p, seq=99, issued_at=1.17, expires_at=1.26)),
    )
    for name, fields in [
        ("wrong_session", dict(session="other")),
        ("NaN", dict(issued_at=float("nan"))),
        ("extended_lease", dict(expires_at=2)),
        ("negative_sequence", dict(seq=-1)),
        ("future", dict(issued_at=1.08)),
        ("unapproved_action", dict(action="forward4")),
        ("invalid_head", dict(action="head_yaw", head_yaw_deg=-9.0)),
    ]:
        r = LeaseReceiver(g.session)
        test(
            "receiver_" + name,
            not r.accept(1.06, dict(p, **fields)) and r.poll(1.06)["action"] == "stop",
        )
    r = LeaseReceiver(g.session)
    r.accept(1.06, p)
    test(
        "same_sequence_with_different_payload",
        not r.accept(1.061, dict(p, action="hold")) and r.fault == "sequence_replay",
    )
    for source, stamp, lifetime in [
        ("imu", 0.95, 0.12),
        ("head", 0.92, 0.15),
        ("gait", 0.92, 0.15),
        ("camera", 0.82, 0.25),
    ]:
        # Arrange an initially fresh input with only 20 ms of remaining life.
        g = MotionGuard()
        s = sample(1.05)
        if source != "camera":
            s[source + "_t"] = stamp
        p = g.apply(1.05, {"action": "hold"}, s, stamp if source == "camera" else 1.05)
        r = LeaseReceiver(g.session)
        test(
            "shortened_" + source + "_deadline",
            g.armed
            and abs(p["expires_at"] - stamp - lifetime) < 1e-8
            and r.accept(1.06, p)
            and r.poll(1.069)["action"] == "hold"
            and r.poll(1.071)["reason"] == "lease_expired",
        )
    real = {}
    with tempfile.TemporaryDirectory() as tmp:
        for case in ("producer_frozen", "observer_terminated", "normal_close", "explicit_cancel"):
            g = MotionGuard()
            with Watchdog(Path(tmp) / case, g.session) as remote:
                now = time.monotonic()
                p = g.apply(now, dict(action="hold"), sample(now), now)
                ans = remote.send(p)
                test(
                    case + "_handshake",
                    ans["action"] == "hold" and read(remote.status)["last_seq"] == p["seq"],
                )
                if case == "producer_frozen":
                    until = time.monotonic() + 1
                    while time.monotonic() < until and read(remote.status)["action"] != "stop":
                        time.sleep(0.002)
                    s = read(remote.status)
                    test(
                        "independent_process_expires_frozen_producer",
                        s["action"] == "stop" and s["reason"] == "lease_expired",
                    )
                    real["producer_freeze_to_watchdog_stop_ms"] = 1000 * (
                        s["checked_at"] - p["issued_at"]
                    )
                    real["over_100ms_deadline_poll_lag_ms"] = 1000 * (
                        s["checked_at"] - p["expires_at"]
                    )
                    test("resume_after_freeze_blocked", remote.send(p)["action"] == "stop")
                if case == "observer_terminated":
                    remote.process.terminate()
                    remote.process.wait(timeout=3)
                    test("observer_failure_stops_producer", remote.send(p)["action"] == "stop")
                if case == "explicit_cancel":
                    stop = g.stop(time.monotonic(), "operator_cancel")
                    test("explicit_cancel_dispatched", remote.send(stop)["action"] == "stop")
            if case == "explicit_cancel":
                test(
                    "cancel_reason_preserved_on_exit",
                    read(remote.status)["reason"] == "operator_cancel",
                )
            if case == "normal_close":
                test("orderly_shutdown_latched", read(remote.status)["action"] == "stop")
    return dict(
        all_pass=True,
        named_checks=len(checks),
        checks=checks,
        wall_clock_measurements=real,
        lease_ms=LEASE_S * 1000,
        scope="Host software scheduling; no physical motor stop latency measured",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = run()
    print(json.dumps(result, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")
