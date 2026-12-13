"""Create labelled procedural synthetic exposures, test the route and exercise fault cases."""

import argparse
import json
from pathlib import Path
import tempfile
import shutil
import cv2
import numpy as np
from missions import InspectionRoute
from inspect_route import run
from compare_stations import compare
from marker import DICTIONARY
from guard_watch import publish
from safety_guard import MotionGuard


def background(alternate=False):
    """Geometric workspace with no downloaded images or people."""
    y, x = np.indices((540, 960))
    level = 68 + ((3 * x + 2 * y) // 49) % 34
    panel = np.stack((level + 24, level + 12, level), axis=-1).astype(np.uint8)
    for k, color in enumerate([(89, 152, 198), (167, 134, 78), (63, 129, 119)]):
        p = 65 + 305 * k
        cv2.rectangle(panel, (p, 245), (p + 205, 449), color, -1)
        cv2.circle(panel, (p + 100, 346), 45 + 8 * (alternate and k == 1), (64, 67, 72), -1)
    return panel


def measured(t, yaw=0.0):
    return dict(
        imu_t=t,
        tilt_deg=1.0,
        head_t=t,
        head_yaw_deg=yaw,
        gait_t=t,
        gait_state="idle",
        support="double",
    )


def scene(tag, photo, changed=False, exposure=0):
    h, w = 540, 960
    scale = min(w / photo.shape[1], h / photo.shape[0])
    bg = np.full((h, w, 3), 95, np.uint8)
    pic = cv2.resize(photo, None, fx=scale, fy=scale)
    xx = (w - pic.shape[1]) // 2
    yy = (h - pic.shape[0]) // 2
    bg[yy : yy + pic.shape[0], xx : xx + pic.shape[1]] = pic
    x, y = 450 + (exposure % 3 - 1), 60
    side = 60
    # ISO/gain change and 1-pixel camera movement, but the paper is physically the same.
    bg[y - 8 : y + side + 8, x - 8 : x + 2 * side + 20] = 232
    tile = cv2.aruco.generateImageMarker(DICTIONARY, tag, side)
    bg[y : y + side, x : x + side] = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
    x2 = x + round(1.2 * side)
    cv2.rectangle(bg, (x2 + 5, y + 8), (x2 + (45 if changed else 14), y + 47), (28, 30, 32), -1)
    return cv2.convertScaleAbs(bg, alpha=1.0 - 0.015 * (exposure % 3))


def exercise(out):
    out.mkdir(exist_ok=False, parents=True)
    first, second = background(), background(True)

    def images(recheck=False, problem=None):
        for i in range(60):
            t = round(i * 0.05, 4)
            tag = 7 if i < 11 else 12
            shown = 6 if problem == "wrong" else tag
            img = scene(shown, second if tag == 12 and recheck else first, tag == 12 and recheck, i)
            if problem == "cover" and i == 6:
                img[:] = 100
            state = measured(t)
            if problem == "single" and i == 15:
                state["support"] = "swing"
            if problem == "stale" and i == 14:
                state["imu_t"] = t - 0.5
            if problem == "frozen_neutral" and i >= 20:
                state["head_t"] = 1.0
            yield img, t, t + 0.01, state

    checks = {}
    fault_reasons = {}
    normal = run(images(), out / "first", [7, 12], "generated_fixture")
    recheck = run(images(True), out / "second", [7, 12], "generated_fixture")
    checks["two_ordered_acks_and_measured_neutral"] = all(
        v["complete"] and [i["tag"] for i in v["visits"]] == [7, 12] for v in [normal, recheck]
    )
    result = compare(out / "first", out / "second", out / "change")
    statuses = [x["status"] for x in result["stations"]]
    checks["stable_and_changed_station"] = statuses == [
        "no_change_above_threshold",
        "persistent_change",
    ]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for fault, reason in [
            ("cover", "target_missing_or_changed"),
            ("single", "unowned_motion_or_unstable_support"),
            ("stale", "imu_stale"),
            ("wrong", "input_ended_before_completion"),
            ("frozen_neutral", "head_stale"),
        ]:
            r = run(images(problem=fault), tmp / fault, [7, 12], "generated_fixture")
            fault_reasons[fault] = r["reason"]
            expected = {reason, "lease_expired"} if fault == "frozen_neutral" else {reason}
            checks[fault] = (not r["complete"]) and r["reason"] in expected
        stop_path = tmp / "cancel"
        stop_path.touch()
        r = run(images(), tmp / "aborted", [7, 12], "generated_fixture", stop_path)
        checks["explicit_cancel"] = r["reason"] == "operator_stop_file" and not r["visits"]
        try:
            compare(out / "first", out / "first", tmp / "duplicate")
        except ValueError:
            checks["reused_archive_refused"] = True
        else:
            checks["reused_archive_refused"] = False
        shutil.copytree(out / "second", tmp / "tamper")
        (tmp / "tamper/tag07.png").write_bytes(b"corrupted")
        x = compare(out / "first", tmp / "tamper", tmp / "tamper_review")
        checks["damaged_image_not_counted_as_change"] = (
            x["stations"][0].get("status") == "inconclusive"
        )
        manifest = json.loads((tmp / "tamper/route.json").read_text())
        manifest["visits"].pop()
        publish(tmp / "tamper/route.json", manifest)
        try:
            compare(out / "first", tmp / "tamper", tmp / "incomplete")
        except ValueError:
            checks["claimed_complete_missing_station_refused"] = True
        else:
            checks["claimed_complete_missing_station_refused"] = False

    # An asynchronous receiver may return the previous saved frame after the next camera frame.
    def pending():
        task = InspectionRoute()
        g = MotionGuard()
        for k in range(15):
            t = k * 0.05
            marker = dict(target_id="tag:7", confidence=1.0, x=0.0)
            req = task.tick(t + 0.01, measured(t), t, marker)
            p = g.apply(t + 0.01, req, measured(t), t)
            if p["action"] == "capture":
                return task, g, t, marker, p
        raise AssertionError("no pending capture")

    route, g, t, mark, p = pending()
    r = route.tick(t + 0.06, measured(t + 0.05), t + 0.05, mark)
    checks["pending_ack_waits"] = r["action"] == "hold" and route.pending == t
    route.accept(p, t, "persisted.png")
    checks["ack_selects_next_id"] = route.tag == 12
    route, g, t, mark, p = pending()
    route.defer(dict(action="hold"), t)
    checks["guard_reject_same_frame_not_reused"] = (
        route.tick(t + 0.012, measured(t), t, mark)["action"] == "hold"
    )
    checks["guard_reject_next_exposure_recaptures"] = (
        route.tick(t + 0.06, measured(t + 0.05), t + 0.05, mark)["action"] == "capture"
    )
    route, g, t, mark, p = pending()
    for i in range(1, 11):
        ts = t + 0.05 * i
        req = route.tick(ts + 0.01, measured(ts), ts, mark)
    checks["ack_timeout_latched"] = (
        req["action"] == "stop" and req["reason"] == "capture_ack_timeout"
    )
    route, g, t, mark, p = pending()
    try:
        route.accept(p, t + 0.01, "wrong.png")
    except ValueError:
        pass
    checks["mismatched_ack_aborts"] = route.state == "aborted" and not route.saved
    result = dict(
        conditions="Synthetic camera and nominal telemetry, geometric backgrounds made in memory",
        checks=checks,
        fault_reasons=fault_reasons,
        comparison=statuses,
        all_pass=all(checks.values()),
    )
    publish(out / "checks.json", result)
    print(result)
    if not result["all_pass"]:
        raise AssertionError([k for k, v in checks.items() if not v])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    exercise(p.parse_args().out)
