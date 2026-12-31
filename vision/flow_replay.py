"""离线合成流。人物是匿名轮廓框，标记由 OpenCV 识别，通路判断独立模拟。"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vision")]
from edge.safety_guard import LeaseReceiver, MotionGuard
from edge.task_control import TaskController, finite
from marker import DICTIONARY, read_tag
from observe import Session

CALIBRATION = dict(
    resolution_px=[640, 360],
    K=[[640, 0, 319.5], [0, 640, 179.5], [0, 0, 1]],
    dist=[0.0] * 5,
    tag_black_width_m=0.08,
    validated_z_interval_m=[0.35, 1.40],
    validated_error_m=0.025,
)


@dataclass(frozen=True)
class Scenario:
    title: str
    mode: str
    at: int
    reason: str
    tickets_ms: tuple = ()
    proposal_test: bool = True
    calibrated: bool = True


PERSON, TAG, PHOTO = "frame_person", "approach_tag", "inspect_tag"
CASES = {
    "framing": Scenario("单框移动，只构图", PERSON, 3, "center_target"),
    "hidden_swap": Scenario("相同画面，身份无法分辨", PERSON, 3, "center_target"),
    "crossing": Scenario("同类交叉，次框较弱", PERSON, 4, "person_reselection_required"),
    "ambiguous_start": Scenario("首帧多人，禁止自动认领", PERSON, 0, "person_reselection_required"),
    "lost": Scenario("已锁定的框消失", PERSON, 4, "person_reselection_required"),
    "dropped": Scenario("生产者断流，独立接收端过期", PERSON, 6, "lease_expired"),
    "unmarked_object": Scenario("无标记物体，仅计数", TAG, 4, "target_missing_or_changed"),
    "inspect": Scenario("七号标记定点检查", PHOTO, 9, "save_this_frame"),
    "default": Scenario("已见标记，默认未启用接近", TAG, 4, "forward_not_enabled", proposal_test=False),
    "standoff": Scenario("已到模拟保持距离", TAG, 4, "standoff_reached"),
    "no_depth": Scenario("缺少模拟内参", TAG, 2, "metric_range_or_error_missing", calibrated=False),
    "wrong_tag": Scenario("标记换号", TAG, 4, "target_missing_or_changed"),
    "two_tags": Scenario("两个同号标记", TAG, 4, "target_missing_or_changed"),
    "obstacle": Scenario("提议前通道受阻", TAG, 4, "path_blocked_or_unknown"),
    "obstacle_busy": Scenario("模拟执行中出现障碍", TAG, 5, "path_blocked_or_unknown", (200,)),
    "corridor_uncertain": Scenario("模拟误差跨过通道阈值", TAG, 4, "path_blocked_or_unknown"),
    "unknown": Scenario("无独立通路读数", TAG, 4, "path_blocked_or_unknown"),
    "stale": Scenario("图像已过期", TAG, 4, "camera_stale"),
    "frame_clock": Scenario("漏检后图像时间倒退", TAG, 2, "camera_out_of_order"),
    "clearance_clock": Scenario("确认阶段通路时钟倒退", TAG, 2, "clearance_clock"),
    "repeated_frame": Scenario("重复曝光不增加票数", TAG, 4, "await_new_image", (300,)),
    "conflicting_frame": Scenario("同一时间戳却换了图像内容", TAG, 3, "camera_frame_conflict"),
    "frozen_clearance": Scenario("三张图只配一次通路读数", TAG, 4, "await_new_clearance", (350,)),
    "old_ack": Scenario("执行回执早于请求", TAG, 5, "gait_ack_predates_request", (200,)),
    "same_ack": Scenario("执行与结束回执同一时间", TAG, 6, "gait_ack_not_newer", (200,)),
}


class Plane:
    """Minimal grayscale image interface used by the regular observation-quality check."""
    size = (640, 360)

    def __init__(self, background):
        self.gray = np.full((360, 640), background, np.uint8)

    def convert(self, mode):
        if mode != "L":
            raise ValueError("grayscale only")
        return self

    def resize(self, size):
        return cv2.resize(self.gray, size, interpolation=cv2.INTER_AREA)

    def boxes(self):
        # Tall components stand in for person candidates. The label is only a fixture.
        _, _, stats, _ = cv2.connectedComponentsWithStats((self.gray < 160).astype("uint8"))
        for x, y, w, h, area in stats[1:]:
            if area > 10000:
                patch = self.gray[y:y + h, x:x + w]
                yield dict(
                    label="person" if h > w else "object",
                    confidence=0.95 if patch.mean() < 80 else 0.62,
                    xyxy=[int(v) for v in (x, y, x + w, y + h)],
                )


def clearance(distance, error):
    """Synthetic independent corridor sensor. 0.70 m is only a fixture threshold."""
    if not finite(distance) or not finite(error) or not 0 < error < distance:
        return None
    if distance - error > 0.70:
        return True
    if distance + error < 0.70:
        return False
    return None


def variation(seed):
    if seed is None:
        return 0, 0, 230, 35, 115, 64
    rng = np.random.default_rng(seed)
    limits = ((-10, 11), (-14, 15), (210, 246), (15, 61), (90, 146), (62, 73))
    return tuple(int(rng.integers(a, b)) for a, b in limits)


def sample(name, k, settings):
    """Only this test fixture knows which scenario is being generated."""
    t = 1 + k / 20
    if name == "dropped" and 4 <= k < 11:
        return t, None
    stamp = t
    if (name == "repeated_frame" and k in (3, 4)) or (name == "conflicting_frame" and k == 3):
        stamp = 1.1
    if name == "stale" and k == 4:
        stamp = t - 0.3
    if name == "frame_clock" and k == 2:
        stamp = 1.025
    sensors = dict(
        imu_t=t, head_t=t, gait_t=t, tilt_deg=1.0, head_yaw_deg=0.0,
        support="double", gait_state="idle", estop=False, fault=False, clear_t=t,
    )
    corridor = (1.20, 0.03)
    if (name == "obstacle" and k == 4) or (name == "obstacle_busy" and k == 5):
        corridor = (0.36, 0.03)
    if name == "corridor_uncertain" and k == 4:
        corridor = (0.71, 0.04)
    if name == "unknown":
        sensors.update(clear_t=None)
        corridor = (None, None)
    if name == "frozen_clearance" and k in (3, 4):
        sensors["clear_t"] = 1.1
    if name == "clearance_clock" and k == 2:
        sensors["clear_t"] = 1.01
    if name in ("obstacle_busy", "old_ack", "same_ack") and k == 5:
        sensors.update(gait_ticket=1, gait_state="busy", support="swing")
    if name == "old_ack" and k in (4, 5):
        sensors["gait_t"] = 1.16 if k == 4 else 1.18
    if name == "same_ack" and k == 6:
        sensors.update(gait_t=1.25, gait_ticket=1)
    dx, dy, background, strong, weak, side = settings
    image = Plane(background)
    if CASES[name].mode == PERSON:
        x = dx + (388, 398, 408, 410, 414, 402, 372, 336)[min(k, 7)]
        band = image.gray[65 + dy:295 + dy]
        if (name == "crossing" and k == 4) or (name == "ambiguous_start" and k == 0):
            band[:, 356 + dx:424 + dx] = weak
            band[:, 448 + dx:516 + dx] = strong
        elif not (name == "lost" and k == 4):
            band[:, x - 34:x + 34] = strong
    elif name == "unmarked_object":
        image.gray[120 + dy:240 + dy, 225 + dx:415 + dx] = strong
    elif not (name == "frame_clock" and k == 1):
        width = 92 if name == "standoff" else side
        code = 12 if name == "wrong_tag" and k == 4 else 7
        x = 325 if name == "conflicting_frame" and k == 3 else 320
        tile = cv2.aruco.generateImageMarker(DICTIONARY, code, width)
        for cx in ([200, 440] if name == "two_tags" and k == 4 else [x]):
            l, u = cx + dx - width // 2, 180 + dy - width // 2
            image.gray[u:u + width, l:l + width] = tile
    return t, (stamp, image, sensors, corridor)


def simulate(name, settings):
    case = CASES[name]
    person = case.mode == PERSON
    enabled = case.mode == TAG and case.proposal_test
    calibration = CALIBRATION if case.calibrated else None
    ctl = TaskController(allow_bursts=enabled).start(case.mode, "person:1" if person else "tag:7")
    guard = MotionGuard()
    receiver = LeaseReceiver(guard.session)
    session = Session()
    trace = []
    for k in range(13):
        now, data = sample(name, k, settings)
        row = dict(ms=k * 50, task=None, guard=None, reason=None)
        if data is not None:
            stamp, image, feedback, corridor = data
            boxes = list(image.boxes())
            seen = session.process(image, stamp, boxes) if person or boxes else {}
            visual = seen["target"] if person else read_tag(image.gray, 7, calibration)
            obs = dict(feedback, t=stamp, motion_ok=enabled, path_clear=clearance(*corridor))
            if person:
                obs.update(quality_ok=seen["quality_ok"], needs_reselect=seen["needs_reselect"])
            obs.update(visual or {})
            intent = ctl.tick(now, obs)
            verdict = guard.apply(now, intent, obs, stamp)
            receiver.accept(now, verdict)
            row.update(
                frame_ms=round(1000 * (stamp - 1)), clear=obs["path_clear"],
                corridor_m=corridor[0], corridor_error_m=corridor[1],
                clear_ms=None if obs["clear_t"] is None else round(1000 * (obs["clear_t"] - 1)),
                boxes=len(boxes), inventory=seen.get("inventory", {}), target=obs.get("target_id"),
                x=obs.get("x"), range_m=obs.get("range_m"), task=intent["action"], reason=intent["reason"],
                guard=verdict["action"], guard_reason=verdict["reason"],
            )
        outcome = receiver.poll(now)
        row.update(receiver=outcome["action"], receiver_reason=outcome["reason"])
        trace.append(row)
    event = trace[case.at]
    observed = event["reason"] if event["task"] else event["receiver_reason"]
    tickets = [e for e in trace if e["task"] == "forward4"]
    passed = observed == case.reason and tuple(e["ms"] for e in tickets) == case.tickets_ms
    passed &= all(e["guard"] == e["receiver"] == "stop" for e in tickets)
    if event["receiver"] == "stop":
        passed &= all(e["receiver"] == "stop" for e in trace[case.at:])
    if event["task"] == "stop":
        passed &= all(e["task"] == "stop" for e in trace[case.at:])
    return dict(name=name, title=case.title, passed=passed, event=event, trace=trace)


def replay(name=None, seed=None):
    settings = variation(seed)
    rows = [simulate(k, settings) for k in ([name] if name else CASES)]
    return dict(
        source="synthetic_vision_flow", seed=seed, hardware_output=False, authorizes_motion=False,
        passed=sum(r["passed"] for r in rows), total=len(rows), all_checks=all(r["passed"] for r in rows),
        results=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help="只演练指定场景并列出逐帧记录")
    parser.add_argument("--seed", type=int, help="可复算地改变位置、明暗、标记大小")
    parser.add_argument("--json", action="store_true", help="输出机器可读的完整轨迹")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("种子必须为非负整数")
    report = replay(args.case, args.seed)
    if args.json:
        print(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2))
    else:
        print("纯离线演练，无设备输出。各列依次为毫秒、任务建议、独立检查、接收端及原因。")
        if args.case:
            print("逐帧附上候选数、横向位置、标记深度及独立通道距离，距离单位为米。")
        for result in report["results"]:
            print("符合" if result["passed"] else "差异", result["name"], result["title"])
            for e in (result["trace"] if args.case else [result["event"]]):
                extra = ""
                if args.case and e["task"]:
                    nums = [e[key] for key in ("x", "range_m", "corridor_m")]
                    extra = f"框 {e['boxes']} " + " ".join("—" if x is None else f"{x:.3f}" for x in nums)
                print(e["ms"], e["task"] or "断流", e["guard"] or "—", e["receiver"],
                      e["reason"] or "—", e["receiver_reason"], extra)
        print("符合预期", report["passed"], "/", report["total"])
    return int(not report["all_checks"])


if __name__ == "__main__":
    main()
