"""Stationary multi-tag inspection. The caller validates every intent and acknowledges a saved frame."""

from collections import deque
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "edge"))
from task_control import TaskController, finite, fresh


def completed_pair(before, after):
    routes = []
    for folder in (before, after):
        route = json.loads((folder / "route.json").read_text(encoding="utf8"))
        if (
            route.get("state") != "complete"
            or route.get("complete") is not True
            or not 2 <= len(route["tags"]) <= 6
            or route["tags"] != [x["tag"] for x in route["visits"]]
            or len(set(route["tags"])) != len(route["tags"])
            or not route.get("session")
        ):
            raise ValueError(
                "A complete neutral-confirmed route with all expected stations is required"
            )
        routes.append(route)
    a, b = routes
    if a["tags"] != b["tags"] or a["session"] == b["session"]:
        raise ValueError("Use two distinct sessions with identical ordered station IDs")
    return a, b


class InspectionRoute:
    def __init__(self, tags=(7, 12)):
        if (
            not 2 <= len(tags) <= 6
            or len(set(tags)) != len(tags)
            or any(type(t) is not int or not 0 <= t < 50 for t in tags)
        ):
            raise ValueError("Use 2 to 6 distinct DICT_4X4_50 marker numbers (0 to 49)")
        self.tags = tuple(tags)
        self.state = "inspect"
        self.saved = []
        self.pending = self.pending_since = self.deferred_frame = None
        self.phase_start = self.last_time = self.last_frame = None
        self.neutral_samples = deque()
        self.reason = None
        self.controller = TaskController().start("inspect_tag", f"tag:{self.tag}")

    @property
    def tag(self):
        return self.tags[len(self.saved)] if self.state == "inspect" else None

    def abort(self, reason="operator"):
        self.state = "aborted"
        self.reason = str(reason)
        self.pending = None
        return self.controller.stop(self.reason)

    def accept(self, packet, frame_t, filename):
        if (
            self.state != "inspect"
            or self.pending is None
            or packet.get("action") != "capture"
            or packet.get("frame_t") != frame_t
            or self.pending != frame_t
            or packet.get("target_id") != f"tag:{self.tag}"
            or not filename
        ):
            self.abort("invalid_capture_ack")
            raise ValueError("Capture acknowledgement does not match the active tag and image")
        self.saved.append(dict(tag=self.tag, frame_t=frame_t, image=str(filename)))
        self.pending = self.pending_since = self.deferred_frame = self.phase_start = None
        if len(self.saved) == len(self.tags):
            self.state = "neutral"
        else:
            self.controller = TaskController().start("inspect_tag", f"tag:{self.tag}")

    def defer(self, packet, frame_t):
        """Guard declined this exposure before delivery. Reacquire against a later source frame."""
        if packet.get("action") != "hold" or self.pending != frame_t:
            self.abort("invalid_capture_deferral")
            raise ValueError("Only a guarded hold for the current pending capture can be deferred")
        self.deferred_frame = self.pending
        self.pending = self.pending_since = None

    def tick(self, now, telemetry, frame_t, marker):
        if self.state == "aborted":
            return self.controller.stop(self.reason)
        if self.state == "complete":
            return dict(action="hold", reason="route_complete", intent_only=True)
        if not finite(now) or now < 0 or (self.last_time is not None and now < self.last_time):
            return self.abort("clock_regressed")
        self.last_time = now
        if self.phase_start is None:
            self.phase_start = now
        if now - self.phase_start > 15:
            return self.abort("phase_timeout")
        if finite(frame_t):
            if self.last_frame is not None and frame_t < self.last_frame:
                return self.abort("frame_regressed")
            self.last_frame = frame_t
        if self.state == "inspect":
            obs = dict(telemetry or {}, t=frame_t)
            if marker:
                obs.update({k: marker[k] for k in ("target_id", "confidence", "x") if k in marker})
            self.controller.captured = self.pending is not None or self.deferred_frame == frame_t
            intent = self.controller.tick(now, obs)
            if intent["action"] == "stop":
                return self.abort(intent["reason"])
            if self.pending is not None:
                if now - self.pending_since > 0.4:
                    return self.abort("capture_ack_timeout")
                return dict(action="hold", reason="await_capture_ack", intent_only=True)
            if intent["action"] == "capture":
                self.pending = frame_t
                self.pending_since = now
            return intent
        s = telemetry or {}
        stamp, yaw, tilt = s.get("head_t"), s.get("head_yaw_deg"), s.get("tilt_deg")
        stable = (
            fresh(now, stamp, 0.15)
            and fresh(now, s.get("imu_t"), 0.12)
            and fresh(now, s.get("gait_t"), 0.15)
            and fresh(now, frame_t, 0.25)
            and finite(yaw)
            and abs(yaw) <= 0.4
            and finite(tilt)
            and abs(tilt) <= 3
            and s.get("gait_state") == "idle"
            and s.get("support") == "double"
        )
        if not stable or (
            self.neutral_samples
            and (stamp < self.neutral_samples[-1][0] or stamp - self.neutral_samples[-1][0] > 0.15)
        ):
            self.neutral_samples.clear()
        if stable and (not self.neutral_samples or stamp > self.neutral_samples[-1][0]):
            self.neutral_samples.append((stamp, yaw))
            while len(self.neutral_samples) > 2 and stamp - self.neutral_samples[1][0] >= 0.30:
                self.neutral_samples.popleft()
            angles = [a for _, a in self.neutral_samples]
            if (
                len(angles) >= 4
                and stamp - self.neutral_samples[0][0] >= 0.30
                and max(angles) - min(angles) <= 0.4
            ):
                self.state = "complete"
                return dict(action="hold", reason="route_complete", intent_only=True)
        return dict(action="return_neutral", reason="return_after_inspection", intent_only=True)
