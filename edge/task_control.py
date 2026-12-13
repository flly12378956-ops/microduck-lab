"""Microduck finite-action planner. Runs offline and emits intent dictionaries only."""

from collections import deque
from math import isfinite


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def fresh(now, stamp, limit):
    return finite(stamp) and 0 <= now - stamp <= limit


class TaskController:
    """One owner ticks with a local monotonic clock; source times use that clock."""

    def __init__(self, *, allow_bursts=False):
        self.allow_bursts = allow_bursts is True
        self.count = 0
        self.mode = "stop"
        self.ticket = None
        self.fault = None
        self.last_tick = None
        self._clear_task()

    def _clear_task(self):
        self.frames = 0
        self.first_frame = None
        self.locked = False
        self.last_frame = None
        self.last_centered = None
        self.last_head_command = None
        self.captured = False
        self.arrived = False
        self.start_range = None
        self.range_history = deque(maxlen=3)
        self.await_progress = False
        self.burst_seen = False

    def start(self, mode, target_id=None):
        """Explicit operator request. A new task checks support and gait state anew."""
        if mode not in ("frame_person", "inspect_tag", "approach_tag", "stop"):
            raise ValueError("Unknown task")
        if mode != "stop":
            kind = "person:" if mode == "frame_person" else "tag:"
            if (
                not isinstance(target_id, str)
                or not target_id.startswith(kind)
                or not target_id[len(kind) :]
            ):
                raise ValueError("Use a persistent person:<track> or tag:<dictionary-id>")
        if self.ticket is not None and mode != "stop":
            raise ValueError("Stop the current ticket before starting a new task")
        self._clear_task()
        self.mode, self.target, self.ticket, self.fault = mode, target_id, None, None
        return self

    def stop(self, reason="operator"):
        self.mode = "stop"
        self.fault = reason
        self.ticket = None
        return self._request("stop", reason)

    def _request(self, action, reason, **kwargs):
        result = {"action": action, "reason": reason, "intent_only": True}
        if action == "stop":
            result["stop_policy"] = "request_supported_stop; prohibit_next_burst"
        return dict(result, **kwargs)

    def _unavailable(self, reason):
        self.frames = 0
        self.last_centered = None
        if self.locked or self.ticket is not None:
            return self.stop(reason)
        return self._request("hold", reason)

    def tick(self, now, obs):
        if not finite(now) or (self.last_tick is not None and now < self.last_tick):
            return self.stop("invalid_monotonic_clock")
        dt = 0.05 if self.last_tick is None else min(0.15, now - self.last_tick)
        self.last_tick = now
        if self.mode == "stop":
            return self._request("stop", self.fault or "operator")
        if not isinstance(obs, dict) or not fresh(now, obs.get("t"), 0.25):
            return self._unavailable("camera_stale")
        if not fresh(now, obs.get("imu_t"), 0.12) or not finite(obs.get("tilt_deg")):
            return self._unavailable("imu_stale")
        if abs(obs["tilt_deg"]) > 8:
            return self.stop("excess_tilt")
        if not finite(obs.get("head_yaw_deg")):
            return self._unavailable("head_feedback_missing")
        gait = obs.get("gait_state")
        support = obs.get("support")
        if gait not in ("idle", "busy") or support not in ("double", "swing"):
            return self._unavailable("gait_feedback_missing")
        if self.ticket is None and (gait != "idle" or support != "double"):
            return self.stop("unowned_motion_or_unstable_support")
        if self.last_frame is not None and obs["t"] < self.last_frame:
            return self.stop("camera_out_of_order")
        if (
            obs.get("target_id") != self.target
            or not finite(obs.get("confidence"))
            or not 0.65 <= obs["confidence"] <= 1
        ):
            return self._unavailable("target_missing_or_changed")
        x = obs.get("x")
        if not finite(x) or not -1 <= x <= 1:
            return self._unavailable("invalid_target_position")
        stamp = obs["t"]
        new_frame = self.last_frame != stamp
        if new_frame:
            if self.last_frame is not None and stamp - self.last_frame > 0.25:
                if self.locked:
                    return self.stop("gap_between_captures")
                self.frames = 0
            if self.frames == 0:
                self.first_frame = stamp
            self.frames += 1
            self.last_frame = stamp
        if self.frames < 3 or stamp - self.first_frame < 0.04:
            return self._request("hold", "acquiring_three_frames")
        self.locked = True
        if self.mode == "approach_tag":
            return self._approach(now, obs, x, gait, support, new_frame)
        yaw = obs["head_yaw_deg"]
        if abs(yaw) > 8:
            return self.stop("head_feedback_outside_working_range")
        if abs(x) > 0.075:
            self.last_centered = None
            # Right in the image is negative model yaw. Rate-limit against commanded and measured angles.
            if not new_frame:
                return self._request("hold", "await_new_image")
            last = yaw if self.last_head_command is None else self.last_head_command
            delta = min(1.0, 10 * dt)
            desired = max(-6.0, min(6.0, yaw - 16 * x))
            target = max(last - delta, min(last + delta, desired))
            target = max(-6.0, min(6.0, target))
            self.last_head_command = target
            if abs(target - yaw) < 0.05:
                return self._request("hold", "head_at_limit")
            return self._request("head_yaw", "center_target", head_yaw_deg=round(target, 4))
        self.last_head_command = yaw
        if self.mode == "inspect_tag" and abs(obs["tilt_deg"]) > 3:
            self.last_centered = None
            return self._request("hold", "wait_quiet_posture")
        if self.last_centered is None:
            self.last_centered = stamp
        if (
            self.mode == "inspect_tag"
            and not self.captured
            and abs(obs["tilt_deg"]) <= 3
            and stamp - self.last_centered >= 0.3
        ):
            self.captured = True
            return self._request("capture", "save_this_frame", frame_t=stamp, target_id=self.target)
        return self._request("hold", "target_centered")

    def _approach(self, now, obs, x, gait, support, new_frame):
        z = obs.get("range_m")
        error = obs.get("range_error_m")
        if not finite(z) or z <= 0 or not finite(error) or not 0 < error <= 0.035:
            return self._unavailable("metric_range_or_error_missing")
        if new_frame:
            self.range_history.append(z)
        if not self.allow_bursts or obs.get("motion_ok") is not True:
            if self.ticket is not None:
                return self.stop("motion_permission_withdrawn")
            return self._request("hold", "forward_not_enabled")
        if obs.get("path_clear") is not True or not fresh(now, obs.get("clear_t"), 0.25):
            return self._unavailable("path_blocked_or_unknown")
        if abs(x) > 0.10 or abs(obs["head_yaw_deg"]) > 2:
            return self._unavailable("marker_not_on_body_axis")
        if z - error < 0.45:
            return self.stop("target_inside_minimum_range")
        if self.ticket is not None:
            if now - self.issued_at > (14.0 if self.burst_seen else 0.40):
                return self.stop("gait_ack_timeout")
            if gait == "busy":
                if obs.get("gait_ticket") != self.ticket:
                    return self.stop("wrong_gait_ticket")
                if z - error < 0.48:
                    return self.stop("approach_stop_margin")
                self.burst_seen = True
                return self._request("monitor", "executing", ticket=self.ticket)
            if not self.burst_seen:
                return self._request("monitor", "await_gait_ack", ticket=self.ticket)
            if obs.get("gait_ticket") != self.ticket or support != "double":
                return self.stop("missing_settled_gait_ack")
            self.ticket = None
            self.frames = 0
            self.range_history.clear()
            self.await_progress = True
            return self._request("hold", "burst_complete_reobserve")
        if self.arrived:
            return self._request("hold", "standoff_reached")
        if len(self.range_history) < 3 or max(self.range_history) - min(self.range_history) > 0.045:
            return self._request("hold", "confirm_metric_range")
        if self.await_progress:
            self.await_progress = False
            if abs(z - self.start_range) > 0.20 or self.start_range - z < 0.015:
                return self.stop("implausible_or_insufficient_progress")
        if not new_frame:
            return self._request("hold", "await_new_image")
        # 0.50 m standoff, plus 0.10 m allowance for the whole four-step primitive.
        if z - error <= 0.60:
            self.arrived = True
            return self._request("hold", "standoff_reached")
        self.count += 1
        self.ticket = self.count
        self.issued_at, self.start_range, self.burst_seen = now, z, False
        return self._request(
            "forward4", "one_calibrated_burst", ticket=self.ticket, max_steps=4, expiry_s=0.40
        )
