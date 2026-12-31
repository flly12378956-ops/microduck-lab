"""Microduck finite-action planner. Runs offline and emits intent dictionaries only."""

from collections import deque
from math import isfinite


def finite(value):
    return (type(value) is int and abs(value) <= 2**53) or (
        type(value) is float and isfinite(value)
    )


def fresh(now, stamp, limit):
    return finite(now) and finite(stamp) and stamp >= 0 and 0 <= now - stamp <= limit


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
        self.seen_frame = None
        self.frame_values = None
        self.feedback_times = {}
        self.person_x = None
        self.last_centered = None
        self.last_head_command = None
        self.captured = False
        self.arrived = False
        self.start_bounds = None
        self.reobserve_after = None
        self.range_history = deque(maxlen=3)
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

    def _acquired(self, stamp, new_frame):
        if new_frame:
            if self.frames == 0:
                self.first_frame = stamp
            self.frames += 1
        return self.frames >= 3 and stamp - self.first_frame >= 0.04

    def tick(self, now, obs):
        if self.mode == "stop" and self.fault:
            return self._request("stop", self.fault)
        if not finite(now) or now < 0 or (self.last_tick is not None and now < self.last_tick):
            return self.stop("invalid_monotonic_clock")
        dt = 0.05 if self.last_tick is None else min(0.15, now - self.last_tick)
        self.last_tick = now
        if self.mode == "stop":
            return self._request("stop", self.fault or "operator")
        approach = self.mode == "approach_tag" and self.allow_bursts
        if isinstance(obs, dict):
            # An old image must not mask an explicit stop on the same tick.
            for flag in ("estop", "fault"):
                if obs.get(flag, False) is not False:
                    return self.stop(flag)
        if not isinstance(obs, dict) or not fresh(now, obs.get("t"), 0.25):
            return self._unavailable("camera_stale")
        # Even a frame with no target advances the camera clock.
        stamp = obs["t"]
        if self.seen_frame is not None and stamp < self.seen_frame:
            return self.stop("camera_out_of_order")
        new_frame = stamp != self.seen_frame
        self.seen_frame = stamp
        if new_frame:
            self.frame_values = None
        new_clearance = False
        if approach and fresh(now, obs.get("clear_t"), 0.25):
            previous = self.feedback_times.get("clear_t")
            if previous is not None and obs["clear_t"] < previous:
                return self.stop("clearance_clock")
            new_clearance = obs["clear_t"] != previous
            self.feedback_times["clear_t"] = obs["clear_t"]
        for source, age in (("imu", 0.12), ("head", 0.15), ("gait", 0.15)):
            key = source + "_t"
            # Legacy stationary exercises provide just the IMU time. Once a
            # feedback stream exists, silently dropping its timestamp is invalid.
            required = source == "imu" or approach or key in self.feedback_times
            if not required and key not in obs:
                continue
            stamp = obs.get(key)
            if not fresh(now, stamp, age):
                return self._unavailable(source + "_stale")
            if stamp < self.feedback_times.get(key, stamp):
                return self.stop(source + "_clock")
            self.feedback_times[key] = stamp
        if approach and ("estop" not in obs or "fault" not in obs):
            return self._unavailable("interlock_status_missing")
        if not finite(obs.get("tilt_deg")):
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
        person = self.mode == "frame_person"
        if obs.get("needs_reselect", False) is not False or obs.get("quality_ok", True) is not True:
            return self.stop("person_reselection_required" if person else "target_reselection_required")
        if (
            obs.get("target_id") != self.target
            or not finite(obs.get("confidence"))
            or not (0.70 if person else 0.65) <= obs["confidence"] <= 1
        ):
            return self._unavailable("target_missing_or_changed")
        x = obs.get("x")
        if not finite(x) or not -1 <= x <= 1:
            return self._unavailable("invalid_target_position")
        stamp = obs["t"]
        values = (x, obs["confidence"])
        if self.mode == "approach_tag":
            values += tuple(
                obs[k] if finite(obs.get(k)) else None for k in ("range_m", "range_error_m")
            )
        if self.frame_values is not None and self.frame_values != values:
            return self.stop("camera_frame_conflict")
        self.frame_values = values
        if person:
            # x spans [-1, 1]. The detector's horizontal association limit is
            # 0.20 of the image width. An unchanged track label is not identity.
            if self.person_x is not None and abs(x - self.person_x) >= 0.40:
                return self.stop("person_track_jump")
            if new_frame:
                self.person_x = x
        if new_frame:
            if self.last_frame is not None and stamp - self.last_frame > 0.25:
                if self.locked:
                    return self.stop("gap_between_captures")
                self.frames = 0
            self.last_frame = stamp
        # After a ticket, check approach hazards and both source times before counting.
        if self.reobserve_after is None and not self._acquired(stamp, new_frame):
            return self._request("hold", "acquiring_three_frames")
        self.locked = True
        if self.mode == "approach_tag":
            return self._approach(now, obs, x, gait, support, new_frame, new_clearance)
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

    def _approach(self, now, obs, x, gait, support, new_frame, new_clearance):
        z = obs.get("range_m")
        error = obs.get("range_error_m")
        if (
            not finite(z) or z <= 0
            or not finite(error) or not 0 < error <= 0.035
            or not z - error < z < z + error
        ):
            return self._unavailable("metric_range_or_error_missing")
        if not self.allow_bursts or obs.get("motion_ok") is not True:
            self.range_history.clear()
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
            if z - error < 0.48:
                return self.stop("approach_stop_margin")
            ack = obs.get("gait_ticket")
            matches = type(ack) is int and ack == self.ticket
            if gait == "busy":
                if not matches:
                    return self.stop("wrong_gait_ticket")
                if obs["gait_t"] <= self.issued_at:
                    return self.stop("gait_ack_predates_request")
                self.busy_stamp = obs["gait_t"]
                self.burst_seen = True
                return self._request("monitor", "executing", ticket=self.ticket)
            if not self.burst_seen:
                if support != "double":
                    return self.stop("unstable_while_awaiting_ack")
                return self._request("monitor", "await_gait_ack", ticket=self.ticket)
            if not matches or support != "double":
                return self.stop("missing_settled_gait_ack")
            if obs["gait_t"] <= self.busy_stamp:
                return self.stop("gait_ack_not_newer")
            self.ticket = None
            self.reobserve_after = now
            self.frames = 0
            self.range_history.clear()
            return self._request("hold", "burst_complete_reobserve")
        if self.reobserve_after is not None:
            # Both observations must originate after local confirmation of double support.
            if min(obs["t"], obs["clear_t"]) <= self.reobserve_after:
                return self._request("hold", "await_post_motion_observation")
            if not self._acquired(obs["t"], new_frame):
                return self._request("hold", "acquiring_three_frames")
            self.reobserve_after = None
        if self.arrived:
            return self._request("hold", "standoff_reached")
        if not new_frame:
            return self._request("hold", "await_new_image")
        # A frozen path sample cannot corroborate several exposures.
        if not new_clearance:
            self.range_history.clear()
            return self._request("hold", "await_new_clearance")
        self.range_history.append((min(obs["t"], obs["clear_t"]), z, z - error, z + error))
        stamps, values, lows, highs = zip(*self.range_history)
        if (
            len(values) < 3
            or not fresh(now, min(stamps), 0.25)
            or max(values) - min(values) > 0.045
            or max(lows) > min(highs)
        ):
            return self._request("hold", "confirm_metric_range")
        lower, upper = min(lows), max(highs)
        if self.start_bounds is not None:
            # Recheck the complete progress interval on every candidate. A hold
            # for inconclusive range must not discharge the next progress check.
            before_low, before_high = self.start_bounds
            if before_high - lower > 0.20 or before_low - upper < 0.015:
                return self.stop("implausible_or_insufficient_progress")
        # 0.50 m standoff, plus 0.10 m allowance for the whole four-step primitive.
        if z - error <= 0.60:
            self.arrived = True
            return self._request("hold", "standoff_reached")
        if lower <= 0.60:
            return self._request("hold", "confirm_metric_range")
        self.count += 1
        self.ticket = self.count
        self.issued_at, self.start_bounds, self.burst_seen = now, (lower, upper), False
        return self._request(
            "forward4", "one_calibrated_burst", ticket=self.ticket, max_steps=4, expiry_s=0.40
        )
