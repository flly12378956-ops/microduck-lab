"""Stationary task motion guard and a separate expiring receiver. No hardware I/O."""

from math import isfinite
from uuid import uuid4


def finite(value):
    return (type(value) is int and abs(value) <= 2**53) or (
        type(value) is float and isfinite(value)
    )


LEASE_S = 0.100
HEAD_LIMIT_DEG = 6.0
SLEW_DEG_S = 8.0


class MotionGuard:
    """Create one instance per explicit operator task. Faults latch for its lifetime."""

    def __init__(self):
        self.session = uuid4().hex
        self.seq = 0
        self.fault = None
        self.armed = False
        self.previous = None
        self.sensor_times = {}
        self.last_angle = None
        self.angle_time = None
        self.bad_tracking_since = None
        self.used_frame = None
        self.input_deadline = None

    def _packet(self, now, action, reason, **fields):
        self.seq += 1
        end = now + LEASE_S
        if self.input_deadline is not None and action in ("head_yaw", "capture", "hold"):
            end = min(end, self.input_deadline)
        return dict(
            session=self.session,
            seq=self.seq,
            issued_at=now,
            expires_at=end,
            action=action,
            reason=reason,
            intent_only=True,
            **fields,
        )

    def stop(self, now, reason):
        self.fault = self.fault or reason
        return self._packet(
            now if finite(now) else 0.0,
            "stop",
            self.fault,
            stop_policy="inhibit_new_targets_and_request_supported_stop",
        )

    def apply(self, now, intent, telemetry, frame_t):
        if not finite(now) or now < 0 or (self.previous is not None and now < self.previous):
            return self.stop(now, "clock_fault")
        if self.fault:
            return self.stop(now, self.fault)
        if self.armed and now - self.previous > LEASE_S + 1e-9:
            return self.stop(now, "producer_deadline")
        self.previous = now
        action = intent.get("action") if isinstance(intent, dict) else None
        if action == "stop":
            return self.stop(now, intent.get("reason") or "operator_stop")
        if action not in ("hold", "head_yaw", "capture", "return_neutral"):
            return self.stop(now, "stationary_action_only")
        sensor = telemetry if isinstance(telemetry, dict) else {}
        for flag in ("estop", "fault"):
            if sensor.get(flag, False) is not False:
                return self.stop(now, flag)
        stamps = dict(
            camera=frame_t,
            imu=sensor.get("imu_t"),
            head=sensor.get("head_t"),
            gait=sensor.get("gait_t"),
        )
        for key, limit in [("imu", 0.12), ("head", 0.15), ("gait", 0.15), ("camera", 0.25)]:
            t = stamps[key]
            if finite(t) and (t > now + 1e-9 or t < self.sensor_times.get(key, t)):
                return self.stop(now, key + "_clock")
            if not finite(t) or t < 0 or now >= t + limit:
                if self.armed:
                    return self.stop(now, key + "_stale")
                return self._packet(now, "hold", "await_" + key)
        self.sensor_times.update(stamps)
        self.input_deadline = min(
            stamps["imu"] + 0.12,
            stamps["head"] + 0.15,
            stamps["gait"] + 0.15,
            stamps["camera"] + 0.25,
        )
        yaw, tilt = sensor.get("head_yaw_deg"), sensor.get("tilt_deg")
        if not finite(yaw) or not finite(tilt):
            return self.stop(now, "invalid_posture")
        if abs(tilt) > 6 or abs(yaw) > 7.5:
            return self.stop(now, "posture_outside_stationary_envelope")
        if sensor.get("support") != "double" or sensor.get("gait_state") != "idle":
            return self.stop(now, "feet_not_stationary")
        if not self.armed:
            self.last_angle, self.angle_time = yaw, now
            self.armed = True
        if abs(self.last_angle - yaw) > 2.0:
            if self.bad_tracking_since is None:
                self.bad_tracking_since = now
            if now - self.bad_tracking_since >= 0.20 - 1e-9:
                return self.stop(now, "head_tracking_error_persistent")
        else:
            self.bad_tracking_since = None
        if action == "hold":
            return self._packet(now, "hold", intent.get("reason") or "stationary_hold")
        if self.used_frame == frame_t:
            return self._packet(now, "hold", "frame_already_consumed")
        if action == "capture":
            if not finite(intent.get("frame_t")) or abs(frame_t - intent["frame_t"]) > 1e-7:
                return self.stop(now, "capture_frame_mismatch")
            if abs(tilt) > 3 or abs(self.last_angle - yaw) > 1:
                return self._packet(now, "hold", "capture_requires_settling")
            self.used_frame = frame_t
            return self._packet(
                now,
                "capture",
                "save_matching_frame",
                frame_t=frame_t,
                target_id=intent.get("target_id"),
            )
        target = 0.0 if action == "return_neutral" else intent.get("head_yaw_deg")
        if not finite(target) or abs(target) > HEAD_LIMIT_DEG:
            return self.stop(now, "head_target_outside_limits")
        self.used_frame = frame_t
        delta = SLEW_DEG_S * min(LEASE_S, now - self.angle_time)
        next_angle = self.last_angle + max(-delta, min(delta, target - self.last_angle))
        if abs(next_angle) > HEAD_LIMIT_DEG + 1e-8:
            return self.stop(now, "head_start_outside_command_range")
        self.last_angle, self.angle_time = next_angle, now
        return self._packet(
            now, "head_yaw", intent.get("reason") or "bounded_head_target", head_yaw_deg=next_angle
        )


class LeaseReceiver:
    """Consumer-clock watchdog. Feed packets with accept, obtain an output with poll."""

    def __init__(self, session):
        if not isinstance(session, str) or not session:
            raise ValueError("Expected operator-selected session")
        self.session = session
        self.packet = None
        self.fault = None
        self.last_time = None
        self.last_capture_seq = None

    def _now(self, now):
        if not finite(now) or now < 0 or (self.last_time is not None and now < self.last_time):
            self.fault = self.fault or "receiver_clock_fault"
        else:
            self.last_time = now
            if self.packet and now >= self.packet["expires_at"]:
                self.fault = self.fault or "lease_expired"
        return not self.fault

    def accept(self, now, packet):
        if not self._now(now):
            return False
        if not isinstance(packet, dict) or packet.get("session") != self.session:
            self.fault = "unexpected_session"
            return False
        seq = packet.get("seq")
        if type(seq) is not int or seq < 1:
            self.fault = "invalid_sequence"
            return False
        if self.packet and seq == self.packet["seq"] and packet == self.packet:
            return False  # Polling the same file does not extend its deadline.
        if self.packet and seq <= self.packet["seq"]:
            self.fault = "sequence_replay"
            return False
        issued, end = packet.get("issued_at"), packet.get("expires_at")
        if (
            not finite(issued)
            or not finite(end)
            or issued < 0
            or not issued <= now < end
            or end - issued > LEASE_S + 1e-9
            or (self.packet and issued < self.packet["issued_at"])
        ):
            self.fault = "invalid_lease"
            return False
        action = packet.get("action")
        if (
            action not in ("hold", "head_yaw", "capture", "stop")
            or packet.get("intent_only") is not True
        ):
            self.fault = "receiver_action_blocked"
            return False
        if action == "head_yaw" and (
            not finite(packet.get("head_yaw_deg")) or abs(packet["head_yaw_deg"]) > HEAD_LIMIT_DEG
        ):
            self.fault = "receiver_target_outside_limits"
            return False
        if action == "stop":
            self.fault = packet.get("reason") or "requested_stop"
            return False
        self.packet = packet.copy()
        return True

    def poll(self, now):
        if not self._now(now):
            return dict(
                action="stop",
                reason=self.fault,
                intent_only=True,
                stop_policy="inhibit_new_targets_and_request_supported_stop",
            )
        if not self.packet:
            return dict(action="hold", reason="await_first_lease", intent_only=True)
        if self.packet["action"] == "capture":
            if self.last_capture_seq == self.packet["seq"]:
                return dict(action="hold", reason="capture_consumed", intent_only=True)
            self.last_capture_seq = self.packet["seq"]
        return self.packet.copy()
