"""Pure, deterministic shadow controller. Intentionally no actuator interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite, sin, tau

PERIOD_US = 10_000
AXES = tuple(f"{side}{i}" for side in "LR" for i in range(5))
SCENARIOS = (
    "nominal",
    "tilt",
    "late",
    "stale",
    "tracking",
    "bus_timeout",
    "lost_target",
    "sequence",
    "frozen",
    "estop",
)
FAULT_FRAME = 300
TOTAL = 601
LIMITS = {
    "period_max_us": 15_000,
    "imu_age_max_us": 20_000,
    "reply_max_us": 12_000,
    "intent_max_us": 150_000,
    "tilt_max_deg": 12,
    "error_max_deg": 5,
    "bad_tracking_samples": 3,
    "warmup_samples": 20,
}
FIELDS = {
    "seq",
    "clock_us",
    "imu_us",
    "intent_us",
    "tilt_deg",
    "reply_us",
    "target_deg",
    "observed_deg",
    "target_visible",
    "stop_requested",
}


def number(x, *, integer=False):
    return (type(x) is int and abs(x) <= 2**53) or (
        not integer and type(x) is float and isfinite(x) and abs(x) <= 2**53
    )


def validate(f):
    if type(f) is not dict or set(f) != FIELDS:
        raise ValueError("frame schema differs")
    for key in ("seq", "clock_us", "imu_us", "intent_us"):
        if not number(f[key], integer=True) or f[key] < 0:
            raise ValueError("invalid counter or timestamp")
    if f["reply_us"] is not None and (not number(f["reply_us"], integer=True) or f["reply_us"] < 0):
        raise ValueError("invalid reply_us")
    if not number(f["tilt_deg"]) or abs(f["tilt_deg"]) > 180:
        raise ValueError("invalid tilt_deg")
    for key in ("target_deg", "observed_deg"):
        if (
            type(f[key]) is not list
            or len(f[key]) != len(AXES)
            or any(not number(v) or abs(v) > 180 for v in f[key])
        ):
            raise ValueError(f"invalid {key}")
    for key in ("target_visible", "stop_requested"):
        if type(f[key]) is not bool:
            raise ValueError(f"invalid {key}")


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    worst_axis: str
    error_deg: float
    age_us: int
    period_us: int | None

    def json(self):
        return asdict(self)


class Monitor:
    """Stop decisions latch for this run. A stop record cannot brake a robot."""

    def __init__(self):
        self.prev = None
        self.fault = None
        self.consecutive = [0] * len(AXES)
        self.count = 0

    def tick(self, f):
        validate(f)
        now = f["clock_us"]
        age = now - f["imu_us"]
        ttl = now - f["intent_us"]
        prev = self.prev
        dt = None if prev is None else now - prev[0]
        errors = [abs(x - y) for x, y in zip(f["target_deg"], f["observed_deg"])]
        worst = max(range(len(errors)), key=errors.__getitem__)
        for j, error in enumerate(errors):
            self.consecutive[j] = self.consecutive[j] + 1 if error > LIMITS["error_max_deg"] else 0
        rules = [
            (f["stop_requested"], "operator_stop"),
            (prev is not None and f["seq"] != prev[1] + 1, "sequence_gap"),
            (dt is not None and not 0 < dt <= LIMITS["period_max_us"], "period_outside_budget"),
            (not 0 <= age <= LIMITS["imu_age_max_us"], "imu_age"),
            (prev is not None and f["imu_us"] <= prev[2], "imu_frozen"),
            (not 0 <= ttl <= LIMITS["intent_max_us"], "intent_expired"),
            (prev is not None and f["intent_us"] < prev[3], "intent_regressed"),
            (not f["target_visible"], "target_lost"),
            (f["reply_us"] is None or f["reply_us"] > LIMITS["reply_max_us"], "reply_timeout"),
            (abs(f["tilt_deg"]) >= LIMITS["tilt_max_deg"], "tilt"),
            (max(self.consecutive) >= LIMITS["bad_tracking_samples"], "tracking_error"),
        ]
        self.prev = now, f["seq"], f["imu_us"], f["intent_us"]
        self.count += 1
        if self.fault is None:
            self.fault = next((name for hit, name in rules if hit), None)
        state = (
            "STOP_LATCHED"
            if self.fault
            else ("WARMUP" if self.count <= LIMITS["warmup_samples"] else "SHADOW")
        )
        return Decision(state, self.fault or "ok", AXES[worst], round(errors[worst], 5), age, dt)


def samples(scenario="tilt"):
    """Artificial ten-channel test wave. Degrees are unrelated to physical servo zeros."""
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario")
    for i in range(TOTAL):
        t = i * PERIOD_US + 1_000_000
        if scenario == "late" and i >= FAULT_FRAME:
            t += 18_000
        goals = [round((j % 5 + 1) * sin(i * tau / 128 + j * 0.34), 4) for j in range(10)]
        measured = [round(v + 0.18 * sin(0.2 * i + j), 4) for j, v in enumerate(goals)]
        f = dict(
            seq=i,
            clock_us=t,
            imu_us=t - 2_000,
            intent_us=t - (i % 5) * PERIOD_US,
            reply_us=1800 + (i * 23) % 700,
            tilt_deg=round(1.4 * sin(i / 22), 4),
            target_deg=goals,
            observed_deg=measured,
            target_visible=True,
            stop_requested=False,
        )
        if i == FAULT_FRAME:
            if scenario == "tilt":
                f["tilt_deg"] = 18.0
            if scenario == "stale":
                f["imu_us"] -= 40_000
            if scenario == "frozen":
                f["imu_us"] -= PERIOD_US
            if scenario == "bus_timeout":
                f["reply_us"] = None
            if scenario == "lost_target":
                f["target_visible"] = False
            if scenario == "estop":
                f["stop_requested"] = True
        if scenario == "sequence" and i >= FAULT_FRAME:
            f["seq"] += 1
        if scenario == "tracking" and FAULT_FRAME <= i < FAULT_FRAME + 6:
            measured[3] = round(goals[3] + 7, 4)
        yield f
