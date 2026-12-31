"""Additional offline screen for refusal and longer sequences.

Use tools.gyro_forecast.score and tools.step_review.condensed without changes
for the four-step controller. This module never substitutes a successful hold
or a shortened movement for completion of a requested sequence.
"""

import math
from numbers import Real
import numpy as np

from tools import gait_shape as g


class Fixed:
    """Counterfactual profile. Ignores all sensors. No output backend."""

    def __init__(self, walk):
        self.walk = walk

    def tick(self, sample, gyro, nominal):
        return self.walk[sample].copy()


def _between(value, lo, hi):
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and lo <= value <= hi
    )


def reasons(v, n):
    if type(n) is not int or n not in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        raise ValueError("unknown landing count")
    result = []
    if v["samples"] != 1400 or v["warnings"] != 0 or v["stop_s"] is not None:
        result.append("incomplete")
    if v["saturation_substeps"] != 0:
        result.append("saturation")
    if v["sides"] != "RLRLRLRLRLRL"[:n]:
        result.append("support_order")
    lengths = v["steps_mm"]
    gaps = v["intervals_ms"]
    if len(lengths) != n or not all(_between(x, 20, math.inf) for x in lengths):
        result.append("step_length")
    if len(gaps) != max(0, n - 1) or not all(_between(t, 1, 700) for t in gaps):
        result.append("interval")
    joint = v["filled"]
    # A sub-microdegree exceedance can print as exactly 0.500000.
    if (
        v.get("first_over_ms") is not None
        or v.get("screen", {}).get("twist_max_half_degree", True) is not True
        or not all(
            _between(x, 0, 0.5)
            for x in (v["peak_twist_deg"], v["joined_twist_deg"], joint["twist_deg"])
        )
    ):
        result.append("twist")
    if not all(_between(x, 0, 2) for x in (v["peak_slip_mm"], joint["slip_mm"])):
        result.append("slip")
    if not joint["within"] and "slip" not in result and "twist" not in result:
        result.append("missing_support")
    if not v["rest_tail"] or not v["rest_tail"]["quiet_diagnostic"]:
        result.append("tail")
    return result


def motion(trial, n):
    data = g.gm.frozen.loaded.describe(trial.sim, model=trial.model)
    data.update(
        filled=trial.audit["filled"],
        joined_twist_deg=trial.audit["previous"],
        hardware_output=False,
    )
    data["duration_reasons"] = reasons(data, n)
    return data


def hold_minimum(loads, start):
    if start is None or start < 0 or start >= len(loads):
        return None
    value = float(np.min(loads[start:]))
    return value if math.isfinite(value) else None


def extended(trial, control, walk, request):
    """Separate score for a no-step hold or a longer sequence with its own forks."""
    sw = control.status()
    t, n, fork = sw["trigger_ms"], sw["planned_steps"], sw["fork_ms"]
    value = motion(trial, n)
    errors = list(value["duration_reasons"])
    sim = trial.sim
    deviation = g.lab.exact_departure(sim.controls, walk)
    sent, _ = g.lab.first_difference(sim.controls, walk, trial.delay)
    applied = g.lab.applied_time(sent, trial.delay, sim)
    changed = g.lab.applied_time(deviation, trial.delay, sim)
    later = move = None
    landed = [z["ms"] for z in value["landings"]]
    if t is not None:
        xy = sim.qpos[t // 10 :, :2]
        if len(xy):
            move = float(np.linalg.norm(xy - xy[0], axis=1).max() * 1000.0)
        later = sum(k >= t for k in landed)
    if sw["switched"]:
        if (
            t is None
            or fork is None
            or t + 20 > fork
            or deviation != fork
            or sent is None
            or applied is None
            or applied != sent + trial.delay
            or changed != fork + trial.delay
            or sent != sw["tick_fork_ms"]
        ):
            errors.append("transition")
    elif t is not None or n != request or deviation is not None:
        errors.append("unhandled_request")
    if sw["too_late"] and "unhandled_request" not in errors:
        errors.append("unhandled_request")
    minimum = hold_minimum(sim.loads, applied) if n == 0 else None
    if n == 0 and (minimum is None or minimum <= 1.0):
        errors.append("hold_load")
    if sw.get("late_recovery") and later != 0:
        errors.append("late_landing")
    tail = value["rest_tail"]
    filled = value["filled"]
    done = n == request and not errors and t is None
    value.update(
        switch=sw,
        planned_fork_ms=fork,
        first_changed_goal_ms=sent,
        first_applied_ms=applied,
        first_float_goal_ms=deviation,
        first_float_applied_ms=changed,
        max_post_request_xy_mm=move,
        later_landings=later,
        after_hold_min_N=minimum,
        physical_screen=not value["duration_reasons"],
        branch_ok=n > 0 and not errors,
        hold_ok=n == 0 and not errors,
        four_clean=False,
        full_clean=done,
        extended_failures=errors,
    )
    compact = dict(
        ok=value["branch_ok"],
        hold_ok=value["hold_ok"],
        four=False,
        full=done,
        seven=value["checks_pass"],
        phys=value["physical_screen"],
        planned=n,
        late=sw["too_late"],
        rescue=sw.get("late_recovery", False),
        advisory=sw["baseline_first_ms"],
        rawgoal=deviation,
        sliptime=max(filled["intervals"], key=lambda z: z["slip_mm"], default={}).get(
            "max_slip_ms"
        ),
        req=t,
        fork=fork,
        sent=sent,
        applied=applied,
        sides=value["sides"],
        dist=value["steps_mm"],
        land=landed,
        intervals=value["intervals_ms"],
        twist=[value["peak_twist_deg"], value["joined_twist_deg"], filled["twist_deg"]],
        slip=[value["peak_slip_mm"], filled["slip_mm"]],
        sat=value["saturation_substeps"],
        warn=value["warnings"],
        stop=value["stop_s"],
        torque=value["peak_abs_motor_Nm"],
        tilt=value["peak_tilt_deg"],
        axis=value["peak_axis"],
        feet=None if not tail else [tail["min_load_left_N"], tail["min_load_right_N"]],
        quiet=bool(tail and tail["quiet_diagnostic"]),
        dx=value["dx_mm"],
        dy=value["dy_mm"],
        after=later,
        move=move,
        veto=sw["used_veto"],
    )
    return value, compact
