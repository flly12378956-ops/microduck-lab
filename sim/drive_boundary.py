"""Offline F00 drive boundaries on nominal, unclipped simulated trajectories."""

from dataclasses import replace

import numpy as np

from . import plant, stride_eval, stride_routes, stride_score, stride_stream
from .drive_margin import DriveMargin

_CAP, _INTERCEPT, _SPEED = DriveMargin().envelope()
_TOLERANCE = 1e-6  # Same comparison as plant.force_limit.


def _peak(cap, slope, demand, velocity):
    required = np.maximum(cap, slope)
    step, axis = np.unravel_index(required.argmax(), required.shape)
    scale = float(required[step, axis])
    binding = "speed" if slope[step, axis] > cap[step, axis] else "cap"
    return dict(
        required_scale=scale,
        drop_fraction=1.0 - scale,
        speed_term_max=float(slope.max()),
        binding=binding if scale else None,
        axis=int(axis) if scale else None,
        time_ms=float(step * (plant.DT * 1000)) if scale else None,
        demand_Nm=float(demand[step, axis]) if scale else None,
        velocity_rad_s=float(velocity[step, axis]) if scale else None,
    )


def limits(demand, velocity):
    """Invert each margin separately on matching (substeps, 10) signed arrays.

    Time begins at substep zero. An already clipped nominal trajectory is
    unsuitable even if its saturation counter is zero. No state is fed back.
    """
    d, v = np.asarray(demand), np.asarray(velocity)
    if (
        d.ndim != 2
        or d.shape[1] != 10
        or not len(d)
        or d.shape != v.shape
        or any(x.dtype.kind not in "fiu" for x in (d, v))
    ):
        raise ValueError("expected matching nonempty real F00 arrays")
    d, v = (np.asarray(x, dtype=np.float64) for x in (d, v))
    if not np.isfinite(d).all() or not np.isfinite(v).all():
        raise ValueError("nonfinite drive trace")
    speed = np.abs(v) / _SPEED
    driving = ((d > 0) & (v > 0)) | ((d < 0) & (v < 0))
    magnitude = np.abs(d)
    line = _INTERCEPT * np.maximum(0.0, 1.0 - speed)
    if np.any(magnitude > _CAP) or np.any(driving & (magnitude > line)):
        raise ValueError("nominal demand already clipped")

    def invert(tolerance):
        # For positive required torque, invert both the flat cap and
        # the sloping part. At zero no speed constraint remains.
        need = np.maximum(0.0, magnitude - tolerance)
        active = driving & (need > 0)
        cap = need / _CAP
        torque = np.divide(need, line, out=np.zeros_like(d), where=active)
        supply = np.where(active, speed + need / _INTERCEPT, 0.0)
        return dict(
            torque_scale=_peak(cap, torque, d, v),
            voltage_scale=_peak(cap, supply, d, v),
        )

    return dict(
        substeps=len(d),
        max_abs_velocity_rad_s=float(np.abs(v).max()),
        unclipped=invert(0.0),
        counted=invert(_TOLERANCE),
    )


class _Capture:
    """Read the PD input immediately before the unchanged nominal limiter."""

    def __init__(self):
        self.drive = DriveMargin()
        self.demand = np.empty((plant.SAMPLES * 20, 10))
        self.velocity = np.empty_like(self.demand)
        self.seen = 0

    def force_limit(self, m, d, goal, i):
        if i != self.seen or i >= len(self.demand):
            raise RuntimeError("nonsequential F00 drive capture")
        self.velocity[i] = d.qvel[6:]
        self.demand[i] = 40.0 * (goal - d.qpos[7:]) - 0.6 * self.velocity[i]
        self.seen += 1
        return self.drive.force_limit(m, d, goal, i)


def rails():
    """One nominal reference per paired background and terrain."""
    jobs = [j for j in stride_stream.select("rails") if j.run.drive == DriveMargin()]
    expected = {(i, t) for i in range(4) for t in plant.TERRAINS}
    found = {(j.run.case["cluster"], j.run.case["terrain"]) for j in jobs}
    if found != expected or len(jobs) != len(expected):
        raise ValueError("expected four complete rails backgrounds")
    return jobs


def _first_on_trace(trace, drive):
    cap, intercept, speed = drive.envelope()
    d, v = trace.demand, trace.velocity
    line = intercept * np.maximum(0.0, 1.0 - np.abs(v) / speed)
    available = np.where(d * v > 0, np.minimum(cap, line), cap)
    failed = np.flatnonzero(np.any(np.abs(d) > available + _TOLERANCE, axis=1))
    return float(failed[0] / 2) if len(failed) else None


def _bracket(run, trial, trace, bounds, key):
    from . import stride_fast

    result = {}
    for side, scale in (
        ("below", bounds["counted"][key]["required_scale"] - 1e-4),
        ("above", bounds["unclipped"][key]["required_scale"] + 1e-4),
    ):
        if not 0 < scale <= 1:
            raise ValueError("boundary too close to a scale endpoint")
        drive = DriveMargin(**{key: scale})
        other = run(stride_fast, drive)
        if side == "below":
            result["predicted_first_ms"] = _first_on_trace(trace, drive)
        result[side] = dict(
            scale=scale,
            saturation_substeps=other.sim.saturated,
            first_sat_ms=other.sensor.first_sat_ms,
            same_states=all(
                np.array_equal(getattr(trial.sim, field), getattr(other.sim, field))
                for field in (
                    "qpos",
                    "gyro",
                    "controls",
                    "loads",
                    "torque",
                    "tilt",
                    "com",
                )
            ),
            duration_reasons=stride_score.motion(other, 12)["duration_reasons"],
        )
    return result


def analyze(job, profile, *, native=False):
    """One 14 s reference. Optional independent native reruns on either side."""
    if (
        profile not in ("e3", "s40")
        or job.run.drive != DriveMargin()
        or job.variant != "r2"
        or job.jitter != 0
    ):
        raise ValueError("expected a fixed R2 plan, constant delay and nominal drive")
    walk = stride_routes.plan(profile, 12)
    zero = np.zeros((plant.SAMPLES, 3))

    def run(engine, drive):
        return engine.rollout(
            replace(job.run, drive=drive),
            stride_score.Fixed(walk),
            zero,
            zero,
            job.variant,
        )

    trace = _Capture()
    trial = run(stride_eval, trace)
    if (
        trace.seen != len(trace.demand)
        or trial.sim.stop_time is not None
        or trial.sim.warnings
        or trial.sim.saturated
        or not np.array_equal(walk, trial.sim.controls)
    ):
        raise ValueError("requires a complete unsaturated nominal rollout")
    bounds = limits(trace.demand, trace.velocity)
    if not np.allclose(
        np.abs(trace.demand).reshape(plant.SAMPLES, 20, 10).max(axis=1),
        trial.sim.torque,
        rtol=0,
        atol=1e-12,
    ):
        raise RuntimeError("nominal force and recorded PD demand disagree")
    result = dict(
        profile=profile,
        row=job.run.row,
        cluster=job.run.case["cluster"],
        terrain=job.run.case["terrain"],
        delay_ms=trial.delay,
        source="fixed_reference_r2",
        job_id=stride_stream.identity(job),
        commands_sha=trial.extra()["commands_sha"],
        hardware_output=False,
        authorizes_motion=False,
        nominal=stride_score.motion(trial, 12),
        limits=bounds,
    )
    if native:
        result["native"] = {
            key: _bracket(run, trial, trace, bounds, key)
            for key in ("torque_scale", "voltage_scale")
        }
    return result


def main(argv=None):
    import argparse
    import json

    jobs = {j.run.row: j for j in rails()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        choices=jobs,
        default=list(jobs),
        help="nominal rails row numbers (default: all 12)",
    )
    parser.add_argument(
        "--native-rows",
        type=int,
        nargs="+",
        choices=jobs,
        default=[],
        help="also run the optional C kernel on either side of each boundary",
    )
    args = parser.parse_args(argv)
    if (
        len(set(args.rows)) != len(args.rows)
        or len(set(args.native_rows)) != len(args.native_rows)
        or not set(args.native_rows).issubset(args.rows)
    ):
        parser.error("choose distinct rows and a native subset of those rows")
    for row in args.rows:
        for profile in ("e3", "s40"):
            result = analyze(jobs[row], profile, native=row in args.native_rows)
            print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
