"""Equal torque and voltage scales on fixed simulation tables. No hardware I/O."""

import argparse
from dataclasses import replace
import json

import numpy as np

from sim import drive_boundary, stride_eval, stride_plans, stride_score, stride_stream
from sim.drive_margin import DriveMargin
from tools import effort_scan

SCALES = (0.89, 0.895, 0.898, 0.899, 0.9, 0.901, 0.905, 0.91)


def limits(demand, velocity):
    """Invert a common drive multiplier on a complete nominal trace."""
    # Keep the single-scale inversion's shape, dtype and clipping checks.
    drive_boundary.limits(demand, velocity)
    d = np.asarray(demand, dtype=float)
    v = np.asarray(velocity, dtype=float)
    cap, intercept, speed = DriveMargin().envelope()
    driving = ((d > 0) & (v > 0)) | ((d < 0) & (v < 0))
    half_speed = np.abs(v) / (2 * speed)

    def invert(tolerance):
        need = np.maximum(0.0, np.abs(d) - tolerance)
        flat = np.sqrt(need / cap)
        # During positive work, x * (x - abs(v) / speed) >= need / intercept.
        line = half_speed + np.hypot(half_speed, np.sqrt(need / intercept))
        line = np.where(driving & (need > 0), line, 0.0)
        return drive_boundary._peak(flat, line, d, v)

    return {
        "unclipped": invert(0.0),
        "counted": invert(drive_boundary._TOLERANCE),
    }


def replay(job, profile, scale):
    """Reintegrate the complete motion and keep all existing failure reasons."""
    drive = DriveMargin(scale, scale)
    changed = replace(
        job,
        run=replace(job.run, drive=drive),
        condition=f"full-{scale:g}-{scale:g}",
    )
    return dict(
        scale=scale,
        job_id=stride_stream.identity(changed),
        hardware_output=False,
        authorizes_motion=False,
        **effort_scan.run(changed, profile),
    )


def analyze(job, profile):
    """Compare nominal trace predictions with independent full reruns."""
    if job.run.drive != DriveMargin() or job.jitter:
        raise ValueError("expected a nominal fixed-delay job")
    table = effort_scan.reference(profile, 12)
    trace = drive_boundary._Capture()
    trial = stride_eval.rollout(
        replace(job.run, drive=trace),
        stride_score.Fixed(table),
        effort_scan.ZERO,
        effort_scan.ZERO,
        job.variant,
    )
    sim = trial.sim
    if (
        trace.seen != len(trace.demand)
        or sim.stop_time is not None
        or sim.warnings
        or sim.saturated
        or not np.array_equal(sim.controls, table)
    ):
        raise ValueError("expected an unsaturated complete reference")
    bounds = limits(trace.demand, trace.velocity)
    peaks = np.abs(trace.demand).reshape(len(table), 20, 10).max(axis=1)
    if not np.allclose(peaks, sim.torque, rtol=0, atol=1e-12):
        raise RuntimeError("nominal PD request differs from applied torque")
    cases = [("grid", x) for x in SCALES]
    cases += [
        ("below", bounds["counted"]["required_scale"] - 1e-4),
        ("above", bounds["unclipped"]["required_scale"] + 1e-4),
    ]
    runs = []
    for role, x in cases:
        drive = DriveMargin(x, x)
        first = drive_boundary._first_on_trace(trace, drive)
        runs.append(
            dict(role=role, nominal_first_counted_ms=first, **replay(job, profile, x))
        )
    return dict(
        hardware_output=False,
        authorizes_motion=False,
        profile=profile,
        commands_sha=stride_plans.digest(table),
        family=job.family,
        nominal_job_id=stride_stream.identity(job),
        row=job.run.row,
        terrain=job.run.case["terrain"],
        nominal=effort_scan.run(job, profile),
        bounds=bounds,
        runs=runs,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("rails", "frames"), default="rails")
    profiles = effort_scan.PROFILES + effort_scan.mild.ALTERNATIVES
    parser.add_argument("--profile", choices=profiles, default="j3")
    args = parser.parse_args(argv)
    jobs = (
        drive_boundary.rails()
        if args.group == "rails"
        else effort_scan.jobs("frames")
    )
    for job in jobs:
        result = analyze(job, args.profile)
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
