"""Offline effort comparisons. No device backend, motion authorization or bank."""

import argparse
from dataclasses import replace
import json

import numpy as np

from sim import (
    drive_boundary,
    drive_margin,
    plant,
    stride_cases as cases,
    stride_effort,
)
from sim import stride_effort_full as e8, stride_effort_mild as mild
from sim import stride_eval, stride_fast, stride_plans, stride_routes
from sim import stride_score, stride_stream as stream

ZERO = np.zeros((plant.SAMPLES, 3))
PROFILES = ("m18", "l6", "e8")


def jobs(group):
    if group == "development":
        yield from stream.select("supply")
        yield from stream.select("rails")
    elif group == "capacity":
        pairs = ((1, 0.85), (0.85, 1), (1, 0.86), (0.86, 1), (0.8, 1), (0.9, 0.9))
        for job in stream.select("rails"):
            if job.run.drive != cases.margins()[0]:
                continue
            for t, v in pairs:
                drive = drive_margin.DriveMargin(t, v)
                yield replace(
                    job,
                    run=replace(job.run, drive=drive),
                    condition=f"full-{t:g}-{v:g}",
                )
    elif group == "frames":
        yield from stream.select("frames")
    else:
        raise ValueError("unknown experiment")


def window(demand, velocity, drive):
    """Limits on a fixed nominal input trace, preserving half-open substeps."""
    left, right = 2 * drive.start_ms, 2 * drive.end_ms
    d, v = np.asarray(demand), np.asarray(velocity)
    if d.ndim != 2 or d.shape != v.shape or len(d) < right:
        raise ValueError("incomplete input")
    d, v = d[left:right], v[left:right]
    bounds = drive_boundary.limits(d, v)["unclipped"]
    d, v = d.astype(float), v.astype(float)
    cap, intercept, speed = drive.envelope()
    line = intercept * np.maximum(0.0, 1 - np.abs(v) / speed)
    available = np.where(d * v > 0, np.minimum(cap, line), cap)
    violations = np.flatnonzero(np.any(np.abs(d) > available, axis=1))
    k, axis = np.unravel_index(np.abs(d).argmax(), d.shape)
    return dict(
        peak_demand_Nm=float(abs(d[k, axis])),
        peak_axis=int(axis),
        peak_ms=float((left + k) / 2),
        torque_bound=bounds["torque_scale"]["required_scale"],
        voltage_bound=bounds["voltage_scale"]["required_scale"],
        speed_term=bounds["voltage_scale"]["speed_term_max"],
        min_margin_Nm=float((available - np.abs(d)).min()),
        first_clipped_ms=float((left + violations[0]) / 2) if len(violations) else None,
    )


def reference(profile, steps, deadline=None):
    if profile == "e8":
        if deadline is None:
            if steps != 12:
                raise ValueError("a shortened reference requires a deadline")
            return e8.reference()
        n, table = e8.choice(deadline)
        if not n or n != steps or table is None:
            raise ValueError("a hold or missing response is not a completed return")
        return table
    if deadline is not None:
        raise ValueError("the full deadline set applies only to e8")
    if profile in mild.ALTERNATIVES:
        if steps != 12:
            raise ValueError("this experiment only covers twelve steps")
        return mild.reference(profile)
    if profile == "m18":
        return stride_routes.plan("m18", steps)
    return stride_effort.plan(profile, steps)


def limits(job, profile):
    """Capture signed PD requests for the fixed nominal 12-step reference."""
    if job.run.drive != cases.margins()[0] or job.jitter:
        raise ValueError("nominal drive and fixed delay required")
    table = reference(profile, 12)
    trace = drive_boundary._Capture()
    trial = stride_eval.rollout(
        replace(job.run, drive=trace),
        stride_score.Fixed(table),
        ZERO,
        ZERO,
        job.variant,
    )
    sim = trial.sim
    if (
        trace.seen != 28000
        or sim.stop_time is not None
        or sim.warnings
        or sim.saturated
        or not np.array_equal(sim.controls, table)
    ):
        raise ValueError("nominal trace is not complete and unsaturated")
    if not np.allclose(
        np.abs(trace.demand).reshape(plant.SAMPLES, 20, 10).max(axis=1),
        sim.torque,
        atol=1e-12,
        rtol=0,
    ):
        raise RuntimeError("PD and applied torque disagree")
    return {
        slot: window(trace.demand, trace.velocity, cases.margins()[slot])
        for slot in (0, 7, 9, 10, 11)
    }


def run(job, profile, steps=12, deadline=None):
    """Run an entire preselected trajectory and retain each failed gate."""
    table = reference(profile, steps, deadline)
    trial = stride_fast.rollout(
        job.run,
        stride_score.Fixed(table),
        ZERO,
        ZERO,
        job.variant,
        arrivals=stream.delivery(job),
    )
    metrics = stride_score.motion(trial, steps)
    lengths = trial.audit["landing_exact_mm"]
    slips = trial.audit["slip_exact_mm"]
    reasons = list(metrics["duration_reasons"])
    for reason in stride_routes.exact_errors(lengths, slips, steps):
        if reason not in reasons:
            reasons.append(reason)
    peak = max(trial.audit["demand_Nm"])
    if not np.isfinite(peak):
        raise ValueError("invalid drive demand")
    return dict(
        motion_complete=not reasons,
        twelve_complete=steps == 12 and not reasons,
        reasons=reasons,
        requested_steps=steps,
        sides=metrics["sides"],
        first_over_ms=metrics.get("first_over_ms"),
        quiet_tail=bool(
            metrics["rest_tail"] and metrics["rest_tail"]["quiet_diagnostic"]
        ),
        min_step_mm=min(lengths, default=None),
        max_gap_ms=max(metrics["intervals_ms"], default=None),
        peak_slip_mm=max(
            (v for v in (slips, metrics["filled"]["slip_mm"]) if v is not None),
            default=None,
        ),
        peak_twist_deg=max(
            (
                v
                for v in (
                    metrics["peak_twist_deg"],
                    metrics["joined_twist_deg"],
                    metrics["filled"]["twist_deg"],
                )
                if v is not None
            ),
            default=None,
        ),
        saturated_substeps=trial.sim.saturated,
        first_saturation_ms=trial.sensor.first_sat_ms,
        peak_demand_Nm=peak,
        peak_torque_Nm=metrics["peak_abs_motor_Nm"],
        peak_tilt_deg=metrics["peak_tilt_deg"],
        dx_mm=metrics["dx_mm"],
        stop_s=metrics["stop_s"],
        warnings=metrics["warnings"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", choices=("development", "frames", "capacity"), default="development"
    )
    parser.add_argument(
        "--profile", choices=PROFILES + mild.ALTERNATIVES, nargs="+", default=PROFILES
    )
    parser.add_argument(
        "--steps", type=int, choices=(2, 3, 6, 8, 10, 11, 12), default=12
    )
    parser.add_argument("--slots", type=int, choices=range(12), nargs="+")
    parser.add_argument("--bounds", action="store_true")
    parser.add_argument(
        "--returns",
        action="store_true",
        help="check the nine fixed e8 return tables, excluding holds",
    )
    args = parser.parse_args(argv)
    if args.returns and (args.bounds or args.steps != 12):
        parser.error("use --returns alone for the nine preselected step counts")
    if args.returns and args.profile != PROFILES and args.profile != ["e8"]:
        parser.error("returns require e8")
    if (
        not args.returns
        and args.steps != 12
        and any(p in ("e8", *mild.ALTERNATIVES) for p in args.profile)
    ):
        parser.error("choose --profile m18 l6 for --steps or --returns for e8")
    if args.returns:
        items = [("e8", n, k) for k, n in e8.DEADLINES if n]
    else:
        items = [(p, args.steps, None) for p in args.profile]
    if len(set(args.profile)) != len(args.profile):
        parser.error("choose distinct profiles")
    if args.bounds and (args.steps != 12 or args.slots is not None):
        parser.error("bounds use the complete nominal 12-step reference")
    if args.bounds and args.group != "development":
        parser.error("bounds use the paired nominal development cases")
    if args.group == "capacity" and (args.slots or args.returns or args.steps != 12):
        parser.error(
            "capacity pairs use complete twelve-step tables and fixed scale pairs"
        )
    for job in jobs(args.group):
        drive = job.run.drive
        if args.group == "capacity" and drive not in cases.margins():
            slot = None
        else:
            slot = cases.margins().index(drive)
        if args.bounds:
            # supply and rails cover the same 12 physical nominal cases.
            if job.family == "supply" or slot:
                continue
        elif args.slots and slot not in args.slots:
            continue
        for profile, steps, deadline in items:
            row = dict(
                hardware_output=False,
                authorizes_motion=False,
                controller="fixed",
                family=job.family,
                row=job.run.row,
                job_id=stream.identity(job),
                terrain=job.run.case["terrain"],
                slot=slot,
                profile=profile,
                deadline_tick=deadline,
                commands_sha=stride_plans.digest(reference(profile, steps, deadline)),
            )
            if args.group == "capacity":
                row.update(
                    torque_scale=drive.torque_scale, voltage_scale=drive.voltage_scale
                )
            if args.bounds:
                row["bounds"] = limits(job, profile)
            else:
                row.update(run(job, profile, steps, deadline))
            print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
