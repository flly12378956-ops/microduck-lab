"""Measure the M20 return windows on just the first three synthetic frames cases.

Each fixed branch is evaluated once per case. No classifier or new inputs.
The sweep is a post-hoc diagnostic. It is never available to either observer.
"""

from itertools import islice
import json

import numpy as np

from sim import stride_brake, stride_fast, stride_plans, stride_routes
from sim import stride_score, stride_stream
from vision.floor_watch import FRONT_MM, HALF_MM, LAG_MS, REACH_MM, WIDTH_MM


def windows(*, extended=False):
    """Inclusive 10 ms windows for M20 or the external-stop extension."""
    if type(extended) is not bool:
        raise ValueError("explicit comparison flag required")
    if extended:
        from sim.stride_interrupt import choice
    else:
        choice = stride_brake.choice
    start = 0
    n, ref = choice(0)
    for k in range(1, 1400):
        steps, new = choice(k)
        if steps != n or new is not ref:
            yield start, 10 * k - 10, n, ref
            start, n, ref = 10 * k, steps, new
    if ref is not None or n != 12:
        raise ValueError("expected an interval without an available return")
    yield start, 13990, n, stride_routes.plan("m18", 12)


def sweep(q, first_ms, last_ms):
    """Project every later front half-rectangle onto the last observed heading."""
    q = np.asarray(q, dtype=float)
    if (
        q.ndim != 2
        or len(q) != 1400
        or q.shape[1] < 7
        or not np.isfinite(q).all()
        or np.max(abs(np.linalg.norm(q[:, 3:7], axis=1) - 1)) > 1e-6
        or any(type(v) is not int or v % 10 for v in (first_ms, last_ms))
        or not 0 <= first_ms <= last_ms < 14000
    ):
        raise ValueError("invalid sampled trajectory or receiver window")
    w, x, y, z = q[:, 3:7].T
    fx, fy = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
    if np.min(np.hypot(fx, fy)) < 0.9:
        raise ValueError("heading is outside this diagnostic")
    yaw = np.arctan2(fy, fx)
    xy = q[:, :2] * 1000
    # Any alert k in the window may be based on data up to LAG_MS old.
    # The branch is the same throughout, so their union is a single interval.
    a = max(0, first_ms - LAG_MS) // 10
    advance = lateral = after = 0.0
    for i in range(a, last_ms // 10 + 1):
        d = xy[i:] - xy[i]
        c, s = np.cos(yaw[i]), np.sin(yaw[i])
        dx, dy = d @ [c, s], d @ [-s, c]
        diff = yaw[i:] - yaw[i]
        u, v = np.cos(diff), np.sin(diff)
        front = dx + FRONT_MM * np.maximum(u, 0) + HALF_MM * abs(v)
        side = np.maximum(abs(dy), abs(dy + FRONT_MM * v)) + HALF_MM * abs(u)
        advance = max(advance, float(front.max() - FRONT_MM))
        lateral = max(lateral, float(side.max()))
        if i >= first_ms // 10:
            after = max(after, float(np.hypot(dx, dy).max()))
    return dict(advance_mm=advance, lateral_mm=lateral, after_alert_mm=after)


def branches(job, *, extended=False):
    """One full trajectory first, then each finite return with the same prefix."""
    sig, arrivals = stride_stream.signals(job), stride_stream.delivery(job)
    full = stride_routes.plan("m18", 12)
    baseline = None
    for lo, hi, n, table in reversed(list(windows(extended=extended))):
        e = stride_fast.rollout(
            job.run,
            stride_score.Fixed(table),
            sig.even,
            sig.odd,
            job.variant,
            arrivals=arrivals,
        )
        a = e.sim
        if (
            a.stop_time is not None
            or a.warnings
            or not np.array_equal(a.controls, table)
        ):
            raise ValueError("incomplete fixed-table replay")
        first = changed = None
        if n == 12:
            baseline = e
        else:
            first, sent = stride_plans.first(table, full)
            if first < hi + 20 or sent is None or sent < first:
                raise ValueError("unavailable branch at this receiver tick")
            changed = int(arrivals[sent // 10])
            stop = first // 10
            pairs = [(baseline.sensor.half, e.sensor.half)]
            for key in ("qpos", "controls", "gyro"):
                pairs.append((getattr(baseline.sim, key), getattr(a, key)))
            if any(not np.array_equal(b[:stop], d[:stop]) for b, d in pairs):
                raise ValueError("branches diverged before the first difference")
        v = stride_score.motion(e, n)
        steps, slip = e.audit["landing_exact_mm"], e.audit["slip_exact_mm"]
        faults = list(v["duration_reasons"]) + stride_routes.exact_errors(
            steps, slip, n
        )
        if n == 0 and stride_score.hold_minimum(a.loads, changed) <= 1:
            faults.append("unloaded_hold")
        extent = sweep(a.qpos, lo, hi)
        if extent["advance_mm"] >= REACH_MM or extent["lateral_mm"] >= WIDTH_MM:
            faults.append("outside_sweep")
        row = dict(
            first_ms=lo,
            last_ms=hi,
            planned=n,
            first_difference_ms=first,
            wait_ms=None if changed is None else changed - lo,
            available=n != 12,
            steps_mm=steps,
            slip_mm=slip,
            landings_after=sum(z["ms"] >= lo for z in v["landings"]),
            max_interval_ms=max(v["intervals_ms"], default=None),
            twist_deg=max(
                v["peak_twist_deg"], v["joined_twist_deg"], v["filled"]["twist_deg"]
            ),
            saturation=v["saturation_substeps"],
            errors=sorted(set(faults)),
            surface=job.run.case["terrain"],
            input_sha=stride_stream.identity(job),
            table_sha=stride_plans.digest(table),
            samples_sha=stride_plans.digest(a.qpos),
            **extent,
        )
        yield row, e


def demo():
    rows = []
    for job in islice(stride_stream.select("frames"), 3):
        rows.extend(row for row, _ in branches(job))
    return dict(
        hardware_output=False,
        authorizes_motion=False,
        real_gait_verified=False,
        status="SYNTHETIC_ONLY",
        returns=rows,
    )


if __name__ == "__main__":
    report = demo()
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(int(any(row["errors"] for row in report["returns"])))
