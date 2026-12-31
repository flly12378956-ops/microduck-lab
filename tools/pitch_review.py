"""Strict offline cross-checks on M29/M30 logs. Never sends targets."""

import argparse
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

from sim import stride_plans as plans, stride_score as score
from tools import pitch_trial as t

SEED = 163054
DRAWS = 5000
require = t.require


def available(channel, stamp, when):
    require(
        type(stamp) is int
        and stamp % 5 == 0
        and 0 <= stamp < 14000
        and type(when) is int
        and channel.ready(stamp // 5) <= when,
        "future, missing or off-grid gyro evidence",
    )


@lru_cache(maxsize=240)
def expected(key, alarm, samples):
    if key not in t.ARM_NAMES:
        raise ValueError("unrecognized command profile")
    profile = t.old if key == "m29" else t.pitch
    if alarm is not None:
        require(
            type(alarm) is int and 0 <= alarm <= 14000 and alarm % 10 == 0,
            "invalid alarm",
        )
    steps, branch = (
        profile.choice(alarm // 10)
        if alarm is not None and alarm < 14000
        else (12, None)
    )
    ref = profile.full()
    path = branch if branch is not None else ref
    require(type(samples) is int and 0 <= samples <= 1400, "unknown span")
    return (
        steps,
        branch is not None,
        plans.first(path, ref),
        plans.digest(path[:samples]),
    )


def command(key, row):
    sw = row["switch"]
    steps, active, stamps, digest = expected(
        key, row["req"], row["physical"]["samples"]
    )
    require(
        steps == row["planned"]
        and active == sw["switched"]
        and digest == row["arm_sha"],
        "unexpected command selection",
    )
    require(stamps == (sw["fork_ms"], sw["tick_fork_ms"]), "changed first difference")
    if active:
        require(stamps[0] >= row["req"] + 20, "insufficient fork reserve")


def crosscheck(job, key, row, schedule):
    t.verify_arm(key, row)
    command(key, row)
    sw, m = row["switch"], row["physical"]
    require(
        m["hardware_output"] is False
        and m["duration_reasons"] == score.reasons(m, row["planned"]),
        "inconsistent physics",
    )
    require(
        sw["trigger_ms"] == row["req"]
        and sw["reason"] == row["reason"]
        and sw["planned_steps"] == row["planned"],
        "misreported decision",
    )
    if row["req"] is not None:
        available(job.channel, sw["evidence_ms"], row["req"])
    limit = m["stop_s"] * 1000 if m["stop_s"] is not None else m["samples"] * 10
    applied = t.trial.arrived(sw["tick_fork_ms"], schedule, limit)
    require(row["applied"] == applied, "impossible delivery")
    require(
        m["saturation_substeps"] == row["sat"]
        and (row["sat"] == 0) == (row["first_sat"] is None),
        "inconsistent saturation",
    )
    require(
        row["intervals"] == m["intervals_ms"]
        and len(row["dist"]) == len(m["steps_mm"])
        and np.allclose(row["dist"], m["steps_mm"], rtol=0, atol=5.01e-6),
        "landing mismatch",
    )
    require(
        row["twist"]
        == max(m["peak_twist_deg"], m["joined_twist_deg"], m["filled"]["twist_deg"]),
        "twist mismatch",
    )
    require(
        all(
            row["slip"] >= v
            for v in (m["peak_slip_mm"], m["filled"]["slip_mm"])
            if v is not None
        ),
        "slip mismatch",
    )
    errors = set(
        m["duration_reasons"]
        + t.trial.routes.exact_errors(row["dist"], row["slip"], row["planned"])
    )
    require(errors <= set(row["errors"]), "dropped violation")


def transitions(rows, *, balanced=True):
    """Bootstrap paired changes over physical backgrounds, preserving repeats."""
    if not rows:
        raise ValueError("empty panel")
    groups = defaultdict(list)
    fail = []
    full = []
    short = []
    lost = []
    same = []
    for i, r in enumerate(rows, 1):
        old, new = (r["arms"][k]["outcome"] for k in t.ARM_NAMES)
        groups[(r["profile"], r["cluster"])].append(
            [int(new == s) - int(old == s) for s in ("complete", "failed")]
        )
        if old != "failed" and new == "failed":
            fail.append(i)
        if old == "complete" and new != "complete":
            lost.append(i)
        if old == "failed" and new == "complete":
            full.append(i)
        if old == "failed" and new == "short":
            short.append(i)
        if old == new == "failed":
            same.append(i)
    result = dict(
        rows=len(rows),
        backgrounds=len(groups),
        new_failures=fail,
        lost_completions=lost,
        resolved_to_short=short,
        resolved_to_complete=full,
        persistent_failures=same,
    )
    if not balanced:
        return result
    require(len(set(map(len, groups.values()))) == 1, "uneven trial repetitions")
    x = np.array([np.mean(v, axis=0) for v in groups.values()])
    idx = np.random.default_rng(SEED).integers(0, len(x), size=(DRAWS, len(x)))
    limits = np.percentile(100 * x[idx].mean(axis=1), [2.5, 97.5], axis=0)
    result["delta_pp"] = {
        k: dict(
            mean=round(float(100 * x[:, i].mean()), 6),
            interval=np.round(limits[:, i], 6).tolist(),
        )
        for i, k in enumerate(("complete", "failed"))
    }
    return result


def report(folder):
    summary = t.inspect(folder)
    head, rows = t.review.read_log(folder)
    require(
        json.loads((folder / "summary.json").read_bytes()) == summary,
        "summary mismatch",
    )
    jobs = t.panel(head["suite"])
    for job, row in zip(jobs, rows, strict=True):
        times, _ = t.baseline.base.clock.timeline(t.stream.delivery(job), head["clock"])
        for key, v in row["arms"].items():
            crosscheck(job, key, v, times)
    out = transitions(
        rows, balanced=head["suite"] not in ("saturation", "examples", "edge")
    )
    out.update(
        summary, cohort=head["suite"], clock=head["clock"], input_sha=head["input_sha"]
    )
    out["limits"] = {}
    for k in t.ARM_NAMES:
        a = [r["arms"][k] for r in rows]
        ok = [v for v in a if v["outcome"] == "complete"]
        out["limits"][k] = dict(
            first_saturation_ms=dict(
                Counter(str(v["first_sat"]) for v in a if v["sat"])
            ),
            failing_rows=[i for i, v in enumerate(a, 1) if v["outcome"] == "failed"],
            completed_bounds=None
            if not ok
            else dict(
                shortest_mm=min(min(v["dist"]) for v in ok),
                longest_ms=max(max(v["intervals"]) for v in ok),
                peak_twist_deg=max(v["twist"] for v in ok),
                peak_slip_mm=max(v["slip"] for v in ok),
                peak_Nm=max(v["torque"] for v in ok),
            ),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    result = report(a.folder)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(result["cohort"], result["counts"], result.get("delta_pp", {}))
    print("New failures", result["new_failures"])


if __name__ == "__main__":
    main()
