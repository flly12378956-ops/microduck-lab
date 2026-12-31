"""Recheck complete simulation logs, keeping refusals and unguarded controls separate."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import stride_score as score, stride_stops as stops, stride_plans as plans
from tools import step_review, stride_trial as protocol, stride_run as runner

OUTCOMES = ("complete", "short", "hold", "failed", "reference")
require = step_review.require


def read_log(folder):
    """Detect incomplete jobs and accidental edits. This is not authentication."""
    try:
        raw = [
            (folder / p).read_bytes()
            for p in ("manifest.json", "rows.jsonl", "complete.json")
        ]
        header = json.loads(raw[0])
        entries = [json.loads(b) for b in raw[1].splitlines()]
        finish = json.loads(raw[2])
    except (OSError, ValueError) as e:
        raise ValueError(f"unreadable or incomplete run at {folder.name}") from e
    require(
        isinstance(header, dict) and header.get("expected") == len(entries) > 0,
        "run length",
    )
    require(
        finish
        == dict(
            manifest_sha256=sha256(raw[0]).hexdigest(),
            rows_sha256=sha256(raw[1]).hexdigest(),
            rows=len(entries),
        ),
        "log mismatch",
    )
    return header, entries


def inputs(header):
    tags, count = header["families"], header["groups"]
    runs = protocol.select(tags, count)
    ids = [protocol.identity(r) for r in runs]
    require(
        len(ids) == header["expected"]
        and len(set(ids)) == len(ids)
        and sha256(protocol.pack(ids).encode()).hexdigest() == header["input_sha"],
        "input mismatch",
    )
    tags_expanded = [tag for tag in tags for _ in protocol.select([tag], count)]
    return list(zip(tags_expanded, runs, strict=True))


def result(asked, n, errors, guard):
    require(
        type(asked) is int
        and type(n) is int
        and type(guard) is bool
        and n in {4: (0, 2, 3, 4), 12: (0, 2, 4, 6, 8, 10, 12)}.get(asked, ())
        and (guard or n == asked),
        "invalid motion count",
    )
    if errors:
        return "failed"
    if not guard:
        return "reference"
    if n == 0:
        return "hold"
    return "complete" if n == asked else "short"


def transition(v, asked, lag):
    sw = v["switch"]
    t, n = sw["trigger_ms"], sw["planned_steps"]
    if t is not None:
        require(type(t) is int and t % 10 == 0 and 0 <= t < 14000, "trigger time")
    if not sw["switched"]:
        return (
            []
            if (
                t is None
                and not sw["too_late"]
                and n == asked
                and sw["fork_ms"] is None
                and all(
                    v[k] is None
                    for k in (
                        "planned_fork_ms",
                        "first_changed_goal_ms",
                        "first_applied_ms",
                        "first_float_goal_ms",
                        "first_float_applied_ms",
                    )
                )
            )
            else ["unhandled_request"]
        )
    name = "s1" if asked == 4 else "e3"
    if t is None:
        return ["transition"]
    # Legacy H has no pre-walk refusal. Its earliest available landing
    # target is two steps even when the request arrived during warm-up.
    decision = 251 if "requested" not in v and asked == 4 and t <= 2500 else t // 10
    expected, targets = stops.choose(name, decision)
    if targets is None or expected != n:
        return ["transition"]
    fork, goal = plans.first(targets, plans.reference(name))
    timing = (
        not sw["too_late"]
        and fork == v["planned_fork_ms"] == sw["fork_ms"] == v["first_float_goal_ms"]
        and fork >= t + 20
        and goal == v["first_changed_goal_ms"] == sw.get("tick_fork_ms", goal)
        and v["first_float_applied_ms"] == fork + lag
        and v["first_applied_ms"] == goal + lag
    )
    errors = [] if timing else ["transition"]
    if n == 0 and (v["after_hold_min_N"] is None or v["after_hold_min_N"] <= 1):
        errors.append("hold_load")
    if sw.get("late_recovery") and v["later_landings"] != 0:
        errors.append("late_landing")
    return errors


def details(v, n, asked, guard, lag):
    require(v["hardware_output"] is False, "hardware output")
    if v.get("requested") is not None:
        require(v["requested"] == asked and v["protected"] is guard, "policy mismatch")
    if asked == 4 and n > 0:
        step_review.condensed(v, lag)
    land = v["landings"]
    times = [x["ms"] for x in land]
    require(
        all(type(t) is int and 0 <= t < 14000 for t in times)
        and v["sides"] == "".join(x["side"] for x in land)
        and v["steps_mm"] == [x["length_mm"] for x in land]
        and v["intervals_ms"] == [b - a for a, b in zip(times, times[1:])],
        "inconsistent steps",
    )
    tail = v["rest_tail"]
    if tail:
        quiet = (
            min(tail["min_load_left_N"], tail["min_load_right_N"]) > 1
            and tail["max_xy_from_first_mm"] <= 1
            and tail["peak_com_speed_mm_s"] <= 5
            and tail["tilt_span_deg"] <= 0.5
            and tail["yaw_span_deg"] <= 0.5
        )
        require(quiet == tail["quiet_diagnostic"], "tail mismatch")
    sw = v["switch"]
    t = sw["trigger_ms"]
    require(
        sw["planned_steps"] == n
        and (t is None or v["later_landings"] == sum(x >= t for x in times)),
        "request chronology",
    )
    require(
        type(v["saturation_substeps"]) is int and v["saturation_substeps"] >= 0,
        "saturation",
    )
    physical = score.reasons(v, n)
    errors = physical + transition(v, asked, lag)
    if "duration_reasons" in v:
        require(
            v["duration_reasons"] == physical
            and set(v["extended_failures"]) == set(errors),
            "extended failure mismatch",
        )
    require(
        v["physical_screen"] is (not physical)
        and v["branch_ok"] is (n > 0 and not errors)
        and v.get("hold_ok", False) is (n == 0 and not errors),
        "inconsistent acceptance",
    )
    full = n == asked and not errors and t is None
    require(
        v.get("full_clean", v["four_clean"]) is full
        and v["four_clean"] is (full and asked == 4),
        "inconsistent length",
    )
    return errors, times


def describe(header, group, run, row):
    code = protocol.identity(run)
    require(
        row["id"] == code
        and row["hardware_output"] is False
        and all(
            protocol.pack(row[k]) == protocol.pack(v) for k, v in asdict(run).items()
        ),
        "scenario mismatch",
    )
    policy = header["policy"]
    asked = 12 if policy.startswith("e3") else 4
    guard = not policy.endswith("_fixed")
    data = row["metrics"]
    sw = data["switch"]
    n = sw["planned_steps"]
    lag = run.case["delay_ms"]
    errors, times = details(data, n, asked, guard, lag)
    kind = result(asked, n, errors, guard)
    summary = row["summary"]
    filled = data["filled"]
    t = row["telemetry"]
    require(
        (t["first_sat_ms"] is None) == (data["saturation_substeps"] == 0),
        "limit mismatch",
    )
    twist = [data["peak_twist_deg"], data["joined_twist_deg"], filled["twist_deg"]]
    slip = [data["peak_slip_mm"], filled["slip_mm"]]
    fields = dict(
        planned=n,
        ok=data["branch_ok"],
        dist=data["steps_mm"],
        land=times,
        intervals=data["intervals_ms"],
        twist=twist,
        slip=slip,
        sat=data["saturation_substeps"],
        req=sw["trigger_ms"],
        late=sw["too_late"],
        fork=sw["fork_ms"],
        sent=data["first_changed_goal_ms"],
        applied=data["first_applied_ms"],
        torque=data["peak_abs_motor_Nm"],
        move=data["max_post_request_xy_mm"],
        after=data["later_landings"],
        dx=data["dx_mm"],
        dy=data["dy_mm"],
    )
    if policy != "h":
        fields.update(
            requested=asked,
            protected=guard,
            hold_ok=data.get("hold_ok", False),
            full=kind in ("complete", "reference"),
        )
    require(
        all(protocol.pack(summary[k]) == protocol.pack(x) for k, x in fields.items()),
        "summary mismatch",
    )
    rowlabel = f"{run.name}-{run.row}"
    if policy != "h":
        if sw["trigger_ms"] is None:
            table = plans.reference("s1" if asked == 4 else "e3")
        else:
            table = stops.choose("s1" if asked == 4 else "e3", sw["trigger_ms"] // 10)[
                1
            ]
            if table is None:
                table = plans.reference("s1" if asked == 4 else "e3")
        require(
            plans.digest(table[: data["samples"]]) == t["commands_sha"],
            "unexpected commands",
        )
    return dict(
        id=code,
        name=rowlabel,
        policy=policy,
        variant=header["variant"],
        family=group,
        terrain=run.case["terrain"],
        cluster=run.case.get("cluster", rowlabel),
        seed=run.case["seed"],
        lag=lag,
        drive=asdict(run.drive),
        mass_g=t["mass_g"],
        case=run.case,
        asked=asked,
        outcome=kind,
        errors=errors,
        trigger=sw.get("reason"),
        saturation_ms=t["first_sat_ms"],
        max_tilt=data["peak_tilt_deg"],
        physical=not score.reasons(data, n),
        **fields,
    )


def verified(folder):
    h, raw = read_log(folder)
    policy = h["policy"]
    require(
        policy in runner.POLICIES + ("h",)
        and h["variant"] in protocol.VARIANTS
        and h["schema"] == 1
        and h["source"] == "offline_simulation"
        and h["hardware_output"] is False
        and h["authorizes_motion"] is False,
        "offline schema",
    )
    sources = protocol.sources(policy)
    if policy != "h":
        sources.update(
            {
                p: sha256((protocol.ROOT / p).read_bytes()).hexdigest()
                for p in runner.FILES
            }
        )
    else:
        require(h["bank_sha"] == runner.ev.H_SHA, "H bank mismatch")
    # First frozen runs predate the raw crossing check. Recompute their
    # verdicts with the stricter test above. Any disagreement fails closed.
    path = "sim/stride_score.py"
    old_hash = "eb5dd01230106354781a81f764e463e29734524a7d4e71c940c20e6d0d62a88f"
    before_eleven = "e448d2df922e46cf1dcc52f83f628e718af165f553c3eefa9bfbddb9e4b206e0"
    before_odd_returns = "3d95f558d0c6a2fe3cf2a6e08e3886cd3ecca3553e7262920566a9bfb7709502"
    if path in sources and h["sources"].get(path) in (old_hash, before_eleven, before_odd_returns):
        sources[path] = h["sources"][path]
    require(h["sources"] == sources, "source versions differ from the recorded run")
    rows = [describe(h, tag, r, x) for (tag, r), x in zip(inputs(h), raw, strict=True)]
    return h, rows


def pair(previous, current):
    """Paired change in complete outcomes. Clustered bootstrap for independent blind draws."""
    require(
        [r["id"] for r in previous] == [r["id"] for r in current] and len(current) > 0,
        "pairing failed",
    )
    a = np.array([x["outcome"] == "complete" for x in previous])
    b = np.array([x["outcome"] == "complete" for x in current])
    delta = b.astype(int) - a.astype(int)
    report = dict(
        cases=len(current),
        gained=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        same_complete=int((a & b).sum()),
        delta=float(delta.mean()),
    )
    if all(r["family"] == "blind" for r in current):
        grouped = defaultdict(list)
        for r, v in zip(current, delta):
            grouped[r["cluster"]].append(v)
        if len(grouped) > 1:
            require(len(set(map(len, grouped.values()))) == 1, "unbalanced clusters")
            means = np.array([np.mean(arr) for arr in grouped.values()])
            rng = np.random.default_rng(491385)
            diffs = means[rng.integers(len(means), size=(5000, len(means)))].mean(
                axis=1
            )
            report.update(
                clusters=len(means), ci95=np.percentile(diffs, [2.5, 97.5]).tolist()
            )
    return report


def statistics(rows):
    complete = [x for x in rows if x["outcome"] in ("complete", "reference")]
    reasons = Counter(e for x in rows for e in x["errors"])
    counts = Counter(x["outcome"] for x in rows)
    responded = [x for x in rows if x["req"] is not None and x["applied"] is not None]
    cleared = [x for x in responded if x["outcome"] in ("short", "hold")]
    extra = {}
    if complete:
        extra = dict(
            min_mm=min(min(t["dist"]) for t in complete),
            max_interval_ms=max(max(t["intervals"]) for t in complete),
            max_twist_deg=max(max(t["twist"]) for t in complete),
            max_slip_mm=max(max(t["slip"]) for t in complete),
            max_torque_Nm=max(t["torque"] for t in complete),
            max_tilt_deg=max(t["max_tilt"] for t in complete),
            dx_range_mm=[
                min(t["dx"] for t in complete),
                max(t["dx"] for t in complete),
            ],
            max_abs_dy_mm=max(abs(t["dy"]) for t in complete),
        )
    return dict(
        total=len(rows),
        **{k: counts[k] for k in OUTCOMES},
        errors=dict(reasons),
        responded=len(responded),
        max_wait_ms=max((x["applied"] - x["req"] for x in responded), default=None),
        max_short_wait_ms=max(
            (x["applied"] - x["req"] for x in cleared if x["outcome"] == "short"),
            default=None,
        ),
        max_later_steps=max((x["after"] for x in cleared), default=None),
        max_later_xy_mm=max((x["move"] for x in cleared), default=None),
        max_later_failed_xy_mm=max(
            (
                x["move"]
                for x in rows
                if x["outcome"] == "failed" and x["move"] is not None
            ),
            default=None,
        ),
        late=sum(x["late"] for x in rows),
        saturation=sum(x["sat"] > 0 for x in rows),
        completed_bounds=extra,
    )


def groups(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["family"]].append(r)
        g[f"{r['family']}/{r['terrain']}"].append(r)
    return g


def report(folder, baseline=None):
    h, rows = verified(folder)
    table = {k: statistics(items) for k, items in groups(rows).items()}
    if baseline is not None:
        old, before = verified(baseline)
        for k in ("input_sha", "python", "mujoco", "numpy"):
            require(old[k] == h[k], "inconsistent comparison")
        require(
            not any(m["policy"].endswith("_fixed") for m in (old, h)),
            "reference is not guarded",
        )
        index = groups(before)
        for name, items in groups(rows).items():
            table[name]["paired"] = pair(index[name], items)
    return dict(
        policy=h["policy"],
        variant=h["variant"],
        hardware_output=False,
        authorizes_motion=False,
        source="rechecked_simulation",
        previous=None if baseline is None else [old["policy"], old["variant"]],
        counts=table,
        failures=[r for r in rows if r["outcome"] == "failed"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--pair", type=Path, help="baseline with identical ordered inputs")
    p.add_argument(
        "--out", type=Path, help="new local file with summaries and failure details"
    )
    a = p.parse_args()
    stats = report(a.run, a.pair)
    print(stats["policy"], stats["variant"], " offline only")
    print(
        "suite | total | complete | short | hold | failed | reference | late | saturated"
    )
    for name, row in stats["counts"].items():
        print(
            f"{name:16}", *(row[k] for k in ("total", *OUTCOMES, "late", "saturation"))
        )
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(stats, f, allow_nan=False, indent=2, ensure_ascii=False)
            f.write("\n")


if __name__ == "__main__":
    main()
