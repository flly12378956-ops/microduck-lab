"""Verify offline anonymous target trials. Optionally replay from the scene seeds.

An internally consistent log is not proof of physical safety or authenticity.
This module opens only local files. It has no device transport.
"""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

from sim import stride_interrupt as cuts, stride_plans as plans
from tools import candidate_replay as cli, candidate_deadline as deadline

STAGES = ("original", "through1067", "through1070")


def require(ok, error):
    if not ok:
        raise ValueError(error)


def finite(*items):
    return all(type(x) in (int, float) and math.isfinite(x) for x in items)


def sha(x):
    return isinstance(x, str) and bool(re.fullmatch("[a-f0-9]{64}", x))


@lru_cache(maxsize=4200)
def route(t, stage):
    if stage not in STAGES:
        raise ValueError("unknown brake stage")
    n, table = (12, None) if t is None else cuts.choice(t // 10, rear=False)
    if stage != STAGES[0] and t in deadline.RECEIPTS_MS:
        n, table = 11, deadline.extra()
    elif stage == STAGES[2] and t in deadline.LATER_MS:
        n, table = 11, deadline.latest()
    if table is None:
        return (
            12,
            plans.digest(cuts.full()),
            None,
            None,
            None,
            "complete" if t is None else "late",
        )
    a, b = plans.first(table, cuts.full())
    require(t + 20 <= a <= b, "impossible preparation")
    return n, plans.digest(table), a, b, b + 4, "short" if n else "hold"


def check(row, stage="original"):
    """Cross-check quantities that are independently exposed in the log."""
    require(
        row["hardware_output"] is False and row["authorizes_motion"] is False,
        "motion flag",
    )
    sense = row["sense"]
    require(
        sha(sense["observed_sha"]) and type(sense["started"]) is bool,
        "observation proof",
    )
    t = sense["request_ms"]
    m, c, d, post = (row[k] for k in ("motion", "controller", "distances", "post"))
    if not sense["started"]:
        veto = sense["veto_ms"]
        require(
            type(veto) is int
            and -300 <= veto <= 0
            and veto % 10 == 0
            and row["response"] == "denied"
            and row["issues"] == []
            and all(z is None for z in (t, m, c, d, post, row["event"])),
            "motion after denial",
        )
        return
    require(
        t == sense["veto_ms"]
        and (t is None or (type(t) is int and t % 10 == 0 and 0 <= t < 14000)),
        "receipt time",
    )
    n, key, a, b, applied, result = route(t, stage)
    require(
        m is not None
        and d is not None
        and sha(m["pose_sha"])
        and m["duration_ms"] == 14000
        and (n, key, a, b, applied, result)
        == (
            m["planned"],
            m["table_sha"],
            m["first_change_ms"],
            m["first_integer_ms"],
            m["effective_ms"],
            row["response"],
        ),
        "wrong command history",
    )
    errors = set(m["errors"])
    land = m["landings_ms"]
    steps = m["steps_mm"]
    require(
        all(type(v) is int and 0 <= v < 14000 for v in land)
        and len(steps) == len(land)
        and m["intervals_ms"] == [y - x for x, y in zip(land, land[1:])],
        "landing times",
    )
    require(
        type(m["saturation"]) is int
        and m["saturation"] >= 0
        and type(m["quiet"]) is bool
        and finite(m["slip_mm"], m["twist_deg"], *steps)
        and min(m["slip_mm"], m["twist_deg"]) >= 0,
        "bad metrics",
    )
    for condition, name in (
        (m["saturation"] > 0, "saturation"),
        (not m["quiet"], "tail"),
        (len(steps) != n or any(v < 20 for v in steps), "step_length"),
        (
            len(m["intervals_ms"]) != max(0, n - 1)
            or any(not 1 <= v <= 700 for v in m["intervals_ms"]),
            "interval",
        ),
        (m["twist_deg"] > 0.5, "twist"),
        (m["slip_mm"] > 2, "slip"),
    ):
        require(not condition or name in errors, "undisclosed " + name)
    if c is not None:
        require(
            c["matches"] is True
            and c["table_sha"] == key
            and c["reason"] == ("visual_stop" if t is not None else None)
            and c["outcome"]
            == ("failed" if (c["errors"] or result == "late") else result),
            "closed loop disagrees",
        )
        errors.update(c["errors"])
    require(
        finite(d["minimum_mm"], d["start_mm"], d["final_mm"])
        and d["minimum_mm"] <= min(d["start_mm"], d["final_mm"]),
        "depth minimum",
    )
    if d["minimum_mm"] < 450:
        errors.add("standoff")
    if d["front_gap_mm"] is not None:
        require(finite(d["front_gap_mm"]), "front gap")
        if d["front_gap_mm"] <= 0:
            errors.add("front_screen")
    if d["depth_error_mm"] is not None:
        require(finite(d["depth_error_mm"]) and d["depth_error_mm"] >= 0, "depth error")
    if d["depth_error_mm"] is None or d["depth_error_mm"] > 20:
        errors.add("depth_bound")
    if result == "late":
        errors.add("unhandled_request")
    require(row["issues"] == sorted(errors), "failure set changed")
    require((post is None) == (t is None), "missing response timing")
    if post is not None:
        require(
            isinstance(post, dict)
            and set(post)
            == {
                "wait_ms",
                "more_landings",
                "last_landing_delay_ms",
                "max_planar_mm",
                "peak_at_ms",
                "max_forward_mm",
                "end_planar_mm",
            },
            "post-alert schema",
        )
        after = [x for x in land if x >= t]
        require(
            post["wait_ms"] == (None if applied is None else applied - t)
            and post["more_landings"] == len(after)
            and post["last_landing_delay_ms"] == (after[-1] - t if after else None),
            "response which does not match the landings",
        )
        require(
            finite(
                post["peak_at_ms"],
                post["max_planar_mm"],
                post["end_planar_mm"],
                post["max_forward_mm"],
            )
            and t <= post["peak_at_ms"] <= 14000
            and post["peak_at_ms"] * 2 % 1 == 0
            and min(post["end_planar_mm"], post["max_forward_mm"]) >= 0
            and max(post["end_planar_mm"], post["max_forward_mm"])
            <= post["max_planar_mm"] + 1e-9,
            "post-alert movement",
        )


def identity(r):
    return (r["surface"], r["repeat"], r["scene"]["name"], r["method"])


def load_rows(p):
    content = p.read_bytes()
    rows = [json.loads(line) for line in content.splitlines()]
    require(
        content == b"".join((cli.pack(r) + "\n").encode() for r in rows),
        "noncanonical rows",
    )
    return rows, sha256(content).hexdigest()


def amended(rows, pairs, suite, closed):
    """Create each complete comparison. No deletions or conditional denominators."""
    require(suite in ("development", "audit"), "complete suites only")
    index = {identity(r): r for r in rows}
    require(len(index) == len(rows), "duplicate")
    wanted = {k for k in index if k[2] in deadline.FOCUS}
    output = {}
    for stage in STAGES[1:]:
        merged = dict(index)
        seen = set()
        for p in pairs:
            if p["suite"] != suite:
                continue
            for old, new in zip(p[STAGES[0]], p[stage], strict=True):
                k = identity(old)
                require(
                    k in wanted
                    and k not in seen
                    and old == index[k]
                    and identity(new) == k,
                    "unexpected pair",
                )
                seen.add(k)
                require(old["sense"] == new["sense"], "different measurements")
                t = old["sense"]["request_ms"]
                if t not in deadline.RECEIPTS_MS and not (
                    stage == STAGES[2] and t in deadline.LATER_MS
                ):
                    require(new == old, "unrelated row changed")
                merged[k] = new
        require(seen == wanted, "incomplete paired observations")
        result = list(merged.values())
        cli.validate(result, suite, None, closed)
        for r in result:
            check(r, stage)
        output[stage] = cli.summary(result)
    return output


def inspect(folder, *, replay=False, bank=None, augment=None, amendment=None):
    note = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    rows, sig = load_rows(folder / "rows.jsonl")
    suite, case, closed = note["suite"], note["selected"], note["closed_loop"]
    require(type(closed) is bool and sig == note["rows_sha256"], "changed input")
    cli.validate(rows, suite, case, closed)
    for r in rows:
        check(r)
    summary = cli.summary(rows)
    require(cli.pack(note["results"]) == cli.pack(summary), "summary differs")
    requests = {
        (r["surface"], r["sense"]["request_ms"]) for r in rows if r["sense"]["started"]
    }
    requests.update((r["surface"], None) for r in rows)
    require(
        note["distinct_controller_runs"] == (len(requests) if closed else 0),
        "wrong controller replay count",
    )
    report = dict(
        suite=suite,
        source_sha=sig,
        closed_loop=closed,
        methods=summary,
        rows=len(rows),
        recomputed=False,
        hardware_output=False,
        authorizes_motion=False,
        real_gait_verified=False,
    )
    if amendment:
        pairs, key = load_rows(amendment / "paired.jsonl")
        require(
            Counter(r["suite"] for r in pairs) == {"development": 9, "audit": 27},
            "wrong paired suite",
        )
        report.update(pairs_sha=key, extensions=amended(rows, pairs, suite, closed))
    if replay:
        require(
            closed == (bank is not None) == (augment is not None),
            "calibration mode must match original",
        )
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            target = Path(tmp) / "replay"
            cli.run(
                SimpleNamespace(
                    bank=bank, augment=augment, out=target, suite=suite, case=case
                )
            )
            _, new = load_rows(target / "rows.jsonl")
            require(new == sig, "fresh trajectory differs")
            if amendment:
                rebuilt, _, _ = deadline.run(bank, augment)
                require(cli.pack(rebuilt) == cli.pack(pairs), "fresh branches differ")
        report["recomputed"] = True
    elif bank is not None or augment is not None:
        raise ValueError("use --replay for calibration")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("folder", type=Path)
    p.add_argument("--amendment", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--bank", type=Path)
    p.add_argument("--augment", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out and a.out.exists():
        p.error("output must be new")
    data = inspect(
        a.folder, replay=a.replay, bank=a.bank, augment=a.augment, amendment=a.amendment
    )
    if a.out:
        with a.out.open("x", encoding="utf8") as fh:
            print(cli.pack(data), file=fh)
    print(data["suite"], data["rows"], "new physics replay", data["recomputed"])
    for name, group in [
        ("original", data["methods"]),
        *data.get("extensions", {}).items(),
    ]:
        print(name, " ".join(f"{k}={g['met']}/{g['rows']}" for k, g in group.items()))


if __name__ == "__main__":
    main()
