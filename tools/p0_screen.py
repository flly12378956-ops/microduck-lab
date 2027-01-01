"""One bounded P0 screen, no hardware. Retain failing rows and do not resample."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

from sim import p0_panel as p
from tools import landing_trial as t
from tools.p0_reference import KNOWN
from timing.p0_clock import MS

ARMS = ("direct", "host", "anchored")
N = 96
BUDGET = 900
FROZEN = "65770bb10bf4f164cb4f38567d245abcf413572d6fa17a618bff78ab57243e97"
ROOT = Path(__file__).resolve().parents[1]
pack = t.protocol.pack
require = t.require


def digest(data):
    return sha256(pack(data).encode("ascii")).hexdigest()


def manifest(rows, workers):
    require(
        type(workers) is int and 1 <= workers <= 3 and len(rows) == N, "screen size"
    )
    fixed = digest([dict(case=asdict(r), timing=p.clocks(r).proof) for r in rows])
    require(fixed == FROZEN, "panel/transport changed")
    upstream = t.manifest(t.panel("fresh"), "fresh", workers, "direct", None)
    extra = (
        "tools/p0_reference.py",
        "tools/p0_screen.py",
        "tools/r2_causality.py",
        "sim/p0_panel.py",
        "timing/p0_replay.py",
        "timing/p0_clock.py",
    )
    return dict(
        expected=N,
        workers=workers,
        arms=list(ARMS),
        panel=fixed,
        upstream=upstream,
        extra={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in extra},
        input_seeds=list(p.SEEDS),
        max_integrations=N * 3,
        seconds=BUDGET,
        main_policy="M34",
        unchanged=True,
        reference="90247cf6d448acfde4c710b4f5e1f3461ea4260e",
        hardware_output=False,
        real_motion_data=False,
        authorizes_motion=False,
    )


def remaining(done, elapsed):
    require(
        type(done) is int
        and 0 <= done <= N
        and math.isfinite(elapsed)
        and elapsed >= 0,
        "budget",
    )
    return max(0, BUDGET - elapsed) if done < N else 0


def regressions(before, after):
    reasons = []
    if before["outcome"] != "failed" and after["outcome"] == "failed":
        reasons.append("new_failure")
    if after["sat"] > before["sat"]:
        reasons.append("more_saturation")
    if (
        before["first_sat"] is not None
        and after["first_sat"] is not None
        and after["first_sat"] < before["first_sat"]
    ):
        reasons.append("earlier_saturation")
    reasons.extend(sorted(set(after["errors"]) - set(before["errors"])))
    return reasons


def checkpoint(old, new, bad, now):
    # A single net gain among 36 is 2.78 pp. Two weak blocks close the route.
    return now <= bad and (new - old >= 1 or now < bad)


def evidence(case, clocks, value, arm):
    """Physical timing evidence after scoring. Never provide it to M34."""
    req = value["req"]
    sw = value["switch"]
    fork = sw["fork_ms"]
    sample = sw["evidence_ms"]
    result = dict(
        ack_ns=None,
        position_ns=None,
        nominal_lead_ms=None,
        first_effect_ns=None,
        decision_end_ns=None,
        host_queue_ns=None,
        visible_ns=None,
        lead_after_plan_ns=None,
    )
    if req is None or req >= 14000:
        return result
    i = req // 10
    require(sample is not None and sample % 5 == 0, "untraceable alert")
    ready = clocks.channel.ready(sample // 5)
    require(ready <= req, "unpublished evidence")
    duration = int(clocks.ready_ms[i]) * MS
    # Model the same work through queue insertion, not a measured host time.
    end = req * MS + 3 * duration // 4
    result.update(
        decision_end_ns=end, host_queue_ns=req * MS + duration, visible_ns=ready * MS
    )
    if fork is not None:
        effect = int(getattr(clocks, arm)[fork // 10]) * MS
        result.update(
            nominal_lead_ms=fork - req,
            first_effect_ns=effect,
            lead_after_plan_ns=effect - end,
        )
    return result


def integrate(task):
    case, arm, fit = task
    start = time.monotonic_ns()
    require(arm in ARMS, "unknown clock")
    cl = p.clocks(case)
    # The armed path is the existing immutable two-slot *host* commit queue.
    # Its receiver clock is not applied here. The only plant timing is 'times'.
    memory = "direct" if arm == "direct" else "anchored"
    times = getattr(cl, arm)
    model, opts = t.old.learn(fit)
    signals = replace(p.stream.signals(case.job), channel=cl.channel)
    controller = t.trim.M34(model, signals.stats, **opts)
    v = t.measure(case.job, times, memory, signals, controller)
    return dict(
        result=v,
        elapsed_ns=time.monotonic_ns() - start,
        timing=evidence(case, cl, v, arm),
    )


def hazards(arms):
    original = arms["direct"]["result"]
    fail = {}
    for arm in ARMS[1:]:
        reasons = regressions(original, arms[arm]["result"])
        if reasons:
            fail[arm] = reasons
    return fail


def verify_row(i, case, row):
    cl = p.clocks(case)
    require(
        row.get("index") == i + 1
        and row.get("case") == asdict(case)
        and row.get("timing") == cl.proof
        and row.get("hardware_output") is False
        and set(row.get("arms", ())) == set(ARMS),
        "panel order or trace mismatch",
    )
    arms = row["arms"]
    require(row["regressions"] == hazards(arms), "misreported regressions")
    for arm in ARMS:
        part = arms[arm]
        v = part["result"]
        require(
            type(part["elapsed_ns"]) is int and part["elapsed_ns"] > 0,
            "missing runtime",
        )
        t.crosscheck(case.job, "m34", v, getattr(cl, arm))
        require(
            part["timing"] == evidence(case, cl, v, arm),
            "incorrect visibility or effect",
        )
        sw = v["switch"]
        if v["physical"]["stop_s"] is None:
            require(
                sw["issued"] == 1400
                and sw["generated_samples"] == 2800
                and sw["max_sample_age_ms"] == cl.proof["max_age_ms"]
                and sw["consumed_samples"]
                == sum(ti <= 14000 for ti in cl.channel.times),
                "policy view and event history disagree",
            )
        key = f"{case.source}/{case.row}/{arm}"
        if key in KNOWN:
            require(digest(v) == KNOWN[key], "archive mismatch " + key)
    for other in ("host", "anchored"):
        if cl.proof[other + "_arrival_sha"] == cl.proof["direct_arrival_sha"]:
            require(
                digest(arms[other]["result"]) == digest(arms["direct"]["result"]),
                "same delivery disagrees",
            )


def stats(rows):
    def result(r, k):
        return r["arms"][k]["result"]

    block = {}
    for arm in ARMS:
        series = [result(r, arm) for r in rows]
        leads = [r["arms"][arm]["timing"]["lead_after_plan_ns"] for r in rows]
        count = Counter(v["outcome"] for v in series)
        data = dict(
            counts={k: count[k] for k in ("complete", "short", "hold", "failed")},
            errors=dict(Counter(e for v in series for e in v["errors"])),
            reasons=dict(Counter(v["reason"] for v in series if v["reason"])),
            saturation_substeps=sum(v["sat"] for v in series),
            min_step_mm=min((d for v in series for d in v["dist"]), default=None),
            max_interval_ms=max(
                (d for v in series for d in v["intervals"]), default=None
            ),
            max_slip_mm=max(
                (v["slip"] for v in series if v["slip"] is not None), default=None
            ),
            max_twist_deg=max((v["twist"] for v in series), default=None),
            effective_lead_under_20ms=[
                r["index"]
                for r, lead in zip(rows, leads)
                if lead is not None and lead < 20 * MS
            ],
            elapsed_ns=sum(r["arms"][arm]["elapsed_ns"] for r in rows),
        )
        if arm != "direct":
            pairs = [
                (result(r, "direct")["outcome"], v["outcome"])
                for r, v in zip(rows, series)
            ]
            data["transitions"] = dict(Counter(x + "->" + y for x, y in pairs))
            data["lost_complete"] = [
                r["index"]
                for (x, y), r in zip(pairs, rows)
                if x == "complete" and y != x
            ]
            data["lost_short_to_hold"] = [
                r["index"]
                for (x, y), r in zip(pairs, rows)
                if x == "short" and y == "hold"
            ]
            data["gained_complete"] = [
                r["index"]
                for (x, y), r in zip(pairs, rows)
                if x != "complete" and y == "complete"
            ]
        block[arm] = data
    return block


def summary(rows):
    subsets = {str(b): [r for r in rows if r["case"]["block"] == b] for b in range(3)}
    blocks = {k: stats(v) for k, v in subsets.items()}
    development = subsets["1"] + subsets["2"]
    checkpoints = []
    for b in ("1", "2"):
        d = blocks[b]["direct"]["counts"]
        h = blocks[b]["host"]["counts"]
        if len(subsets[b]) == 36:
            checkpoints.append(
                checkpoint(d["complete"], h["complete"], d["failed"], h["failed"])
            )
    frozen = [r["index"] for r in rows if r["regressions"]]
    developing = stats(development)
    h = developing["host"]
    d = developing["direct"]
    # A research decision only. Existing failures still preclude deployment.
    expand = bool(
        len(rows) == N
        and not frozen
        and any(checkpoints)
        and h["counts"]["complete"] > d["counts"]["complete"]
        and h["counts"]["hold"] <= d["counts"]["hold"]
        and not h["effective_lead_under_20ms"]
    )
    return dict(
        pairs=len(rows),
        integrations=3 * len(rows),
        by_block=blocks,
        development=developing,
        by_factor={
            n: stats([r for r in development if r["case"]["name"] == n])
            for n in p.VARIANTS
        },
        new_violations=frozen,
        checkpoints=checkpoints,
        expand=expand,
        authorizes_motion=False,
        hardware_output=False,
        real_motion_data=False,
        changed_default=False,
    )


def write(path, data):
    with path.open("x", encoding="ascii") as f:
        print(pack(data), file=f)


def review(folder):
    """Rebuild the calendars, histories, checksums, labels and decision."""
    file = folder / "progress.json"
    progress = json.loads(file.read_bytes())
    rows = p.panel()
    raw = [(folder / name).read_bytes() for name in ("manifest.json", "rows.jsonl")]
    header = json.loads(raw[0])
    expected = manifest(rows, header["workers"])
    if t.same_sources(expected["upstream"]["sources"], header["upstream"]["sources"]):
        expected["upstream"]["sources"] = header["upstream"]["sources"]
    require(expected == header, "changed implementation or input")
    log = [json.loads(line) for line in raw[1].splitlines()]
    require(
        progress["panel_sha"] == sha256(raw[0]).hexdigest()
        and progress["rows_sha"] == sha256(raw[1]).hexdigest()
        and progress["pairs"] == len(log) <= N
        and progress["launched"] == 3 * len(log)
        and 0 < progress["elapsed_ns"] <= BUDGET * 10**9,
        "invalid run ledger",
    )
    for i, r in enumerate(log):
        verify_row(i, rows[i], r)
        require(not r["regressions"] or i == len(log) - 1, "continued after failure")
    report = summary(log)
    reason = "hard_stop" if report["new_violations"] else "complete"
    require(
        progress["status"] == reason and (reason == "hard_stop" or len(log) == N),
        "premature end or untrusted ledger",
    )
    require(
        report == json.loads((folder / "summary.json").read_bytes()), "changed decision"
    )
    return report


def run(fit, folder, workers):
    """One triple per batch. No speculative submission of subsequent inputs."""
    start = time.monotonic_ns()

    def elapsed():
        return time.monotonic_ns() - start

    cases = p.panel()
    header = manifest(cases, workers)
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "manifest.json", header)
    ledger = folder / "rows.jsonl"
    status = "incomplete"
    records = []
    launched = 0
    try:
        t.trial.engine.build()
        t.old.learn(fit)
        with (
            ledger.open("x", encoding="ascii", newline="\n") as log,
            mp.get_context("fork").Pool(workers) as pool,
        ):
            for i, case in enumerate(cases):
                left = remaining(i, elapsed() / 1e9)
                if not left:
                    raise TimeoutError("screen budget")
                launched += 3
                results = pool.map_async(integrate, [(case, k, fit) for k in ARMS]).get(
                    timeout=left
                )
                arms = dict(zip(ARMS, results, strict=True))
                row = dict(
                    index=i + 1,
                    case=asdict(case),
                    timing=p.clocks(case).proof,
                    arms=arms,
                    regressions=hazards(arms),
                    hardware_output=False,
                )
                print(pack(row), file=log, flush=True)
                verify_row(i, case, row)
                records.append(row)
                if row["regressions"]:
                    status = "hard_stop"
                    print("HARD STOP", i + 1, row["regressions"], flush=True)
                    break
                if len(records) in (6, 24, 60, 96) or len(records) % 12 == 0:
                    print(
                        f"{len(records)}/96 | {launched} integrations | {elapsed() / 1e9:.2f} s",
                        flush=True,
                    )
            else:
                status = "complete"
            if elapsed() > BUDGET * 10**9:
                raise TimeoutError("budget")
    except BaseException as e:
        status = "incomplete"
        write(
            folder / "failure.json",
            dict(error=type(e).__name__, launched=launched, verified=len(records)),
        )
        raise
    finally:
        write(
            folder / "progress.json",
            dict(
                status=status,
                pairs=len(records),
                launched=launched,
                elapsed_ns=elapsed(),
                rows_sha=sha256(ledger.read_bytes()).hexdigest()
                if ledger.exists()
                else None,
                panel_sha=sha256((folder / "manifest.json").read_bytes()).hexdigest(),
            ),
        )
    write(folder / "summary.json", summary(records))
    return review(folder)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True, dest="mode")
    launch = sub.add_parser("run")
    launch.add_argument("--fit", required=True, type=Path)
    launch.add_argument("--workers", default=3, type=int, choices=(1, 2, 3))
    launch.add_argument("--out", required=True, type=Path)
    sub.add_parser("review").add_argument("folder", type=Path)
    sub.add_parser("trace").add_argument("index", type=int, choices=range(1, N + 1))
    a = cli.parse_args()
    if a.mode == "trace":
        print(pack(p.detail(p.panel()[a.index - 1])))
        return
    r = run(a.fit, a.out, a.workers) if a.mode == "run" else review(a.folder)
    print(
        pack(
            dict(
                pairs=r["pairs"],
                counts={k: r["development"][k]["counts"] for k in ARMS},
                expand=r["expand"],
                new_violations=r["new_violations"],
                hardware_output=False,
            )
        )
    )
    if a.mode == "run" and r["new_violations"]:
        sys.exit(3)


if __name__ == "__main__":
    main()
