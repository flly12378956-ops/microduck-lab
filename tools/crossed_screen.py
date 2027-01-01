"""Bounded offline comparison of direct M34 vs the P0 host scheduler.

The runner submits only the current matched row. The published decision
is rebuilt from clocks, source hashes, archived measurements and controls.
"""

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

from sim import crossed_delay as x
from tools import p0_screen as old

t, p = old.t, old.p
pack, require, digest = old.pack, old.require, old.digest
BASE = "796feea4ac336941c9df9eda2f2212f48faf1fbd"
FINGERPRINT = "e5404d81a65eda3f63d295bcbbb9d0d981bb1ddd95cf9d7c427b1bdc37dbfeee"
LIMIT = 288
SECONDS = 900
A, B = "direct", "host"
LABELS = ("complete", "short", "hold", "failed")


def gate(before, after, size):
    return (
        sum(before.values()) == sum(after.values()) == size
        and after["hold"] <= before["hold"]
        and after["complete"] >= before["complete"]
        and after["failed"] <= before["failed"]
        and (
            (after["complete"] - before["complete"]) * 100 >= 2 * size
            or after["failed"] < before["failed"]
        )
    )


def time_left(used, extra, elapsed):
    require(
        type(used) is int
        and 0 <= used <= LIMIT
        and type(extra) is int
        and 1 <= extra <= 3
        and math.isfinite(elapsed)
        and elapsed >= 0,
        "budget",
    )
    return max(0, SECONDS - elapsed) if used + extra <= LIMIT else 0


def evidence(case, cl, result, arm):
    v = old.evidence(case, cl, result, arm)
    stop = result["physical"]["stop_s"]
    if (
        stop is not None
        and v["first_effect_ns"] is not None
        and v["first_effect_ns"] >= round(stop * 1e9)
    ):
        v.update(first_effect_ns=None, lead_after_plan_ns=None)
    return v


def check_siblings(group):
    """Compare physical outputs, not preparation timestamps or CPU times."""
    ref = group[0]
    direct = ref["timing"]["direct_arrival_sha"]
    disturbed = group[1]["timing"]["direct_arrival_sha"] if len(group) > 1 else None
    seen = {}
    for i, r in enumerate(group):
        timing = r["timing"]
        require(
            timing["noise_sha"] == ref["timing"]["noise_sha"], "different sensor noise"
        )
        require(
            timing["direct_arrival_sha"] == (disturbed if i else direct), "different A"
        )
        expected = (direct, direct, disturbed, None)[i]
        if expected is not None:
            require(timing["host_arrival_sha"] == expected, "wrong B schedule")
        else:
            require(timing["host_arrival_sha"] not in (direct, disturbed), "unmixed B")
        for arm in (A, B):
            key = timing[arm + "_arrival_sha"]
            d = digest(r["arms"][arm]["result"])
            require(seen.setdefault(key, d) == d, "same arrival, different result")


def integrate(task):
    case, arm, fit = task
    start = time.monotonic_ns()
    require(arm in (A, B), "bad arm")
    cl = x.clocks(case)
    model, opts = t.old.learn(fit)
    signals = replace(p.stream.signals(case.job), channel=cl.channel)
    policy = t.trim.M34(model, signals.stats, **opts)
    # Only host-side commitment is reused. No receiver-side scheduling.
    value = t.measure(
        case.job,
        getattr(cl, arm),
        "direct" if arm == A else "anchored",
        signals,
        policy,
    )
    return dict(
        result=value,
        elapsed_ns=time.monotonic_ns() - start,
        timing=evidence(case, cl, value, arm),
    )


def visible(case, cl, part, clock):
    v = part["result"]
    require(part["timing"] == evidence(case, cl, v, clock), "bad chronology")
    state = v["switch"]
    if v["physical"]["stop_s"] is None:
        require(
            state["issued"] == 1400
            and state["generated_samples"] == 2800
            and state["max_sample_age_ms"] == cl.proof["max_age_ms"]
            and state["consumed_samples"] == sum(s <= 14000 for s in cl.channel.times),
            "inconsistent sample release",
        )


def fingerprint(cases):
    return digest([dict(case=asdict(r), timing=x.clocks(r).proof) for r in cases])


def manifest(spec, cases, workers):
    require(type(workers) is int and 1 <= workers <= 3 and len(cases) == 96, "bounds")
    key = fingerprint(cases)
    require(key == spec.fingerprint, "changed test inputs or clocks")
    upstream = t.manifest(t.panel("fresh"), "fresh", workers, "direct", None)
    deps = (
        "tools/p0_screen.py",
        "tools/r2_causality.py",
        "sim/p0_panel.py",
        "timing/p0_replay.py",
        "timing/p0_clock.py",
        "sim/crossed_delay.py",
        "tools/crossed_screen.py",
        *spec.deps,
    )
    return dict(
        stage=spec.name,
        baseline=BASE,
        panel=key,
        workers=workers,
        seeds=list(spec.seeds),
        expected=96,
        limits=[LIMIT, SECONDS],
        arms=list(spec.arms),
        upstream=upstream,
        controls=spec.controls(),
        extra={f: sha256((old.ROOT / f).read_bytes()).hexdigest() for f in deps},
        hardware_output=False,
        real_motion_data=False,
        authorizes_motion=False,
    )


def paired(rows, arm):
    common = [r for r in rows if arm in r["arms"]]
    series = [r["arms"][arm]["result"] for r in common]
    counts = Counter(v["outcome"] for v in series)
    pairs = [
        (r["arms"][A]["result"]["outcome"], v["outcome"])
        for r, v in zip(common, series, strict=True)
    ]
    leads = [r["arms"][arm]["timing"]["lead_after_plan_ns"] for r in common]
    return dict(
        counts={k: counts[k] for k in LABELS},
        transitions=dict(Counter(i + "->" + j for i, j in pairs)),
        errors=dict(Counter(e for v in series for e in v["errors"])),
        lost=[
            r["index"]
            for r, (i, j) in zip(common, pairs, strict=True)
            if i == "complete" and j != "complete"
        ],
        gained=[
            r["index"]
            for r, (i, j) in zip(common, pairs, strict=True)
            if i != "complete" and j == "complete"
        ],
        saturation_substeps=sum(v["sat"] for v in series),
        min_step_mm=min((a for v in series for a in v["dist"]), default=None),
        max_interval_ms=max((a for v in series for a in v["intervals"]), default=None),
        max_twist_deg=max((v["twist"] for v in series), default=None),
        max_slip_mm=max(
            (v["slip"] for v in series if v["slip"] is not None), default=None
        ),
        min_lead_after_plan_ns=min((v for v in leads if v is not None), default=None),
        below_lead=[
            r["index"]
            for r, v in zip(common, leads, strict=True)
            if v is not None and v < 20 * old.MS
        ],
    )


def grouped(rows, key, names):
    groups = {}
    for r in rows:
        groups.setdefault(str(key(r)), []).append(r)
    return {k: {a: paired(items, a) for a in names} for k, items in groups.items()}


def summarize(rows, challenger, size):
    parts = grouped(rows, lambda r: r["case"]["block"], (A, challenger))
    gates = []
    for b in ("1", "2"):
        if b in parts:
            v = parts[b]
            gates.append(
                gate(v[A]["counts"], v[challenger]["counts"], size)
                and not v[challenger]["below_lead"]
            )
    failures = [r["index"] for r in rows if challenger in r["regressions"]]
    result = dict(
        by_block=parts,
        gates=gates,
        failed_at=failures,
        expand=len(rows) == 96 and not failures and gates == [True, True],
        pairs=len(rows),
        integrations=sum(len(r["arms"]) for r in rows),
        authorized=False,
        hardware_output=False,
        authorizes_motion=False,
        changed_default=False,
    )
    return result


class Cross:
    name = "clock"
    arms = (A, B)
    panel = staticmethod(x.panel)
    deps = ()
    seeds = x.SEEDS
    fingerprint = FINGERPRINT

    @staticmethod
    def controls():
        return {"policy": "M34", "receiving_buffer": False, "variants": list(x.KINDS)}

    @staticmethod
    def evaluate(mapper, case, active, fit):
        tasks = [(case, a, fit) for a in active]
        return dict(zip(active, mapper(integrate, tasks), strict=True))

    @staticmethod
    def validate(case, row, past, cl):
        for arm, part in row["arms"].items():
            t.crosscheck(case.job, "m34", part["result"], getattr(cl, arm))
            visible(case, cl, part, arm)
        check_siblings(past[len(past) // 4 * 4 :] + [row])

    @staticmethod
    def summary(rows):
        result = summarize(rows, B, 48)
        for key, get in (
            ("background", lambda r: r["case"]["job"]["run"]["case"]["cluster"]),
            ("source", lambda r: r["case"]["name"]),
            ("delay", lambda r: r["case"]["job"]["run"]["case"]["delay_ms"]),
        ):
            result["by_" + key] = grouped(rows, get, (A, B))
        return result


def failures(arms):
    bad = {}
    for k, arm in arms.items():
        if k != A:
            reasons = old.regressions(arms[A]["result"], arm["result"])
            if reasons:
                bad[k] = reasons
    return bad


def validate(spec, case, row, past, active):
    cl = x.clocks(case)
    require(
        row["index"] == len(past) + 1
        and row["case"] == asdict(case)
        and row["timing"] == cl.proof
        and row["hardware_output"] is False
        and set(row["arms"]) == set(active),
        "row order, trace or frozen arm",
    )
    for part in row["arms"].values():
        require(
            type(part["elapsed_ns"]) is int
            and part["elapsed_ns"] > 0
            and part["result"]["hardware_output"] is False,
            "bad record",
        )
    require(row["regressions"] == failures(row["arms"]), "hidden failure")
    spec.validate(case, row, past, cl)
    return [k for k in active if k not in row["regressions"]]


def review(spec, folder):
    def read(key):
        return json.loads((folder / key).read_bytes())

    meta = read("manifest.json")
    cases = spec.panel()
    expected = manifest(spec, cases, meta["workers"])
    if t.same_sources(expected["upstream"]["sources"], meta["upstream"]["sources"]):
        expected["upstream"]["sources"] = meta["upstream"]["sources"]
    require(meta == expected, "source/input mismatch")
    progress = read("progress.json")
    for key, path in (("panel_sha", "manifest.json"), ("rows_sha", "rows.jsonl")):
        require(
            progress[key] == sha256((folder / path).read_bytes()).hexdigest(),
            "checksum",
        )
    active = list(spec.arms)
    rows = []
    for line in (folder / "rows.jsonl").read_bytes().splitlines():
        require(1 < len(active) and len(rows) < len(cases), "extra work after stop")
        r = json.loads(line)
        active = validate(spec, cases[len(rows)], r, rows, active)
        rows.append(r)
    summary = spec.summary(rows)
    require(
        progress["pairs"] == len(rows)
        and 0 < progress["elapsed_ns"] <= SECONDS * 10**9
        and progress["launched"] == summary["integrations"] <= LIMIT
        and progress["status"] == ("complete" if len(active) > 1 else "hard_stop")
        and (len(rows) == len(cases) or active == [A]),
        "incomplete experiment",
    )
    require(summary == read("summary.json"), "altered decision")
    return summary


def run(spec, fit, folder, workers):
    start = time.monotonic_ns()

    def elapsed():
        return time.monotonic_ns() - start

    cases = spec.panel()
    header = manifest(spec, cases, workers)
    folder.mkdir(parents=True, exist_ok=False)
    old.write(folder / "manifest.json", header)
    ledger = folder / "rows.jsonl"
    records = []
    status = "incomplete"
    launched = 0

    def left(n):
        available = time_left(launched, n, elapsed() / 1e9)
        if not available:
            raise TimeoutError("physics budget")
        return available

    try:
        t.trial.engine.build()
        t.old.learn(fit)
        with (
            ledger.open("x", encoding="ascii", newline="\n") as log,
            mp.get_context("fork").Pool(workers) as pool,
        ):

            def mapper(fn, tasks):
                nonlocal launched
                timeout = left(len(tasks))
                launched += len(tasks)
                return pool.map_async(fn, tasks).get(timeout=timeout)

            active = list(spec.arms)
            for i, case in enumerate(cases, 1):
                left(len(active))
                arms = spec.evaluate(mapper, case, active, fit)
                row = dict(
                    index=i,
                    case=asdict(case),
                    timing=x.clocks(case).proof,
                    arms=arms,
                    regressions=failures(arms),
                    hardware_output=False,
                )
                print(pack(row), file=log, flush=True)
                active = validate(spec, case, row, records, active)
                records.append(row)
                if row["regressions"] or i == 1 or i % 12 == 0:
                    print(
                        f"{i}/96, {launched} integrations, {elapsed() / 1e9:.3f}s",
                        row["regressions"],
                        flush=True,
                    )
                if len(active) == 1:
                    status = "hard_stop"
                    break
            else:
                status = "complete"
        if elapsed() > SECONDS * 10**9:
            raise TimeoutError("budget")
    except BaseException as exc:
        status = "incomplete"
        old.write(
            folder / "failure.json",
            dict(type=type(exc).__name__, verified=len(records), launched=launched),
        )
        raise
    finally:
        old.write(
            folder / "progress.json",
            dict(
                status=status,
                pairs=len(records),
                launched=launched,
                elapsed_ns=elapsed(),
                panel_sha=sha256((folder / "manifest.json").read_bytes()).hexdigest(),
                rows_sha=sha256(ledger.read_bytes()).hexdigest()
                if ledger.exists()
                else None,
            ),
        )
    old.write(folder / "summary.json", spec.summary(records))
    return review(spec, folder)


def cli(spec):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    args = modes.add_parser("run")
    args.add_argument("--fit", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    modes.add_parser("review").add_argument("folder", type=Path)
    args = parser.parse_args()
    r = (
        run(spec, args.fit, args.out, args.workers)
        if args.mode == "run"
        else review(spec, args.folder)
    )
    print(
        pack(
            {
                k: r[k]
                for k in (
                    "pairs",
                    "integrations",
                    "gates",
                    "failed_at",
                    "expand",
                    "hardware_output",
                )
            }
        )
    )
    if args.mode == "run" and any(
        r.get(k, []) for k in ("failed_at", "fixed_failed_at")
    ):
        sys.exit(3)


if __name__ == "__main__":
    cli(Cross)
