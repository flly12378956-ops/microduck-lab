"""Complete only the unused A inputs for diagnosis after both challengers stop.

Same parent directory, absolute time limit and budget. Never reopens the
candidate screen, reruns previous A inputs, or assigns candidate outcomes.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import time

from tools import support_screen as z

c = z.c
require = c.require
NS = 10**9


def remaining(done, used, both_stopped):
    ids = range(max(25, done + 1), 97)
    require(
        both_stopped
        and 1 <= done <= 96
        and 2 * done <= used <= 3 * done
        and used + len(ids) <= c.LIMIT,
        "not a bounded baseline-only continuation",
    )
    return ids


def fixed(folder):
    result = c.review(z.Support, folder)
    ids = remaining(
        result["pairs"],
        result["integrations"],
        bool(result["failed_at"] and result["fixed_failed_at"]),
    )
    p = json.loads((folder / "progress.json").read_bytes())
    return ids, p


def checked(row, case, i):
    trace = c.x.clocks(case)
    require(
        row["index"] == i
        and row["case"] == asdict(case)
        and row["timing"] == trace.proof
        and row["hardware_output"] is False
        and set(row["arms"]) == {"direct"}
        and row["regressions"] == {},
        "not the precommitted A input",
    )
    a = row["arms"]["direct"]
    require(a["elapsed_ns"] > 0, "missing duration")
    c.t.crosscheck(case.job, "m34", a["result"], trace.direct)
    c.visible(case, trace, a, "direct")


def summary(rows, p):
    return dict(
        by_block=c.grouped(rows, lambda r: r["case"]["block"], ("direct",)),
        by_background=c.grouped(
            rows, lambda r: r["case"]["job"]["run"]["case"]["cluster"], ("direct",)
        ),
        stage_integrations=p["launched"] + len(rows),
        parent=p["rows_sha"],
        paired_candidate_observations=0,
        expand=False,
        hardware_output=False,
    )


def read(folder):
    ids, p = fixed(folder)
    group = z.panel()
    rows = [json.loads(x) for x in (folder / "direct.jsonl").read_bytes().splitlines()]
    for i, row in zip(ids, rows, strict=True):
        checked(row, group[i - 1], i)
    proof = json.loads((folder / "direct.json").read_bytes())
    report = summary(rows, p)
    require(
        proof["summary"] == report
        and proof["launched"] == len(rows)
        and proof["rows_sha"]
        == sha256((folder / "direct.jsonl").read_bytes()).hexdigest()
        and proof["source_sha"] == sha256(Path(__file__).read_bytes()).hexdigest()
        and p["elapsed_ns"]
        <= proof["begin_elapsed_ns"]
        <= proof["end_elapsed_ns"]
        <= c.SECONDS * NS,
        "wrong baseline ledger",
    )
    return report


def run(folder, fit, start):
    # Use an external UTC time captured immediately BEFORE the parent command.
    initial = time.time_ns() - start
    anchor = time.monotonic_ns()

    def age():
        return max(time.time_ns() - start, initial + time.monotonic_ns() - anchor)

    ids, p = fixed(folder)
    require(
        start <= (folder / "manifest.json").stat().st_mtime_ns
        and p["elapsed_ns"] <= initial
        and initial < c.SECONDS * NS,
        "old or reset stage clock",
    )
    group = z.panel()
    ledger = folder / "direct.jsonl"
    rows = []
    proof = dict(
        source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        start_ns=start,
        begin_elapsed_ns=initial,
        launched=0,
    )
    with ledger.open("x", encoding="ascii", newline="\n") as log:
        try:
            c.t.trial.engine.build()
            c.t.old.learn(fit)
            with mp.get_context("fork").Pool(3) as pool:
                for j in range(0, len(ids), 3):
                    batch = ids[j : j + 3]
                    seconds = c.time_left(
                        p["launched"] + proof["launched"], len(batch), age() / NS
                    )
                    if not seconds:
                        raise TimeoutError("shared physics budget")
                    tasks = [(group[i - 1], "direct", fit) for i in batch]
                    proof["launched"] += len(tasks)
                    values = pool.map_async(c.integrate, tasks).get(timeout=seconds)
                    for i, part in zip(batch, values, strict=True):
                        case = group[i - 1]
                        row = dict(
                            index=i,
                            case=asdict(case),
                            timing=c.x.clocks(case).proof,
                            arms={"direct": part},
                            regressions={},
                            hardware_output=False,
                        )
                        print(c.pack(row), file=log, flush=True)
                        checked(row, case, i)
                        rows.append(row)
                    if len(rows) % 12 == 0:
                        print(
                            f"A only {len(rows)} rows, stage {age() / NS:.2f}s",
                            flush=True,
                        )
        finally:
            proof.update(
                end_elapsed_ns=age(),
                summary=summary(rows, p),
                rows_sha=sha256(ledger.read_bytes()).hexdigest(),
            )
            c.old.write(folder / "direct.json", proof)
    return read(folder)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    args = parser.add_subparsers(dest="mode", required=True)
    r = args.add_parser("run")
    r.add_argument("folder", type=Path)
    r.add_argument("--fit", required=True, type=Path)
    r.add_argument("--stage-start-ns", required=True, type=int)
    args.add_parser("review").add_argument("folder", type=Path)
    opt = parser.parse_args()
    report = (
        read(opt.folder)
        if opt.mode == "review"
        else run(opt.folder, opt.fit, opt.stage_start_ns)
    )
    print(
        c.pack(
            dict(
                totals=report["stage_integrations"],
                candidate_pairs=0,
                counts={
                    k: v["direct"]["counts"] for k, v in report["by_block"].items()
                },
            )
        )
    )


if __name__ == "__main__":
    main()
