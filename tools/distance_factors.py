"""Offline 2x2 causal interventions on the known long-distance development cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
from tools import distance_trial as t

ARMS = ("fixed", "friction", "jitter", "joint")


def design():
    for j in t.jobs("range"):
        for arm in ARMS:
            c = dict(j.run.case)
            if arm in ("fixed", "jitter"):
                c["mu"] = 0.8
            yield (
                arm,
                replace(
                    j,
                    run=replace(j.run, case=c),
                    jitter=j.jitter if arm in ("jitter", "joint") else 0,
                ),
            )


def compare(a, b):
    r = dict(both=0, lost=0, recovered=0, neither=0)
    for x, y in zip(a, b, strict=True):
        r[("both" if x else "recovered") if y else ("lost" if x else "neither")] += 1
    return r


def manifest(work, workers):
    header = t.manifest("range", 84, "corrected", workers)
    header.update(
        protocol="r2-factors-v1",
        expected=len(work),
        design=[(a, t.stream.identity(j)) for a, j in design()],
    )
    header["sources"]["tools/distance_factors.py"] = sha256(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    return header


def selected():
    return {t.stream.identity(j): j for _, j in design()}


def review(path, reference):
    h, rows = t.stride_review.read_log(path)
    work = selected()
    t.require(
        t.protocol.pack(h) == t.protocol.pack(manifest(work, h["workers"])),
        "unexpected source or design",
    )
    for job, rec in zip(work.values(), rows, strict=True):
        t.check(rec, job, 84, "corrected")
    data = {v["id"]: v for v in rows}
    arms = {name: [] for name in ARMS}
    for arm, j in design():
        arms[arm].append(data[t.stream.identity(j)])
    reference_h, old = t.read(reference)
    t.require(
        reference_h["family"] == "range"
        and reference_h["mode"] == "corrected"
        and reference_h["steps"] == 84
        and arms["joint"] == old,
        "joint baseline mismatch",
    )
    passed = {k: [not v["metrics"]["errors"] for v in a] for k, a in arms.items()}
    pairs = {
        a + "_to_" + b: compare(passed[a], passed[b])
        for a, b in (
            ("fixed", "friction"),
            ("fixed", "jitter"),
            ("friction", "joint"),
            ("jitter", "joint"),
            ("fixed", "joint"),
        )
    }
    return dict(
        physical_runs=len(rows),
        rows_per_arm=len(old),
        hardware_output=False,
        authorizes_motion=False,
        arms={k: t.summary(a) for k, a in arms.items()},
        pairs=pairs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cycles", type=Path)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--review", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9))
    a = p.parse_args()
    if a.review:
        if a.cycles or a.workers:
            p.error("review does not use --cycles or --workers")
        report = review(a.review, a.reference)
        with a.out.open("x", encoding="ascii") as dest:
            dest.write(t.protocol.pack(report) + "\n")
    else:
        if a.cycles is None:
            p.error("need --cycles")
        h, _ = t.read(a.reference)
        t.require(
            h["family"] == "range" and h["mode"] == "corrected" and h["steps"] == 84,
            "run the range benchmark first",
        )
        tasks = selected()
        model = t.training.load(a.cycles)
        workers = a.workers or 2
        t.d.engine.build()
        apply = partial(t.process, steps=84, mode="corrected", model=model)
        with (
            t.protocol.Log(a.out, manifest(tasks, workers)) as log,
            ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool,
        ):
            for i, row in enumerate(pool.map(apply, tasks.values()), 1):
                log.append(row)
                if i % 30 == 0:
                    print(f"{i}/{len(tasks)}", flush=True)
        report = review(a.out, a.reference)
    print({name: stats["physical"] for name, stats in report["arms"].items()})
    print(report["pairs"])


if __name__ == "__main__":
    main()
