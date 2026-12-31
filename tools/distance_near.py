"""Perturb previously observed terminal triggers without selecting outcomes.

Each listed background had triggered the smaller correction during development.
Retain its first packet timing and draw new physical and gyro perturbations.
Report every trial, including those that no longer trigger. Offline only.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import multiprocessing as mp
from pathlib import Path

import numpy as np

from tools import distance_taper as exp

audit, sim = exp.selector, exp.t
SEED = 1915221211
PARENTS = (
    ("range", 103),
    ("mirror24", 24),
    ("mirror24", 37),
    ("mirror24", 38),
    ("mirror24low", 89),
    ("pairs36", 109),
    ("pairs36", 114),
)
SCALES = (1.0, 0.9)
NAME = "terminal-near"


def samples():
    """Seven known inputs, two radii, three draws, two noises and two drives."""
    index = 0
    for k, (family, number) in enumerate(PARENTS):
        reference = exp.jobs(family)[number - 1]
        first_ms = exp.base.delays(reference)[0]
        for trial in range(3):
            rng = np.random.default_rng(SEED + 3 * k + trial)
            direction = rng.uniform(-1, 1, 6)
            for radius in (1, 5):
                c = dict(reference.run.case, delay_ms=first_ms)
                c["delta_g"] = round(c["delta_g"] + float(radius * direction[0]), 6)
                shift = np.asarray(c["trunk_shift_mm"]) + 0.01 * radius * direction[1:4]
                c["trunk_shift_mm"] = shift.round(6).tolist()
                c["mu"] = round(c["mu"] + float(0.001 * radius * direction[4]), 6)
                if c["terrain"] == "pulse":
                    offset = float(0.001 * radius * direction[5])
                    c["pulse_mu"] = round(c["pulse_mu"] + offset, 6)
                for redraw in (False, True):
                    if redraw:
                        c = dict(c, seed=SEED + 5000 + 3 * k + trial)
                    for scale in SCALES:
                        index += 1
                        info = dict(
                            family=family,
                            parent=number,
                            trial=trial,
                            radius=radius,
                            redraw=redraw,
                            scale=scale,
                        )
                        run = sim.cases.Run(
                            NAME, index, c, sim.cases.DriveMargin(scale)
                        )
                        job = replace(
                            reference, family=NAME, run=run, condition="local", jitter=0
                        )
                        yield info, job


def manifest(workers):
    header = exp.manifest("demo", workers, False)
    name = "tools/distance_near.py"
    header["sources"][name] = audit.file_sha(sim.protocol.ROOT / name)
    jobs = [j for _, j in samples()]
    header.update(
        protocol="continuous-r2-near-v1",
        family=NAME,
        input_sha=audit.input_id(jobs),
        parents=[list(v) for v in PARENTS],
        seed=SEED,
        expected=len(jobs),
        independent=False,
    )
    return header


def compare(pair, model, weights):
    info, job = pair
    item = exp.compare((job, None), model, weights)
    return dict(meta=info, trial=item)


def aggregate(rows):
    stats = dict(
        inputs=len(rows),
        changed=sum(v["changed"] for v in rows),
        passed={},
        clipped={},
        gained={},
        lost={},
    )
    for key in ("anchored", "response", "selective", "taper"):
        stats["passed"][key] = sum(v[key]["ok"] for v in rows)
        stats["clipped"][key] = sum(v[key]["clipped"] for v in rows)
        if key != "taper":
            stats["gained"][key] = [
                v["row"] for v in rows if v["taper"]["ok"] and not v[key]["ok"]
            ]
            stats["lost"][key] = [
                v["row"] for v in rows if v[key]["ok"] and not v["taper"]["ok"]
            ]
    return stats


def verdict(arm):
    values = arm["metrics"]
    return dict(
        ok=not values["errors"],
        clipped=bool(values["saturation"]),
        errors=values["errors"],
        first=arm["first"],
        step83=values["dist"][82] if len(values["dist"]) == 84 else None,
        samples=values["samples"],
    )


def review(folder, weights):
    head, entries = sim.stride_review.read_log(folder)
    sim.require(head == manifest(head["workers"]), "different experiment")
    records = []
    for entry, (meta, job) in zip(entries, samples(), strict=True):
        sim.require(entry["meta"] == meta, "unexpected perturbation")
        item = entry["trial"]
        new = exp.check(item, job, weights, False)
        original = item["original"]["arms"]
        changed = item["changed"] is not None
        held = original["anchored" if changed else "response"]
        records.append(dict(
            row=job.run.row,
            meta=meta,
            changed=changed,
            anchored=verdict(original["anchored"]),
            response=verdict(original["response"]),
            selective=verdict(held),
            taper=verdict(new),
        ))
    cuts = {}
    for field in ("radius", "redraw", "scale"):
        for value in sorted({x["meta"][field] for x in records}):
            selected = [x for x in records if x["meta"][field] == value]
            cuts[f"{field}-{value}"] = aggregate(selected)
    for family, number in PARENTS:
        selected = [
            x for x in records
            if x["meta"]["family"] == family and x["meta"]["parent"] == number
        ]
        cuts[f"{family}-{number}"] = aggregate(selected)
    return dict(
        overall=aggregate(records),
        cuts=cuts,
        rows=records,
        independent=False,
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--cycles", type=Path)
    source.add_argument("--review", type=Path)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new output destination")
    weights = exp.gyro.estimates(a.fit)
    if a.review:
        if a.workers:
            p.error("no workers required for review")
        result = review(a.review, weights)
        with a.out.open("x", encoding="ascii") as stream:
            print(sim.protocol.pack(result), file=stream)
    else:
        workers = a.workers or 2
        model = sim.training.load(a.cycles, profile=exp.base.D1)
        queue = list(samples())
        header = manifest(workers)
        sim.d.engine.build()
        with (
            sim.protocol.Log(a.out, header) as log,
            ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool,
        ):
            proc = partial(compare, model=model, weights=weights)
            for n, row in enumerate(pool.map(proc, queue), 1):
                log.append(row)
                if n % 12 == 0 or n == len(queue):
                    print(f"{n}/{len(queue)}", flush=True)
        result = review(a.out, weights)
    print(result["overall"])


if __name__ == "__main__":
    main()
