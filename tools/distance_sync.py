"""Compare three causal playout clocks on existing 84-step development inputs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path

from sim import stride_playout as clock
from tools import distance_trial as t

FAMILIES = ("demo", "local", "range", "power")
STEPS = 84


def manifest(family, steps, mode, workers, kind):
    if (
        family not in FAMILIES
        or steps != STEPS
        or mode not in t.d.PROFILES
        or kind not in clock.KINDS
    ):
        raise ValueError("unsupported clock experiment")
    h = t.manifest(family, steps, mode, workers)
    h.update(
        protocol="continuous-r2-playout-v1",
        playout=kind,
        lead_ms=clock.LEAD,
        depth=clock.DEPTH,
    )
    for path in ("sim/stride_playout.py", "tools/distance_sync.py"):
        raw = (t.protocol.ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        h["sources"][path] = sha256(raw).hexdigest()
    return h


def process(job, steps, mode, model, kind):
    if steps != STEPS or mode not in t.d.PROFILES or model is None:
        raise ValueError("need an 84-step calibrated controller")
    plant, stamp = clock.plant_input(job, t.d.length(steps), kind)
    # Preserve the original gyro, deadlines, inertia, surface and drive. The
    # physical adapter only supplies the independently audited playout times.
    trial = t.d.simulate(
        plant,
        steps,
        controller=t.h.Heading(steps, model),
        noise=t.d.errors(job, steps),
        profile=mode,
    )
    metrics = t.d.summarize(trial, steps)
    stamp["decision_to_send_ms"] = clock.command_margin(
        steps, mode, metrics["actions"]
    )
    return dict(
        job=asdict(job),
        id=t.stream.identity(job),
        metrics=metrics,
        commands_sha=t.training.digest(trial.commands),
        qpos_sha=t.training.digest(trial.history[:, :17]),
        gyro_sha=t.training.digest(trial.gyro),
        playout=stamp,
    )


def check(row, job, mode, kind):
    t.check(row, job, STEPS, mode)
    _, stamp = clock.plant_input(job, t.d.length(STEPS), kind)
    stamp["decision_to_send_ms"] = clock.command_margin(
        STEPS, mode, row["metrics"]["actions"]
    )
    t.require(
        t.protocol.pack(row["playout"]) == t.protocol.pack(stamp),
        "incorrect timing or feedback margin",
    )


def baseline(folder):
    h, rows = t.stride_review.read_log(folder)
    t.require(
        h["family"] in FAMILIES
        and h["mode"] in t.d.PROFILES
        and h["steps"] == STEPS,
        "need a matching 84-step development reference",
    )
    t.require(
        h == t.manifest(h["family"], STEPS, h["mode"], h["workers"]),
        "incompatible reference manifest",
    )
    jobs = t.jobs(h["family"])
    for row, job in zip(rows, jobs, strict=True):
        t.check(row, job, STEPS, h["mode"])
    return h, rows, jobs


def review(folder, reference):
    prior, old, jobs = baseline(reference)
    h, rows = t.stride_review.read_log(folder)
    family, mode, kind = prior["family"], prior["mode"], h["playout"]
    t.require(
        h == manifest(family, STEPS, mode, h["workers"], kind),
        "different clock, input, calibration or source",
    )
    transition = Counter()
    changed = []
    failures = []
    clock_rows = []
    for i, (a, b, job) in enumerate(zip(old, rows, jobs, strict=True), 1):
        check(b, job, mode, kind)
        timing = b["playout"]
        clock_rows.append(timing)
        if timing["changed_targets"] == 0:
            core = {k: v for k, v in b.items() if k != "playout"}
            t.require(t.protocol.pack(core) == t.protocol.pack(a), "unexpected drift")
        left, right = (v["metrics"]["errors"] for v in (a, b))
        label = (
            ("both" if not left else "recovered")
            if not right
            else ("lost" if not left else "neither")
        )
        transition[label] += 1
        entry = dict(
            row=i, id=a["id"], before=left, after=right, transition=label
        )
        if label in ("recovered", "lost"):
            changed.append(entry)
        if right:
            failures.append(entry)
    return dict(
        family=family,
        mode=mode,
        playout=kind,
        steps=STEPS,
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
        prior=t.summary(old),
        current=t.summary(rows),
        pairs={
            k: transition[k] for k in ("both", "recovered", "lost", "neither")
        },
        identical_schedule=sum(r["changed_targets"] == 0 for r in clock_rows),
        max_pending=max(r["peak_pending"] for r in clock_rows),
        minimum_wait_ms=min(r["min_wait_ms"] for r in clock_rows),
        maximum_wait_ms=max(r["max_wait_ms"] for r in clock_rows),
        min_decision_to_send_ms=min(
            (
                r["decision_to_send_ms"]
                for r in clock_rows
                if r["decision_to_send_ms"] is not None
            ),
            default=None,
        ),
        by_ground={
            surface: t.summary(
                [v for v in rows if v["job"]["run"]["case"]["terrain"] == surface]
            )
            for surface in t.cases.SURFACES
        },
        changed=changed,
        failures=failures,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cycles", type=Path)
    p.add_argument("--kind", choices=clock.KINDS)
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4))
    p.add_argument("--review", type=Path)
    args = p.parse_args()
    if args.review:
        if args.cycles or args.kind or args.workers:
            p.error("review uses only --reference, --review and --out")
        report = review(args.review, args.reference)
        with args.out.open("x", encoding="ascii") as dest:
            dest.write(t.protocol.pack(report) + "\n")
    else:
        if args.cycles is None or args.kind is None:
            p.error("need --kind and --cycles")
        base, _, jobs = baseline(args.reference)
        workers = args.workers or 2
        mode = base["mode"]
        header = manifest(base["family"], STEPS, mode, workers, args.kind)
        model = t.training.load(args.cycles, profile=mode)
        t.d.engine.build()
        worker = partial(
            process, steps=STEPS, mode=mode, model=model, kind=args.kind
        )
        with (
            t.protocol.Log(args.out, header) as log,
            ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool,
        ):
            for i, row in enumerate(pool.map(worker, jobs), 1):
                log.append(row)
                if i % 15 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)}", flush=True)
        report = review(args.out, args.reference)
    print(report["current"], report["pairs"])


if __name__ == "__main__":
    main()
