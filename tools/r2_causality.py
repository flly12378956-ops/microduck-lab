"""Reproduce the M34 timing fault, separate two drive factors, and test clocking.

Everything here is offline. Plant labels flow to the evaluator, never M34.
A fixed 12-step replay is a physical counterfactual only. It has no clearance
or authority to replace the policy. Receiver timing is also an assumption.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np

from sim import stride_cases as cases, stride_relay as relay, stride_stream as stream
from sim.drive_margin import DriveMargin
from tools import landing_trial as t

SEEDS = {"clock-a": 159243401, "clock-b": 329870221}
SUITES = ("fault", "fresh", *SEEDS)
require = t.require


def timing(first, request, applied):
    """Classify the first event relative to the request and actual receipt."""
    for value in (first, request, applied):
        if value is not None and (
            type(value) not in (float, int)
            or not math.isfinite(value)
            or not 0 <= value <= 14000
        ):
            raise ValueError("invalid timestamp")
    if applied is not None and (request is None or applied < request):
        raise ValueError("impossible delivery")
    if first is None:
        return "clear"
    if request is None:
        return "no_request"
    if first < request:
        return "before_request"
    if applied is None:
        return "not_applied"
    return "in_transit" if first < applied else "at_or_after_effect"


def sample(label):
    if label == "fresh":
        return t.panel("fresh")
    if label == "fault":
        old = t.panel("fresh")
        jobs = []
        for i in (528, 531, 532):
            j = old[i]
            for drive in (
                DriveMargin(),
                DriveMargin(0.95, 1, 3300, 5400),
                DriveMargin(1, 0.94, 3300, 5400),
                DriveMargin(0.95, 0.94, 3300, 5400),
            ):
                jobs.append(replace(j, run=replace(j.run, drive=drive)))
        return jobs
    if label not in SEEDS:
        raise ValueError("unknown input set")
    seed = SEEDS[label]
    rng = np.random.default_rng(seed)
    jobs = []
    # Each cluster has two noisy observations of the same 3 x 2 physical grid.
    for i, delay in enumerate(rng.permutation([2, 3, 4, 5, 5, 6, 7, 8])):
        front = bool(i % 2)
        shift = rng.uniform(-0.60, 0.60, 3)
        if front:
            shift[0] = rng.uniform(0.40, 0.80)
        base = dict(
            cluster=i,
            delay_ms=int(delay),
            mu=round(float(rng.uniform(0.73, 0.89)), 6),
            delta_g=round(
                float(rng.uniform(32, 60) if front else rng.uniform(-48, 48)), 5
            ),
            trunk_shift_mm=shift.round(6).tolist(),
        )
        burst = dict(
            pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
            pulse_shift_ms=int(rng.integers(-100, 101)),
        )
        ch = stream.Channel(int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2)
        low = DriveMargin(0.95, 0.94, 3300, 5400) if front else DriveMargin(0.90)
        for rep in range(2):
            obs = dict(
                seed=seed + 2 * i + rep,
                noise_dps=round(float(rng.uniform(0.22, 0.52)), 6),
                rho=round(float(rng.uniform(0, 0.48)), 6),
                bias=rng.uniform(-0.4, 0.4, 3).round(6).tolist(),
                ramp=rng.uniform(-0.1, 0.1, 3).round(6).tolist(),
            )
            for terrain in cases.SURFACES:
                cfg = dict(base, terrain=terrain, **obs)
                if terrain == "pulse":
                    cfg.update(burst)
                for drive in (DriveMargin(), low):
                    run = cases.Run(label, len(jobs) + 1, cfg, drive)
                    jobs.append(
                        stream.Job(label, run, channel=ch, jitter=1 + i // 2 % 2)
                    )
    return jobs


def fixed(job):
    """Same direct arrival series and drive, no decision feedback. Not a policy pass."""
    zero = np.zeros((1400, 3))
    run = t.trial.engine.rollout(
        job.run,
        t.score.Fixed(t.pitch.full()),
        zero,
        zero,
        job.variant,
        arrivals=stream.delivery(job),
    )
    quality = t.score.motion(run, 12)
    dist = run.audit["landing_exact_mm"]
    slip = run.audit["slip_exact_mm"]
    errors = set(
        quality["duration_reasons"] + t.trial.routes.exact_errors(dist, slip, 12)
    )
    return dict(
        errors=sorted(errors),
        first_sat=run.extra()["first_sat_ms"],
        dist=dist,
        slip=slip,
        physical=quality,
        hardware_output=False,
    )


def arm(job, fit, kind):
    times, _ = relay.timeline(stream.delivery(job), kind)
    bank, kw = t.old.learn(fit)
    sig = stream.signals(job)
    policy = t.trim.M34(bank, sig.stats, **kw)
    return t.measure(job, times, kind, sig, policy)


def evaluate(item, *, fit):
    i, job, prior = item
    direct = arm(job, fit, "direct") if prior is None else prior
    anchored = arm(job, fit, "anchored") if job.jitter else None
    return dict(
        index=i,
        id=stream.identity(job),
        cluster=job.run.case["cluster"],
        job=asdict(job),
        direct=direct,
        anchored=anchored,
        fixed=fixed(job),
        hardware_output=False,
    )


def aggregate(rows):
    require(
        len(rows) > 0 and [r["index"] for r in rows] == list(range(1, len(rows) + 1)),
        "incomplete or duplicate rows",
    )
    pairs = [r for r in rows if r["anchored"] is not None]

    def count(block, k):
        return dict(Counter(r[k]["outcome"] for r in block))

    def events(block, k):
        return dict(
            Counter(
                timing(v["first_sat"], v["req"], v["applied"])
                for v in (r[k] for r in block)
                if v["first_sat"] is not None
            )
        )

    physics = {}
    for row in rows:
        how = row["direct"]["outcome"]
        c = physics.setdefault(how, Counter())
        c["violated" if row["fixed"]["errors"] else "clean"] += 1
    new = [
        r["index"]
        for r in pairs
        if r["direct"]["outcome"] != "failed" and r["anchored"]["outcome"] == "failed"
    ]
    return dict(
        n=len(rows),
        direct=count(rows, "direct"),
        direct_saturation=events(rows, "direct"),
        fixed_physics_only=physics,
        paired=len(pairs),
        paired_direct=count(pairs, "direct"),
        anchored=count(pairs, "anchored"),
        anchored_saturation=events(pairs, "anchored"),
        clock_transitions=dict(
            Counter(
                r["direct"]["outcome"] + "->" + r["anchored"]["outcome"] for r in pairs
            )
        ),
        new_failures=new,
        authorizes_motion=False,
        hardware_output=False,
        real_motion_data=False,
    )


def manifest(name, jobs, workers, prior):
    base = t.manifest(t.panel("fresh"), "fresh", workers, "direct", None)
    return dict(
        suite=name,
        expected=len(jobs),
        workers=workers,
        prior_sha=prior,
        inputs=t.baseline.reserve.signature(jobs),
        base=base,
        probe_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        hardware_output=False,
        authorizes_motion=False,
    )


def review(folder):
    header, rows = t.review.read_log(folder)
    name = header["suite"]
    jobs = sample(name)
    h = manifest(name, jobs, header["workers"], header["prior_sha"])
    require(
        header == h and (name == "fresh" or header["prior_sha"] is None),
        "protocol changed",
    )
    for job, r in zip(jobs, rows, strict=True):
        require(
            r["id"] == stream.identity(job)
            and r["job"] == asdict(job)
            and r["hardware_output"] is False
            and r["cluster"] == job.run.case["cluster"]
            and bool(job.jitter) == (r["anchored"] is not None),
            "wrong job",
        )
        for kind in ("direct", "anchored") if job.jitter else ("direct",):
            times, _ = relay.timeline(stream.delivery(job), kind)
            t.crosscheck(job, "m34", r[kind], times)
        f = r["fixed"]
        q = f["physical"]
        errors = sorted(
            set(
                t.score.reasons(q, 12)
                + t.trial.routes.exact_errors(f["dist"], f["slip"], 12)
            )
        )
        require(
            errors == f["errors"]
            and f["hardware_output"] is False
            and q["hardware_output"] is False
            and (f["first_sat"] is None) == (q["saturation_substeps"] == 0),
            "altered physics score",
        )
    return aggregate(rows)


def run(name, folder, fit, workers, prior=None):
    jobs = sample(name)
    saved = [None] * len(jobs)
    source = None
    require(
        type(workers) is int and 1 <= workers <= 6 and not folder.exists(),
        "use 1-6 workers and a new directory",
    )
    if prior is not None:
        require(
            name == "fresh"
            and t.inspect(prior) == json.loads((prior / "summary.json").read_bytes()),
            "unverified previous run",
        )
        head, records = t.review.read_log(prior)
        require(
            head["suite"] == "fresh" and head["clock"] == "direct",
            "mismatched previous run",
        )
        saved = [r["arms"]["m34"] for r in records]
        source = sha256((prior / "rows.jsonl").read_bytes()).hexdigest()
    start = time.monotonic()
    with t.protocol.Log(folder, manifest(name, jobs, workers, source)) as log:
        t.trial.engine.build()
        t.old.learn(fit)
        fn = partial(evaluate, fit=fit)
        items = zip(range(1, len(jobs) + 1), jobs, saved, strict=True)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for i, row in enumerate(pool.map(fn, items), 1):
                log.append(row)
                if i % 24 == 0 or i == len(jobs):
                    print(
                        f"{i}/{len(jobs)} in {time.monotonic() - start:.1f}s",
                        flush=True,
                    )
    result = review(folder)
    with (folder / "summary.json").open("x", encoding="ascii") as out:
        print(t.protocol.pack(result), file=out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="mode")
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--suite", required=True, choices=SUITES)
    for key in ("fit", "out"):
        run_cmd.add_argument("--" + key, required=True, type=Path)
    run_cmd.add_argument("--prior", type=Path)
    run_cmd.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    sub.add_parser("review").add_argument("folder", type=Path)
    a = parser.parse_args()
    if a.mode == "run":
        result = run(a.suite, a.out, a.fit, a.workers, a.prior)
    else:
        result = review(a.folder)
        require(
            result == json.loads((a.folder / "summary.json").read_bytes()),
            "wrong summary",
        )
    print(t.protocol.pack(result))


if __name__ == "__main__":
    main()
