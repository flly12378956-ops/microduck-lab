"""Optional smaller right-foot correction for an uncertain terminal decision.

All decisions are made before transmission from the 200 Hz gyro callback.
The archived path checks existing controls and reruns every changed case.
A new panel integrates the physical experiment for every input.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from functools import partial
import multiprocessing as mp
from pathlib import Path

import numpy as np

from tools import distance_selective as selector

base, gyro, t = selector.base, selector.gyro, selector.t
PRIOR = "5abc8ea128212b3352621c5daef67dcb435ab2f48c826f39912da842e68e0a3d"
EXTRA = ("turn20", "turn20low")
SEED = 1680086751


def panel(family):
    """Twenty new backgrounds, with matched sensor noise and drive levels."""
    if family not in EXTRA:
        raise ValueError("unknown panel")
    rng = np.random.default_rng(SEED)
    drive = t.cases.DriveMargin(0.9 if family == EXTRA[1] else 1.0)
    for cluster in range(20):
        shift = rng.uniform(-0.8, 0.8, 3).round(5).tolist()
        c = dict(
            cluster=cluster,
            delta_g=round(float(rng.uniform(-60, 60)), 5),
            trunk_shift_mm=shift,
            delay_ms=int(rng.integers(2, 7)),
            mu=round(float(rng.uniform(0.73, 0.89)), 6),
        )
        pulse = dict(
            pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
            pulse_shift_ms=int(rng.integers(-100, 101)),
        )
        channel = t.stream.Channel(int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2)
        for rep in range(2):
            key = 2 * cluster + rep
            noisy = dict(
                c,
                seed=SEED + 20000 + key,
                noise_dps=round(float(rng.uniform(0.22, 0.52)), 6),
                rho=round(float(rng.uniform(0.0, 0.48)), 6),
                bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
                ramp=rng.uniform(-0.10, 0.10, 3).round(5).tolist(),
            )
            for j, terrain in enumerate(t.cases.SURFACES):
                case = dict(noisy, terrain=terrain, **(pulse if terrain == "pulse" else {}))
                yield t.stream.Job(
                    family,
                    t.cases.Run(family, 3 * key + j + 1, case, drive),
                    channel=channel,
                    jitter=2,
                )


def jobs(family):
    return list(panel(family)) if family in EXTRA else selector.jobs(family)


def prior(folder, weights):
    header, rows = t.stride_review.read_log(folder)
    f = header["family"]
    old = selector.manifest(f, header["workers"], header["archived"])
    before = deepcopy(old)
    before["sources"][selector.SOURCE] = PRIOR
    t.require(header == old or header == before, "different prior")
    for row, job in zip(rows, selector.jobs(f), strict=True):
        selector.check(row, job, weights, header["archived"])
    return f, [z["original"] for z in rows]


def manifest(family, workers, archived):
    if type(archived) is not bool or (archived and family in EXTRA):
        raise ValueError("expected a new integrated experiment")
    info = selector.manifest("demo", workers, archived)
    rows = jobs(family)
    source = "tools/distance_taper.py"
    info["sources"][source] = selector.file_sha(t.protocol.ROOT / source)
    info.update(
        family=family,
        expected=len(rows),
        protocol="continuous-r2-terminal-taper-v1",
        reference=PRIOR,
        taper=[list(p) for p in gyro.TAPER],
        seed=SEED if family in EXTRA else None,
        input_sha=selector.input_id(rows),
    )
    return info


def execute(job, model, weights):
    policy = gyro.Response(weights, taper=True)
    noise = t.d.errors(job, base.f.STEPS)
    run = t.d.simulate(
        job,
        base.f.STEPS,
        profile=base.D1,
        noise=noise,
        controller=t.h.Heading(base.f.STEPS, model),
        response=policy,
        track_contacts=True,
        transport=base.f.phase.Transport("anchored", base.delays(job)),
    )
    return policy.decisions, base.record(run, noise)


def revised(original):
    active, trace = selector.projection(original)
    if not active:
        return False, trace, None
    # The conflict branch has no earlier reference edits. All 38 feedback
    # updates have been determined before the first affected target.
    previous = original["arms"]["anchored"]
    plan = t.d.reference(base.f.STEPS, base.D1)
    for a in previous["metrics"]["actions"]:
        t.d.adjust(plan, a["tick"], a["gain"])
    t.require(t.training.digest(plan) == previous["commands_sha"], "wrong base plan")
    trace[-1]["command"] = "taper"
    gyro.commit(trace[-1], plan)
    return True, trace, plan


def compare(pair, model, weights):
    job, archived = pair
    original = base.compare(job, model, weights) if archived is None else archived
    active, expected, _ = revised(original)
    integrated = archived is None or active
    result = None
    if integrated:
        events, actual = execute(job, model, weights)
        t.require(selector.digest(events) == selector.digest(expected), "decision replay")
        if active:
            result = actual
        else:
            t.require(
                selector.digest(actual) == selector.digest(original["arms"]["response"]),
                "unrelated movement changed",
            )
    entry = dict(
        original=original,
        rerun=integrated,
        events=expected,
        changed=result,
    )
    check(entry, job, weights, archived is not None)
    return entry


def check(entry, job, weights, archived):
    original = entry["original"]
    base.check_response(original, job, weights)
    active, expected, commands = revised(original)
    updated = entry["changed"]
    t.require(
        entry["rerun"] is (not archived or active)
        and selector.digest(expected) == selector.digest(entry["events"])
        and active == (updated is not None),
        "inconsistent terminal correction",
    )
    if not active:
        return original["arms"]["response"]
    prior = original["arms"]["anchored"]
    details = updated["metrics"]
    count = details["samples"]
    base.check_support(updated)
    arrived = updated["received_count"]
    expected_count = max(0, 2 * count - 2)
    t.require(
        updated["commands_sha"] == t.training.digest(commands[:count])
        and t.d.within_limits(commands[:count]) is details["limits"]
        and selector.digest(details["actions"])
        == selector.digest(prior["metrics"]["actions"])
        and type(arrived) is int
        and (
            arrived == expected_count
            or (details["stop_s"] is not None and arrived == expected_count - 1)
        )
        and len(bytes.fromhex(updated["received_sha"])) == 32,
        "terminal movement not reproducible",
    )
    # Audit the unchanged profile and heading trace separately, as in the
    # base experiment. The combined command digest was checked above.
    prefix = t.d.reference(base.f.STEPS, base.D1)
    for a in details["actions"]:
        t.d.adjust(prefix, a["tick"], a["gain"])
    matched = dict(
        updated,
        id=original["id"],
        job=asdict(job),
        commands_sha=t.training.digest(prefix[:count]),
    )
    t.check(matched, job, base.f.STEPS, base.D1)
    return updated


def review(folder, weights):
    head, rows = t.stride_review.read_log(folder)
    family = head["family"]
    archived = head["archived"]
    t.require(head == manifest(family, head["workers"], archived), "wrong source")
    accepted = Counter()
    updated = []
    changes = []
    failures = []
    for i, (entry, job) in enumerate(zip(rows, jobs(family), strict=True), 1):
        output = check(entry, job, weights, archived)
        updated.append(output)
        orig = entry["original"]["arms"]
        used = entry["changed"] is not None
        no_edit = orig["anchored" if used else "response"]
        results = dict(orig, selective=no_edit, taper=output)
        for name, item in results.items():
            if not item["metrics"]["errors"]:
                accepted[name] += 1
            else:
                failures.append(dict(
                    row=i, arm=name, errors=item["metrics"]["errors"], first=item["first"]
                ))
        if used:
            changes.append(dict(
                row=i, scores=[v["score"] for v in entry["events"]],
                passed={name: not v["metrics"]["errors"] for name, v in results.items()},
            ))
    return dict(
        family=family,
        archived=archived,
        n=len(rows),
        integrated=sum(x["rerun"] for x in rows),
        passed={k: accepted[k] for k in (*base.MODES, "selective", "taper")},
        summary=t.summary(updated),
        changes=changes,
        failures=failures,
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    once = parser.add_mutually_exclusive_group(required=True)
    once.add_argument("--family", choices=(*selector.FAMILIES, *EXTRA))
    once.add_argument("--prior", type=Path)
    once.add_argument("--review", type=Path)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycles", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3))
    a = parser.parse_args()
    if a.out.exists():
        parser.error("choose a new destination")
    weights = gyro.estimates(a.fit)
    if a.review:
        if a.workers or a.cycles:
            parser.error("use --review with --fit and --out")
        report = review(a.review, weights)
        with a.out.open("x", encoding="ascii") as f:
            print(t.protocol.pack(report), file=f)
    else:
        if not a.cycles:
            parser.error("need a D1 calibration")
        workers = a.workers or 2
        model = t.training.load(a.cycles, profile=base.D1)
        if a.prior:
            family, controls = prior(a.prior, weights)
        else:
            family = a.family
            controls = [None] * len(jobs(family))
        stamp = manifest(family, workers, a.prior is not None)
        work = list(zip(jobs(family), controls, strict=True))
        t.d.engine.build()
        with (
            t.protocol.Log(a.out, stamp) as log,
            ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool,
        ):
            proc = partial(compare, model=model, weights=weights)
            for i, row in enumerate(pool.map(proc, work), 1):
                log.append(row)
                if i % 12 == 0 or i == len(work):
                    print(f"{i}/{len(work)}", flush=True)
        report = review(a.out, weights)
    print(report["family"], report["passed"], "smaller pulse", len(report["changes"]))


if __name__ == "__main__":
    main()
