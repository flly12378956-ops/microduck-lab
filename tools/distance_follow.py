"""Check an optional right-leg pulse after a mild left balance trim.

This is an offline experiment. There is one causal gyro controller for all
drive levels. Commands are never sent to hardware.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from functools import partial
import multiprocessing as mp
from pathlib import Path

import numpy as np

from tools import distance_taper as taper

selector, base, t, gyro = taper.selector, taper.base, taper.t, taper.gyro
PREVIOUS = "c709c0386bbc2b6ef879e3ce2f4fb9251cdc3ddf31ea4285e929596f4f4b5497"
EXTRA = ("follow16", "follow16low")
SEED = 1066187157
FAMILIES = (*selector.FAMILIES, *taper.EXTRA, *EXTRA)


def panel(family):
    """Sixteen new backgrounds, with matched sensor noise and drive levels."""
    if family not in EXTRA:
        raise ValueError("unknown panel")
    rng = np.random.default_rng(SEED)
    drive = t.cases.DriveMargin(0.9 if family == EXTRA[1] else 1.0)
    for cluster in range(16):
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
                seed=SEED + 30000 + key,
                noise_dps=round(float(rng.uniform(0.22, 0.52)), 6),
                rho=round(float(rng.uniform(0.0, 0.48)), 6),
                bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
                ramp=rng.uniform(-0.10, 0.10, 3).round(5).tolist(),
            )
            for j, terrain in enumerate(t.cases.SURFACES):
                extra = pulse if terrain == "pulse" else {}
                case = dict(noisy, terrain=terrain, **extra)
                yield t.stream.Job(
                    family,
                    t.cases.Run(family, 3 * key + j + 1, case, drive),
                    channel=channel,
                    jitter=2,
                )


def jobs(family):
    return list(panel(family)) if family in EXTRA else taper.jobs(family)


def from_prior(folder, weights):
    header, rows = t.stride_review.read_log(folder)
    family = header["family"]
    archived = header["archived"]
    now = taper.manifest(family, header["workers"], archived)
    before = deepcopy(now)
    before["sources"][selector.SOURCE] = PREVIOUS
    t.require(header == before or header == now, "unrecognized source")
    for job, row in zip(jobs(family), rows, strict=True):
        taper.check(row, job, weights, archived)
    return family, rows, archived


def manifest(family, workers, archived, inner_reused):
    if type(archived) is not bool or type(inner_reused) is not bool:
        raise ValueError("invalid experiment flags")
    if (archived and family in EXTRA) or (not archived and not inner_reused):
        raise ValueError("incompatible input source")
    info = taper.manifest("demo", workers, False)
    name = "tools/distance_follow.py"
    info["sources"][name] = selector.file_sha(t.protocol.ROOT / name)
    work = jobs(family)
    info.update(
        protocol="continuous-r2-right-after-mild-left-v1",
        family=family,
        expected=len(work),
        archived=archived,
        inner_reused=inner_reused,
        minimum_balance_score=gyro.CONFLICT[0],
        comparison_sha=PREVIOUS,
        input_sha=selector.input_id(work),
        seed=SEED if family in EXTRA else None,
    )
    return info


def plan(row):
    """After simulation, reconstruct the only branch that could have changed."""
    trace = deepcopy(row["events"])
    if [event["command"] for event in trace] != ["launch", "balance_left", None]:
        return trace, None
    if trace[1]["score"] < gyro.CONFLICT[0]:
        return trace, None
    observed = row["original"]["arms"]["response"]
    actions = observed["metrics"]["actions"]
    t.require(
        len(actions) == 38 and actions[-1]["tick"] == 5604 and not row["changed"],
        "missing heading prefix",
    )
    reference = t.d.reference(base.f.STEPS, base.D1)
    for event in trace[:-1]:
        gyro.apply(reference, event["command"])
    for action in actions:
        t.d.adjust(reference, action["tick"], action["gain"])
    t.require(t.training.digest(reference) == observed["commands_sha"], "altered prior")
    trace[-1]["command"] = "taper"
    gyro.commit(trace[-1], reference)
    return trace, reference


def execute(job, model, weights):
    live = gyro.Response(weights, taper=True, follow=True)
    noise = t.d.errors(job, base.f.STEPS)
    motion = t.d.simulate(
        job,
        base.f.STEPS,
        controller=t.h.Heading(base.f.STEPS, model),
        noise=noise,
        profile=base.D1,
        transport=base.f.phase.Transport("anchored", base.delays(job)),
        response=live,
        track_contacts=True,
    )
    return live.decisions, base.record(motion, noise)


def compare(task, model, weights, inner_reused):
    job, source = task
    archived = source is not None
    if not archived:
        original = base.compare(job, model, weights)
        # Reuse this same pair for an unchanged taper control. If the first
        # taper rule fires, compare() runs that control separately from zero.
        source = taper.compare((job, original), model, weights)
    events, table = plan(source)
    changed = table is not None
    integrate = not archived or changed
    result = None
    if integrate:
        live, actual = execute(job, model, weights)
        t.require(
            selector.digest(live) == selector.digest(events), "wrong gyro control"
        )
        if changed:
            result = actual
        else:
            before = source["changed"] or source["original"]["arms"]["response"]
            t.require(selector.digest(actual) == selector.digest(before), "new outcome")
    row = dict(previous=source, rerun=integrate, events=events, changed=result)
    check(row, job, weights, archived, inner_reused)
    return row


def check(row, job, weights, archived, inner_reused):
    previous = row["previous"]
    old = taper.check(previous, job, weights, inner_reused)
    events, table = plan(previous)
    new = row["changed"]
    t.require(
        selector.digest(events) == selector.digest(row["events"])
        and (table is None) == (new is None)
        and row["rerun"] is (not archived or new is not None),
        "wrong terminal decision",
    )
    if new is None:
        return old
    base.check_support(new)
    detail = new["metrics"]
    count = detail["samples"]
    received = new["received_count"]
    expected = max(0, 2 * count - 2)
    t.require(
        type(received) is int
        and (received == expected or (
            detail["stop_s"] is not None and received == expected - 1
        ))
        and len(bytes.fromhex(new["received_sha"])) == 32
        and t.training.digest(table[:count]) == new["commands_sha"]
        and t.d.within_limits(table[:count]) is detail["limits"]
        and selector.digest(detail["actions"])
        == selector.digest(old["metrics"]["actions"]),
        "inconsistent terminal motion",
    )
    heading = t.d.reference(base.f.STEPS, base.D1)
    for event in detail["actions"]:
        t.d.adjust(heading, event["tick"], event["gain"])
    witness = dict(
        new,
        id=previous["original"]["id"],
        job=asdict(job),
        commands_sha=t.training.digest(heading[:count]),
    )
    t.check(witness, job, base.f.STEPS, base.D1)
    return new


def review(folder, weights):
    head, rows = t.stride_review.read_log(folder)
    f, archived, reused = head["family"], head["archived"], head["inner_reused"]
    t.require(head == manifest(f, head["workers"], archived, reused), "wrong manifest")
    results = {arm: [] for arm in ("anchored", "response", "taper", "follow")}
    gains, losses, changes, errors = [], [], [], []
    for i, (job, row) in enumerate(zip(jobs(f), rows, strict=True), 1):
        current = check(row, job, weights, archived, reused)
        previous = row["previous"]
        controls = previous["original"]["arms"]
        old = previous["changed"] or controls["response"]
        for key, record in dict(controls, taper=old, follow=current).items():
            results[key].append(record)
            issues = record["metrics"]["errors"]
            if issues:
                errors.append(dict(
                    row=i, policy=key, first=record["first"], errors=issues
                ))
        if row["changed"]:
            changes.append(i)
        passed = not current["metrics"]["errors"]
        if passed != (not old["metrics"]["errors"]):
            (gains if passed else losses).append(i)
    return dict(
        family=f,
        count=len(rows),
        archived=archived,
        integrated=sum(row["rerun"] for row in rows),
        changes=changes,
        gains=gains,
        losses=losses,
        failures=errors,
        summary={name: t.summary(records) for name, records in results.items()},
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--family", choices=FAMILIES)
    group.add_argument("--prior", type=Path)
    group.add_argument("--review", type=Path)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cycles", type=Path)
    p.add_argument("--workers", type=int, choices=(1, 2, 3))
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a new output destination")
    weights = gyro.estimates(a.fit)
    if a.review:
        if a.workers or a.cycles:
            p.error("no cycles or workers needed for review")
        report = review(a.review, weights)
        with a.out.open("x", encoding="ascii") as dst:
            print(t.protocol.pack(report), file=dst)
    else:
        if not a.cycles:
            p.error("need a D1 calibration")
        model = t.training.load(a.cycles, profile=base.D1)
        workers = a.workers or 2
        if a.prior:
            family, records, reused = from_prior(a.prior, weights)
        else:
            family, reused = a.family, True
            records = [None] * len(jobs(family))
        head = manifest(family, workers, a.prior is not None, reused)
        work = list(zip(jobs(family), records, strict=True))
        t.d.engine.build()
        with (
            t.protocol.Log(a.out, head) as log,
            ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool,
        ):
            proc = partial(compare, model=model, weights=weights, inner_reused=reused)
            for i, row in enumerate(pool.map(proc, work), 1):
                log.append(row)
                if i % 12 == 0 or i == len(work):
                    print(f"{i}/{len(work)}", flush=True)
        report = review(a.out, weights)
    print(
        report["family"],
        {key: values["physical"] for key, values in report["summary"].items()},
        report["gains"],
        report["losses"],
    )


if __name__ == "__main__":
    main()
