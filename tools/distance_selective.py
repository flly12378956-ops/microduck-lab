"""One causal terminal veto on the 84-step D1 gyro experiment, offline only.

Use --prior to audit unchanged rows and re-integrate every affected input
from the frozen response experiment. Use --family to re-integrate all arms.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path

import numpy as np

from tools import distance_response as base

t = base.t
gyro = base.response
SOURCE = "sim/stride_response.py"
PREVIOUS = "a3200b68a2e5c903ecfa6415a3797620ab76ad2998d042744de13d62375d080e"
EXTRA = ("pairs36", "pairs36low")
FAMILIES = (*base.FAMILIES, *EXTRA)
SEED = 781649843
COUNTS = 36


def panel(family):
    """Same physical backgrounds and sensors at both drive levels."""
    if family not in EXTRA:
        raise ValueError("unknown paired panel")
    rng = np.random.default_rng(SEED)
    scale = t.cases.DriveMargin(0.9 if family == EXTRA[1] else 1.0)
    for i in range(COUNTS):
        shared = dict(
            cluster=i,
            delay_ms=int(rng.integers(2, 7)),
            delta_g=round(float(rng.uniform(-60, 60)), 5),
            trunk_shift_mm=rng.uniform(-0.8, 0.8, 3).round(5).tolist(),
            mu=round(float(rng.uniform(0.73, 0.89)), 6),
        )
        channel = t.stream.Channel(int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2)
        pulse = dict(
            pulse_shift_ms=int(rng.integers(-100, 101)),
            pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
        )
        for rep in range(2):
            key = 2 * i + rep
            noisy = dict(
                shared,
                seed=SEED + 10000 + key,
                bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
                rho=round(float(rng.uniform(0.0, 0.48)), 6),
                noise_dps=round(float(rng.uniform(0.22, 0.52)), 6),
                ramp=rng.uniform(-0.10, 0.10, 3).round(5).tolist(),
            )
            for j, terrain in enumerate(t.cases.SURFACES):
                c = dict(noisy, terrain=terrain, **(pulse if terrain == "pulse" else {}))
                yield t.stream.Job(
                    family,
                    t.cases.Run(family, 3 * key + j + 1, c, scale),
                    channel=channel,
                    jitter=2,
                )


def jobs(family):
    if family in EXTRA:
        return list(panel(family))
    return base.jobs(family)


def file_sha(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def digest(value):
    return sha256(t.protocol.pack(value).encode("ascii")).hexdigest()


def input_id(items):
    return digest([
        (t.stream.identity(j), base.f.phase.digest(base.delays(j))) for j in items
    ])


def manifest(family, workers, archived):
    items = jobs(family)
    if archived and family in EXTRA:
        raise ValueError("new panels require physical integration")
    if type(archived) is not bool:
        raise ValueError("invalid comparison type")
    source = base.manifest("demo", workers)
    name = "tools/distance_selective.py"
    source["sources"][name] = file_sha(t.protocol.ROOT / name)
    return dict(
        protocol="continuous-r2-selective-v1",
        family=family,
        workers=workers,
        archived=archived,
        expected=len(items),
        steps=base.f.STEPS,
        targets=base.f.COUNT,
        simulation=source["env"],
        calibration=source["calibration"],
        gyro_fit=gyro.MODEL,
        settings=list(gyro.CONFLICT),
        previous_hash=PREVIOUS,
        input_sha=input_id(items),
        sources=source["sources"],
        seed=SEED if family in EXTRA else None,
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
    )


def prior(folder, weights):
    header, rows = t.stride_review.read_log(folder)
    family = header["family"]
    expected = base.manifest(family, header["workers"])
    old = deepcopy(expected)
    old["sources"][SOURCE] = PREVIOUS
    t.require(header == expected or header == old, "unrecognized response version")
    for item, job in zip(rows, base.jobs(family), strict=True):
        base.check_response(item, job, weights)
    return family, rows


def projection(original):
    """Only the command and its timing fields may change on the last event."""
    revised = deepcopy(original["changes"])
    keep = False
    if len(revised) == len(gyro.MOVES):
        end = revised[-1]
        keep = gyro.keep_terminal(end["command"], end["score"], revised[:-1])
        if keep:
            end.update(command=None, first_target=None, margin_ms=None)
    return keep, revised


def execute(job, model, weights):
    """Commit decisions in the normal sensor callback, with no archived inputs."""
    noise = t.d.errors(job, base.f.STEPS)
    receiver = gyro.Response(weights, selective=True)
    motion = t.d.simulate(
        job,
        base.f.STEPS,
        controller=t.h.Heading(base.f.STEPS, model),
        noise=noise,
        profile=base.D1,
        transport=base.f.phase.Transport("anchored", base.delays(job)),
        response=receiver,
        track_contacts=True,
    )
    return receiver.decisions, base.record(motion, noise)


def compare(pair, model, weights):
    job, saved = pair
    original = base.compare(job, model, weights) if saved is None else saved
    keep, decisions = projection(original)
    selected = "anchored" if keep else "response"
    expected = original["arms"][selected]
    # A changed result has no earlier correction. Reproduce the entire
    # anchored trajectory using the live gyro veto, including every action.
    tested = saved is None or keep
    if tested:
        trace, record = execute(job, model, weights)
        t.require(digest(trace) == digest(decisions), "live veto mismatch")
        t.require(digest(record) == digest(expected), "physical mismatch")
    return dict(
        original=original,
        kept_reference=keep,
        observed_sha=digest(decisions),
        result_sha=digest(expected),
        integrated=tested,
    )


def check(row, job, weights, archived):
    original = row["original"]
    base.check_response(original, job, weights)
    keep, changes = projection(original)
    name = "anchored" if keep else "response"
    result = original["arms"][name]
    t.require(
        row["kept_reference"] is keep
        and row["integrated"] is (not archived or keep)
        and row["observed_sha"] == digest(changes)
        and row["result_sha"] == digest(result),
        "incorrect selective result",
    )
    return result


def review(folder, weights):
    header, rows = t.stride_review.read_log(folder)
    family, archived = header["family"], header["archived"]
    t.require(header == manifest(family, header["workers"], archived), "different run")
    accepted = Counter()
    extra = []
    failures = []
    changes = []
    transfers = {"recovered": [], "lost": []}
    for index, (row, job) in enumerate(zip(rows, jobs(family), strict=True), 1):
        current = check(row, job, weights, archived)
        old = row["original"]
        a, b = (old["arms"][k] for k in base.MODES)
        for name, item in zip(("anchored", "response", "selective"), (a, b, current)):
            if not item["metrics"]["errors"]:
                accepted[name] += 1
            else:
                failures.append(dict(
                    row=index,
                    arm=name,
                    errors=item["metrics"]["errors"],
                    first=item["first"],
                ))
        extra.append(current)
        before = not b["metrics"]["errors"]
        after = not current["metrics"]["errors"]
        if before != after:
            transfers["recovered" if after else "lost"].append(index)
        if row["kept_reference"]:
            changes.append(dict(
                row=index,
                scores=[v["score"] for v in old["changes"]],
                before=before,
                after=after,
            ))
    return dict(
        family=family,
        archived=archived,
        expected=len(rows),
        integrated=sum(int(x["integrated"]) for x in rows),
        accepted={k: accepted[k] for k in ("anchored", "response", "selective")},
        transitions=transfers,
        kept=changes,
        summary=t.summary(extra),
        failures=failures,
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
    p.add_argument("--cycles", type=Path)
    p.add_argument("--workers", type=int, choices=(1, 2, 3))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("use a new output path")
    weights = gyro.estimates(a.fit)
    if a.review:
        if a.workers or a.cycles:
            p.error("--review takes only --fit and --out")
        result = review(a.review, weights)
        with a.out.open("x", encoding="ascii") as dst:
            print(t.protocol.pack(result), file=dst)
    else:
        if not a.cycles:
            p.error("a D1 calibration is required")
        workers = a.workers or 2
        model = t.training.load(a.cycles, profile=base.D1)
        family = a.family
        if a.prior:
            family, archived = prior(a.prior, weights)
        else:
            archived = [None] * len(jobs(family))
        work = list(zip(jobs(family), archived, strict=True))
        stamp = manifest(family, workers, a.prior is not None)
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
        result = review(a.out, weights)
    print(
        result["family"],
        result["accepted"],
        "kept original",
        len(result["kept"]),
        result["transitions"],
    )


if __name__ == "__main__":
    main()
