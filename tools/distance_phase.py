"""D1 clock comparison on known development inputs and one fixed extension."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path

import numpy as np

from sim import stride_phase as phase, stride_playout as clock
from tools import distance_trial as t

STEPS = 84
MODE = "corrected"
COUNT = t.d.length(STEPS)
EXTRA = "clock18"
FAMILIES = ("demo", "local", "range", "power", EXTRA)
DESIGN_SEED = 734028511
WIRE_SEED = 731282049
WAVES = ("cycle", "burst", "uniform")


def extension():
    """18 new physical backgrounds, each with two gyro draws and three surfaces."""
    rng = np.random.default_rng(DESIGN_SEED)
    for i in range(18):
        channel = t.stream.Channel(
            int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2
        )
        common = dict(
            cluster=i,
            delay_ms=2 + 2 * ((i // 3) % 3),
            delta_g=round(float(rng.uniform(-60, 60)), 5),
            trunk_shift_mm=rng.uniform(-0.8, 0.8, 3).round(5).tolist(),
            mu=round(float(rng.uniform(0.73, 0.89)), 6),
        )
        pulse = dict(
            pulse_shift_ms=int(rng.integers(-100, 101)),
            pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
        )
        for rep in range(2):
            k = 2 * i + rep
            c = dict(
                common,
                seed=DESIGN_SEED + 10000 + k,
                noise_dps=round(float(rng.uniform(0.22, 0.52)), 6),
                bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
                rho=round(float(rng.uniform(0, 0.48)), 6),
                ramp=rng.uniform(-0.10, 0.10, 3).round(5).tolist(),
            )
            for j, terrain in enumerate(t.cases.SURFACES):
                case = dict(c, terrain=terrain, **(pulse if terrain == "pulse" else {}))
                yield t.stream.Job(
                    EXTRA,
                    t.cases.Run(EXTRA, 3 * k + j + 1, case),
                    channel=channel,
                    jitter=2,
                    condition=WAVES[i % 3],
                )


def jobs(family):
    if family not in FAMILIES:
        raise ValueError("unknown development family")
    return list(extension()) if family == EXTRA else t.jobs(family)


def delays(job):
    """Environment-side synthesis only. All three arms get the same packet lags."""
    k = np.arange(COUNT)
    if job.family != EXTRA:
        order = t.d.schedule(job, COUNT)
        stamps = np.searchsorted(order, k + 1, side="left") // 2
        values = tuple(map(int, stamps - 10 * k))
        test, _ = phase.Transport("direct", values).compile(COUNT)
        t.require(np.array_equal(test, order), "inexact reference transport")
        return values

    c = job.run.case
    rng = np.random.default_rng(WIRE_SEED + c["cluster"])
    if job.condition == "cycle":
        pattern = np.array([0, 1, -1, 0, 0, 1, 0, -1, -1, 0, 1])
        shift = int(rng.integers(0, 11))
        change = 2 * pattern[(k // 9 + k // 37 + shift) % 11]
    elif job.condition == "burst":
        change = np.zeros(COUNT, dtype=np.int64)
        for second in range(0, COUNT, 100):
            i = second + int(rng.integers(0, 95))
            first = int(rng.choice((-2, 2)))
            change[i : i + 3] = first
            change[i + 3 : i + 6] = -first
    elif job.condition == "uniform":
        change = rng.integers(-2, 3, COUNT)
    else:
        raise ValueError("unknown clock waveform")
    return tuple(map(int, change + c["delay_ms"]))


def manifest(family, workers):
    if type(workers) is not int or workers not in (1, 2, 3):
        raise ValueError("invalid worker count")
    tests = jobs(family)
    sources = t.training.sources()
    for path in (
        "sim/stride_playout.py",
        "sim/stride_phase.py",
        "tools/distance_trial.py",
        "tools/distance_phase.py",
    ):
        raw = (t.protocol.ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        sources[path] = sha256(raw).hexdigest()
    keys = [[t.stream.identity(j), phase.digest(delays(j))] for j in tests]
    return dict(
        protocol="continuous-r2-phase-v1",
        family=family,
        workers=workers,
        mode=MODE,
        steps=STEPS,
        expected=len(tests),
        arms=list(phase.MODES),
        first=phase.FIRST,
        half_steps=list(phase.HALF_STEPS),
        lead_ms=clock.LEAD,
        env=t.training.environment(),
        sources=sources,
        input_sha=sha256(t.protocol.pack(keys).encode()).hexdigest(),
        extra_seeds=[DESIGN_SEED, WIRE_SEED] if family == EXTRA else None,
        calibration=t.training.FITS[MODE],
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
    )


def integrate(job, model, noise, transport):
    run = t.d.simulate(
        job,
        STEPS,
        controller=t.h.Heading(STEPS, model),
        noise=noise,
        profile=MODE,
        transport=transport,
    )
    return dict(
        metrics=t.d.summarize(run, STEPS),
        commands_sha=t.training.digest(run.commands),
        qpos_sha=t.training.digest(run.history[:, :17]),
        gyro_sha=t.training.digest(run.gyro),
    )


def compare(job, model):
    trace = delays(job)
    noise = t.d.errors(job, STEPS)
    results = {}
    prior = []
    for name in phase.MODES:
        transport = phase.Transport(name, trace)
        order, info = transport.compile(COUNT)
        # Reuse only identical applied indices within one job. The controller,
        # noise, initial state and all physical parameters are then identical.
        for source, indices in prior:
            if np.array_equal(order, indices):
                detail = results[source]["detail"]
                break
        else:
            source = name
            detail = integrate(job, model, noise, transport)
            prior.append((name, order))
        results[name] = dict(timing=info, physical_source=source, detail=detail)
    return dict(job=asdict(job), id=t.stream.identity(job), arms=results)


def check(row, job):
    t.require(set(row["arms"]) == set(phase.MODES), "missing comparison")
    trace = delays(job)
    previous = []
    for name in phase.MODES:
        arm = row["arms"][name]
        detail = arm["detail"]
        t.check(dict(detail, id=row["id"], job=row["job"]), job, STEPS, MODE)
        indices, info = phase.Transport(name, trace).compile(COUNT)
        t.require(
            t.protocol.pack(info) == t.protocol.pack(arm["timing"]),
            "incorrect playout audit",
        )
        for key, old in previous:
            if np.array_equal(old, indices):
                t.require(
                    arm["physical_source"] == key
                    and t.protocol.pack(detail)
                    == t.protocol.pack(row["arms"][key]["detail"]),
                    "nonidentical result for repeated schedule",
                )
                break
        else:
            t.require(arm["physical_source"] == name, "undue reuse")
            previous.append((name, indices))
        if name != "direct":
            clock.command_margin(STEPS, MODE, detail["metrics"]["actions"])


def transition(rows, a, b):
    changes = dict(both=[], recovered=[], lost=[], neither=[])
    for i, row in enumerate(rows, 1):
        x, y = (
            not row["arms"][k]["detail"]["metrics"]["errors"] for k in (a, b)
        )
        key = ("both" if x else "recovered") if y else ("lost" if x else "neither")
        changes[key].append(i)
    return changes


def review(path):
    h, rows = t.stride_review.read_log(path)
    t.require(h == manifest(h["family"], h["workers"]), "incompatible manifest")
    for row, j in zip(rows, jobs(h["family"]), strict=True):
        check(row, j)
    results = {}
    for name in phase.MODES:
        records = [v["arms"][name]["detail"] for v in rows]
        timing = [v["arms"][name]["timing"] for v in rows]
        results[name] = dict(
            summary=t.summary(records),
            physical_runs=sum(v["arms"][name]["physical_source"] == name for v in rows),
            maximum_pending=max(x["peak_pending"] for x in timing),
            interval_ms=[
                min(x["period_ms"][0] for x in timing),
                max(x["period_ms"][1] for x in timing),
            ],
            by_surface={
                surface: t.summary(
                    [
                        v["arms"][name]["detail"]
                        for v in rows
                        if v["job"]["run"]["case"]["terrain"] == surface
                    ]
                )
                for surface in t.cases.SURFACES
            },
            failures=[
                dict(row=i, errors=v["metrics"]["errors"])
                for i, v in enumerate(records, 1)
                if v["metrics"]["errors"]
            ],
        )
        if h["family"] == EXTRA:
            results[name]["by_wave"] = {
                w: t.summary(
                    [
                        v["arms"][name]["detail"]
                        for v in rows
                        if v["job"]["condition"] == w
                    ]
                )
                for w in WAVES
            }
    return dict(
        family=h["family"],
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
        results=results,
        direct_to_clock=transition(rows, "direct", "anchored"),
        direct_to_phase=transition(rows, "direct", "shaped"),
        clock_to_phase=transition(rows, "anchored", "shaped"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--family", choices=FAMILIES)
    p.add_argument("--workers", type=int, choices=(1, 2, 3))
    p.add_argument("--cycles", type=Path)
    p.add_argument("--review", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.review:
        if a.family or a.workers or a.cycles:
            p.error("review takes only --review and --out")
        report = review(a.review)
        with a.out.open("x", encoding="ascii") as dest:
            dest.write(t.protocol.pack(report) + "\n")
    else:
        if a.cycles is None or a.family is None:
            p.error("need --cycles and --family")
        workers = a.workers or 2
        model = t.training.load(a.cycles, profile=MODE)
        tasks = jobs(a.family)
        t.d.engine.build()
        with (
            t.protocol.Log(a.out, manifest(a.family, workers)) as log,
            ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool,
        ):
            for i, item in enumerate(pool.map(partial(compare, model=model), tasks), 1):
                log.append(item)
                if i % 12 == 0 or i == len(tasks):
                    print(f"{i}/{len(tasks)}", flush=True)
        report = review(a.out)
    print(
        {k: v["summary"]["physical"] for k, v in report["results"].items()},
        {k: len(v) for k, v in report["clock_to_phase"].items()},
    )


if __name__ == "__main__":
    main()
