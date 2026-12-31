"""Offline continuous walking benchmark with paired inputs. No hardware interface."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from sim import stride_distance as d, stride_heading as h, stride_cycles as training
from sim import stride_stream as stream, stride_cases as cases
from tools import stride_trial as protocol, stride_review

MODES = ("raw", "trim", "integral", *d.PROFILES)
SEEDS = {"local": 561903401, "range": 720850291, "held": 991024271, "wide": 1163244313}
FAMILIES = ("demo", "dev", "power", *SEEDS)
require = stride_review.require


def random_jobs(family):
    seed = SEEDS[family]
    rng = np.random.default_rng(seed)
    broad = family in ("range", "wide")
    mass, shift = (60.0, 0.8) if broad else (48.0, 0.60)
    for i in range(27 if family in ("held", "wide") else 18):
        lag = i % 9
        channel = stream.Channel(
            int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2 if broad else 1
        )
        common = dict(
            cluster=i,
            delay_ms=lag,
            delta_g=round(float(rng.uniform(-mass, mass)), 5),
            trunk_shift_mm=rng.uniform(-shift, shift, 3).round(5).tolist(),
            mu=round(float(rng.uniform(0.73, 0.89)), 6) if broad else 0.8,
        )
        window = 100 if broad else 70
        pulse = dict(
            pulse_shift_ms=int(rng.integers(-window, window + 1)),
            pulse_mu=round(
                float(rng.uniform(*((0.555, 0.675) if broad else (0.58, 0.65)))), 6
            ),
        )
        for rep in range(2):
            k = 2 * i + rep
            c = dict(
                common,
                seed=seed + 10000 + k,
                noise_dps=round(float(rng.uniform(0.22, 0.52 if broad else 0.42)), 6),
                bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
                rho=round(float(rng.uniform(0, 0.48 if broad else 0.30)), 6),
                ramp=rng.uniform(-0.10, 0.10, 3).round(5).tolist(),
            )
            for j, t in enumerate(cases.SURFACES):
                case = dict(c, terrain=t, **(pulse if t == "pulse" else {}))
                yield stream.Job(
                    family,
                    cases.Run(family, 3 * k + j + 1, case),
                    channel=channel,
                    jitter=min(lag, 2) if broad else 0,
                )


def jobs(family):
    if family in SEEDS:
        return list(random_jobs(family))
    frames = list(stream.select("frames"))[:3]
    if family == "demo":
        return frames
    rails = list(stream.select("rails"))
    if family == "power":
        return rails
    if family != "dev":
        raise ValueError("unknown family")
    result = []
    for v in (-0.1, -0.045, 0.0, 0.045, 0.1):
        for job in [j for j in rails if j.condition == "scale-00"] + frames:
            case = dict(job.run.case, ramp=[v, -v, v])
            result.append(
                replace(
                    job,
                    family=family,
                    run=replace(job.run, case=case, row=len(result) + 1),
                )
            )
    return result


def manifest(family, steps, mode, workers):
    if mode not in MODES or type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("invalid experiment")
    sources = training.sources()
    sources["tools/distance_trial.py"] = sha256(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    inputs = [stream.identity(j) for j in jobs(family)]
    return dict(
        protocol="continuous-r2-v1",
        steps=steps,
        duration_ms=d.length(steps) * 10,
        mode=mode,
        workers=workers,
        expected=len(inputs),
        family=family,
        calibration=training.FITS.get(mode),
        input_sha=sha256(protocol.pack(inputs).encode()).hexdigest(),
        sources=sources,
        env=training.environment(),
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
    )


def process(job, steps, mode, model):
    if mode not in MODES or (model is not None) != (mode in d.PROFILES):
        raise ValueError("policy/calibration mismatch")
    if mode in ("raw", "trim"):
        trial = d.simulate(
            job, steps, gains=[2] * h.cycles(steps) if mode == "trim" else None
        )
    else:
        trial = d.simulate(
            job,
            steps,
            controller=h.Heading(steps, model),
            noise=d.errors(job, steps),
            profile=mode if mode in d.PROFILES else "corrected",
        )
    return dict(
        job=asdict(job),
        id=stream.identity(job),
        metrics=d.summarize(trial, steps),
        commands_sha=training.digest(trial.commands),
        qpos_sha=training.digest(trial.history[:, :17]),
        gyro_sha=training.digest(trial.gyro),
    )


def check(row, job, steps, mode):
    v = row["metrics"]
    require(
        row["id"] == stream.identity(job)
        and protocol.pack(row["job"]) == protocol.pack(asdict(job)),
        "input mismatch",
    )
    require(
        v["requested"] == steps
        and v["hardware_output"] is False
        and v["authorizes_motion"] is False
        and v["recovery"] is False
        and v["errors"] == d.reasons(v, steps),
        "invalid verdict or output",
    )
    count = v["samples"]
    require(
        type(count) is int
        and 0 < count <= d.length(steps)
        and (count == d.length(steps) or v["stop_s"] is not None),
        "incomplete replay",
    )
    if v["tail"]:
        t = v["tail"]
        quiet = (
            min(t["loads_N"]) > 1
            and t["xy_mm"] <= 1
            and t["speed_mm_s"] <= 5
            and t["tilt_deg"] <= 0.5
            and t["yaw_deg"] <= 0.5
        )
        require(t["quiet"] is quiet, "incorrect rest label")
    plan = d.reference(steps, mode if mode in d.PROFILES else "corrected")
    phases = [
        h.START + h.CYCLE * i
        for i in range(h.cycles(steps))
        if h.START + h.CYCLE * i < count
    ]
    records = v["actions"]
    require(
        len(records) == (len(phases) if mode in ("integral", *d.PROFILES) else 0),
        "action count",
    )
    err = 0.0
    for i, tick in enumerate(phases):
        if mode == "raw":
            continue
        gain = 2
        if records:
            a = records[i]
            require(
                a["tick"] == tick
                and len(a["bias"]) == 3
                and np.isfinite(a["bias"]).all()
                and ((mode in d.PROFILES and i > 0) or not any(a["bias"])),
                "invalid timing or bias",
            )
            err = 0.65 * (a["yaw"] - 5.50) + 0.35 * err
            gain = max(1, min(3, round(2 + 2 * err)))
            require(a["gain"] == gain, "gain mismatch")
        d.adjust(plan, tick, gain)
    require(
        training.digest(plan[:count]) == row["commands_sha"]
        and d.within_limits(plan[:count]) == v["limits"],
        "target replay mismatch",
    )


def compatible(a, b):
    for header in (a, b):
        require(
            header["authorizes_motion"] is False
            and header["hardware_output"] is False
            and header["protective_return"] is False,
            "invalid hardware flag",
        )
    for key in (
        "steps",
        "expected",
        "protocol",
        "duration_ms",
        "input_sha",
        "family",
        "sources",
        "env",
    ):
        require(a[key] == b[key], "incompatible run " + key)


def read(folder):
    header, rows = stride_review.read_log(folder)
    family, n, mode = header["family"], header["steps"], header["mode"]
    require(
        header == manifest(family, n, mode, header["workers"]),
        "different inputs or source tree",
    )
    for row, job in zip(rows, jobs(family), strict=True):
        check(row, job, n, mode)
    return header, rows


def summary(entries):
    metrics = [v["metrics"] for v in entries]
    ok = [v for v in metrics if not v["errors"]]
    reasons = Counter(e for v in metrics for e in v["errors"])
    bounds = None
    if ok:
        bounds = dict(
            min_mm=min(min(x["dist"]) for x in ok),
            max_gap_ms=max(int(np.diff(x["land"]).max()) for x in ok),
            dx_mm=[f(x["dx_mm"] for x in ok) for f in (min, max)],
            max_abs_dy_mm=max(abs(x["dy_mm"]) for x in ok),
            max_abs_yaw_deg=max(abs(x["yaw_deg"]) for x in ok),
            max_twist_deg=max(max(x["twist"]) for x in ok),
            max_slip_mm=max(max(x["slip"]) for x in ok),
            max_torque_Nm=max(x["torque_Nm"] for x in ok),
        )
    return dict(
        count=len(metrics),
        physical=len(ok),
        failed=len(metrics) - len(ok),
        reasons=dict(reasons),
        bounds=bounds,
    )


def review(folder, pair=None):
    header, rows = read(folder)
    result = dict(
        mode=header["mode"],
        family=header["family"],
        steps=header["steps"],
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
        all=summary(rows),
        ground={
            t: summary([v for v in rows if v["job"]["run"]["case"]["terrain"] == t])
            for t in cases.SURFACES
        },
        failures=[
            dict(row=i + 1, id=v["id"], reasons=v["metrics"]["errors"])
            for i, v in enumerate(rows)
            if v["metrics"]["errors"]
        ],
    )
    if header["family"] == "power":
        result["drive"] = {
            k: summary([v for v in rows if v["job"]["condition"] == k])
            for k in sorted(set(v["job"]["condition"] for v in rows))
        }
    if pair is not None:
        prev, other = read(pair)
        compatible(header, prev)
        counts = Counter()
        groups = defaultdict(list)
        for a, b in zip(other, rows, strict=True):
            require(a["id"] == b["id"], "mismatched rows")
            x, y = (not r["metrics"]["errors"] for r in (a, b))
            counts[
                ("both" if x else "gain") if y else ("loss" if x else "neither")
            ] += 1
            if header["family"] in SEEDS:
                groups[a["job"]["run"]["case"]["cluster"]].append(int(y) - int(x))
        result["pair"] = dict(counts, prior=prev["mode"])
        if groups:
            avg = np.array([np.mean(g) for g in groups.values()])
            rng = np.random.default_rng(6271384)
            draws = avg[rng.integers(len(avg), size=(5000, len(avg)))].mean(axis=1)
            result["pair"].update(
                clusters=len(groups),
                delta=float(avg.mean()),
                ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--family", choices=FAMILIES)
    p.add_argument("--steps", type=int)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--cycles", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9))
    p.add_argument("--review", type=Path)
    p.add_argument("--pair", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.review:
        if any(x is not None for x in (a.family, a.mode, a.steps, a.cycles, a.workers)):
            p.error("use --review with --out and optional --pair")
        report = review(a.review, a.pair)
        with a.out.open("x", encoding="ascii") as f:
            f.write(protocol.pack(report) + "\n")
        print(report["all"], report.get("pair", {}))
        return
    if not a.mode or not a.family or a.steps is None or a.pair:
        p.error("need --mode, --family, --steps, no --pair")
    if (a.mode in d.PROFILES) != (a.cycles is not None):
        p.error("only calibrated modes require --cycles")
    workers = a.workers or 2
    header = manifest(a.family, a.steps, a.mode, workers)
    model = training.load(a.cycles, profile=a.mode) if a.cycles is not None else None
    d.engine.build()
    worker = partial(process, steps=a.steps, mode=a.mode, model=model)
    tasks = jobs(a.family)
    start = time.monotonic()
    with (
        protocol.Log(a.out, header) as log,
        ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool,
    ):
        for i, record in enumerate(pool.map(worker, tasks), 1):
            log.append(record)
            if i % 15 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)}  {time.monotonic() - start:.1f} s", flush=True)
    print(review(a.out)["all"])


if __name__ == "__main__":
    main()
