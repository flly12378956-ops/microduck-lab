"""Check a causal, fixed pre-roll selector for D1 in software only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path

import numpy as np

from sim import stride_probeclock as gate
from tools import distance_phase as f

t = f.t
CROSS = "probe6"
SEED = 296112349
WIRE = 893540711
STATES = ("steady", "started", "ended", "variable")
ARM = "probe"


def crossed():
    """Six backgrounds crossed with pre-roll and moving jitter independently."""
    rng = np.random.default_rng(SEED)
    for i in range(6):
        channel = t.stream.Channel(int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2)
        c = dict(
            cluster=i,
            delay_ms=2 + 2 * (i % 3),
            delta_g=round(float(rng.uniform(-60, 60)), 5),
            trunk_shift_mm=rng.uniform(-0.8, 0.8, 3).round(5).tolist(),
            mu=round(float(rng.uniform(0.73, 0.89)), 6),
            seed=SEED + 10000 + i,
            noise_dps=round(float(rng.uniform(0.22, 0.52)), 6),
            bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
            rho=round(float(rng.uniform(0, 0.48)), 6),
            ramp=rng.uniform(-0.10, 0.10, 3).round(5).tolist(),
        )
        pulse = dict(
            pulse_shift_ms=int(rng.integers(-100, 101)),
            pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
        )
        for h, condition in enumerate(STATES):
            for j, surface in enumerate(t.cases.SURFACES):
                case = dict(c, terrain=surface, **(pulse if surface == "pulse" else {}))
                yield t.stream.Job(
                    CROSS,
                    t.cases.Run(CROSS, 12 * i + 3 * h + 1 + j, case),
                    channel=channel,
                    jitter=2 * (h % 2),
                    condition=condition,
                )


def jobs(family):
    return list(crossed()) if family == CROSS else f.jobs(family)


def prelude(job):
    """Synthesize inert receipt records. No exposure to movement packet values."""
    k = np.arange(-gate.COUNT, 0)
    c = job.run.case
    # This fixture appends no command to the plant. Unlike variable timing
    # during the walk, a mismatch between prelude and walk is intentional.
    if job.family == CROSS:
        rng = np.random.default_rng(WIRE + c["cluster"])
        a = 2 if job.condition in ("ended", "variable") else 0
        wobble = rng.integers(-a, a + 1, len(k))
    elif job.family == f.EXTRA and job.condition in ("burst", "uniform"):
        rng = np.random.default_rng(WIRE + 100 + c["cluster"])
        if job.condition == "uniform":
            wobble = rng.integers(-2, 3, len(k))
        else:
            i = int(rng.integers(0, 95))
            p = int(rng.choice((-2, 2)))
            wobble = np.zeros(len(k), dtype=np.int64)
            wobble[i : i + 3] = p
            wobble[i + 3 : i + 6] = -p
    else:
        shift = 0
        if job.family == f.EXTRA:
            rng = np.random.default_rng(f.WIRE_SEED + c["cluster"])
            shift = int(rng.integers(0, 11))
        pattern = np.array([0, 1, -1, 0, 0, 1, 0, -1, -1, 0, 1])
        wobble = job.jitter * pattern[(k // 9 + k // 37 + shift) % 11]
    lag = c["delay_ms"] + wobble
    t.require(min(lag) >= 0 and max(lag) <= 10, "unbounded probe delay")
    return tuple(map(int, 10 * k - f.clock.LEAD + lag))


def decision(stamps):
    receiver = gate.ProbeClock()
    for i, stamp in enumerate(stamps, -gate.COUNT):
        receiver.observe(i, stamp)
    return receiver.lock()


def attach(row, job):
    # No movement times, controls, IDs or plant inputs go to the gate.
    stamps = prelude(job)
    selected, changed = decision(stamps)
    t.require(stamps[-1] <= -f.clock.LEAD, "late prelude")
    source = row["arms"][selected]
    # The baseline and fixed-offset measurements are both already present.
    # The receiver is locked before frame 0, so the entire sequence must
    # match the selected arm. Validate every half-millisecond, not only counts.
    trace = f.delays(job)
    order, timing = f.phase.Transport(selected, trace).compile(f.COUNT)
    expected = np.searchsorted(
        np.arange(f.COUNT) * 20
        + 2 * trace[0]
        + (
            np.pad(f.phase.HALF_STEPS, (245, f.COUNT - 254))
            if selected == "shaped"
            else 0
        ),
        np.arange(20 * f.COUNT),
        side="right",
    )
    t.require(
        np.array_equal(order, expected) and timing == source["timing"],
        "incompatible replay",
    )
    return dict(
        row,
        probe=dict(
            receipts_ms=list(stamps),
            selected=selected,
            first_uneven=changed,
            lock_ms=stamps[-1],
            order_sha=timing["order_sha"],
        ),
    )


def manifest(family, workers):
    parent = f.manifest("demo" if family == CROSS else family, workers)
    sources = dict(parent["sources"])
    for name in ("sim/stride_probeclock.py", "tools/distance_probeclock.py"):
        data = (t.protocol.ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        sources[name] = sha256(data).hexdigest()
    keys = [
        [t.stream.identity(j), f.phase.digest(f.delays(j)), f.phase.digest(prelude(j))]
        for j in jobs(family)
    ]
    return dict(
        parent,
        family=family,
        protocol="continuous-r2-probe-v1",
        expected=len(keys),
        arms=list(f.phase.MODES) + [ARM],
        observations=gate.COUNT,
        extra_seeds=[SEED, WIRE, f.DESIGN_SEED, f.WIRE_SEED],
        sources=sources,
        input_sha=sha256(t.protocol.pack(keys).encode()).hexdigest(),
    )


def expand(row):
    return dict(row, arms=dict(row["arms"], probe=row["arms"][row["probe"]["selected"]]))


def results(rows):
    arms = list(f.phase.MODES) + [ARM]
    details = {k: [r["arms"][k]["detail"] for r in rows] for k in arms}
    return dict(
        total=len(rows),
        shaped=[i for i, r in enumerate(rows, 1) if r["probe"]["selected"] == "shaped"],
        summary={k: t.summary(v) for k, v in details.items()},
        changes={k: f.transition(rows, k, ARM) for k in f.phase.MODES},
        failures=[
            dict(row=i, errors=z["metrics"]["errors"])
            for i, z in enumerate(details[ARM], 1)
            if z["metrics"]["errors"]
        ],
    )


def review(path):
    head, rows = t.stride_review.read_log(path)
    family = head["family"]
    t.require(head == manifest(family, head["workers"]), "incompatible probe log")
    for r, j in zip(rows, jobs(family), strict=True):
        f.check(r, j)
        t.require(
            t.protocol.pack(r) == t.protocol.pack(attach(r, j)),
            "invalid probe decision",
        )
    data = [expand(r) for r in rows]
    out = dict(
        family=family,
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
        **results(data),
    )
    if family == CROSS:
        out["states"] = {
            c: results([r for r in data if r["job"]["condition"] == c]) for c in STATES
        }
        # Nominal arrival of the first packet is held common in this crossed
        # diagnostic. After the buffer, all four conditions must agree in each
        # fixed arm. For the direct arm only movement jitter may differ.
        for i in range(0, len(data), 12):
            for j in range(3):
                four = data[i + j : i + 12 : 3]
                for arm, expected in (
                    ("direct", (0, 1, 0, 1)),
                    ("anchored", (0, 0, 0, 0)),
                    ("shaped", (0, 0, 0, 0)),
                    (ARM, (0, 0, 2, 2)),
                ):
                    d = [t.protocol.pack(x["arms"][arm]["detail"]) for x in four]
                    t.require(
                        all(d[n] == d[m] for n, m in enumerate(expected)),
                        "cross comparison changed",
                    )
    return out


def generate(a):
    if a.phase_log is not None:
        head, rows = t.stride_review.read_log(a.phase_log)
        family = head["family"]
        tasks = jobs(family)
        n = head["workers"]
        t.require(head == f.manifest(family, n), "incompatible phase log")
        with t.protocol.Log(a.out, manifest(family, n)) as log:
            for r, j in zip(rows, tasks, strict=True):
                f.check(r, j)
                log.append(attach(r, j))
    else:
        n = a.workers or 2
        model = t.training.load(a.cycles, profile=f.MODE)
        tasks = jobs(CROSS)
        t.d.engine.build()
        with (
            t.protocol.Log(a.out, manifest(CROSS, n)) as log,
            ProcessPoolExecutor(n, mp_context=mp.get_context("fork")) as workers,
        ):
            rows = workers.map(partial(f.compare, model=model), tasks)
            for i, (r, j) in enumerate(zip(rows, tasks, strict=True), 1):
                log.append(attach(r, j))
                if i % 12 == 0:
                    print(f"{i}/{len(tasks)}", flush=True)
    return review(a.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--phase-log", type=Path)
    src.add_argument("--cycles", type=Path)
    src.add_argument("--review", type=Path)
    parser.add_argument("--workers", choices=(1, 2, 3), type=int)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    if a.workers and a.cycles is None:
        parser.error("only new simulations take --workers")
    if a.review:
        out = review(a.review)
        with a.out.open("x", encoding="ascii") as dest:
            dest.write(t.protocol.pack(out) + "\n")
    else:
        out = generate(a)
    print(
        out["family"],
        {k: v["physical"] for k, v in out["summary"].items()},
        {k: len(v) for k, v in out["changes"]["anchored"].items()},
    )


if __name__ == "__main__":
    main()
