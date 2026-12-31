"""Paired D1 and gyro-selected 84-step plans. Offline, with no hardware interface."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path

import numpy as np

from sim import stride_contact_events as contacts, stride_response as response
from tools import distance_probeclock as probe

f, t = probe.f, probe.t
OLD = (*f.FAMILIES, probe.CROSS)
NEW = ("mirror24", "mirror24low")
CALIBRATION = "calibration216"
FAMILIES = (*OLD, CALIBRATION, *NEW)
SEED = 958413921
WIRE = 423769601
D1 = "corrected"
MODES = ("anchored", "response")


def new_jobs(family):
    """Matched nominal and reduced drive. No arm can see the selected scale."""
    if family not in NEW:
        raise ValueError("unknown control panel")
    rng = np.random.default_rng(SEED)
    drive = t.cases.DriveMargin(0.90 if family == NEW[1] else 1.0)
    for b in range(24):
        channel = t.stream.Channel(int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2)
        common = dict(
            cluster=b,
            delay_ms=int(rng.integers(2, 7)),
            delta_g=round(float(rng.uniform(-60, 60)), 5),
            trunk_shift_mm=rng.uniform(-0.8, 0.8, 3).round(5).tolist(),
            mu=round(float(rng.uniform(0.73, 0.89)), 6),
        )
        pulse = dict(
            pulse_shift_ms=int(rng.integers(-100, 101)),
            pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
        )
        for rep in range(2):
            key = 2 * b + rep
            c = dict(
                common,
                seed=SEED + 10000 + key,
                noise_dps=round(float(rng.uniform(0.22, 0.52)), 6),
                bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
                rho=round(float(rng.uniform(0.00, 0.48)), 6),
                ramp=rng.uniform(-0.10, 0.10, 3).round(5).tolist(),
            )
            for j, terrain in enumerate(t.cases.SURFACES):
                case = dict(c, terrain=terrain, **(pulse if terrain == "pulse" else {}))
                yield t.stream.Job(
                    family,
                    t.cases.Run(family, 3 * key + j + 1, case, drive),
                    channel=channel,
                    jitter=2,
                )


def jobs(family):
    if family not in FAMILIES:
        raise ValueError("unavailable panel")
    if family == CALIBRATION:
        from tools import fit_distance_response as fit

        return [fit.walk_job(i) for i in range(216)]
    return list(new_jobs(family)) if family in NEW else probe.jobs(family)


def delays(job):
    if job.family not in NEW:
        return f.delays(job)
    # Piecewise integer jitter with one random 10--80 ms dwell per level.
    case = job.run.case
    rng = np.random.default_rng(WIRE + case["cluster"])
    offsets = rng.integers(-2, 3, f.COUNT)
    hold = rng.integers(1, 9, f.COUNT)
    lag = case["delay_ms"] + np.repeat(offsets, hold)[: f.COUNT]
    return tuple(map(int, lag))


def manifest(family, workers):
    if type(workers) is not int or workers not in (1, 2, 3):
        raise ValueError("worker count")
    variants = jobs(family)
    sources = t.training.sources()
    for name in (
        "sim/stride_playout.py",
        "sim/stride_phase.py",
        "sim/stride_probeclock.py",
        "sim/stride_response.py",
        "sim/stride_contact_events.py",
        "tools/distance_trial.py",
        "tools/distance_phase.py",
        "tools/distance_probeclock.py",
        "tools/distance_response.py",
        "tools/fit_distance_response.py",
    ):
        data = (t.protocol.ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        sources[name] = sha256(data).hexdigest()
    identities = [(t.stream.identity(j), f.phase.digest(delays(j))) for j in variants]
    return dict(
        protocol="continuous-r2-response-v1",
        family=family,
        used_for_fit=family == CALIBRATION,
        workers=workers,
        steps=f.STEPS,
        targets=f.COUNT,
        expected=len(variants),
        lead_ms=f.clock.LEAD,
        arms=list(MODES),
        labels=list(response.MOVES),
        commands=list(response.COMMANDS),
        decisions_ms=[(k - 1) * 5 + response.WAIT for k in response.SIGNALS],
        limits=list(response.LIMITS),
        env=t.training.environment(),
        sources=sources,
        input_sha=sha256(t.protocol.pack(identities).encode()).hexdigest(),
        extra_seeds=[SEED, WIRE] if family in NEW else None,
        calibration=t.training.FITS[D1],
        gyro_fit=response.MODEL,
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
    )


def record(run, noise):
    n = max(0, len(run.gyro) - 2)
    metrics = t.d.summarize(run, f.STEPS)
    evidence = run.audit["contact_events"]
    saturated = np.flatnonzero(run.history[:, 31])
    axis = None
    if len(saturated):
        # This is an interval maximum. The exact clipping axis can differ.
        axis = int(np.argmax(run.history[saturated[0], 33:]))
    return dict(
        metrics=metrics,
        support=evidence,
        first=contacts.earliest(metrics, evidence),
        peak_axis_first_saturated_interval=axis,
        commands_sha=t.training.digest(run.commands),
        qpos_sha=t.training.digest(run.history[:, :17]),
        gyro_sha=t.training.digest(run.gyro),
        received_count=n,
        received_sha=t.training.digest(run.gyro[:n] + noise[:n]),
    )


def compare(job, model, weights):
    transport = f.phase.Transport("anchored", delays(job))
    _, info = transport.compile(f.COUNT)
    noise = t.d.errors(job, f.STEPS)
    receiver = response.Response(weights)

    def walk(policy):
        return t.d.simulate(
            job,
            f.STEPS,
            controller=t.h.Heading(f.STEPS, model),
            noise=noise,
            profile=D1,
            transport=transport,
            response=policy,
            track_contacts=True,
        )

    actual = walk(receiver)
    result = record(actual, noise)
    changes = [item["first_target"] for item in receiver.decisions if item["command"]]
    if changes:
        before = walk(None)
        k = min(changes)
        fields = (("history", 1), ("commands", 1), ("loads", 10), ("gyro", 2))
        for field, mult in fields:
            left, right = (getattr(r, field)[: mult * k] for r in (actual, before))
            t.require(np.array_equal(left, right), "movement changed before first edit")
        baseline = record(before, noise)
    else:
        baseline = result
    return dict(
        id=t.stream.identity(job),
        job=asdict(job),
        timing=info,
        motions=1 + int(bool(changes)),
        changes=receiver.decisions,
        arms=dict(anchored=baseline, response=result),
    )


def check_events(events, job, count, weights, actions):
    expected = sum(tick <= count for tick in response.SIGNALS)
    t.require(len(events) == expected, "missing gyro decision")
    labels = []
    for index, row in enumerate(events):
        stage = response.MOVES[index]
        j = response.SIGNALS[index] - 1
        value = np.array(row["values"], dtype=float)
        size = response.SIZES[index]
        t.require(
            value.shape == (size,)
            and np.isfinite(value).all()
            and row["stage"] == stage
            and row["stamp_ms"] == 5 * j
            and row["ready_ms"] == t.d._ready(job.channel, j)
            and row["decision_ms"] == 5 * j + response.WAIT
            and 5 * j <= row["ready_ms"] <= row["decision_ms"],
            "incorrect sensor input or timing",
        )
        prior_yaw = None
        if stage == "balance":
            eligible = [a["yaw"] for a in actions if a["tick"] < response.FIRST]
            t.require(len(eligible) == response.CYCLES, "incorrect heading prefix")
            prior_yaw = response.yaw_mean(eligible[-response.YAW_WINDOW :])
        t.require(row["prior_yaw_deg"] == prior_yaw, "incorrect heading estimate")
        estimate, command = response.choice(stage, value, weights, labels, prior_yaw)
        t.require(
            estimate == row["score"] and row["command"] == command,
            "incorrect gyro decision",
        )
        if command:
            labels.append(command)
    return labels


def check_support(item):
    v = item["metrics"]
    info = item["support"]
    seen = set()
    for kind, phases, limit in (
        ("twist", ("raw", "merged", "filled"), 0.5),
        ("slip", ("raw", "filled"), 2.0),
    ):
        for tag, value in zip(phases, v[kind], strict=True):
            name = tag + "_" + kind
            peak = info["peaks"].get(name)
            if value is None:
                t.require(peak is None, "unexpected support peak")
                continue
            t.require(peak is not None and abs(peak - value) <= 1e-9, "support peak")
            if peak > limit:
                seen.add(name)
                cross = info["crossings"][name]
                a, b = cross["span"]
                t.require(
                    type(cross["ms"]) is int
                    and 0 <= a <= cross["ms"] < b <= 10 * v["samples"]
                    and b - a > 60
                    and cross["foot"] in ("L", "R"),
                    "invalid support crossing",
                )
    axis = item["peak_axis_first_saturated_interval"]
    t.require(
        seen == set(info["crossings"])
        and item["first"] == contacts.earliest(v, info)
        and (
            (type(axis) is int and 0 <= axis < 10)
            if v["saturation"] else axis is None
        ),
        "invalid event evidence",
    )


def check_response(row, job, weights):
    def detail(name):
        return dict(row["arms"][name], id=row["id"], job=row["job"])

    base, chosen = map(detail, MODES)
    t.check(base, job, f.STEPS, D1)
    _, info = f.phase.Transport("anchored", delays(job)).compile(f.COUNT)
    t.require(info == row["timing"], "wrong receiver timing")
    v = chosen["metrics"]
    for item in (base, chosen):
        check_support(item)
        n = item["received_count"]
        expected = max(0, 2 * item["metrics"]["samples"] - 2)
        t.require(
            type(n) is int
            and (
                n == expected
                or (n == expected - 1 and item["metrics"]["stop_s"] is not None)
            )
            and len(bytes.fromhex(item["received_sha"])) == 32,
            "invalid gyro length or digest",
        )
    labels = check_events(
        row["changes"], job, chosen["received_count"], weights, v["actions"]
    )
    t.require(row["motions"] == 1 + int(bool(labels)), "wrong integration count")
    if not labels:
        t.require(
            t.protocol.pack(base) == t.protocol.pack(chosen), "no-op changed output"
        )

    # Rebuild the heading-only reference for the existing profile audit.
    # The actual combined command digest is checked separately below.
    reference = t.d.reference(f.STEPS, D1)
    for move in v["actions"]:
        t.d.adjust(reference, move["tick"], move["gain"])
    count = v["samples"]
    heading_sha = t.training.digest(reference[:count])
    auxiliary = dict(chosen, commands_sha=heading_sha)
    t.check(auxiliary, job, f.STEPS, D1)
    f.clock.command_margin(f.STEPS, D1, v["actions"])
    plan = t.d.reference(f.STEPS, D1)
    for event in row["changes"]:
        if event["stage"] == "landing":
            for move in v["actions"]:
                t.d.adjust(plan, move["tick"], move["gain"])
        prior = plan.copy()
        response.apply(plan, event["command"])
        changed = np.flatnonzero((plan != prior).any(axis=1))
        first, margin = None, None
        if len(changed):
            first = int(changed[0])
            margin = first * f.clock.PERIOD - f.clock.LEAD - event["decision_ms"]
        t.require(
            (margin is None or margin > 0)
            and event["first_target"] == first
            and event["margin_ms"] == margin
            and (event["command"] is not None) == (first is not None),
            "late or unrecorded edit",
        )
    if len(row["changes"]) < 3:
        for move in v["actions"]:
            t.d.adjust(plan, move["tick"], move["gain"])
    t.require(
        t.training.digest(plan[:count]) == chosen["commands_sha"]
        and t.d.within_limits(plan[:count]) == v["limits"],
        "combined targets not reproducible",
    )
    return labels


def review(folder, weights):
    header, rows = t.stride_review.read_log(folder)
    family = header["family"]
    t.require(header == manifest(family, header["workers"]), "incompatible run")
    histories = Counter()
    margins = []
    fail = []
    for i, (row, job) in enumerate(zip(rows, jobs(family), strict=True), 1):
        labels = check_response(row, job, weights)
        histories["+".join(labels) or "unchanged"] += 1
        margins.extend(e["margin_ms"] for e in row["changes"] if e["command"])
        for arm in MODES:
            z = row["arms"][arm]["metrics"]
            if z["errors"]:
                fail.append(dict(
                    row=i, arm=arm, errors=z["errors"], first=row["arms"][arm]["first"]
                ))
    pairs = [dict(arms={a: {"detail": row["arms"][a]} for a in MODES}) for row in rows]
    return dict(
        family=family,
        used_for_fit=family == CALIBRATION,
        motions=sum(x["motions"] for x in rows),
        histories=dict(histories),
        minimum_margin_ms=min(margins, default=None),
        summary={a: t.summary([x["arms"][a] for x in rows]) for a in MODES},
        changes=f.transition(pairs, *MODES),
        failures=fail,
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
    )


def replay(folder, model, weights, indices):
    """Repeat the physics and sensor pipeline for named 1-based log rows."""
    header, entries = t.stride_review.read_log(folder)
    family = header["family"]
    t.require(header == manifest(family, header["workers"]), "incompatible run")
    selected = jobs(family)
    t.require(
        len(set(indices)) == len(indices)
        and all(type(i) is int and 1 <= i <= len(selected) for i in indices),
        "bad or duplicate row numbers",
    )
    for index in indices:
        j = selected[index - 1]
        record = compare(j, model, weights)
        check_response(record, j, weights)
        t.require(
            t.protocol.pack(record) == t.protocol.pack(entries[index - 1]),
            "physical replay mismatch",
        )
    return dict(
        family=family,
        reproduced=list(indices),
        hardware_output=False,
        authorizes_motion=False,
        protective_return=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--family", choices=FAMILIES)
    p.add_argument("--workers", type=int, choices=(1, 2, 3))
    p.add_argument("--cycles", type=Path)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--replay", type=Path)
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument("--review", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("use a new output path")
    weights = response.estimates(a.fit)
    if a.replay:
        if a.family or a.workers or a.review or not a.cycles or not a.rows:
            p.error("replay takes --cycles, --fit, --replay, --rows and --out")
        model = t.training.load(a.cycles, profile=D1)
        result = replay(a.replay, model, weights, a.rows)
        with a.out.open("x", encoding="ascii") as dest:
            dest.write(t.protocol.pack(result) + "\n")
        print(result["family"], "reproduced", result["reproduced"])
        return
    if a.rows:
        p.error("--rows is only supported with --replay")
    if a.review:
        if a.family or a.workers or a.cycles:
            p.error("review takes only --review, --fit and --out")
        result = review(a.review, weights)
        with a.out.open("x", encoding="ascii") as dest:
            dest.write(t.protocol.pack(result) + "\n")
    else:
        if not a.cycles or not a.family:
            p.error("need --cycles and --family")
        workers = a.workers or 2
        model = t.training.load(a.cycles, profile=D1)
        batch = jobs(a.family)
        t.d.engine.build()
        with (
            t.protocol.Log(a.out, manifest(a.family, workers)) as log,
            ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool,
        ):
            work = partial(compare, model=model, weights=weights)
            for i, row in enumerate(pool.map(work, batch), 1):
                log.append(row)
                if i % 12 == 0 or i == len(batch):
                    print(f"{i}/{len(batch)}", flush=True)
        result = review(a.out, weights)
    print(
        result["family"],
        {k: v["physical"] for k, v in result["summary"].items()},
        {k: len(v) for k, v in result["changes"].items()},
    )


if __name__ == "__main__":
    main()
