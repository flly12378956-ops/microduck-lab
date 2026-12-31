"""Repeat both members of every failing drive pair and date the first possible response.

Checks complete 14 s trials only. This offline observer runs after the controller.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sim import stride_plans as plans
from tools import stream_trial as trial, stream_review as reader
from tools import stride_trial as protocol, stride_review
from tools.stride_review import require


def first(a, b):
    at = np.flatnonzero(np.any(a != b, axis=1))
    return int(at[0]) if len(at) else None


def prefix(channel, t, x, y, u, v):
    """Separate physical arrival, 5 ms queue polling and 10 ms goal decisions."""
    for a in (x, y, u, v):
        require(np.isfinite(a).all(), "nonfinite pair")
    require(
        x.shape == y.shape == (2800, 3) and u.shape == v.shape == (1400, 10),
        "need full traces",
    )
    require(t is None or 0 <= t < 14000, "invalid saturation clock")
    i = first(x, y)
    k = first(u, v)
    sample = None if i is None else i * 5
    command = None if k is None else k * 10
    cutoff = 14000 if t is None else t
    a = min(2800, int(cutoff // 5) + 1)
    b = min(1400, int(cutoff // 10) + 1)
    require(
        plans.digest(x[:a]) == plans.digest(y[:a])
        and plans.digest(u[:b]) == plans.digest(v[:b]),
        "pair diverged before reaching the limit",
    )
    ready = ingest = decision = None
    if i is not None:
        ready = channel.ready(i)
        if ready <= 14000:
            ingest = ((ready + 4) // 5) * 5
            if ingest <= 13990:
                decision = ((ingest + 9) // 10) * 10
    if command is not None:
        require(
            decision is not None and decision <= command, "command changed before input"
        )
    return dict(
        first_sat_ms=t,
        sample_ms=sample,
        ready_ms=ready,
        ingest_ms=ingest,
        decision_ms=decision,
        first_command_ms=command,
        common_samples=a,
        common_goals=b,
        gyro_prefix=plans.digest(x[:a]),
        command_prefix=plans.digest(u[:b]),
    )


def capture(job, record, *, policy, bank, augment):
    engine = trial.engine
    run = engine.rollout
    data = []

    def observe(*args, **kwargs):
        result = run(*args, **kwargs)
        require(
            result.sim.stop_time is None and result.sensor.seen == 1400,
            "not a full replay",
        )
        x = np.empty((2800, 3))
        x[::2] = result.sim.gyro
        x[1::2] = result.sensor.half
        data.append((x, result.sim.controls.copy()))
        return result

    with patch.object(engine, "rollout", observe):
        row = trial.process(job, policy=policy, bank=bank, augment=augment)
    require(
        len(data) == 1 and protocol.pack(row) == protocol.pack(record),
        "replay mismatch",
    )
    x, u = data[0]
    v = row["telemetry"]
    require(
        [plans.digest(z) for z in (x[::2], x[1::2], u)]
        == [v[key] for key in ("gyro_sha", "half_sha", "commands_sha")],
        "signal mismatch",
    )
    return x, u


def check_pair(entry, **kwargs):
    first_job, second_job = sorted(entry, key=lambda z: -z[0].run.drive.torque_scale)
    (j, a), (k, b) = first_job, second_job
    require(
        j.run.drive.torque_scale == 1
        and k.run.drive.torque_scale == 0.90
        and j.channel == k.channel
        and j.run.case == k.run.case
        and j.run.row == k.run.row
        and j.family == k.family,
        "not a drive pair",
    )
    require(
        all(
            a["telemetry"][key] == b["telemetry"][key]
            for key in ("static", "delivery_sha")
        ),
        "different schedule",
    )
    x, u = capture(j, a, **kwargs)
    y, v = capture(k, b, **kwargs)
    t = min(
        (
            r["telemetry"]["first_sat_ms"]
            for r in (a, b)
            if r["telemetry"]["first_sat_ms"] is not None
        ),
        default=None,
    )
    timing = prefix(j.channel, t, x, y, u, v)
    return dict(
        family=j.family,
        row=j.run.row,
        ids=[a["id"], b["id"]],
        timing=timing,
        nominal=a["summary"],
        reduced=b["summary"],
    )


def jobs(data):
    h, records = reader.verified(data)
    require(
        h.get("mixed_drive") is True and h["policy"] in trial.LOCAL,
        "need matched protected trials",
    )
    physical = trial.select(h["families"], h["groups"], mixed_drive=True)
    _, raw = stride_review.read_log(data)
    samples = {
        "frames": {1},
        "bench": {27, 44, 55},
        "blind": {119, 120, 246},
        "past": {1, 220, 234},
    }
    pairs = []
    for i in range(0, len(records), 2):
        j = physical[i]
        if j.run.row in samples.get(j.family, ()) or any(
            v["outcome"] == "failed" for v in records[i : i + 2]
        ):
            pairs.append(list(zip(physical[i : i + 2], raw[i : i + 2], strict=True)))
    require(pairs, "no witnesses")
    return h, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("data", type=Path)
    p.add_argument("--bank", required=True, type=Path)
    p.add_argument("--augment", required=True, type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    h, pairs = jobs(a.data)
    policy = h["policy"]
    info = dict(
        family="first-difference-v1",
        expected=len(pairs),
        policy=policy,
        inputs=h["input_sha"],
        workers=a.workers,
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
        trial_sources=h["sources"],
        hardware_output=False,
        authorizes_motion=False,
    )
    trial.engine.build()
    trial.learn(a.bank, a.augment, policy)
    trial.assessor(a.bank, policy)
    trial.local_prior(a.bank, a.augment, policy)
    fn = partial(check_pair, policy=policy, bank=a.bank, augment=a.augment)
    with (
        protocol.Log(a.out, info) as log,
        ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool,
    ):
        rows = []
        for i, record in enumerate(pool.map(fn, pairs), 1):
            log.append(record)
            rows.append(record["timing"])
            if i % 10 == 0:
                print(i, len(pairs), flush=True)
    events = [r for r in rows if r["first_sat_ms"] is not None]
    print("pairs", len(rows), "saturated", len(events))
    for key in (
        "sample_ms",
        "ready_ms",
        "ingest_ms",
        "decision_ms",
        "first_command_ms",
    ):
        lags = [r[key] - r["first_sat_ms"] for r in events if r[key] is not None]
        print(key, len(lags), min(lags, default=None), max(lags, default=None))


if __name__ == "__main__":
    main()
