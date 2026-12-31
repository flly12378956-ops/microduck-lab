"""Replay private host timing on prescribed M18 references. Simulation only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import plant
from tools import release_clock as host, stride_jitter as j
from tools import stride_review, stride_trial as protocol
from tools.stride_review import require

STEP = 500_000
GRID = np.arange(1400, dtype=np.int64) * 10_000_000
GRID.flags.writeable = False
SEEDS = tuple(range(907318001, 907318009))
DROPS = (196, 337, 388, 451, 518, 582, 625, 626, 647, 714, 780, 845, 910, 975, 1040, 1105)
FIXED = {
    6: "c5f67d87cdef4cb6058a92bfd4279a749c08d3a8c837caf1371b4a35cc4be509",
    12: "18798fbce711636e222e5ec3a4ab055e4fce8b95f4383bd26ea7f87983fe61b2",
}


def link(key):
    """One simulated residual delay per slot, including the slots with no packet."""
    require(type(key) is int and key in (2, 3, 4) + SEEDS, "unknown link sequence")
    if key in SEEDS:
        return np.random.Generator(np.random.PCG64(key)).integers(2, 5, 1400, dtype=np.int64)
    return np.full(1400, key, dtype=np.int64)


def arms(mode, rows):
    """Relative ns and -1 for absent slots. Never export an absolute host clock."""
    host.analyse(mode, rows)
    ideal = GRID + host.FLOOR[mode]
    released = np.full(1400, -1, dtype=np.int64)
    planned = released.copy()
    origin = rows[0]["deadline_ns"]
    for row in rows:
        k = row["slot"]
        if row["release_ns"] is not None:
            released[k] = row["release_ns"] - origin
            planned[k] = row["planned_ns"] - origin
    gap = np.where(released < 0, -1, ideal)
    return dict(ideal=ideal, gap=gap, planned=planned, observed=released)


def vector(x):
    return isinstance(x, np.ndarray) and x.shape == (1400,) and x.dtype.kind == "i"


def arrival(tx, residual):
    """Add the synthetic link in ns, then ceil exactly once to the physics grid."""
    require(
        vector(tx) and vector(residual)
        and ((tx == -1) | ((tx >= GRID) & (tx < GRID + host.PERIOD))).all()
        and ((residual >= 2) & (residual <= 4)).all(),
        "unsupported release or residual",
    )
    at = np.full(1400, -1, dtype=np.int64)
    keep = tx >= 0
    ns = tx[keep].astype(np.int64) + residual[keep].astype(np.int64) * host.MS
    at[keep] = (ns + STEP - 1) // STEP
    require((np.diff(at[keep]) > 0).all(), "reordered or coincident deliveries")
    return at


def indices(at):
    """The last delivered original slot + 1, or zero for the model key pose."""
    require(
        vector(at) and ((at == -1) | (
            (at >= GRID // STEP) & (at <= GRID // STEP + 28)
        )).all(), "invalid application times",
    )
    slots = np.flatnonzero(at >= 0)
    times = at[slots]
    require((np.diff(times) > 0).all(), "non-monotonic application times")
    lookup = np.r_[0, slots + 1]
    substep = np.arange(28000)
    idx = lookup[np.searchsorted(times, substep, side="right")]
    require((idx <= substep // 20 + 1).all(), "unavailable command")
    return np.ascontiguousarray(idx, dtype=np.int32)


@lru_cache(maxsize=2, typed=True)
def table(n):
    require(type(n) is int and n in FIXED, "unknown M18 reference")
    walk = j.routes.plan("m18", n)
    require(j.plans.digest(walk) == FIXED[n], "changed M18 reference")
    return walk


class Player(j.Prescribed):
    """Known sample index and a fixed test request, no arrival or plant inputs."""

    def __init__(self, n):
        super().__init__(12)
        self.walk = table(12)
        self.request = n
        self.alternate = table(n)

    def decide(self, k):
        if self.request == 6 and k == 540:
            self.walk = self.alternate
            self.sw = (5400, 6260, 6260)
        return super().decide(k)


def transition(n, at, limit):
    """Find the first transmitted differences, allowing the branch packet to be lost."""
    short, long = table(n), table(12)
    keep = (at >= 0) & (at < limit)

    def first(changed):
        k = np.flatnonzero(keep & changed.any(axis=1))
        return float(at[k[0]] * 0.5) if len(k) else None

    raw = first(short != long)
    tick = first(np.rint(short / plant.TICK) != np.rint(long / plant.TICK))
    lost = bool(n == 6 and (not keep[626] or raw is None or tick is None))
    return dict(first_float_ms=raw, first_tick_ms=tick, missed_fork=lost)


def integrate(job, queue, signals, at):
    """Same native windows and sensor FIFO as stride_fast, with a sparse 0.5 ms index."""
    engine = j.engine
    order = indices(at)
    engine.check_trace(signals.even)
    engine.check_trace(signals.odd)
    args = engine.options(job.run)
    case = job.run.case
    step = engine.build()
    model = engine.r2_inertia.model(
        job.variant, case.get("delta_g", 0), case.get("trunk_shift_mm", (0, 0, 0))
    )
    engine.validate(model)
    d = engine.mj.MjData(model)
    d.qpos[:] = model.key_qpos[0]
    engine.mj.mj_forward(model, d)
    model.geom_friction[:, 0] = args[1]
    if args[0] == 2:
        model.geom_friction[0, 0] = 0.005
    commands = np.zeros((1401, 10))
    commands[0] = model.key_ctrl[0]
    out = np.zeros((1400, 43))
    raw = np.empty((14000, 28))
    gyro = np.empty((1400, 3))
    pointers = tuple(a.ctypes.data for a in (args, order, commands, out, raw))
    if step(model._address, d._address, -1, *pointers):
        raise RuntimeError("cannot start F00 integration")
    stop = None
    for t in range(2800):
        k = t // 2
        reading = np.rad2deg(d.sensordata[:3])
        if t % 2 == 0:
            gyro[k] = reading + signals.even[k]
            commands[k + 1] = queue.tick(k, gyro[k].copy(), None)
        else:
            queue.observe_half(k, reading + signals.odd[k])
        status_code = step(model._address, d._address, t, *pointers)
        if status_code < 0:
            raise RuntimeError(f"invalid simulation kernel status {status_code}")
        if status_code:
            stop = round(float(d.time), 4)
            break
    if stop is None:
        queue.finish()
    count = k + 1
    out = out[:count]
    raw = raw[:10 * count - (9 if stop is not None else 0)]
    require(
        np.isfinite(out).all() and np.isfinite(raw).all()
        and not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied),
        "invalid simulation state",
    )
    loads, footprint, audit = engine.measurements(raw)
    tilt = np.rad2deg(np.arccos(np.clip(out[:, 30], -1, 1)))
    sim = plant.Rollout(
        out[:, :17].copy(), gyro[:count], loads, tilt, out[:, 17:27].copy(),
        commands[1:count + 1].copy(), out[:, 27:30].copy(), float(model.body_mass.sum()),
        int(out[:, 31].sum()), stop, int(sum(w.number for w in d.warning)), footprint,
    )
    return SimpleNamespace(sim=sim, model=model, audit=audit)


def evaluate(item, metrics):
    n, terrain, at = item
    count, stop, sw = metrics["samples"], metrics["stop_s"], metrics["switch"]
    trigger = 5400 if n == 6 and count > 540 else None
    target = 6 if trigger is not None else 12
    fork = 6260 if target == 6 else None
    require(
        1 <= count <= 1400 and sw["issued"] == count
        and sw["trigger_ms"] == trigger and sw["planned_steps"] == target
        and sw["fork_ms"] == sw["tick_fork_ms"] == fork
        and sw["switched"] == (trigger is not None)
        and 0 <= sw["consumed_samples"] <= sw["generated_samples"] <= 2800
        and 0 <= sw["max_sample_age_ms"] <= 10 and 1 <= sw["queue_depth"] <= 3
        and (stop is not None or (count == 1400 and sw["consumed_samples"] == 2800))
        and sw["protected"] is metrics["hardware_output"] is False,
        "unexpected controller or sensor evidence",
    )
    fork_info = transition(n, at, 28000 if stop is None else round(stop * 2000))
    physical = sorted(set(j.score.reasons(metrics, target) + j.routes.exact_errors(
        metrics["landing_exact_mm"], metrics["slip_exact_mm"], target
    )))
    require(
        metrics["duration_reasons"] == j.score.reasons(metrics, target)
        and metrics["steps_mm"] == [round(x, 5) for x in metrics["landing_exact_mm"]],
        "inconsistent physical evidence",
    )
    delivery = []
    if (at < 0).any():
        delivery.append("missing")
    if (at >= 28000).any():
        delivery.append("after_horizon")
    if fork_info["missed_fork"]:
        delivery.append("missed_fork")
    return dict(
        n=n, terrain=terrain, timing_sha=j.digest(at), delivery=delivery,
        physical=physical, metrics=metrics, hardware_output=False,
        authorizes_motion=False, **fork_info,
    )


def simulate(item):
    n, terrain, at = item
    job = j.jobs()[49 + j.TERRAINS.index(terrain)]
    signals = j.stream.signals(job)
    controller = j.dispatch.Queue(Player(n), signals.channel)
    trial = integrate(job, controller, signals, at)
    state = controller.status()
    metrics = j.score.motion(trial, state["planned_steps"])
    metrics.update(
        switch=state, landing_exact_mm=trial.audit["landing_exact_mm"],
        slip_exact_mm=trial.audit["slip_exact_mm"],
    )
    require(
        np.array_equal(trial.sim.controls, table(n)[:metrics["samples"]]),
        "prescribed goals changed",
    )
    return evaluate(item, metrics)


def status(source, delivery, physical):
    flagged = source is not None and (source["round"] == "RECHECK" or source["phase"])
    return "RECHECK" if flagged or delivery or physical else "SIMULATION_ONLY"


def evidence(folder, report, mode):
    phase = report["phases"][mode]
    raw = host.read_file(folder / (mode + ".csv"), 1048576)
    require(sha256(raw).hexdigest() == phase["csv_sha256"], "changed release records")
    rows = host.parse(raw)
    tags = [
        k for k in (
            "expired_wake", "expired_ready", "expired_wait", "skipped_slots",
            "outside_8_12ms", "ready_over_2ms", "release_over_2ms",
        ) if phase[k]
    ]
    if phase["first_fault"]:
        tags.append(phase["first_fault"]["reason"])
    require(bool(tags) == phase["recheck"], "unaccounted timing fault")
    source = dict(
        round=report["status"], phase=tags, first_fault=phase["first_fault"],
        schedule_recheck=phase["schedule_recheck"], model_recheck=phase["model_recheck"],
        release_sha=phase["csv_sha256"], expired=[
            row["slot"] for row in rows if row["result"] != "marked"
        ], skipped=phase["skipped_slots"],
    )
    return source, arms(mode, rows)


def design(group, folders):
    """Deduplicate identical physical grids. Retain every original verdict separately."""
    times, matrix = {}, []

    def add(number, mode, key, source, candidates):
        wire = link(key)
        baseline = j.digest(arrival(candidates["ideal"], wire))
        for arm, tx in candidates.items():
            at = arrival(tx, wire)
            digest = j.digest(at)
            times[digest] = at
            matrix.append(dict(
                number=number, mode=mode, link=key, arm=arm, source=source,
                ideal=baseline, sha=digest, missing=np.flatnonzero(at < 0).tolist(),
            ))

    if group == "scan":
        require(folders is None, "synthetic scan takes no records")
        ideal = GRID + host.FLOOR["gate2"]
        candidates = {"ideal": ideal}
        for start in DROPS:
            tx = ideal.copy()
            tx[start:start + 2] = -1
            candidates[f"drop{start}"] = tx
        add(0, "gate2", 3, None, candidates)
    else:
        require(
            group in ("fixed", "independent") and folders is not None and len(folders) == 3,
            "supply release rounds 1, 2 and 3",
        )
        host.compare(folders)
        for number, folder in enumerate(folders, 1):
            report = host.review(folder)
            require(report["round"] == number, "wrong round")
            for mode in host.MODES:
                source, candidates = evidence(folder, report, mode)
                for key in ((2, 3, 4) if group == "fixed" else SEEDS):
                    add(number, mode, key, source, candidates)
    return matrix, times


def tasks(times):
    return [(n, terrain, at) for at in times.values() for n in (12, 6) for terrain in j.TERRAINS]


def labels(matrix, row):
    return [
        dict(
            index=i,
            time_status=status(case["source"], row["delivery"], []),
            status=status(case["source"], row["delivery"], row["physical"]),
        )
        for i, case in enumerate(matrix) if case["sha"] == row["timing_sha"]
    ]


def manifest(group, matrix, times):
    body = j.manifest([], {})
    body["sources"].update(j.evaluator.sources("m18"))
    body["sources"]["tools/release_replay.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    for name in (
        "sim/controller.py", "tools/release_clock.py", "tools/shadow_clock.py",
        "microduck_lab/shadow.py", "edge/task_control.py",
    ):
        body["sources"][name] = sha256((protocol.ROOT / name).read_bytes()).hexdigest()
    body.update(
        group=group, expected=len(tasks(times)), logical=len(matrix) * 6,
        matrix=matrix, matrix_sha=j.key(matrix), step_ns=STEP,
        references={str(n): j.plans.digest(table(n)) for n in FIXED},
        counterfactual=True,
    )
    return body


def summarize(matrix, rows):
    lookup = {(x["timing_sha"], x["n"], x["terrain"]): x for x in rows}
    counts = {}
    for row in rows:
        for tag in row["labels"]:
            case = matrix[tag["index"]]
            ref = lookup[case["ideal"], row["n"], row["terrain"]]
            bad, old = bool(row["physical"]), bool(ref["physical"])
            label = f'{case["number"]} {case["mode"]} {case["arm"]} {row["n"]}'
            stats = counts.setdefault(label, Counter())
            stats["cases"] += 1
            stats["physical_failed"] += int(bad)
            stats["time_recheck"] += int(tag["time_status"] == "RECHECK")
            stats["recovered"] += int(old and not bad)
            stats["lost"] += int(not old and bad)
    recheck = any(v["physical_failed"] or v["time_recheck"] for v in counts.values())
    return dict(
        status="RECHECK" if recheck else "SIMULATION_ONLY",
        comparisons=counts, rollouts=len(rows), logical=len(matrix) * 6,
        hardware_output=False, authorizes_motion=False, counterfactual=True,
    )


def review(folder, records):
    saved, rows = stride_review.read_log(folder)
    group = saved["group"]
    matrix, times = design(group, records)
    require(
        protocol.pack(saved) == protocol.pack(manifest(group, matrix, times)),
        "changed source, timing or recipe",
    )
    for item, row in zip(tasks(times), rows, strict=True):
        expected = evaluate(item, row["metrics"])
        expected["labels"] = labels(matrix, expected)
        require(protocol.pack(expected) == protocol.pack(row), "inconsistent verdict")
    return summarize(matrix, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--review", type=Path)
    parser.add_argument("--group", choices=("scan", "fixed", "independent"))
    parser.add_argument("--records", nargs=3, type=Path)
    parser.add_argument("--workers", choices=(1, 2), type=int)
    opts = parser.parse_args()
    if opts.review and (opts.workers or opts.group):
        parser.error("review takes only the log and original records")
    if opts.out and (not opts.group or opts.out.exists()):
        parser.error("choose a group and a new directory")
    try:
        if opts.out:
            matrix, times = design(opts.group, opts.records)
            recipe = manifest(opts.group, matrix, times)
            j.engine.build()
            with (
                protocol.Log(opts.out, recipe) as log,
                ProcessPoolExecutor(
                    max_workers=opts.workers or 1, mp_context=mp.get_context("fork")
                ) as pool,
            ):
                for i, row in enumerate(pool.map(simulate, tasks(times)), 1):
                    row["labels"] = labels(matrix, row)
                    log.append(row)
                    if i % 100 == 0:
                        print(i, recipe["expected"], file=sys.stderr, flush=True)
        result = review(opts.out or opts.review, opts.records)
        print(protocol.pack(result))
        return int(result["status"] == "RECHECK")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        print("STOP", error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
