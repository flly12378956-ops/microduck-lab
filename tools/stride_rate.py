"""Offline timing experiments with fixed S43 plans. No hardware or output API."""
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

from sim import plant, stride_fast as engine, stride_plans as plans
from tools import stride_host as host, stride_jitter as clock
from tools import stride_review, stride_trial as protocol
from tools.stride_review import require

SEEDS = tuple(range(260105001, 260105013))
MODES = ("hold", "local", "direct")
FLOORS = {"gate1": 1, "gate2": 2}
GRID = np.arange(2800, dtype=np.int64) * 5
GRID.flags.writeable = False
CONTROLS = (("zero", 0, 0), ("standard", 1, 0), ("standard", 2, 0))


def cases(group):
    if group == "controls":
        return list(CONTROLS)
    if group not in ("development", "validation"):
        raise ValueError("unknown experiment")
    seeds = clock.SEEDS if group == "development" else SEEDS
    normal = [
        (kind, amp, seed)
        for kind in clock.KINDS for amp in (1, 2)
        for seed in (seeds if kind == "random" else seeds[:4])
    ]
    return normal + [("mixed", 2, seed) for seed in seeds]


def modes(case):
    return MODES + tuple(FLOORS) if case[0] == "mixed" else MODES


def sequence(kind, amp, seed):
    """Generate post-release delay and host lateness, in integer milliseconds."""
    if type(seed) is not int or type(amp) is not int:
        raise ValueError("integer timing parameters required")
    start = np.zeros(2800, dtype=np.int64)
    if (kind, amp, seed) in CONTROLS:
        delta = clock.arrivals(kind, amp, seed) - clock.TICKS
        return np.repeat(delta, 2), start
    if (
        kind not in clock.KINDS + ("mixed",) or amp not in (1, 2)
        or seed not in clock.SEEDS + SEEDS or (kind == "mixed" and amp != 2)
    ):
        raise ValueError("unknown timing stream")

    def generator(branch):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, branch])))

    def draw(bound, branch):
        u = generator(branch).random(1400)
        return (u * (2 * bound + 1)).astype(np.int64) - bound

    # Even packets reproduce the old streams. Odd random packets draw separately.
    if kind == "slow":
        phase = 2 * int(generator(101).integers(0, 200))
        ticks = (np.arange(2800) + phase) % 400
        wave = np.minimum(ticks, 400 - ticks) / 100.0 - 1
        delay = 4 + np.rint(amp * wave).astype(np.int64)
    elif kind == "burst":
        delay = np.full(2800, 4, dtype=np.int64)
        rng = generator(102)
        for block in range(14):
            k = 200 * block + 2 * int(rng.integers(2, 93))
            delay[k : k + 6] += amp
            delay[k + 6 : k + 12] -= amp
    else:
        bound = 1 if kind == "mixed" else amp
        delay = np.empty(2800, dtype=np.int64)
        delay[0::2] = draw(bound, 103)
        delay[1::2] = draw(bound, 104)
        if kind == "mixed":
            start[0::2] = 1 + draw(1, 105)
            start[1::2] = 1 + draw(1, 106)
            delay += 3
        else:
            delay += 4
    return delay, start


def release_ms(mode, slot, ready):
    """A hypothetical host lower bound. No access to the post-release delay."""
    if (
        mode not in FLOORS or type(slot) is not int or type(ready) is not int
        or slot % 10 or not 0 <= slot < 14000 or not slot <= ready <= slot + 2
    ):
        raise ValueError("invalid host timing")
    return max(ready, slot + FLOORS[mode])


def clocks(case, mode):
    """Times of packets released on the host and setpoints applied in simulation."""
    if mode not in modes(case):
        raise ValueError("unsupported clock")
    delay, start = sequence(*case)
    tx = GRID + start
    if mode != "direct":
        tx, delay = tx[::2], delay[::2]
    if mode in FLOORS:
        tx = np.array(
            [release_ms(mode, i * 10, int(t)) for i, t in enumerate(tx)], dtype=np.int64
        )
    at = tx + delay
    if mode == "local":
        # The receiver applies one midpoint, then one endpoint 5 ms later.
        at = np.repeat(at, 2)
        at[1::2] += 5
    return tx, at


def clocks_sha(group, *, extended=False):
    return clock.key([
        (x, mode, clock.digest(tx), clock.digest(at))
        for x in cases(group) for mode in (modes(x) if extended else MODES)
        for tx, at in [clocks(x, mode)]
    ])


def midpoint(k, prev, goal):
    if k < 2:
        return goal.copy()
    a = np.rint(prev / plant.TICK)
    b = np.rint(goal / plant.TICK)
    return np.rint((a + b) / 2) * plant.TICK


@lru_cache(maxsize=10, typed=True)
def events(n, mode):
    """Offline reconstruction for the audit only."""
    original = host.table("s43", n)
    if mode == "hold" or mode in FLOORS:
        return original
    if mode not in ("local", "direct"):
        raise ValueError("unsupported mode")
    cmds = np.repeat(original, 2, axis=0)
    for k in range(2, 1400):
        cmds[2 * k] = midpoint(k, original[k - 1], original[k])
    cmds.flags.writeable = False
    return cmds


def map_slots(at, mode):
    """Rebase indices into a small view per 5 ms window of the existing C kernel."""
    grid = GRID if mode in ("local", "direct") else clock.TICKS
    if (
        mode not in MODES + tuple(FLOORS) or not isinstance(at, np.ndarray)
        or at.dtype.kind != "i" or at.shape != grid.shape
        or (at < grid).any() or (at > grid + 6).any() or (np.diff(at) <= 0).any()
    ):
        raise ValueError("bad event schedule")
    idx = np.searchsorted(at.astype(np.int64) * 2, np.arange(28000), side="right")
    idx = idx.reshape(2800, 10)
    # In the first 20 ms every available setpoint is the key pose. Checked below.
    idx[:4] = 0
    offset = idx[:, 0].copy()
    order = (idx - offset[:, None]).astype(np.int32)
    old_limit = np.arange(2800) // 2 + 1
    available = np.arange(2800) + 1 if len(at) == 2800 else old_limit
    require(
        (order >= 0).all() and (order <= 2).all()
        and (order <= old_limit[:, None]).all()
        and (idx <= available[:, None]).all(),
        "unavailable target",
    )
    return order.ravel(), offset


def integrate(job, queue, signals, mode, at):
    """Retain the original kernel, gyro queue, integration and footprint screen."""
    if mode not in ("local", "direct"):
        return engine.rollout(
            job.run, queue, signals.even, signals.odd, job.variant, arrivals=at
        )
    engine.check_trace(signals.even)
    engine.check_trace(signals.odd)
    order, offset = map_slots(at, mode)
    step = engine.build()
    args = engine.options(job.run)
    row = job.run.case
    model = engine.r2_inertia.model(
        job.variant, row.get("delta_g", 0), row.get("trunk_shift_mm", (0, 0, 0))
    )
    engine.validate(model)
    d = engine.mj.MjData(model)
    d.qpos[:] = model.key_qpos[0]
    engine.mj.mj_forward(model, d)
    model.geom_friction[:, 0] = args[1]
    if args[0] == 2:
        model.geom_friction[0, 0] = 0.005
    goals = np.zeros((1400, 10))
    actions = np.zeros((2801, 10))
    actions[0] = model.key_ctrl[0]
    out = np.zeros((1400, 43))
    raw = np.empty((14000, 28))
    gyro = np.empty((1400, 3))
    stop = None

    def window(t, view):
        return step(
            model._address, d._address, t, args.ctypes.data, order.ctypes.data,
            view.ctypes.data, out.ctypes.data, raw.ctypes.data,
        )

    if window(-1, actions):
        raise RuntimeError("cannot start F00 integration")
    for t in range(2800):
        k = t // 2
        reading = np.rad2deg(d.sensordata[:3])
        if t % 2 == 0:
            gyro[k] = reading + signals.even[k]
            goals[k] = queue.tick(k, gyro[k].copy(), None)
            actions[t + 1] = midpoint(k, goals[max(k - 1, 0)], goals[k])
        else:
            queue.observe_half(k, reading + signals.odd[k])
            actions[t + 1] = goals[k]
        if t < 4 and not np.array_equal(actions[t + 1], actions[0]):
            raise ValueError("changed key pose")
        # Only commands through this half-slot exist. map_slots checks every index.
        status = window(t, actions[offset[t] : t + 2])
        if status < 0:
            raise RuntimeError(f"invalid window status {status}")
        if status:
            stop = round(float(d.time), 4)
            break
    count = k + 1
    out = out[:count]
    raw = raw[:10 * count - (9 if stop is not None else 0)]
    require(
        np.isfinite(out).all() and np.isfinite(raw).all()
        and not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied),
        "invalid simulation state",
    )
    require(
        np.array_equal(actions[1 : t + 2], events(queue.status()["planned_steps"], mode)[:t + 1]),
        "unexpected half-slot commands",
    )
    loads, footprint, audit = engine.measurements(raw)
    tilt = np.rad2deg(np.arccos(np.clip(out[:, 30], -1, 1)))
    sim = plant.Rollout(
        out[:, :17].copy(), gyro[:count], loads, tilt, out[:, 17:27].copy(),
        goals[:count].copy(), out[:, 27:30].copy(), float(model.body_mass.sum()),
        int(out[:, 31].sum()), stop, int(sum(w.number for w in d.warning)), footprint,
    )
    return SimpleNamespace(sim=sim, model=model, audit=audit)


def check_actions(n, mode, count, at, limit):
    """Check output timing separately from the 100 Hz planner's branch."""
    actual = events(n, mode)[:count]
    baseline = events(12, mode)[:count]
    q = np.rint(actual / plant.TICK)
    reference = np.rint(baseline / plant.TICK)
    stride = 2 if mode in ("local", "direct") else 1

    def difference(s, order=1):
        d = q[s:] - q[:-s]
        if order == 2:
            d = d[s:] - d[:-s]
        return int(np.max(np.abs(d), initial=0))

    v, a = difference(stride), difference(stride, 2)
    short = difference(1) if stride == 2 else None
    quick = difference(1, 2) if stride == 2 else None
    faults = []
    if v > 8 or a > 3 or np.max(np.abs(q)) > 512 or (short or 0) > 4:
        faults.append("quantization")

    def first(change):
        idx = np.flatnonzero(np.any(change, axis=1))
        if not idx.size:
            return None, None
        i = int(idx[0])
        return i * (10 // stride), (int(at[i]) if at[i] < limit else None)

    raw, changed = first(actual != baseline)
    issued, applied = first(q != reference)
    if n == 6 and (
        changed is None or applied is None or raw < 6260 or issued != 6300
    ):
        faults.append("output_transition")
    late = np.flatnonzero(at[:count] >= limit)
    if len(late) and (not late[0] or not np.all(actual[late] == actual[late[0] - 1])):
        faults.append("late_target")
    return faults, dict(
        diff10=v, acc10=a, diff5=short, acc5=quick, output_float_slot_ms=raw,
        output_float_applied_ms=changed, output_slot_ms=issued, output_applied_ms=applied,
        late_duplicates=0 if "late_target" in faults else len(late),
        events_sent=count, events_applied=count - len(late), output_sha=plans.digest(actual),
    )


def evaluate(item, metrics):
    mode, requested, case, terrain = item
    tx, at = clocks(case, mode)
    sw = metrics["switch"]
    n, count = sw["planned_steps"], metrics["samples"]
    normal = host.table("s43", 12)
    expected = host.table("s43", requested)[:count]
    first, goal = plans.first(expected, normal)
    trigger = 5400 if requested == 6 and count > 540 else None
    stop = metrics["stop_s"]
    require(
        1 <= count <= 1400 and sw["issued"] == count
        and sw["trigger_ms"] == trigger and sw["switched"] == (trigger is not None)
        and n == (6 if trigger is not None else 12)
        and 0 <= sw["consumed_samples"] <= sw["generated_samples"] <= 2800
        and 0 <= sw["max_sample_age_ms"] <= 10 and 1 <= sw["queue_depth"] <= 3
        and (stop is not None or (count == 1400 and sw["consumed_samples"] == 2800))
        and sw["protected"] is metrics["hardware_output"] is False,
        "unexpected controller or sensor evidence",
    )
    limit = stop * 1000 if stop is not None else count * 10
    double = mode in ("local", "direct")
    arrival = at[::2] if double else at
    timing, _, _ = clock.evaluator.timing(sw, first, goal, arrival, limit, None)
    # The kernel can terminate only at the first substep of a 10 ms decision.
    issued = 2 * count - int(stop is not None) if double else count
    extra, diagnostics = check_actions(requested, mode, issued, at, limit)
    timing += extra
    physical = sorted(set(clock.score.reasons(metrics, n) + clock.routes.exact_errors(
        metrics["landing_exact_mm"], metrics["slip_exact_mm"], n
    )))
    require(
        metrics["duration_reasons"] == clock.score.reasons(metrics, n)
        and metrics["steps_mm"] == [round(d, 5) for d in metrics["landing_exact_mm"]],
        "inconsistent physical measurements",
    )
    grid = GRID if double else clock.TICKS
    return dict(
        item=[mode, requested, list(case), terrain], timing=timing, physical=physical,
        errors=sorted(set(timing + physical)), metrics=metrics, hardware_output=False,
        authorizes_motion=False, release_sha=clock.digest(tx), applied_sha=clock.digest(at),
        goal_sha=plans.digest(expected), goal_float_ms=first, goal_tick_ms=goal,
        packets=len(tx), min_gap_ms=int(np.diff(at).min()), max_gap_ms=int(np.diff(at).max()),
        min_delay_ms=int((at - grid).min()), max_delay_ms=int((at - grid).max()),
        delay_sum_ms=int((at - grid).sum()), **diagnostics,
    )


def simulate(item):
    mode, n, case, terrain = item
    job = clock.jobs()[49 + clock.TERRAINS.index(terrain)]
    signals = clock.stream.signals(job)
    queue = clock.dispatch.Queue(host.Player("s43", n), signals.channel)
    trial = integrate(job, queue, signals, mode, clocks(case, mode)[1])
    if trial.sim.stop_time is None:
        queue.finish()
    state = queue.status()
    metrics = clock.score.motion(trial, state["planned_steps"])
    metrics.update(
        switch=state, landing_exact_mm=trial.audit["landing_exact_mm"],
        slip_exact_mm=trial.audit["slip_exact_mm"],
    )
    row = evaluate(item, metrics)
    require(row["goal_sha"] == plans.digest(trial.sim.controls), "unexpected targets")
    return row


def check(item, row):
    expected = evaluate(item, row["metrics"])
    require(protocol.pack(row) == protocol.pack(expected), "inconsistent verdict")


def inputs(group):
    return [
        (mode, n, case, terrain)
        for case in cases(group) for n in (12, 6) for terrain in clock.TERRAINS
        for mode in modes(case)
    ]


def manifest(group):
    items = inputs(group)
    body = clock.manifest([], {})
    body.pop("matrix")
    body.pop("matrix_sha")
    for name, file in (("stride_host", host.__file__), ("stride_rate", __file__)):
        body["sources"][f"tools/{name}.py"] = sha256(Path(file).read_bytes()).hexdigest()
    body.update(
        expected=len(items), group=group, item_sha=clock.key(items),
        clock_sha=clocks_sha(group), extended_sha=clocks_sha(group, extended=True),
        trajectories={
            mode: {str(n): plans.digest(events(n, mode)) for n in (6, 12)}
            for mode in MODES + tuple(FLOORS)
        },
    )
    return body


def summarize(rows):
    paired, details, lookup = {}, [], {}
    for row in rows:
        mode, n, case, terrain = row["item"]
        key = n, tuple(case), terrain
        require(mode not in lookup.setdefault(key, {}), "duplicate record")
        lookup[key][mode] = bool(row["errors"])
        if row["errors"]:
            time = clock.twist_time(row["metrics"]) if "twist" in row["errors"] else None
            details.append([row["item"], row["errors"], time])
    for (n, case, _), flags in lookup.items():
        kind, amp, _ = case
        require(set(flags) == set(modes(case)), "missing method")
        counts = paired.setdefault(f"{n} steps, {kind}, +/-{amp} ms", Counter())
        counts["pairs"] += 1
        for mode in modes(case):
            counts[mode] += int(flags[mode])
            if mode != "hold":
                counts[mode + "_recovered"] += int(flags["hold"] and not flags[mode])
                counts[mode + "_lost"] += int(flags[mode] and not flags["hold"])
    return dict(
        errors_per_mode=paired, failures=details,
        hardware_output=False, authorizes_motion=False,
    )


def review(folder):
    header, rows = stride_review.read_log(folder)
    group = header["group"]
    require(protocol.pack(header) == protocol.pack(manifest(group)), "changed recipe or source")
    for item, row in zip(inputs(group), rows, strict=True):
        check(item, row)
    return summarize(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--review", type=Path)
    parser.add_argument("--group", choices=host.SETS)
    parser.add_argument("--workers", choices=(1, 2, 3), type=int)
    args = parser.parse_args()
    if args.review:
        if args.workers or args.group:
            parser.error("review only accepts the saved directory")
        print(protocol.pack(review(args.review)))
        return
    if args.out.exists():
        parser.error("choose a new output folder")
    group = args.group or "controls"
    engine.build()
    with (
        protocol.Log(args.out, manifest(group)) as log,
        ProcessPoolExecutor(
            max_workers=args.workers or 1, mp_context=mp.get_context("fork")
        ) as pool,
    ):
        for i, row in enumerate(pool.map(simulate, inputs(group)), 1):
            log.append(row)
            if i % 100 == 0:
                print(i, log.manifest["expected"], flush=True)
    print(protocol.pack(review(args.out)))


if __name__ == "__main__":
    main()
