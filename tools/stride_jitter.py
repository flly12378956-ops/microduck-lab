"""Paired S43 command receipt jitter. Offline only, no hardware interface."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import platform
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import stride_dispatch as dispatch, stride_fast as engine
from sim import stride_plans as plans, stride_routes as routes
from sim import stride_score as score, stride_stream as stream
from sim.drive_margin import DriveMargin
from tools import stream_trial as evaluator, stride_review, stride_run
from tools import stride_trial as protocol
from tools.stride_review import require

SEEDS = tuple(range(2026123101, 2026123113))
KINDS = ("slow", "burst", "random")
FLOORS = (0, 4, 5, 6)
TERRAINS = ("level", "pulse", "strip")
TICKS = 10 * np.arange(1400, dtype=np.int64)
TICKS.flags.writeable = False
FIXED = {
    12: "11a70d8da9e3a12ab42c978444c48692667a0ac93a271051922d1f80701666ea",
    6: "d5d68088ad45a2efbc6c3d9d734fa28b0f533c687da822c437961db23c832c70",
}


def key(item):
    return sha256(protocol.pack(item).encode("ascii")).hexdigest()


def digest(timestamps):
    return sha256(timestamps.astype("<i8", copy=False).tobytes()).hexdigest()


@lru_cache(maxsize=1)
def jobs():
    cases = {j.run.row: j for j in stream.select("timing") if 49 <= j.run.row <= 54}
    for i, terrain in enumerate(TERRAINS, 49):
        a, b = cases[i], cases[i + 3]
        require(
            a.run.case == b.run.case
            and a.run.case["terrain"] == terrain
            and a.run.case["delay_ms"] == 4
            and a.variant == b.variant == "r2"
            and a.run.drive == b.run.drive == DriveMargin()
            and a.channel == b.channel == stream.Channel(4, 1, 1)
            and (a.jitter, b.jitter) == (1, 2),
            "unexpected timing fixture",
        )
    for n, h in FIXED.items():
        require(plans.digest(routes.plan("s43", n)) == h, "reference changed")
    return cases


@lru_cache(maxsize=80)
def arrivals(kind, amp, seed):
    """Integer ms relative to the start of a simulated episode."""
    if (kind, amp, seed) == ("zero", 0, 0):
        t = TICKS + 4
    elif kind == "standard" and amp in (1, 2) and seed == 0:
        t = stream.delivery(jobs()[49 + 3 * (amp - 1)])
    else:
        require(kind in KINDS and seed in SEEDS and amp in (1, 2), "unknown stream")
        seq = np.random.SeedSequence([seed, KINDS.index(kind) + 101])
        rng = np.random.Generator(np.random.PCG64(seq))
        if kind == "slow":
            # Seven 2-second triangular cycles, phase chosen before the motion.
            q = (np.arange(1400) + int(rng.integers(0, 200))) % 200
            delta = np.rint(amp * (np.minimum(q, 200 - q) / 50.0 - 1)).astype(np.int64)
        elif kind == "burst":
            # One 30 ms delay cluster and a symmetric recovery per second.
            delta = np.zeros(1400, dtype=np.int64)
            for block in range(14):
                a = 100 * block + int(rng.integers(2, 93))
                delta[a : a + 3] = amp
                delta[a + 3 : a + 6] = -amp
        else:
            # Identical quantile draws for the two amplitude bounds.
            delta = (rng.random(1400) * (2 * amp + 1)).astype(np.int64) - amp
        t = TICKS + 4 + delta
    t.flags.writeable = False
    return t


class Receiver:
    """Post-receipt release in a shared simulated clock, one packet at a time."""

    def __init__(self, floor):
        if type(floor) is not int or floor not in FLOORS:
            raise ValueError("unknown release floor")
        self.floor = floor
        self.next = 0
        self.last = -1

    def put(self, k, issued, received):
        if (
            any(type(v) is not int for v in (k, issued, received))
            or k != self.next
            or k >= 1400
            or issued != 10 * k
            or not issued <= received <= issued + 6
            or received <= self.last
        ):
            raise ValueError("missing, reordered or out-of-budget packet")
        self.last = max(received, issued + self.floor)
        self.next += 1
        return self.last

    def finish(self):
        if self.next != 1400:
            raise ValueError("missing tail")


@lru_cache(maxsize=320)
def schedule(kind, amp, seed, floor):
    receiver = Receiver(floor)
    actual = np.array(
        [
            receiver.put(k, 10 * k, t)
            for k, t in enumerate(arrivals(kind, amp, seed).tolist())
        ],
        dtype=np.int64,
    )
    receiver.finish()
    engine.schedule(4, actual)
    actual.flags.writeable = False
    return actual


def design():
    """Retain all pair IDs. Only share a fixed trial with identical effective times."""
    jobs()
    streams = [("zero", 0, 0), ("standard", 1, 0), ("standard", 2, 0)]
    streams += [(k, a, s) for k in KINDS for a in (1, 2) for s in SEEDS]
    matrix, work = [], {}
    for kind, amp, seed in streams:
        rx = arrivals(kind, amp, seed)
        for floor in FLOORS:
            applied = schedule(kind, amp, seed, floor)
            gaps, lag, wait = np.diff(applied), applied - TICKS, applied - rx
            for terrain in TERRAINS:
                for n, h in FIXED.items():
                    item = dict(
                        kind=kind, amp=amp, seed=seed, floor=floor, terrain=terrain,
                        n=n, walk=h, rx_sha=digest(rx), apply_sha=digest(applied),
                        span=[int(gaps.min()), int(gaps.max())],
                        latency=[int(lag.min()), int(lag.max())],
                        mean_wait_ms=float(wait.mean()), max_wait_ms=int(wait.max()),
                    )
                    item["physical"] = key([n, h, terrain, item["apply_sha"]])
                    item["id"] = key(item)
                    matrix.append(item)
                    work.setdefault(item["physical"], item)
    return matrix, work


class Prescribed:
    """Reference only. A fixed request at 5400 ms tests the existing six-step fork."""

    def __init__(self, n):
        if type(n) is not int or n not in FIXED:
            raise ValueError("unknown branch")
        self.n = n
        self.last = -1
        self.seen = self.emitted = self.oldest = 0
        self.sw = None
        self.walk = routes.plan("s43", 12)

    def ingest(self, k, gyro, ready):
        if (
            k != self.seen
            or type(ready) is not int
            or not 5 * k <= ready <= 5 * k + 10
            or ready <= self.last
            or gyro.shape != (3,)
            or not np.isfinite(gyro).all()
        ):
            raise ValueError("invalid gyro packet")
        self.seen += 1
        self.last = ready

    def decide(self, k):
        if (
            k != self.emitted
            or self.last > 10 * k
            or not max(0, 2 * k - 1) <= self.seen <= 2 * k + 1
        ):
            raise ValueError("invalid decision timing")
        self.emitted += 1
        if self.seen:
            self.oldest = max(self.oldest, 10 * k - 5 * (self.seen - 1))
        if self.n == 6 and k == 540:
            n, alt = routes.choose("s43", k)
            first, sent = plans.first(alt, self.walk)
            require(n == 6 and (first, sent) == (6260, 6300), "changed fork")
            self.walk = alt
            self.sw = (10 * k, first, sent)
        return self.walk[k].copy()

    def finish(self):
        if self.emitted != 1400 or self.seen < 2799:
            raise ValueError("short sensor stream")

    def status(self):
        state = stride_run.Diagnostic("e3").status()
        if self.sw:
            t, first, sent = self.sw
            state.update(
                planned_steps=6, trigger_ms=t, switched=True, fork_ms=first,
                tick_fork_ms=sent, reason="fixed_test_request",
            )
        state.update(
            max_sample_age_ms=self.oldest, consumed_samples=self.seen, issued=self.emitted
        )
        return state


def times(item):
    return schedule(item["kind"], item["amp"], item["seed"], item["floor"])


def simulate(item):
    job = jobs()[49 + TERRAINS.index(item["terrain"])]
    signals = stream.signals(job)
    control = dispatch.Queue(Prescribed(item["n"]), signals.channel)
    trial = engine.rollout(
        job.run, control, signals.even, signals.odd, job.variant, arrivals=times(item)
    )
    if trial.sim.stop_time is None:
        control.finish()
    metrics, summary = evaluator.measure(trial, control, times(item), False, "s43")
    n = summary["planned"]
    errors = sorted(set(metrics["duration_reasons"] + routes.exact_errors(
        metrics["landing_exact_mm"], metrics["slip_exact_mm"], n
    )))
    return dict(
        physical=item["physical"], terrain=item["terrain"], n=item["n"],
        delivery_sha=digest(times(item)), commands_sha=plans.digest(trial.sim.controls),
        errors=errors, summary=summary, metrics=metrics, guarded=False,
        hardware_output=False, authorizes_motion=False,
    )


def check(item, row):
    m = row["metrics"]
    sw = m["switch"]
    n = sw["planned_steps"]
    count = m["samples"]
    expected = routes.plan("s43", item["n"])
    first, sent = plans.first(expected[:count], routes.plan("s43", 12))
    trigger = 5400 if item["n"] == 6 and count > 540 else None
    require(
        row["physical"] == item["physical"]
        and row["terrain"] == item["terrain"]
        and row["n"] == item["n"]
        and row["delivery_sha"] == item["apply_sha"]
        and row["commands_sha"] == plans.digest(expected[:count])
        and row["hardware_output"] is row["authorizes_motion"] is False
        and row["guarded"] is m["protected"] is m["hardware_output"] is False
        and m["full_clean"] is m["branch_ok"] is m["hold_ok"] is False
        and sw["trigger_ms"] == trigger
        and sw["switched"] == (trigger is not None)
        and n == (6 if trigger is not None else 12)
        and sw["issued"] == count
        and 1 <= count <= 1400
        and sw["protected"] is False
        and m["requested"] == 12
        and 0 <= sw["max_sample_age_ms"] <= 10
        and 1 <= sw["queue_depth"] <= 3
        and 0 <= sw["consumed_samples"] <= sw["generated_samples"] <= 2800
        and (
            m["stop_s"] is not None
            or (count == 1400 and sw["consumed_samples"] == 2800)
        ),
        "wrong trajectory, clock or protection flag",
    )
    limit = 1000 * m["stop_s"] if m["stop_s"] is not None else 10 * count
    bad, raw, applied = evaluator.timing(sw, first, sent, times(item), limit, None)
    faults = score.reasons(m, n)
    physical = sorted(set(faults + routes.exact_errors(
        m["landing_exact_mm"], m["slip_exact_mm"], n
    )))
    errors = sorted(set(physical + bad))
    require(
        first == m["first_float_goal_ms"]
        and sent == m["first_changed_goal_ms"]
        and raw == m["first_float_applied_ms"]
        and applied == m["first_applied_ms"]
        and faults == m["duration_reasons"]
        and m["steps_mm"] == [round(x, 5) for x in m["landing_exact_mm"]]
        and m["physical_screen"] is (not physical)
        and row["errors"] == physical
        and m["extended_failures"] == errors
        and row["summary"] == dict(
            outcome=evaluator.label(n, errors, False), errors=errors,
            planned=n, trigger=trigger, applied=applied,
        ),
        "timing or physical verdict mismatch",
    )


def twist_time(metrics):
    """A joined peak time is not a first crossing."""
    if metrics["first_over_ms"] is not None:
        return "raw", metrics["first_over_ms"]
    spans = [x for x in metrics["filled"]["intervals"] if x["twist_deg"] > 0.5]
    if spans:
        return "joined_peak", min(x["max_yaw_ms"] for x in spans)
    return "unknown", None


def summarize(matrix, data):
    # Controls at zero jitter and the original delivery pattern stay separate.
    controls, paired, failures = [], {}, []
    for item in matrix:
        n, amp, floor = item["n"], item["amp"], item["floor"]
        kind, terrain = item["kind"], item["terrain"]
        row = data[item["physical"]]
        errors = row["errors"]
        if kind not in KINDS:
            stamp = twist_time(row["metrics"]) if "twist" in errors else None
            controls.append([n, kind, amp, floor, terrain, row["summary"]["errors"], stamp])
            continue
        name = f"{n} steps, +/-{amp} ms, floor {floor} ms"
        c = paired.setdefault(name, dict(
            pairs=0, failed=0, recovered=0, lost=0, timing_errors=0,
            reasons=Counter(), terrain=Counter(), pattern=Counter(),
            mean_wait_ms=0.0, max_wait_ms=0, effective=set(),
        ))
        raw = digest(schedule(kind, amp, item["seed"], 0))
        baseline = data[key([n, item["walk"], terrain, raw])]["errors"]
        c["pairs"] += 1
        c["effective"].add(item["physical"])
        c["failed"] += int(bool(errors))
        c["recovered"] += int(bool(baseline) and not errors)
        c["lost"] += int(not baseline and bool(errors))
        c["timing_errors"] += int(row["summary"]["errors"] != errors)
        c["mean_wait_ms"] += item["mean_wait_ms"]
        c["max_wait_ms"] = max(c["max_wait_ms"], item["max_wait_ms"])
        if errors:
            c["reasons"].update(errors)
            c["terrain"][terrain] += 1
            c["pattern"][kind] += 1
            stamp = twist_time(row["metrics"]) if "twist" in errors else None
            failures.append([n, amp, floor, kind, item["seed"], terrain, errors, stamp])
    for c in paired.values():
        c["effective"] = len(c["effective"])
        c["mean_wait_ms"] /= c["pairs"]
    return dict(
        hardware_output=False, authorizes_motion=False, physical_runs=len(data),
        pairs=paired, reference_controls=controls, failures=failures,
    )


def manifest(matrix, work):
    sources = evaluator.sources("s43_open")
    sources["tools/stride_review.py"] = sha256(Path(stride_review.__file__).read_bytes()).hexdigest()
    sources["tools/stride_jitter.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(
        expected=len(work), matrix=matrix, matrix_sha=key(matrix),
        timing_inputs=[asdict(x) for x in jobs().values()],
        python=platform.python_version(), numpy=np.__version__,
        mujoco=engine.mj.__version__, sources=sources,
        hardware_output=False, authorizes_motion=False,
    )


def review(folder):
    header, records = stride_review.read_log(folder)
    matrix, work = design()
    require(protocol.pack(header) == protocol.pack(manifest(matrix, work)), "changed run")
    for item, row in zip(work.values(), records, strict=True):
        check(item, row)
    return summarize(matrix, {row["physical"]: row for row in records})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--review", type=Path)
    p.add_argument("--workers", type=int, choices=(1, 2))
    a = p.parse_args()
    if a.review:
        if a.workers is not None:
            p.error("--workers is for simulation only")
        print(protocol.pack(review(a.review)))
        return
    if a.out.exists():
        p.error("choose a new output directory")
    matrix, work = design()
    engine.build()
    with (
        protocol.Log(a.out, manifest(matrix, work)) as log,
        ProcessPoolExecutor(
            max_workers=a.workers or 1, mp_context=mp.get_context("fork")
        ) as pool,
    ):
        for k, row in enumerate(pool.map(simulate, work.values()), 1):
            log.append(row)
            if k % 100 == 0:
                print(k, len(work), flush=True)
    print(protocol.pack(review(a.out)))


if __name__ == "__main__":
    main()
