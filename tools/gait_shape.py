"""Frozen Veto; only the independent model reference and simulated motion change."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import mujoco as mj

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import plant
from tools import (
    gyro_forecast as lab,
    gyro_match as gm,
    gyro_veto as gv,
    late_settle as late,
)
from tools import forecast_scenarios as fs

PREVIOUS = (
    (509, 37, (2, 2, -2, 0, 0, 2, -2, 0, 0, 0)),
    (463, 14, (0, 3, 0, 0, 0, 0, 1, 0, 0, 0)),
    (568, 16, (0, 0, 0, 0, 0, 1, 2, 0, 2, 0)),
)
EVENTS = PREVIOUS + ((474, 5, (0, 0, 0, 0, 0, 0, 0, 0, -1, 0)),)
BRAKE = (538, 14, (0, 0, -6, 0, 0, 0, 0, 0, 0, 0))


def shape(walk, events=EVENTS):
    for pulse in events:
        gm.frozen.pulse(walk, *pulse)


def alternative(bank, bias, sigma, events=EVENTS):
    """Install the same curves in every original detector. No threshold changes."""
    policy = gv.Veto(gm.frozen.loaded.BASE_MODEL(), bank, bias, sigma)
    for channel in (policy.base, policy.matched, policy.extra):
        first = channel.first
        shape(first.walk, events)
        channel.third = late.third_plan(first.walk)
        gm.frozen.pulse(channel.third, *BRAKE)
    return policy


# Third opportunity. The choice sees only the same causal alarm, never contact
# state. The simulator independently checks *whether* both feet really settled.
LAST_FORK = 539
EXTRA_FORK = 542
RETURN_START = 537
RETURN_END = 528
RECENTER_TICKS = 75


def previous_return(walk):
    out = walk.copy()
    u = np.clip(np.arange(len(out) - LAST_FORK) / RECENTER_TICKS, 0.0, 1.0)
    w = (0.5 - 0.5 * np.cos(np.pi * u))[:, None]
    out[LAST_FORK:] = plant.TICK * np.rint(
        ((1.0 - w) * walk[RETURN_START] + w * walk[RETURN_END]) / plant.TICK
    )
    return out


def recover_three(walk, fork=LAST_FORK):
    """Decelerate toward the centre. Keep both differences inside the original envelope."""
    if fork not in (LAST_FORK, EXTRA_FORK):
        raise ValueError("invalid recovery slot")
    out = walk.copy()
    ticks = np.rint(walk / plant.TICK).astype(np.int64)
    u = np.clip(np.arange(len(out) - fork) / RECENTER_TICKS, 0.0, 1.0)
    w = (0.5 - 0.5 * np.cos(np.pi * u))[:, None]
    targets = np.rint((1 - w) * ticks[LAST_FORK] + w * ticks[RETURN_END]).astype(
        np.int64
    )
    bound = 2 if fork == LAST_FORK else 6
    for i in range(fork, fork + 18):
        prev = ticks[i - 1]
        velocity = prev - ticks[i - 2]
        wanted = np.clip(targets[i - fork] - prev, -bound, bound)
        ticks[i] = prev + np.clip(wanted, velocity - 3, velocity + 3)
    ticks[fork + 18 :] = targets[18:]
    if (
        np.max(np.abs(np.diff(ticks, axis=0))) > 8
        or np.max(np.abs(np.diff(ticks, n=2, axis=0))) > 3
    ):
        raise RuntimeError("recovery exceeds simulated differences")
    out[fork:] = ticks[fork:] * plant.TICK
    return out


class LateRecovery:
    """Use only a first alarm in the remaining precomputed command window."""

    def __init__(self, inner, previous_stop=False):
        self.inner = inner
        self.matched = inner.matched
        self.previous_stop = previous_stop
        self.fork = LAST_FORK
        walk = self.matched.first.walk
        self.plans = (
            {LAST_FORK: previous_return(walk)}
            if previous_stop
            else {k: recover_three(walk, k) for k in (LAST_FORK, EXTRA_FORK)}
        )
        self.active = False

    def tick(self, sample, gyro, nominal):
        v = self.inner.tick(sample, gyro, nominal)
        limit = LAST_FORK if self.previous_stop else EXTRA_FORK
        if gv.DECISIONS[-1] < sample <= limit - late.NOTICE and not self.active:
            status = self.inner.status()
            if status["too_late"] and status["trigger_ms"] == sample * 10:
                self.fork = (
                    LAST_FORK if sample + late.NOTICE <= LAST_FORK else EXTRA_FORK
                )
                self.active = True
        return self.plans[self.fork][sample].copy() if self.active else v

    def status(self):
        status = self.inner.status()
        if self.active:
            status.update(
                late_recovery=True,
                missed_earlier_window=True,
                planned_steps=3,
                fork_ms=self.fork * 10,
                switched=True,
                too_late=False,
            )
        return status


def reference(condition, events=EVENTS):
    g, s, d = condition
    m = gm.frozen.loaded.inertial_variant(g, s)
    policy = gm.frozen.Candidate(gm.frozen.loaded.BASE_MODEL())
    shape(policy.walk, events)
    with patch.object(plant, "model", lambda: m):
        trial = plant.run(feedback=policy, delay_ms=d)
    if (
        trial.stop_time is not None
        or trial.warnings
        or len(trial.gyro) != plant.SAMPLES
    ):
        raise RuntimeError("incomplete reference")
    return trial.gyro.copy()


def identity(events=EVENTS):
    walk = gm.frozen.plans(plant.model())[0]
    shape(walk, events)
    data = gm.fingerprint()
    data.update(
        plan_sha256=hashlib.sha256(walk.astype("<f8").tobytes()).hexdigest(),
        events=events,
    )
    return json.loads(json.dumps(data))


def calibrate(out, workers, events=EVENTS):
    curves = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for arr in pool.map(partial(reference, events=events), gm.library_conditions()):
            curves.append(arr)
            if len(curves) % 17 == 0:
                print("整形参考", len(curves), flush=True)
    path = out / "shaped.npy"
    with path.open("xb") as f:
        np.save(f, np.stack(curves), allow_pickle=False)
    with (out / "shaped.json").open("x", encoding="utf8") as f:
        json.dump(
            dict(identity(events), sha256=lab.digest(path)),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


@lru_cache(maxsize=1)
def banks(root, changed, events=EVENTS):
    a = gm.load_bank(root)
    path = changed / "shaped.npy"
    if json.loads((changed / "shaped.json").read_text(encoding="utf8")) != dict(
        identity(events), sha256=lab.digest(path)
    ):
        raise ValueError("incompatible recalibration")
    b = np.load(path, allow_pickle=False, mmap_mode="r")
    if b.shape != a.shape or b.dtype != np.float64 or not np.isfinite(b).all():
        raise ValueError("expected finite independent references")
    if not np.array_equal(a[:, :454], b[:, :454]):
        raise ValueError("pre-change calibration mismatch")
    return a, b


def reserve():
    """Independent off-grid checks. Each configuration is paired on all three terrains."""
    rng = np.random.default_rng(69001831)
    out = []
    for i in range(32):
        shift = np.zeros(3)
        v = float(rng.uniform(0.12, 0.63))
        weight = round(float(rng.uniform(4, 35)), 3) * (-1 if i % 2 else 1)
        if i < 8:
            family = "mass"
        elif i < 16:
            family = "shift"
            shift[i % 3] = v * (-1 if i % 2 else 1)
            weight = 0.0
        elif i < 24:
            family = "mixed"
            shift[(i + 1) % 3] = v * (-1 if i % 4 < 2 else 1)
        else:
            family = "joint"
            shift = rng.uniform(-0.62, 0.62, 3)
        for terrain in gm.frozen.loaded.TERRAIN:
            rec = dict(
                group=family,
                cluster=i,
                terrain=terrain,
                seed=421781 + i,
                noise_dps=round(float(0.25 + 0.055 * (i % 4)), 3),
                bias=[-0.34, 0.29, 0.21],
                delay_ms=(i * 5 + 4) % 9,
                delta_g=weight,
                trunk_shift_mm=shift.round(6).tolist(),
                rho=0.24 if i % 3 else 0.0,
                ramp=[0.09, -0.08, 0.07],
            )
            out.append(rec)
    return out


def fresh():
    """Regression cases, including two failures on an intermediate plan."""
    rng = np.random.default_rng(88704535)
    out = []
    for i in range(40):
        family = ("mass", "shift", "mixed", "joint")[i // 10]
        shift = np.zeros(3)
        weight = round(float(rng.uniform(3, 39)), 3) * (-1 if i % 2 else 1)
        if family in ("shift", "mixed"):
            shift[(i * 2) % 3] = float(rng.uniform(0.1, 0.69)) * (-1 if i % 2 else 1)
        if family == "shift":
            weight = 0.0
        if family == "joint":
            shift = rng.uniform(-0.61, 0.61, 3)
        for terrain in gm.frozen.loaded.TERRAIN:
            out.append(
                dict(
                    group=family,
                    cluster=i,
                    terrain=terrain,
                    seed=719260 + i,
                    noise_dps=(0.23, 0.3, 0.36, 0.41)[i % 4],
                    bias=[0.22, -0.18, -0.33],
                    delay_ms=(i * 7 + 1) % 9,
                    delta_g=weight,
                    trunk_shift_mm=shift.round(6).tolist(),
                    rho=0.19 if i % 3 else 0.0,
                    ramp=[-0.06, 0.08, 0.03] if i % 2 else [0.05, -0.06, 0.01],
                )
            )
    return out


def final_checks(second=False):
    """A sealed test distribution. Do not use to choose the additional correction."""
    r = np.random.default_rng(41703217 if second else 49897133)
    out = []
    for i in range(48):
        family = ("mass", "axis", "offset", "combined")[i // 12]
        mass = round(float(r.uniform(3, 38)), 3) * (-1 if i % 2 else 1)
        shift = np.zeros(3)
        if family != "mass":
            shift[i % 3] = r.choice([-1, 1]) * r.uniform(0.12, 0.7)
        if family == "axis":
            mass = 0.0
        if family == "combined":
            shift = r.uniform(-0.58, 0.58, 3)
        base = dict(
            group=family,
            cluster=i,
            seed=(2140317 if second else 902856) + i,
            noise_dps=round(float(r.uniform(0.22, 0.435)), 3),
            bias=r.uniform(-0.4, 0.4, 3).round(3).tolist(),
            delay_ms=(i * 5 + 2) % 9,
            delta_g=mass,
            trunk_shift_mm=shift.round(6).tolist(),
            rho=(0.27, 0, 0.14)[(i // 3) % 3],
            ramp=r.uniform(-0.09, 0.09, 3).round(3).tolist(),
        )
        for terrain in gm.frozen.loaded.TERRAIN:
            row = dict(base, terrain=terrain)
            if terrain == "pulse":
                row.update(
                    pulse_shift_ms=(-55, 0, 55, 0)[i % 4],
                    pulse_mu=(0.59, 0.619401, 0.645)[(i // 4) % 3],
                )
            out.append(row)
    return out


def experiment(job):
    row, root, changed, cutoff, events, previous_stop = job
    a, b = banks(root, changed, events)
    bias, sigma, noise = fs.inputs(row)
    old = gv.Veto(gm.frozen.loaded.BASE_MODEL(), a, bias, sigma)
    new = LateRecovery(alternative(b, bias, sigma, events), previous_stop)
    left, ca, ga = lab.run_one(row, old, noise, old.matched.first.walk)
    right, cb, gb = lab.run_one(row, new, noise, new.matched.first.walk)
    deadline = gv.DECISIONS[0] * 10
    when = lab.exact_departure(ca, cb)
    if (left["switch"]["planned_steps"] == 2) != (
        right["switch"]["planned_steps"] == 2
    ):
        raise RuntimeError("first fork changed")
    if when is not None and when < 4530:
        raise RuntimeError("early change")
    if left["switch"]["planned_steps"] == 2:
        # Auxiliary alerts can differ after a branch is irrevocably chosen.
        if when is not None or any(left[k] != right[k] for k in left if k != "switch"):
            raise RuntimeError("short branch must be identical")
    if (
        left["switch"]["trigger_ms"] is not None
        and left["switch"]["trigger_ms"] <= deadline
    ):
        if left["switch"]["trigger_ms"] != right["switch"]["trigger_ms"]:
            raise RuntimeError("early alarm changed")
    n = min(len(ga), len(gb))
    observe = n if when is None else min(n, (when + row["delay_ms"]) // 10 + 1)
    if not np.array_equal(ga[:observe], gb[:observe]):
        raise RuntimeError("gyro changed before different controls could have arrived")

    def fingerprint(c, g):
        return hashlib.sha256(
            np.hstack([c[:cutoff], g[:cutoff]]).astype("<f8").tobytes()
        ).hexdigest()

    return dict(
        case=row,
        veto=left,
        shaped=right,
        same_gyro_samples=observe,
        first_pair_difference_ms=when,
        trace_sha256=hashlib.sha256(noise.astype("<f8").tobytes()).hexdigest(),
        signatures=[fingerprint(ca, ga), fingerprint(cb, gb)],
    )


def summarize(records):
    by_mode = lab.aggregate(
        [
            dict(case=row["case"], veto=row["veto"], forecast=row["shaped"])
            for row in records
        ]
    )
    return {k.replace("/forecast", "/shaped"): v for k, v in by_mode.items()}


def evaluate(a):
    events = PREVIOUS if a.previous else EVENTS
    banks(a.bank, a.shape, events)
    previous_stop = a.previous or a.short_window
    tests = {
        "blind": partial(final_checks, True),
        "final": final_checks,
        "fresh": fresh,
        "reserve": reserve,
    }.get(a.suite, lambda: fs.scenarios(a.suite))()
    jobs = [
        (
            row,
            a.bank,
            a.shape,
            (4735 + tests[(i // 3) * 3 + 1].get("pulse_shift_ms", 0) + 9) // 10,
            events,
            previous_stop,
        )
        for i, row in enumerate(tests)
    ]
    trials = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for rec in pool.map(experiment, jobs):
            trials.append(rec)
            if len(trials) % 3 == 0:
                level, pulse, strip = trials[-3:]
                if [t["case"]["terrain"] for t in trials[-3:]] != [
                    "level",
                    "pulse",
                    "strip",
                ]:
                    raise RuntimeError("unpaired terrain order")
                if (
                    len({z["trace_sha256"] for z in trials[-3:]}) != 1
                    or level["signatures"] != pulse["signatures"]
                ):
                    raise RuntimeError("mismatched input or pre-pulse history")
                print(
                    len(trials),
                    "/",
                    len(tests),
                    [t["shaped"]["sides"] for t in trials[-3:]],
                    flush=True,
                )
    result = dict(
        suite=a.suite,
        source="offline_simulation",
        hardware_output=False,
        authorizes_motion=False,
        previous=a.previous,
        short_window=previous_stop,
        numpy=np.__version__,
        mujoco=mj.__version__,
        records=trials,
        counts=summarize(trials),
        sources={
            p.name: lab.digest(p)
            for p in map(
                Path,
                [
                    __file__,
                    lab.__file__,
                    fs.__file__,
                    gv.__file__,
                    gm.__file__,
                    gm.frozen.__file__,
                    plant.__file__,
                    late.__file__,
                ],
            )
        },
        bank_sha=lab.digest(a.bank / "reference.npy"),
        shaped_sha=lab.digest(a.shape / "shaped.npy"),
        gate_dps=gv.EXCESS_LIMIT,
        history=gv.HISTORY,
        decisions=gv.DECISIONS,
        events=events,
        brake=BRAKE,
        recovery=dict(
            fork=LAST_FORK,
            start=RETURN_START if previous_stop else LAST_FORK,
            extension=None if previous_stop else EXTRA_FORK,
            end=RETURN_END,
            duration=RECENTER_TICKS,
            notice=late.NOTICE,
        ),
    )
    lab.write_data(a.out, result)
    for k, v in result["counts"].items():
        print(k, v)
    print("只完成仿真。分开核对原七项、迟报、合并支撑段和实际完成的步数。")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        choices=(
            "grid",
            "core",
            "original",
            "challenge",
            "reserve",
            "fresh",
            "final",
            "blind",
        ),
        required=True,
    )
    p.add_argument(
        "--previous",
        action="store_true",
        help="Reproduce the intermediate plan without the last correction",
    )
    p.add_argument(
        "--short-window",
        action="store_true",
        help="Replay screening prior to bounded recovery",
    )
    p.add_argument("--bank", type=Path, help="flat reference folder from gyro_match.py")
    p.add_argument("--shape", type=Path, help="independent shaped reference folder")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists() or (a.suite != "grid" and (a.bank is None or a.shape is None)):
        p.error("need a new directory and both calibration folders for evaluation")
    a.out.mkdir(parents=True, exist_ok=False)
    if a.suite == "grid":
        calibrate(a.out, a.workers, PREVIOUS if a.previous else EVENTS)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
