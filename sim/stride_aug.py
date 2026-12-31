"""Additional sensor calibration from separate no-noise offline simulations only."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path
import argparse
import time
import numpy as np

from sim import stride_cases as cases, stride_bank as base, stride_routes as routes
from sim import stride_fast as fast, stride_score as score
from tools import stride_trial as protocol, stride_review as review

SEED = 58096717
ROWS = 1296


def reference(plan):
    """Select a calibration motion, independently of the decision policy."""
    if plan == "m26":
        from sim import stride_focus

        return stride_focus.full()
    if plan == "m25":
        from sim import stride_trim

        return stride_trim.full()
    if plan == "m24":
        from sim import stride_posture

        return stride_posture.full()
    if plan == "m21":
        from sim import stride_relief

        return stride_relief.motion(12)
    return routes.plan(plan, 12)


def grid(first=False):
    if first:
        yield from base.grid()
        return
    rng = np.random.default_rng(SEED)
    index = 0
    for lag in range(9):
        for k in range(48):
            common = dict(
                delta_g=round(float(rng.uniform(-60, 60)), 5),
                trunk_shift_mm=rng.uniform(-0.80, 0.80, 3).round(6).tolist(),
                delay_ms=lag,
                mu=round(float(rng.uniform(0.73, 0.89)), 6) if k % 3 else 0.8,
            )
            for terrain in cases.SURFACES:
                row = dict(terrain=terrain, **common)
                if terrain == "pulse":
                    row.update(
                        pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
                        pulse_shift_ms=int(rng.integers(-100, 101)),
                    )
                index += 1
                yield cases.Run("augment", index, row)


def signature(plan, ids, curves):
    if (
        curves.shape != (len(ids), 2800, 3)
        or curves.dtype != np.float64
        or not np.isfinite(curves).all()
        or not 2 <= len(ids) <= ROWS
        or ids.shape != (len(ids),)
        or not np.issubdtype(ids.dtype, np.integer)
        or ids[0] < 1
        or ids[-1] > ROWS
        or not (np.diff(ids) > 0).all()
    ):
        raise ValueError("invalid selection")
    h = sha256(b"md-aug-1")
    h.update(routes.plans.digest(reference(plan)).encode("ascii"))
    h.update(protocol.pack([r.case for r in grid()]).encode("ascii"))
    h.update(ids.astype("<i8").tobytes())
    h.update(curves.astype("<f8").tobytes())
    return h.hexdigest()


def check_rows(inputs, rows, ids, curves):
    if (
        len(rows) != len(inputs)
        or len(ids) != len(curves)
        or [i + 1 for i, r in enumerate(rows) if r["accepted"] is True] != list(ids)
    ):
        raise ValueError("calibration membership mismatch")
    for t, x in zip(inputs, rows, strict=True):
        if any(protocol.pack(x[k]) != protocol.pack(v) for k, v in asdict(t).items()):
            raise ValueError("calibration order mismatch")
    for i, c in zip(ids, curves, strict=True):
        if sha256(c.astype("<f8").tobytes()).hexdigest() != rows[i - 1]["clean_sha"]:
            raise ValueError("sensor data inconsistent with run")


def single(run, *, plan):
    if run.name not in ("fit", "augment") or "seed" in run.case:
        raise ValueError("calibration rows only")
    w = reference(plan)
    zeros = np.zeros((1400, 3))
    trial = fast.rollout(run, score.Fixed(w), zeros, zeros, "r2")
    v = score.motion(trial, 12)
    audit = trial.audit
    extra = routes.exact_errors(audit["landing_exact_mm"], audit["slip_exact_mm"], 12)
    accepted = not (extra or v["duration_reasons"])
    trace = trial.readings() if accepted else None
    h = sha256(trace.astype("<f8").tobytes()).hexdigest() if accepted else None
    return dict(
        **asdict(run),
        accepted=accepted,
        metrics=v,
        exact_errors=extra,
        clean_sha=h,
        telemetry=trial.extra(),
    ), trace


def stamp_for(name, ids, curves, first):
    if first:
        return base.signature(reference(name), curves, ids)
    return signature(name, ids, curves)


def read(folder, profile, *, first=False):
    head, log = review.read_log(folder)
    if (
        head["plan"] != profile
        or head["source"] != ("calibration_only" if first else "augmented_calibration")
        or head["hardware_output"] is not False
        or head["authorizes_motion"] is not False
        or head["seed"] != (cases.FIT_SEED if first else SEED)
        or head["reference"] != routes.plans.digest(reference(profile))
    ):
        raise ValueError("unexpected input")
    with np.load(folder / "bank.npz", allow_pickle=False) as f:
        ids, a, stamp = f["ids"], f["curves"], str(f["stamp"].item())
    if stamp != stamp_for(profile, ids, a, first):
        raise ValueError("bank mismatch")
    check_rows(list(grid(first=first)), log, ids, a)
    for r in log:
        if r["accepted"] is not (
            not (r["exact_errors"] or score.reasons(r["metrics"], 12))
        ):
            raise ValueError("calibration outcome mismatch")
    return a, stamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--plan", required=True, choices=(*routes.PROFILES, "m21", "m24", "m25", "m26")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--first",
        action="store_true",
        help="use the original 702 trial grid, with the selected profile",
    )
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    a = p.parse_args()
    fast.build()
    tasks = list(grid(first=a.first))
    sources = protocol.sources("h")
    for file in (
        "stride_fast.py",
        "stride_window.c",
        "stride_routes.py",
        "stride_aug.py",
        "stride_score.py",
        "stride_bank.py",
        "stride_plans.py",
        "stride_stops.py",
    ):
        sources["sim/" + file] = sha256(
            (Path(__file__).parent / file).read_bytes()
        ).hexdigest()
    if a.plan == "m26":
        source = Path(__file__).with_name("stride_focus.py")
        sources["sim/stride_focus.py"] = sha256(source.read_bytes()).hexdigest()
    if a.plan in ("m24", "m25", "m26"):
        for file in (
            "stride_extension.py",
            "stride_posture.py" if a.plan == "m24" else "stride_trim.py",
        ):
            source = Path(__file__).with_name(file)
            sources["sim/" + file] = sha256(source.read_bytes()).hexdigest()
    if a.plan in ("m21", "m24", "m25", "m26"):
        for file in ("stride_relief.py", "stride_brake.py", "stride_opening.py"):
            source = Path(__file__).with_name(file)
            sources["sim/" + file] = sha256(source.read_bytes()).hexdigest()
    if a.plan in ("m18", "m21", "m24", "m25", "m26"):
        source = Path(__file__).with_name("stride_active.py")
        sources["sim/stride_active.py"] = sha256(source.read_bytes()).hexdigest()
    if a.plan in ("m17b", "m18", "m21", "m24", "m25", "m26"):
        source = Path(__file__).with_name("stride_margin.py")
        sources["sim/stride_margin.py"] = sha256(source.read_bytes()).hexdigest()
    meta = dict(
        source="calibration_only" if a.first else "augmented_calibration",
        seed=cases.FIT_SEED if a.first else SEED,
        plan=a.plan,
        expected=len(tasks),
        variant="r2",
        hardware_output=False,
        authorizes_motion=False,
        sources=sources,
        numpy=np.__version__,
        mujoco=fast.mj.__version__,
        workers=a.workers,
        reference=routes.plans.digest(reference(a.plan)),
    )
    curves = []
    ids = []
    raw = []
    start = time.perf_counter()
    with protocol.Log(a.out, meta) as log, ProcessPoolExecutor(a.workers) as pool:
        for i, (row, x) in enumerate(pool.map(partial(single, plan=a.plan), tasks), 1):
            log.append(row)
            raw.append(row)
            if x is not None:
                curves.append(x)
                ids.append(i)
            if i == 1 or i % 90 == 0 or i == len(tasks):
                print(i, len(ids), round(time.perf_counter() - start, 2), flush=True)
        check_rows(tasks, raw, ids, curves)
        arr = np.stack(curves)
        idx = np.asarray(ids, dtype=np.int64)
        stamp = stamp_for(a.plan, idx, arr, a.first)
        if a.first and a.plan == "e3" and stamp != review.runner.BANK_STAMP["e3"]:
            raise ValueError("first calibration differs")
        with (a.out / "bank.npz").open("xb") as stream:
            np.savez(stream, curves=arr, ids=idx, stamp=stamp)
        print("accepted", len(idx), stamp, flush=True)


if __name__ == "__main__":
    main()
