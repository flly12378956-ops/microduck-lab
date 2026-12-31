"""Reproduce three gyro estimators from offline dynamics and sensor simulations."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import multiprocessing as mp

import numpy as np

from sim import stride_distance as d, stride_response as response
from sim import stride_stream as stream
from sim import stride_cases as cases, stride_cycles as training
from sim import stride_phase as phase
from tools import stride_trial as protocol

EARLY_SEED = 1276369117
COMPLETE_SEED = 20938219


def launches(index):
    rng = np.random.default_rng(EARLY_SEED + index)
    case = dict(
        cluster=index,
        delay_ms=int(rng.integers(0, 9)),
        terrain="level",
        delta_g=round(float(rng.uniform(-65, 65)), 5),
        trunk_shift_mm=rng.uniform(-0.84, 0.84, 3).round(6).tolist(),
        mu=round(float(rng.uniform(0.715, 0.895)), 6),
    )
    for rep in range(3):
        key = 3 * index + rep
        perturbed = dict(
            case,
            seed=EARLY_SEED + 10000 + key,
            noise_dps=round(float(rng.uniform(0.22, 0.53)), 6),
            bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
            rho=round(float(rng.uniform(0.0, 0.48)), 6),
            ramp=rng.uniform(-0.10, 0.10, 3).round(5).tolist(),
        )
        yield stream.Job("launch", cases.Run("launch", key + 1, perturbed))


def opening_example(index):
    """Generate an offline label. No feedback changes the first 3.67 s."""
    examples = list(launches(index))
    first = examples[0]
    c = first.run.case
    native = d.engine
    step = native.build()
    m = native.r2_inertia.model(first.variant, c["delta_g"], c["trunk_shift_mm"])
    native.validate(m)
    data = native.mj.MjData(m)
    data.qpos[:] = m.key_qpos[0]
    native.mj.mj_forward(m, data)
    opt = d.options(first.run, d.length(84), 0)
    m.geom_friction[:, 0] = opt[1]
    end = 367
    targets = np.vstack((m.key_ctrl[0], d.reference(84)[:end]))
    history = np.zeros((end, 43))
    raw = np.empty((10 * end, 28))
    order = d.schedule(first, d.length(84))[:20 * end]
    args = tuple(a.ctypes.data for a in (opt, order, targets, history, raw))
    if step(m._address, data._address, -1, *args):
        raise RuntimeError("invalid launch calibration")
    signal = np.empty((response.STARTUP, 3))
    for i in range(2 * end):
        if i < len(signal):
            signal[i] = np.rad2deg(data.sensordata[:3])
        if step(m._address, data._address, i, *args):
            raise RuntimeError("incomplete launch calibration")
    _, _, audit = native.measurements(raw)
    target = max(*d._twist(raw), audit["filled"]["twist_deg"])
    noisy = [signal + d.errors(j, 84)[:len(signal)] for j in examples]
    return np.array([response.opening(x) for x in noisy]), target


def walk_job(i):
    rng = np.random.default_rng(COMPLETE_SEED + i)
    c = dict(
        cluster=i,
        delay_ms=int(rng.integers(0, 9)),
        terrain=cases.SURFACES[i % 3],
        delta_g=round(float(rng.uniform(-60, 60)), 5),
        trunk_shift_mm=rng.uniform(-0.8, 0.8, 3).round(5).tolist(),
        mu=round(float(rng.uniform(0.73, 0.89)), 6),
        seed=COMPLETE_SEED + 100000 + i,
        noise_dps=round(float(rng.uniform(0.22, 0.52)), 6),
        bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
        rho=round(float(rng.uniform(0.0, 0.48)), 6),
        ramp=rng.uniform(-0.10, 0.10, 3).round(5).tolist(),
    )
    if c["terrain"] == "pulse":
        c.update(
            pulse_shift_ms=int(rng.integers(-100, 101)),
            pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
        )
    channel = stream.Channel(int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2)
    return stream.Job("synth", cases.Run("synth", i + 1, c), channel=channel)


def regress(x, y, penalty):
    center, intercept = x.mean(0), y.mean()
    scale = (np.square(x - center).mean(0) + 0.005) ** -0.5
    z = (x - center) * scale
    gram = z.T @ z
    gram[np.diag_indices_from(gram)] += len(x) * penalty
    weight = scale * np.linalg.solve(gram, z.T @ (y - intercept))
    return dict(
        bias=round(float(intercept - center @ weight), 11),
        coefficient=np.round(weight, 11).tolist(),
    )


def closing_example(index, model):
    j = walk_job(index)
    count = d.length(84)
    trace = phase.Transport("anchored", (j.run.case["delay_ms"],) * count)
    noise = d.errors(j, 84)
    observed = d.simulate(
        j, 84, controller=d.heading.Heading(84, model),
        noise=noise, profile="corrected", transport=trace,
    )
    metrics = d.summarize(observed, 84)
    if len(metrics["dist"]) != 84 or observed.stop_s is not None:
        raise RuntimeError("incomplete terminal calibration")
    received = observed.gyro + noise
    early = received[d.heading.PREFIX : response.MIDDLE]
    last = response.FINISH
    start = last - response.LATE_PAIRS * d.heading.WINDOW
    return (
        response.balance(early),
        response.landing(received[start:last]),
        min(metrics["dist"][31:82:2]),
        metrics["dist"][82],
    )


def combine(launch, closing):
    x = np.concatenate([feature for feature, _ in launch])
    y = np.repeat([target for _, target in launch], 3)
    z, a, target, b = map(np.asarray, zip(*closing, strict=True))
    if (
        x.shape != (1080, response.SIZES[0])
        or z.shape != (216, response.SIZES[1])
        or a.shape != (216, response.SIZES[2])
    ):
        raise ValueError("incomplete gyro dataset")
    return dict(
        design=[EARLY_SEED, COMPLETE_SEED],
        launch=regress(x, y, 2.0),
        balance=regress(z, target, 0.05),
        landing=regress(a, b, 0.01),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cycles", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("use a new output file")
    d.engine.build()
    model = training.load(args.cycles, profile="corrected")
    with ProcessPoolExecutor(
        args.workers, mp_context=mp.get_context("fork")
    ) as pool:
        launch = list(pool.map(opening_example, range(360)))
        print("360 launch backgrounds", flush=True)
        closing = []
        work = partial(closing_example, model=model)
        for i, row in enumerate(pool.map(work, range(216)), 1):
            closing.append(row)
            if i % 24 == 0:
                print(f"{i}/216 complete walks", flush=True)
    estimates = combine(launch, closing)
    with args.out.open("x", encoding="ascii", newline="\n") as stream_out:
        stream_out.write(protocol.pack(estimates) + "\n")
    response.estimates(args.out)
    print("Frozen gyro model reproduced", response.MODEL)


if __name__ == "__main__":
    main()
