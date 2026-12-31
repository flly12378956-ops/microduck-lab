"""Independent offline test inputs only. Never pass case data to a policy."""

from dataclasses import replace

import numpy as np
from sim import stride_cases as cases, stride_stream as stream
from sim.drive_margin import DriveMargin

PANELS = {
    "reserve": (608477317, 36),
    "drift": (618431983, 18),
    "corner": (631571221, 9),
}


def jobs():
    """Two inertial draws, three floor cases, same two drive scales per body."""
    trials = []
    for tag, (seed, n) in PANELS.items():
        gen = np.random.default_rng(seed)
        wide = tag == "drift"
        cap, offset = (60, 0.8) if wide else (48, 0.6)
        for c in range(n):
            lag = c % 9
            mass = gen.uniform(-cap, cap)
            shift = gen.uniform(-offset, offset, 3)
            if tag == "corner":
                mass = gen.uniform(32, 60)
                shift[0] = gen.uniform(0.4, 0.8)
            case = dict(
                cluster=c,
                delay_ms=lag,
                delta_g=round(mass, 4),
                trunk_shift_mm=shift.round(5).tolist(),
                mu=round(gen.uniform(0.73, 0.89), 6) if wide else 0.80,
            )
            span = 100 if wide else 70
            pulse = dict(
                pulse_mu=round(
                    gen.uniform(*((0.555, 0.675) if wide else (0.58, 0.65))), 6
                ),
                pulse_shift_ms=int(gen.integers(-span, span + 1)),
            )
            channel = stream.Channel(
                int(gen.integers(2, 7)), int(gen.integers(1, 3)), 2 if wide else 1
            )
            for r in range(2):
                idx = 2 * c + r
                sensors = dict(
                    seed=seed + 10000 + idx,
                    noise_dps=round(gen.uniform(0.22, 0.52 if wide else 0.42), 5),
                    rho=round(gen.uniform(0, 0.48 if wide else 0.30), 5),
                    bias=gen.uniform(-0.4, 0.4, 3).round(5).tolist(),
                    ramp=gen.uniform(-0.1, 0.1, 3).round(5).tolist(),
                )
                for j, floor in enumerate(cases.SURFACES):
                    params = dict(case, **sensors, terrain=floor)
                    if floor == "pulse":
                        params.update(pulse)
                    run = cases.Run(tag, idx * 3 + j + 1, params)
                    a = stream.Job(
                        tag, run, channel=channel, jitter=min(lag, 2) if wide else 0
                    )
                    b = replace(
                        a, run=replace(run, drive=DriveMargin(torque_scale=0.9))
                    )
                    trials.extend((a, b) if (idx + j) % 2 == 0 else (b, a))
    return trials
