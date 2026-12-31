"""Independent, stratified test-only panels for the twelve-step simulator.

Never import these labels into a policy. One physical condition is crossed
with three independent IMU seeds, three surfaces and (optionally) two drives.
"""

import numpy as np
from sim import stride_stream as stream, stride_cases as cases

SETS = {"replica": (509107367, 63), "variable": (512907491, 36)}


def inputs(tag):
    if tag not in SETS:
        raise ValueError("unknown stratified suite")
    seed, n = SETS[tag]
    wide = tag == "variable"
    rng = np.random.default_rng(seed)

    def stratified(lo, hi):
        return lo + (hi - lo) * (rng.permutation(n) + rng.random(n)) / n

    g, offset = (60, 0.80) if wide else (48, 0.60)
    mass = stratified(-g, g)
    shifts = np.stack([stratified(-offset, offset) for _ in range(3)], axis=1)
    mus = stratified(0.73, 0.89) if wide else np.full(n, 0.80)
    pulse = stratified(*((0.555, 0.675) if wide else (0.58, 0.65)))
    span = 100 if wide else 70
    times = np.floor(stratified(-span, span + 1)).astype(int)
    for group in range(n):
        lag = group % 9
        base = dict(
            cluster=group,
            delay_ms=lag,
            delta_g=round(float(mass[group]), 4),
            trunk_shift_mm=shifts[group].round(5).tolist(),
            mu=round(float(mus[group]), 6),
        )
        ch = stream.Channel(
            int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2 if wide else 1
        )
        for rep in range(3):
            i = group * 3 + rep
            params = dict(
                base,
                seed=seed + 10000 + i,
                noise_dps=round(float(rng.uniform(0.22, 0.52 if wide else 0.42)), 5),
                bias=rng.uniform(-0.4, 0.4, 3).round(5).tolist(),
                ramp=rng.uniform(-0.1, 0.1, 3).round(5).tolist(),
                rho=round(float(rng.uniform(0, 0.48 if wide else 0.30)), 5),
            )
            for j, terrain in enumerate(cases.SURFACES):
                row = dict(params, terrain=terrain)
                if terrain == "pulse":
                    row.update(
                        pulse_mu=round(float(pulse[group]), 6),
                        pulse_shift_ms=int(times[group]),
                    )
                yield stream.Job(
                    tag,
                    cases.Run(tag, 3 * i + j + 1, row),
                    channel=ch,
                    jitter=min(lag, 2) if wide else 0,
                )
