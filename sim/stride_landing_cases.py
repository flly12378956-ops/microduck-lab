"""Frozen offline trial inputs for a matched M33/M34 test with unseen backgrounds."""

from dataclasses import replace

import numpy as np

from sim import stride_cases as cases, stride_stream as stream
from sim.drive_margin import DriveMargin

SEED = 1087535227
FINGERPRINT = "76e7ff52ebbc6cec62a751762d0e8288d3ae9af87a5b0e343644abfe561ae54b"
GROUPS = ("center", "front", "jitter", "voltage", "voltage", "combined")


def jobs():
    """54 physical backgrounds with two gyro repetitions, three floors and two drives."""
    rng = np.random.default_rng(SEED)
    result = []
    lags = np.concatenate([rng.permutation(9) for _ in range(6)])
    for i in range(54):
        family = GROUPS[i // 9]
        forward = family in ("front", "voltage", "combined")
        disturbed = family in ("jitter", "combined")
        sag = family in ("voltage", "combined")
        lag = int(lags[i])
        grams = rng.uniform(32, 60) if forward else rng.uniform(-48, 48)
        shift = rng.uniform(-0.60, 0.60, 3).round(6).tolist()
        if forward:
            shift[0] = round(float(rng.uniform(0.40, 0.80)), 6)
        mu = round(float(rng.uniform(0.73, 0.89)), 6) if disturbed else 0.8
        config = dict(
            cluster=i,
            delay_ms=lag,
            mu=mu,
            delta_g=round(float(grams), 5),
            trunk_shift_mm=shift,
        )
        pulse = dict(
            pulse_mu=round(float(rng.uniform(0.555, 0.675)), 6),
            pulse_shift_ms=int(rng.integers(-100, 101)),
        )
        channel = stream.Channel(
            int(rng.integers(2, 7)), int(rng.integers(1, 3)), 2 if disturbed else 1
        )
        low = DriveMargin(0.95, 0.94, 3300, 5400) if sag else DriveMargin(0.90)
        for rep in range(2):
            j = 2 * i + rep
            obs = dict(
                seed=SEED + 10000 + j,
                noise_dps=round(
                    float(rng.uniform(0.22, 0.52 if disturbed else 0.42)), 6
                ),
                rho=round(float(rng.uniform(0, 0.48 if disturbed else 0.30)), 6),
                bias=rng.uniform(-0.4, 0.4, 3).round(6).tolist(),
                ramp=rng.uniform(-0.1, 0.1, 3).round(6).tolist(),
            )
            for k, terrain in enumerate(cases.SURFACES):
                row = dict(config, terrain=terrain, **obs)
                if terrain == "pulse":
                    row.update(pulse)
                normal = cases.Run(family, 3 * j + k + 1, row, DriveMargin())
                pair = [normal, replace(normal, drive=low)]
                if (j + k) % 2:
                    pair.reverse()
                result.extend(
                    stream.Job(
                        family,
                        r,
                        channel=channel,
                        jitter=min(lag, 2) if disturbed else 0,
                    )
                    for r in pair
                )
    return result
