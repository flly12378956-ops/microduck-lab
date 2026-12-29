"""Causal gyro prediction on simulated F00. No device access or hardware targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import mujoco as mj

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import footprint, plant  # noqa: E402
from tools import gyro_match as gm, gyro_veto as gv, late_settle as late  # noqa: E402

WINDOW = 70
REGULARIZATION = 0.4
REFERENCE_ALERT = 0.4
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extension():
    """Extra flat curves. The same grid is used for every evaluation."""
    items = [(g, (0, 0, 0)) for g in (-37, -11, 11, 37)]
    for axis in range(3):
        for x in (-0.83, -0.34, 0.34, 0.83):
            v = [0, 0, 0]
            v[axis] = x
            items.append((0, tuple(v)))
        for g in (-23, 23):
            for x in (-0.41, 0.41):
                v = [0, 0, 0]
                v[axis] = x
                items.append((g, tuple(v)))
    return [(g, v, d) for g, v in items for d in range(9)]


FOUR = (568, 16, (0, 0, 0, 0, 0, 1, 2, 0, 2, 0))


def retune(policy):
    """Apply to the four-step table only, after creation of the braking plans."""
    gm.frozen.pulse(policy.walk, *FOUR)


def retune_brake(third):
    """Third landing, small pulse then a smooth yaw trim. Quantized simulation units."""
    gm.frozen.pulse(third, 534, 10, (0, 0, 0, 0, 0, 0, 0, 6, 0, 0))
    u = np.clip((np.arange(len(third)) - 526) / 22, 0.0, 1.0)
    third[:, 5] += plant.TICK * np.rint(5 * (0.5 - 0.5 * np.cos(np.pi * u)))


def curve(condition):
    g, s, d = condition
    m = gm.frozen.loaded.inertial_variant(g, s)
    policy = gm.frozen.Candidate(gm.frozen.loaded.BASE_MODEL())
    retune(policy)
    with patch.object(plant, "model", lambda: m):
        sim = plant.run(feedback=policy, delay_ms=d)
    if sim.stop_time is not None or sim.warnings or len(sim.gyro) != plant.SAMPLES:
        raise RuntimeError("incomplete calibration")
    return sim.gyro.copy()


def metadata(bank):
    return dict(
        reference_sha256=digest(bank / "reference.npy"),
        extension=extension(),
        four=FOUR,
        fingerprint=gm.fingerprint(),
        source="offline_simulation",
        hardware_output=False,
    )


def calibrate(bank, out, workers):
    gm.load_bank(bank)
    meta = metadata(bank)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = []
        for trial in pool.map(curve, gm.library_conditions() + extension()):
            records.append(trial)
            if len(records) % 18 == 0:
                print("新轨迹平地参考", len(records), flush=True)
    path = out / "extra.npy"
    with path.open("xb") as file:
        np.save(file, np.stack(records), allow_pickle=False)
    meta["extra_sha256"] = digest(path)
    with (out / "grid.json").open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write("\n")
    print("仅独立平地参考曲线，旧方案另用原 153 条。")


def load_grid(bank, extra):
    original = gm.load_bank(bank)
    meta = json.loads((extra / "grid.json").read_text(encoding="utf8"))
    path = extra / "extra.npy"
    if meta != dict(json.loads(json.dumps(metadata(bank))), extra_sha256=digest(path)):
        raise ValueError("incompatible reference grid")
    more = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        more.shape
        != (len(gm.library_conditions()) + len(extension()), plant.SAMPLES, 3)
        or more.dtype != np.float64
        or not np.isfinite(more).all()
    ):
        raise ValueError("bad calibration data")
    return original, more


def train(curves):
    """Fit one-step linear predictors using simulated flat curves alone.

    Each target at i is predicted solely from the previous WINDOW gyro samples.
    No evaluation observation is used during fitting. Times are in 10 ms ticks.
    """
    a = np.asarray(curves, dtype=float)
    if (
        a.ndim != 3
        or a.shape[1:] != (plant.SAMPLES, 3)
        or len(a) < 2
        or not np.isfinite(a).all()
    ):
        raise ValueError("expected finite calibration curves")
    mean = a.mean(axis=0)
    centered = a - mean
    weights = np.zeros((plant.SAMPLES, WINDOW * 3, 3))
    for t in range(1, plant.SAMPLES):
        x = centered[:, max(0, t - WINDOW) : t].reshape(len(a), -1)
        cov = x.T @ x
        cov.flat[:: len(cov) + 1] += len(a) * REGULARIZATION**2
        weights[t, -x.shape[1] :] = np.linalg.solve(cov, x.T @ centered[:, t])
    if not np.isfinite(weights).all():
        raise ValueError("nonfinite fitted predictor")
    mean.setflags(write=False)
    weights.setflags(write=False)
    return mean, weights


class Forecast:
    """Strictly past-only prediction. Observe exactly once after each prediction."""

    def __init__(self, params):
        self.mean, self.w = params
        self.history = np.zeros((WINDOW, 3))
        self.index = 0
        self.pending = False

    def expected(self):
        if self.pending or self.index >= plant.SAMPLES:
            raise ValueError("expect one sample per observation")
        self.pending = True
        return self.mean[self.index] + self.history.ravel() @ self.w[self.index]

    def observe(self, reading):
        if (
            not self.pending
            or np.shape(reading) != (3,)
            or not np.isfinite(reading).all()
        ):
            raise ValueError("invalid observation")
        self.history[:-1] = self.history[1:]
        self.history[-1] = reading - self.mean[self.index]
        self.pending = False
        self.index += 1


class Dual:
    """Independent shadow trial. The old controller remains untouched.

    Keep the legacy direct alarm in both available decision windows. The raw
    gyro and one-step predictors remain active through the full 14 seconds.
    The 1.2 dps consecutive-sample alarm and deadlines stay fixed. The new
    uncertainty rule is NOT equivalent to the original Veto. Record overrides.
    """

    def __init__(self, bank, params, bias, noise):
        stock = gm.frozen.loaded.BASE_MODEL()
        self.bias = np.asarray(bias, float).copy()
        if (
            self.bias.shape != (3,)
            or not np.isfinite(self.bias).all()
            or not np.isfinite(noise)
            or noise < 0
        ):
            raise ValueError("invalid synthetic static sample")
        self.noise = noise
        self.mean = Forecast(params)
        self.legacy = gm.CausalMatcher(bank)
        self.raw = late.SecondWindow(stock, flat_gyro=bank[0])
        self.frozen = late.SecondWindow(stock, flat_gyro=np.zeros((plant.SAMPLES, 3)))
        self.online = late.SecondWindow(stock, flat_gyro=np.zeros((plant.SAMPLES, 3)))
        self.chosen = late.SecondWindow(stock)
        retune(self.chosen.first)
        retune_brake(self.chosen.third)
        self.past = np.zeros((gv.HISTORY, 3))
        self.standard = np.zeros((gv.HISTORY, 3))
        self.checks = []
        self.reason = None
        self.first = None

    def tick(self, sample, gyro, nominal):
        if (
            sample != self.mean.index
            or np.shape(gyro) != (3,)
            or not np.isfinite(gyro).all()
        ):
            raise ValueError("nonsequential or invalid observation")
        estimate = self.mean.expected()
        frozen = self.legacy.expected()
        reading = gyro - self.bias
        diff = reading - estimate
        old = reading - frozen
        self.raw.tick(sample, reading, nominal)
        self.frozen.tick(sample, old, nominal)
        self.online.tick(sample, diff, nominal)
        if self.first is None:
            reason = None
            if self.frozen.first.trigger is not None and sample <= gv.DECISIONS[-1]:
                reason = "prefix_alarm"
            elif self.online.first.trigger is not None:
                reason = "innovation"
            if sample in gv.DECISIONS:
                prior = gv.unexplained(self.standard, self.noise)
                value = gv.unexplained(self.past, self.noise)
                legacy_gate = bool(
                    self.raw.first.trigger is not None
                    and self.frozen.first.trigger is None
                    and prior > gv.EXCESS_LIMIT
                )
                self.checks.append(
                    dict(
                        ms=sample * 10,
                        prior=prior,
                        innovation=value,
                        legacy_gate=legacy_gate,
                        continued_despite_gate=bool(
                            legacy_gate
                            and reason is None
                            and prior <= REFERENCE_ALERT
                            and value <= gv.EXCESS_LIMIT
                        ),
                    )
                )
                if reason is None:
                    if prior > REFERENCE_ALERT:
                        reason = "fixed_uncertainty"
                    elif value > gv.EXCESS_LIMIT:
                        reason = "forecast_uncertainty"
            if reason:
                self.first = sample
                self.reason = reason
                self.chosen.first.request_ms = sample * 10
        out = self.chosen.tick(sample, reading, nominal)
        self.past[sample % gv.HISTORY] = diff
        self.standard[sample % gv.HISTORY] = old
        self.mean.observe(reading)
        self.legacy.observe(reading)
        return out

    def status(self):
        return {
            **self.chosen.status(),
            "reason": self.reason,
            "checks": self.checks,
            "raw_first_ms": self.raw.status()["trigger_ms"],
            "forecast_first_ms": self.online.status()["trigger_ms"],
            "prior_first_ms": self.frozen.status()["trigger_ms"],
        }


def joined_support(feet, loads):
    """Also join gaps before removing short runs. Count elapsed time and actual support."""
    n = len(loads)
    peaks = []
    intervals = []
    yaw = np.unwrap(feet.yaw[:n], axis=0)
    for j in range(2):
        keep = (loads[:, j] > 1.0) & (feet.clearance[:n, j] <= 0.0015)
        runs = []
        for a, b in footprint.intervals(keep):
            if runs and a - runs[-1][1] <= 10:
                runs[-1][1] = b
            else:
                runs.append([a, b])
        for a, b in runs:
            if b - a < 61:
                continue
            y = np.rad2deg(np.abs(yaw[a:b, j] - yaw[a, j]))
            s = (
                np.linalg.norm(feet.points[a:b, j, :2] - feet.points[a, j, :2], axis=1)
                * 1000.0
            )
            peaks.append((float(y.max()), float(s.max())))
            intervals.append(
                dict(
                    side="LR"[j],
                    from_ms=int(a),
                    to_ms=int(b - 1),
                    loaded=int(keep[a:b].sum()),
                    twist_deg=float(y.max()),
                    slip_mm=float(s.max()),
                    max_yaw_ms=int(a + np.argmax(y)),
                    max_slip_ms=int(a + np.argmax(s)),
                )
            )
    ok = bool(peaks and len({r["side"] for r in intervals}) == 2)
    return dict(
        intervals=intervals,
        twist_deg=max(x[0] for x in peaks) if ok else None,
        slip_mm=max(x[1] for x in peaks) if ok else None,
        within=ok
        and max(x[0] for x in peaks) <= 0.50
        and max(x[1] for x in peaks) <= 2.0,
    )


def first_difference(t, walk, delay):
    """Integer change relative to this policy's nominal four-step reference."""
    difference = np.rint((t - walk[: len(t)]) / plant.TICK)
    changed = np.flatnonzero(np.any(difference != 0, axis=1))
    first = int(10 * changed[0]) if len(changed) else None
    return first, (
        None if first is None or first + delay >= 10 * len(t) else first + delay
    )


def exact_departure(a, b):
    """First differing float. Re-quantization can change a few bits before changing a tick."""
    n = min(len(a), len(b))
    changed = np.flatnonzero(np.any(a[:n] != b[:n], axis=1))
    return int(10 * changed[0]) if len(changed) else None


def applied_time(goal, delay, sim):
    """A truncated final control slot ends after its first physics step."""
    limit = (
        sim.stop_time * 1000 if sim.stop_time is not None else 10 * len(sim.controls)
    )
    if goal is None or goal + delay >= limit:
        return None
    return goal + delay


def score(sim, m, policy, walk, joined, delay):
    data = gm.frozen.loaded.describe(sim, model=m)
    sw = policy.status()
    n = sw["planned_steps"]
    t = sw["trigger_ms"]
    goal, _ = first_difference(sim.controls, walk, delay)
    applied = applied_time(goal, delay, sim)
    departure = exact_departure(sim.controls, walk)
    planned = {2: 4350, 3: 5230, 4: None}[n]
    expected = {2: 4350, 3: 5250, 4: None}[n]
    if sw.get("late_recovery"):
        if (
            n != 3
            or not sw.get("missed_earlier_window")
            or t is None
            or not 5210 < t <= 5400
        ):
            raise RuntimeError("invalid recovery")
        planned = expected = 5390 if t <= 5370 else 5420
    if sw["fork_ms"] != planned:
        raise RuntimeError("inconsistent braking branch")
    if n != 4 and data["screen"]["completed_14s"]:
        if goal != expected or t is None or t + 20 > planned:
            raise RuntimeError("unexpected command timing")
    elif n == 4 and goal is not None:
        raise RuntimeError("unannounced change of reference")
    t_after = None
    extra = None
    if t is not None and t // 10 < len(sim.qpos):
        xy = sim.qpos[t // 10 :, :2]
        t_after = round(float(np.max(np.linalg.norm(xy - xy[0], axis=1))) * 1000, 6)
        extra = sum(j["ms"] >= t for j in data["landings"])
    checks = data["screen"]
    trajectory = bool(
        all(
            checks[k]
            for k in (
                "completed_14s",
                "every_step_20mm",
                "twist_max_half_degree",
                "slip_max_2mm",
                "no_saturation",
            )
        )
        and data["sides"] == {2: "RL", 3: "RLR", 4: "RLRL"}[n]
        and len(data["intervals_ms"]) == n - 1
        and max(data["intervals_ms"]) <= 700
        and data["rest_tail"]
        and data["rest_tail"]["quiet_diagnostic"]
        and joined["previous"] is not None
        and joined["previous"] <= 0.5
    )
    mechanical = trajectory and joined["filled"]["within"]
    strict = mechanical and not sw["too_late"] and (n == 4 or applied is not None)
    if sw.get("late_recovery"):
        strict = strict and extra == 0
    return dict(
        **data,
        switch=sw,
        planned_fork_ms=planned,
        first_changed_goal_ms=goal,
        first_applied_ms=applied,
        first_float_goal_ms=departure,
        first_float_applied_ms=applied_time(departure, delay, sim),
        max_post_request_xy_mm=t_after,
        later_landings=extra,
        joined_twist_deg=joined["previous"],
        filled=joined["filled"],
        historical_tail_ok=trajectory,
        physical_screen=mechanical,
        branch_ok=strict,
        four_clean=bool(n == 4 and strict and data["checks_pass"] and t is None),
        hardware_output=False,
    )


def run_one(row, policy, trace, walk):
    from tools import forecast_scenarios as fs

    m = gm.frozen.loaded.inertial_variant(
        row.get("delta_g", 0), row.get("trunk_shift_mm", [0] * 3)
    )
    audit = {}

    def measure(feet, loads):
        audit.update(
            previous=gm.frozen.strict_yaw(feet, loads),
            filled=joined_support(feet, loads),
        )
        return footprint.measure(feet, loads)

    with (
        patch.object(plant, "model", lambda: m),
        patch.object(plant, "measure", measure),
    ):
        result = plant.run(feedback=policy, gyro_trace=trace, **fs.physical(row))
    stats = score(result, m, policy, walk, audit, row["delay_ms"])
    return stats, result.controls, result.gyro


def pair(job):
    row, bank, cutoff = job
    from tools import forecast_scenarios as fs

    bias, sigma, trace = fs.inputs(row)
    lib, params = cached_data(bank)
    ref = gm.frozen.loaded.BASE_MODEL()
    baseline = gv.Veto(ref, lib, bias, sigma)
    forecast = Dual(lib, params, bias, sigma)
    a, ca, ga = run_one(row, baseline, trace, baseline.matched.first.walk)
    b, cb, gb = run_one(row, forecast, trace, forecast.chosen.first.walk)
    # Advisory only. The old predictor becomes mismatched even on the same
    # surface once the new plan reaches the plant. Readings precede actuation.
    cmp = exact_departure(forecast.chosen.first.walk, baseline.matched.first.walk)
    decision = b["switch"]["prior_first_ms"]
    changed = exact_departure(cb, baseline.matched.first.walk)
    limit = None if changed is None else changed + row["delay_ms"]
    prior_comparable = bool(
        decision is not None and (limit is None or decision <= limit)
    )
    b.update(
        first_retuned_nominal_ms=cmp,
        prior_comparable_through_ms=limit,
        prior_late_on_common=prior_comparable and decision > gv.DECISIONS[-1] * 10,
        prior_after_divergence=bool(decision is not None and not prior_comparable),
        four_both=bool(
            b["four_clean"]
            and not prior_comparable
            and not any(z["continued_despite_gate"] for z in b["switch"]["checks"])
        ),
    )
    n = min(len(ca), len(cb))
    q, _ = first_difference(ca[:n], cb, 0)
    # The simulator consumes full precision floats. Matched disturbance and
    # commands must be exactly equal until the first differing float, even if
    # both values still correspond to the same integer target.
    departure = exact_departure(ca, cb)
    same = n if departure is None else departure // 10
    upto = n if departure is None else min(n, (departure + row["delay_ms"]) // 10 + 1)
    if (departure is not None and departure < 4350) or not np.array_equal(
        ga[:upto], gb[:upto]
    ):
        raise RuntimeError("evaluation inputs differ before either decision")

    # Prior to the W28 change the level and pulse paths must be identical.
    # Evaluation-only cutoff, never passed into a policy.
    def signature(c, g):
        return hashlib.sha256(
            np.hstack([c[:cutoff], g[:cutoff]]).astype("<f8").tobytes()
        ).hexdigest()

    return dict(
        case=row,
        veto=a,
        forecast=b,
        identical_prefix_samples=same,
        identical_tick_prefix_samples=n if q is None else q // 10,
        trace_sha256=hashlib.sha256(trace.astype("<f8").tobytes()).hexdigest(),
        prefix_signature=[signature(ca, ga), signature(cb, gb)],
        legacy_uncertainty_ms=a["switch"]["trigger_ms"]
        if a["switch"]["used_veto"]
        else None,
    )


@lru_cache(maxsize=1)
def cached_data(bank):
    # Each simulation worker has its own read-only copy. No test observations enter training.
    root, cached = bank
    lib = gm.load_bank(root)
    with np.load(cached, allow_pickle=False) as fitted:
        mean = fitted["mean"].copy()
        w = fitted["weights"].copy()
    if (
        mean.shape != (plant.SAMPLES, 3)
        or w.shape != (plant.SAMPLES, WINDOW * 3, 3)
        or not np.isfinite(mean).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("invalid predictor")
    return lib, (mean, w)


def aggregate(records):
    groups = {}
    for row in records:
        r = row["case"]
        group = r.get("group", "initial")
        for controller in ("veto", "forecast"):
            key = "/".join([group, r["terrain"], controller])
            v = row[controller]
            sw = v["switch"]
            counts = groups.setdefault(
                key,
                {
                    k: 0
                    for k in (
                        "count",
                        "four_seven",
                        "four_clean",
                        "two",
                        "three",
                        "too_late",
                        "late_recovery",
                        "branch_ok",
                        "mechanical_fail",
                        "saturation",
                        "before_pulse",
                        "timely_pulse",
                        "completed_pulse_brake",
                        "late_strip",
                    )
                },
            )
            counts["count"] += 1
            counts["four_seven"] += int(v["checks_pass"])
            counts["four_clean"] += int(v["four_clean"])
            counts["two"] += int(sw["planned_steps"] == 2)
            counts["three"] += int(sw["planned_steps"] == 3)
            counts["too_late"] += int(sw["too_late"])
            counts["late_recovery"] += int(sw.get("late_recovery", False))
            counts["branch_ok"] += int(v["branch_ok"])
            counts["mechanical_fail"] += int(not v["physical_screen"])
            counts["saturation"] += int(v["saturation_substeps"] > 0)
            if r["terrain"] == "pulse":
                start = 4735 + r.get("pulse_shift_ms", 0)
                t = sw["trigger_ms"]
                counts["before_pulse"] += int(t is not None and t < start)
                counts["completed_pulse_brake"] += int(
                    t is not None
                    and start <= t <= 5210
                    and sw["planned_steps"] == 3
                    and v["branch_ok"]
                )
                counts["timely_pulse"] += int(
                    t is not None and start <= t <= 5210 and sw["planned_steps"] == 3
                )
            if r["terrain"] == "strip":
                counts["late_strip"] += int(sw["planned_steps"] != 2)
    return groups


def write_data(out, data):
    with (out / "summary.json").open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def run_suite(a):
    from tools import forecast_scenarios as fs

    original, all_cal = load_grid(a.bank, a.extra)
    trials = fs.scenarios(a.suite)
    # For telemetry signatures use the same pre-change cutoff in paired
    # trials even when the evaluation changes the time of the pulse.
    cached = a.out / "predictor.npz"
    mean, weights = train(all_cal)
    with cached.open("xb") as file:
        np.savez(file, mean=mean, weights=weights)
    bank = (a.bank, cached)
    if not np.array_equal(original[:, :550], all_cal[: len(original), :550]):
        raise RuntimeError("pre-fork reference identity failed")
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [
            (
                row,
                bank,
                (4735 + trials[3 * (i // 3) + 1].get("pulse_shift_ms", 0) + 9) // 10,
            )
            for i, row in enumerate(trials)
        ]
        for r in pool.map(pair, jobs):
            results.append(r)
            if len(results) % 3 == 0:
                level, pulse, strip = results[-3:]
                if len({x["trace_sha256"] for x in (level, pulse, strip)}) != 1:
                    raise RuntimeError("different synthetic input within a triplet")
                if level["prefix_signature"] != pulse["prefix_signature"]:
                    raise RuntimeError("level and pulse diverged early")
                print(
                    len(results),
                    " / ",
                    len(trials),
                    [x["forecast"]["sides"] for x in results[-3:]],
                    flush=True,
                )
    data = dict(
        source="offline_simulation",
        hardware_output=False,
        authorizes_motion=False,
        suite=a.suite,
        numpy=np.__version__,
        mujoco=mj.__version__,
        bank_sha=digest(a.bank / "reference.npy"),
        grid_sha=digest(a.extra / "extra.npy"),
        window=WINDOW,
        regularization=REGULARIZATION,
        time_gates_ms=[10 * i for i in gv.DECISIONS],
        sources={
            f.name: digest(f)
            for f in [
                Path(__file__),
                Path(fs.__file__),
                Path(gm.__file__),
                Path(gv.__file__),
                Path(gm.frozen.__file__),
                Path(late.__file__),
                Path(plant.__file__),
            ]
        },
        records=results,
        counts=aggregate(results),
    )
    write_data(a.out, data)
    for key, n in data["counts"].items():
        print(key, n)
    print("仅完成离线比较，须另看四步、提前收步、迟报和未达标项。")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite", choices=("grid", "core", "original", "challenge"), required=True
    )
    p.add_argument(
        "--bank", type=Path, required=True, help="original gyro_match flat bank"
    )
    p.add_argument("--extra", type=Path, help="new independent calibration grid")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    a = p.parse_args(argv)
    if a.out.exists() or (a.extra is None) != (a.suite == "grid"):
        p.error("need an unused directory, and --extra for each evaluation")
    gm.load_bank(a.bank)
    a.out.mkdir(parents=True, exist_ok=False)
    if a.suite == "grid":
        calibrate(a.bank, a.out, a.workers)
    else:
        run_suite(a)


if __name__ == "__main__":
    main()
