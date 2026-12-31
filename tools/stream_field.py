"""Offline R2 sensitivity analysis with independent A/B stationary recordings.

No device options, bus writes or motion authorization. S6 timing is audited
as recorded, independently of the hypothetical receive and send schedules
used in the 14 s simulator. The fresh test suites never read this module.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
import zipfile
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import field_trial as field, stream_trial as trial, stride_trial as protocol
from sim import (
    timing_guard as timing,
    stride_dispatch as dispatch,
    stride_stream as stream,
)
from sim import r2_inertia, stride_cases as cases, stride_fast as engine
from tools.field_trial import require

LOCKED = dict(
    authorizes_motion=False,
    hardware_output=False,
    command_rtt_ms=None,
    real_gait_verified=False,
)
SIMULATED = stream.Channel(4, 1, 1)
DEMO_ERROR_G = 2.0
LABELS = ("A_to_B", "B_to_A")
MASS = ("model", "mean", "min", "max")
SEND = (0, 4, 8)


def masses(weight, error_g):
    """Conservative input envelope, assuming worst-case per-channel errors add."""
    require(
        type(error_g) in (int, float) and math.isfinite(error_g) and error_g > 0,
        "每通道最大称量误差须为正数，单位 g。",
    )
    mode = weight["mode"]
    inc = weight["display_increment_g"]
    rows = weight["rounds_g"]
    require(
        mode in ("single", "four")
        and not weight["notes"]
        and len(rows) == 3
        and all(
            type(x) in (int, float) and math.isfinite(x) and x > 0 for x in [inc, *rows]
        )
        and statistics.fmean(rows) == weight["mean_g"],
        "称量记录不一致。",
    )
    d = (error_g + inc * 0.5) * (4 if mode == "four" else 1)
    stock = float(r2_inertia.model().body_mass.sum()) * 1000
    out = dict(model=stock, mean=weight["mean_g"], min=min(rows) - d, max=max(rows) + d)
    require(
        all(abs(x - stock) <= 300 for x in out.values()),
        "称量或误差范围超出 R2 模型 ±300 g，请先复核质量分布。未裁剪。",
    )
    return out


def cross(traces):
    require(set(traces) == {"A", "B"}, "需两份独立记录。")
    converted = {}
    for name, x in traces.items():
        y = np.array(x, dtype=np.float64, copy=True)
        require(
            y.ndim == 2
            and y.shape[1] == 3
            and 7000 <= len(y) <= 13000
            and np.isfinite(y).all()
            and np.max(np.abs(y)) <= 250,
            "每轮至少需 7000 个有效三轴样本。",
        )
        y.flags.writeable = False
        converted[name] = y
    a, b = converted["A"], converted["B"]
    require(not np.array_equal(a[:2800], b[:2800]), "两轮扰动窗口重复，请独立采集。")
    return {
        label: stream.Signals(
            stream.stationary(x[:7000], 1), y[:2800:2], y[1:2800:2], SIMULATED
        )
        for label, x, y in ((LABELS[0], a, b), (LABELS[1], b, a))
    }


def audit_fifo(samples, ticks, raw, origin):
    """Cross-check the existing point estimates against validated S6 FIFO brackets."""
    samples, ticks, raw = tuple(samples), tuple(ticks), tuple(raw)
    report = timing.replay(samples, ticks)
    if report["status"] != "OBSERVED":
        return report  # Keep the original fault and counters.
    require(
        raw and len(samples) == len(raw) and origin == raw[0][1],
        "FIFO 原点或行数不符。",
    )
    # S6 already checked the packet order, batch layout, chip deltas and derived CSV.
    # The previous count query started no later than this packet became visible.
    first = []
    receipts = []
    worst_delay, worst_age = 0, None
    uncertain = None
    for i, (s, r) in enumerate(zip(samples, raw, strict=True)):
        seq, prior, start, counted, reading, done, _, index = r[:8]
        require(
            seq == s.seq == i
            and origin <= prior <= start <= counted <= reading <= done
            and prior - origin <= s.sample_ns <= counted - origin
            and s.receive_ns == done - origin,
            "FIFO 样本、可见区间或读取完成时刻不符。",
        )
        if i and index == 0:
            previous = raw[i - 1]
            require(
                prior == previous[2] or prior >= previous[5],
                "上次计数查询不能落在前一批读取事务中。",
            )
        first.append(prior - origin)
        receipts.append(s.receive_ns)
        delay = done - prior
        worst_delay = max(worst_delay, delay)
        if delay > 8 * timing.MS and uncertain is None:
            uncertain = (s.receive_ns, "receive_delay_uncertain", i)

    # As in timing.replay, an equal-time batch is fully visible at this wake.
    for tick in ticks:
        k = bisect_right(receipts, tick.when_ns) - 1
        if k < 0:
            continue
        age = tick.when_ns - first[k]
        worst_age = max(worst_age or 0, age)
        if age > timing.PERIOD and (uncertain is None or tick.when_ns < uncertain[0]):
            uncertain = (tick.when_ns, "sample_age_uncertain", k)
    report.update(
        max_receive_delay_upper_ms=worst_delay / timing.MS,
        max_age_upper_ms=None if worst_age is None else worst_age / timing.MS,
    )
    if uncertain is not None:
        at, reason, seq = uncertain
        report.update(
            status="RECHECK", fault=dict(at_ns=at, reason=reason, seq=seq, axis=None)
        )
    return report


def _load(path, tmp, orient, demo):
    raw = field.back.readzip(path)
    h, data = field.back.validation(raw, allow_fixture=demo)
    require(
        h["source"] == ("fixture" if demo else "jetson-i2c")
        and data
        and h["mode"] == "fifo",
        "仅接受两轮独立的 S6 静止 FIFO 记录。",
    )
    tmp.mkdir()
    f = tmp / "estimated.csv"
    f.write_bytes(data)
    samples = list(timing.read_imu(f))
    if demo:
        # Fixtures use an unrelated test clock for the scheduler.
        report = timing.replay(samples)
    else:
        # Only the original simultaneous wake schedule. Never shift it for a pass.
        wake = tmp / "wake.csv"
        wake.write_bytes(raw["clock_with_imu.csv"])
        origin = h["imu"]["fifo_clock"]["origin_monotonic_ns"]
        ticks = list(timing.read_wakes(wake, origin))
        rows = field.back.csvrows(raw["imu_raw.csv"], field.duck.RAW)
        report = audit_fifo(samples, ticks, rows, origin)
    out = np.array(
        [field.back.rotate(s.gyro_dps, orient) for s in samples], dtype=np.float64
    )
    return out, report


def inputs(base, tmp, axes, demo):
    orient = field.back.axes("x,y,z" if demo else axes)
    logs = {}
    values = {}
    if demo:
        from test_duck import fixture

        weight = field.weigh_in.measure(
            "single", [1], [(2850,), (2851,), (2850,)], demo=True
        )
        files = [
            fixture(tmp / name, seed=seed)[0]
            for name, seed in zip("AB", field.SEEDS, strict=True)
        ]
        meta = dict(source="synthetic_fixture", seeds=field.SEEDS)
    else:
        weight, _, evidence = field.prepare(base, tmp, axes, False)
        files = [base / k for k in field.NAMES[1:]]
        meta = dict(
            source="stationary_archives",
            input_sha=evidence["sha256"],
            capture_check=evidence["independent_capture_check"],
        )
    for name, path in zip("AB", files, strict=True):
        values[name], logs[name] = _load(path, tmp / ("timeline" + name), orient, demo)
    if not demo:
        require(
            field.source_hashes(base) == meta["input_sha"],
            "原始数据有变化，请重新复核。",
        )
    meta.update(
        timeline=logs,
        axis_order="x,y,z" if demo else axes,
        trace_sha={
            k: sha256(x.astype("<f8").tobytes()).hexdigest() for k, x in values.items()
        },
    )
    return weight, values, meta


def permitted(details, demo):
    checks = details["timeline"]
    if set(checks) != {"A", "B"}:
        return False
    if demo:
        return details["source"] == "synthetic_fixture"
    return details["source"] == "stationary_archives" and all(
        log.get("status") == "OBSERVED"
        and log.get("fault") is None
        and log.get("hardware_output") is False
        and log.get("authorizes_motion") is False
        and log.get("planner_clock") == "recorded_wake"
        and log.get("samples", 0) >= 7000
        and log.get("ticks", 0) >= 3400
        for log in checks.values()
    )


def grid():
    return list(product(MASS, LABELS, SEND, field.LABELS))


def single(index, entry, signals, weights, policy, bank, augment):
    key, name, lag, ground = entry
    value = signals[name]
    reference = trial.controller(policy, bank, augment, value.stats)
    channel = dispatch.Queue(reference, value.channel)
    delta = weights[key] - weights["model"]
    case = dict(
        delta_g=delta, trunk_shift_mm=[0.0, 0.0, 0.0], terrain=ground, delay_ms=lag
    )
    job = stream.Job(
        "stationary_replay", cases.Run("s6", index, case), channel=value.channel
    )
    times = stream.delivery(job)
    sim = engine.rollout(job.run, channel, value.even, value.odd, "r2", arrivals=times)
    if sim.sim.stop_time is None:
        channel.finish()
    require(
        math.isclose(sim.sim.mass * 1000, weights[key], abs_tol=1e-6, rel_tol=0),
        "模拟质量与输入不符。",
    )
    require(
        np.allclose(sim.sim.gyro[0], value.even[0], rtol=0, atol=1e-10),
        "首样本与注入不符。",
    )
    metrics, summary = trial.measure(sim, channel, times, True, trial.profile(policy))
    return dict(
        index=index,
        mass_case=key,
        mass_g=weights[key],
        cross=name,
        send_ms=lag,
        terrain=ground,
        summary=summary,
        metrics=metrics,
        telemetry=sim.extra(),
        static=asdict(value.stats),
        **LOCKED,
    )


def assess(a):
    base, out = field.locations(a.root, a.axes, a.out, a.demo)
    checking = getattr(a, "check_only", False)
    if checking:
        require(
            a.policy is None and a.bank is None and a.augment is None,
            "仅检查资料时请移除 --policy、--bank 和 --augment。",
        )
    else:
        require(
            a.bank is not None
            and a.policy in trial.SUPPORT
            and a.policy != "assist"
            and (a.augment is not None) == (a.policy in trial.DUAL),
            "请选择有保护的策略并配齐对应的校准库。",
        )
    require(
        (a.scale_error_g is None) == a.demo,
        "实测模式需要 --scale-error-g，演示模式请勿填入实测参数。",
    )
    with TemporaryDirectory() as tmp:
        weight, z, metadata = inputs(base, Path(tmp), a.axes, a.demo)
    expected_origin = (
        ("synthetic_fixture", "synthetic_demo", "DEMO_ONLY")
        if a.demo
        else ("stationary_archives", "unverified_manual", "RECORDED")
    )
    require(
        (metadata["source"], weight["source"], weight["status"]) == expected_origin,
        "静置记录或称重来源与所选模式不一致。",
    )
    margin = DEMO_ERROR_G if a.demo else a.scale_error_g
    weights = masses(weight, margin)
    info = dict(
        **metadata,
        policy=a.policy,
        **LOCKED,
        masses_g=weights,
        scale_error_g=margin,
        source_kind="synthetic_demo" if a.demo else "unverified_stationary_inputs",
        simulated_channel=asdict(SIMULATED),
        simulated_send_ms=SEND,
        real_motion_data=False,
        status="RECHECK",
        expected=0,
        actual_timing_used_for_control=False,
    )
    ready = permitted(metadata, a.demo)
    if checking:
        # The ordinary demo deliberately continues through a timing fault.
        # Here a synthetic scheduler can never substantiate a recorded wake.
        info.update(check_only=True, simulated_channel=None, simulated_send_ms=None)
        ready = not a.demo and ready
    if not ready or checking:
        if ready:
            cross(z)  # Check both lengths and the two independent injection windows.
            info["status"] = "INPUTS_CHECKED"
        out.mkdir(parents=True, exist_ok=False)
        (out / "report.json").write_text(protocol.pack(info) + "\n", encoding="ascii")
        print(info["status"], "只检查资料，未开始动力学模拟。请查看 report.json。")
        for label, item in metadata["timeline"].items():
            fault = item.get("fault")
            print(
                label,
                item["status"],
                fault["reason"] if fault else item["planner_clock"],
            )
        return 0 if ready else 1
    signals = cross(z)
    # The checked bank is shared. Each row has a new runtime observer.
    trial.learn(a.bank, a.augment, trial.profile(a.policy))
    engine.build()
    rows = grid()
    info.update(
        expected=len(rows),
        status="SYNTHETIC_ONLY" if a.demo else "OFFLINE_ONLY",
        sources=trial.sources(a.policy),
        bank=trial.BANKS[trial.profile(a.policy)],
        companion=trial.AUXILIARY[trial.profile(a.policy)] if a.augment else None,
        numpy=np.__version__,
        mujoco=engine.mj.__version__,
    )
    info["sources"]["tools/stream_field.py"] = sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    counts = defaultdict(Counter)
    errors = Counter()
    with protocol.Log(out, info) as log:
        for i, entry in enumerate(rows, 1):
            r = single(i, entry, signals, weights, a.policy, a.bank, a.augment)
            log.append(r)
            counts[entry[0]][r["summary"]["outcome"]] += 1
            errors.update(r["summary"]["errors"])
            if i % 18 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    (out / "report.json").write_text(
        protocol.pack(dict(info, counts=counts, errors=errors)) + "\n", encoding="ascii"
    )
    print(info["status"], protocol.pack(counts), protocol.pack(errors))
    if a.demo:
        print("演示数据仅用于验证处理流程。保留原始时序检查结果，不视为通过。")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true")
    group.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--bank", type=Path)
    action.add_argument(
        "--check-only", action="store_true", help="只检查资料，不加载校准库或模拟。"
    )
    p.add_argument("--augment", type=Path)
    p.add_argument("--axes")
    p.add_argument("--scale-error-g", type=float)
    p.add_argument("--policy", choices=[s for s in trial.SUPPORT if s != "assist"])
    a = p.parse_args()
    try:
        return assess(a)
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        field.duck.Stop,
        zipfile.BadZipFile,
        csv.Error,
        argparse.ArgumentTypeError,
        json.JSONDecodeError,
    ) as exc:
        print("INVALID 离线复核中止。", str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
