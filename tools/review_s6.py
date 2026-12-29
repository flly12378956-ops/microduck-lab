"""Offline second review of an S6.1 report. Never opens a sensor or authorizes motion.

Run s6/back.py on the original, private Jetson ZIP first. Keep its two output
files together. An internally consistent file is not proof of physical origin.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys


class Block(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Block(message)


def number(v):
    require(
        type(v) in (int, float) and math.isfinite(v), "报告有空值、非数字或无效数值。"
    )
    return v


def count(v, minimum=0):
    require(type(v) is int and v >= minimum, "计数值或单位与 S6.1 不符。")
    return v


def unique_keys(items):
    result = {}
    for key, value in items:
        require(key not in result, "报告含重名字段。请从原 ZIP 复算。")
        result[key] = value
    return result


def check_device(rep, notes):
    require(rep["version"] == "S6.1", "请使用配套的 S6.1 采集和复核程序。")
    require(
        rep["source"] == "jetson-i2c",
        "只接收 Jetson 实测。合成、定时练习均不能替代实测。",
    )
    require(rep["failure"] is None, "这是故障记录，请先看采集时生成的 HTML。")
    require(rep["mode"] == "fifo", "需要默认 FIFO 模式。直读和定时模式仅可诊断。")
    require(rep["static_confirmed"] is True, "缺少静置确认。")
    if rep["mass_g"] is not None:
        require(
            500 <= number(rep["mass_g"]) <= 20000,
            "整机质量单位异常，须为完整称量的克数。",
        )
    require(
        rep["motors_opened"] is False
        and all(rep[k] is None for k in ("servo_bus_ms", "encoder_ms", "frame_ms")),
        "本轮不接动力，也不测舵机、编码器或闭环周期。报告范围异常。",
    )
    info, dev = rep["info"], rep["device"]
    board = str(info["board"]).lower()
    require(
        info["system"] == "linux"
        and info["arch"] in ("arm64", "aarch64")
        and "jetson" in board
        and "orin" in board
        and ("nano" in board or "p3768" in board)
        and "emulat" not in board
        and info["kernel"] != "fixture"
        and info["python"] != "fixture",
        "板型或环境与目标开发套件不符。请核对采集来源。",
    )
    require(
        dev["pins"] == "J12 3 SDA, 5 SCL"
        and dev["address"] in ("0x68", "0x69")
        and dev["who_am_i"] == "0x47",
        "芯片身份或接口不符合预期。先断电对照引脚和模块型号。",
    )
    bus = count(dev["bus"])
    candidates = [count(b["number"]) for b in info["buses"] if b["is_j12"] is True]
    if candidates != [bus]:
        notes.append("不能仅凭报告唯一确认 J12 控制器。核对设备树与实物，勿猜总线号。")
    require(
        dev["lost_counter_zero"] is True, "没有通过 FIFO 丢包检查，保留原包并复采。"
    )
    before = dev["before"]
    require(
        dev["restored"] is True
        and before == dev["after"]
        and not dev.get("restore_issue"),
        "原始配置未确认恢复。停止采集，正常关机断电，检查接线和设备状态。",
    )
    keys = {"0x4E", "0x16", "0x5F", "0x54", "0x4F", "0x50", "0x4C", "0x4D"}
    require(
        set(before) == keys
        and all(re.fullmatch(r"0x[0-9A-F]{2}", v) for v in before.values()),
        "缺少完整的寄存器恢复证据。",
    )
    r = {k: int(v, 16) for k, v in before.items()}
    want = {
        "0x4F": (r["0x4F"] & 16) | 0x67,
        "0x50": (r["0x50"] & 16) | 0x47,
        "0x54": (r["0x54"] & 0xE0) | 1,
        "0x5F": (r["0x5F"] & 0x80) | 7,
        "0x16": (r["0x16"] & 0x3F) | 0x80,
        "0x4E": (r["0x4E"] & 0xD0) | 0x0F,
    }
    require(
        not (r["0x4E"] & 15 or r["0x16"] & 0xC0 or r["0x4D"] & 4)
        and r["0x4C"] & 0xF0 == 0x30
        and dev["during"] == {k: f"0x{v:02X}" for k, v in want.items()},
        "采集配置与 S6.1 200 Hz FIFO 模式不匹配。",
    )


def check_clock(t, seconds, label, notes):
    slots = count(t["planned_slots"])
    wakes = count(t["wakeups"], 1)
    skipped = count(t["skipped_slots"])
    late = t["lateness_us"]
    require(
        slots == count(t["covered_slots"]) == wakes + skipped == seconds * 100
        and count(late["n"]) == wakes
        and count(t["over_10ms"]) <= wakes,
        "定时记录不完整或时隙数不一致，需复采。",
    )
    values = [number(late[k]) for k in ("minimum", "median", "p95", "p99", "maximum")]
    require(0 <= values[0] and values == sorted(values), "定时统计字段不一致。")
    if skipped or t["over_10ms"] or late["maximum"] >= 10000:
        notes.append(
            label + "有时隙跳过或延后至少一个 10 ms 周期。关闭后台负载，复采对照。"
        )
    return (
        f"{label}  100 Hz 唤醒 P99 {late['p99']:.1f} µs，跳过 {skipped} / {slots} 槽。"
    )


def check_trace(path, q):
    n = q["samples"]
    require(
        path.is_file() and 0 < path.stat().st_size < 4 * 1024**2,
        "同目录缺少有效 imu_estimated.csv。请用原始 ZIP 复算，不要手工补表。",
    )
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        header = "stream seq sample_ms receive_ms gx_dps gy_dps gz_dps quiet".split()
        require(next(rows, None) == header, "静置 CSV 表头不符。")
        last_t, last_rx, start, total = None, None, None, 0
        axes = {a: [] for a in "xyz"}
        for k, row in enumerate(rows):
            require(
                len(row) == 8
                and k < n
                and row[:2] == ["imu", str(k)]
                and row[-1] == "1",
                "静置记录缺行、重复、表格错位或含非静止段。",
            )
            t, rx, *rates = [number(float(v)) for v in row[2:7]]
            for axis, value in zip("xyz", rates):
                axes[axis].append(value)
            require(rx >= t >= 0 and rx - t <= 250.000001, "样本时刻和收到时刻矛盾。")
            if k == 0:
                start = t
                rx_start = rx
            else:
                require(t > last_t and rx >= last_rx, "估计时间不连续。")
                if k <= 6000:
                    require(abs(t - last_t - 5) < 0.75, "前 6001 个样本时钟不连续。")
                if k == 6000:
                    require(abs(t - start - 30000) < 100, "前 30 秒时钟超差。")
            total, last_t, last_rx = k + 1, t, rx
        require(total == n, "静置 CSV 行数与报告不一致。请从原始 ZIP 复算。")
        require(
            abs((last_rx - rx_start) / 1000 - q["seconds_by_rx"]) <= 1e-6,
            "静置 CSV 时间与报告不符。",
        )
        size = n // 4
        for axis, v in axes.items():
            expected = q["gyro_dps"][axis]
            actual = dict(
                mean=statistics.fmean(v),
                std=statistics.stdev(v),
                peak_abs=max(map(abs, v)),
                drift=statistics.fmean(v[-size:]) - statistics.fmean(v[:size]),
            )
            require(
                all(abs(value - expected[k]) <= 1e-6 for k, value in actual.items()),
                "静置 CSV 的角速度与报告不符。可能混用了不同轮次，请重新复算。",
            )


def inspect_report(path):
    require(
        path.is_file() and 0 < path.stat().st_size < 300000,
        "找不到相符的 review.json。先用 s6/back.py 复算原始实测包。",
    )
    rep = json.loads(
        path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys
    )
    notes = []
    check_device(rep, notes)
    q = rep["imu"]
    require(
        q["mode"] == "fifo" and q["blocked"] == [],
        "静置筛查未通过。请看 imu.blocked，排查后重采。",
    )
    require(
        q["estimated_trace_ready"] is True, "未得到合格时序，核对 imu.warnings 后重采。"
    )
    require(isinstance(q["warnings"], list), "缺失警告清单。")
    if q["warnings"]:
        notes.append(
            "采集有警告。对照 HTML 复核 imu.warnings，查温漂、安装和时钟，重采对照。"
        )
    seconds = count(rep["seconds_requested"])
    n, hz, duration = (
        count(q["samples"]),
        number(q["rate_hz"]),
        number(q["seconds_by_rx"]),
    )
    require(
        35 <= seconds <= 60
        and 6001 <= n <= 16000
        and 195 <= hz <= 205
        and 0.96 * seconds < duration < 1.04 * seconds
        and abs(hz - (n - 1) / duration) < 0.0001,
        "样本量、持续时间或频率不符合本轮默认采集。不要修改时间戳。",
    )
    g = [number(v) for v in q["gravity_g"]]
    require(
        len(g) == 3
        and 0.83 <= number(q["norm_g"]["median"]) <= 1.17
        and 0 <= number(q["max_deviation_g"]) <= 0.24
        and 0.83 <= math.hypot(*g) <= 1.17,
        "重力或移动幅度异常。重新固定，保持静止再采。",
    )
    lines = [
        f"FIFO  {n} 组，{duration:.3f} s，{hz:.3f} Hz。已记录设置恢复及芯片丢包检查。",
        f"传感器轴重力中值  X {g[0]:+.4f}   Y {g[1]:+.4f}   Z {g[2]:+.4f} g。请另核对前、左、上。",
        check_clock(rep["idle"], 30, "空闲", notes),
        check_clock(rep["during"], seconds, "采集中", notes),
    ]
    for axis in "xyz":
        a = q["gyro_dps"][axis]
        mean, std, drift, peak = [
            number(a[k]) for k in ("mean", "std", "drift", "peak_abs")
        ]
        require(
            abs(mean) <= 2
            and 0 < std <= 1
            and abs(mean) <= peak <= 12
            and 0 < number(q["accel_g"][axis]["std"]) <= 0.045,
            "静态六轴记录异常。检查振动、卡死或晃动，固定后重采。",
        )
        if abs(mean) > 0.15 or std > 0.165 or abs(drift) > 0.08:
            notes.append(
                axis.upper() + " 轴超出原模型静置对照范围。检查热稳定和安装后复采。"
            )
        lines.append(
            f"{axis.upper()} 角速度   均值 {mean:+.4f}   标准差 {std:.4f}   漂移 {drift:+.4f} °/s"
        )
    uncertainty = number(q["fifo_clock"]["visibility_uncertainty_ms"]["p99"])
    require(uncertainty >= 0, "FIFO 可见时刻的误差范围异常。")
    if uncertainty > 5:
        notes.append("FIFO 可见时刻误差范围 P99 超过 5 ms。检查总线负载和调度。")
    check_trace(path.with_name("imu_estimated.csv"), q)
    return lines, notes


def main(argv=None):
    p = argparse.ArgumentParser(description="复核 S6.1 实测报告，仅读本地文件。")
    p.add_argument(
        "review", type=Path, help="s6/back.py 输出的 review.json，保留同目录 CSV。"
    )
    args = p.parse_args(argv)
    try:
        lines, notes = inspect_report(args.review)
    except (
        KeyError,
        TypeError,
        OSError,
        OverflowError,
        IndexError,
        AttributeError,
        csv.Error,
        ValueError,
        RecursionError,
    ) as exc:
        why = (
            str(exc)
            if isinstance(exc, Block)
            else "文件不可读或结构异常。请用配套程序从原 ZIP 复算。"
        )
        print("STOP  " + why)
        print("请不要据此调整参数或启动舵机。")
        return 2
    print(*lines, sep="\n")
    print(
        "仅读本地文件。无法证明来源、安装方向、实际控制时延或带载能力。不得据此使能。"
    )
    if notes:
        print(*notes, sep="\n")
        print("RECHECK  先查明原因并复采，勿直接采用这组数据。")
        return 1
    print("READY_FOR_REVIEW  可交人工复核，不能自动使用或授权运动。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
