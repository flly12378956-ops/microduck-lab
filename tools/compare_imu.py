"""Compare two independent S6.1 report/trace pairs locally. No hardware or writes."""

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys

if __package__:
    from . import review_s6 as review
else:
    import review_s6 as review


def read_pair_member(path):
    _, notes = review.inspect_report(path)
    r = json.loads(
        path.read_text(encoding="utf-8-sig"), object_pairs_hook=review.unique_keys
    )
    start = datetime.fromisoformat(r["started"])
    review.require(
        start.tzinfo is not None, "缺少带时区的采集时间。请用原 ZIP 重新复算。"
    )
    fifo = r["imu"]["fifo_clock"]
    origin = review.count(fifo["origin_monotonic_ns"], 1)
    uncertainty = fifo["visibility_uncertainty_ms"]
    review.require(
        review.number(uncertainty["maximum"]) >= uncertainty["p99"] >= 0,
        "FIFO 范围最大值与 P99 不符，请用原 ZIP 重新复算。",
    )
    # Distinguish separate archives even if renamed, moved, or copied.
    # Compare all 3 axes numerically, independent of ZIP names or CSV formatting.
    with path.with_name("imu_estimated.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        series = [
            tuple(float(row[k]) for k in ("gx_dps", "gy_dps", "gz_dps"))
            for row in csv.DictReader(f)
        ]
    review.require(
        len(series) == r["imu"]["samples"],
        "两次读取时文件不一致。请勿同时修改报告或 CSV。",
    )
    return r, notes, start, origin, series


def compare(first, second):
    review.require(
        not first.samefile(second), "两次选择了同一文件。必须使用两次独立采集。"
    )
    (a, an, ta, oa, va), (b, bn, tb, ob, vb) = map(read_pair_member, (first, second))
    review.require(
        ta != tb and oa != ob and va != vb,
        "采集时间、FIFO 起点或完整角速度序列重复。请勿把同一包复算两次。",
    )
    warnings = [
        f"{tag}  {note}" for tag, notes in (("A", an), ("B", bn)) for note in notes
    ]
    for tag, report in (("A", a), ("B", b)):
        for note in report["imu"]["warnings"]:
            review.require(
                isinstance(note, str) and note and note.isprintable(),
                "采集警告格式异常。请重新复算。",
            )
            warnings.append(f"{tag}  原采集警告  {note[:160]}")
    if (tb - ta).total_seconds() < 33 + a["seconds_requested"]:
        warnings.append(
            "B 的开始时间早于 A，或两轮不足完整采集间隔。核对顺序和系统时钟。"
        )
    if any(a["device"][k] != b["device"][k] for k in ("address", "bus")):
        warnings.append("两轮的总线号或地址不同，请核对传感器和接线。")
    if a["seconds_requested"] != b["seconds_requested"]:
        warnings.append("两轮时长不同。为比较漂移，请保持相同采集时长。")
    qa, qb = a["imu"], b["imu"]
    # A conservative repeatability flag, not an alignment or safety threshold.
    gap = math.dist(qa["gravity_g"], qb["gravity_g"])
    if gap > qa["max_deviation_g"] + qb["max_deviation_g"] + 1.0 / 8192:
        warnings.append(
            "两次重力向量差超出各轮观测波动之和加 1 个加速度计数。核对姿态与固定。"
        )
    lines = ["A 为第一次输入，B 为第二次。差值按 B 减 A。"]
    for tag, q, start in (("A", qa, ta), ("B", qb, tb)):
        g = "  ".join(f"{v:+.5f}" for v in q["gravity_g"])
        lines.append(
            f"{tag}  {start.isoformat()}  {q['samples']} 组，{q['rate_hz']:.3f} Hz，重力 XYZ  {g} g。采集警告 {len(q['warnings'])} 条。"
        )
    lines.append(f"两轮重力向量差的模 {gap:.5f} g。静置无法核对机身前向。")
    lines.append(
        "传感器角速度均值仅估计静置偏置。漂移为末四分之一均值减首四分之一均值。"
    )
    for axis in "xyz":
        va_axis, vb_axis = qa["gyro_dps"][axis], qb["gyro_dps"][axis]
        for key, label in (
            ("mean", "静置均值"),
            ("std", "标准差"),
            ("drift", "漂移"),
            ("peak_abs", "绝对峰值"),
        ):
            left, right = va_axis[key], vb_axis[key]
            lines.append(
                f"{axis.upper()} {label}   A {left:+.6f}   B {right:+.6f}   差 {right - left:+.6f} °/s"
            )
        if abs(vb_axis["mean"] - va_axis["mean"]) > 0.08:
            warnings.append(
                axis.upper()
                + " 轴两轮均值相差超过 0.08 °/s。按本项目复查提示核对温漂和静置环境。"
            )
    for key, label in (("idle", "空闲"), ("during", "采集中")):
        for tag, r in (("A", a), ("B", b)):
            c = r[key]
            t = c["lateness_us"]
            lines.append(
                f"{label} {tag}   100 Hz 唤醒延后 P99 {t['p99']:.1f} µs   最大 {t['maximum']:.1f} µs   跳过 {c['skipped_slots']} 槽"
            )
    for tag, q in (("A", qa), ("B", qb)):
        t = q["fifo_clock"]["visibility_uncertainty_ms"]
        lines.append(
            f"FIFO {tag}   可见时刻范围宽度 P99 {t['p99']:.3f} ms   最大 {t['maximum']:.3f} ms"
        )
    return lines, warnings


def main(argv=None):
    p = argparse.ArgumentParser(
        description="两轮独立的 S6.1 静置报告比较。只读本地文件。"
    )
    p.add_argument("first", type=Path, help="第一轮 review.json")
    p.add_argument("second", type=Path, help="第二轮 review.json")
    args = p.parse_args(argv)
    try:
        lines, notes = compare(args.first, args.second)
    except (
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        OSError,
        AttributeError,
        csv.Error,
        RecursionError,
        OverflowError,
    ) as exc:
        msg = (
            str(exc)
            if isinstance(exc, review.Block)
            else "报告或配套文件无法读取。请从两个原始 ZIP 分别复算到新目录。"
        )
        print("STOP  " + msg)
        print("请分别运行 tools/review_s6.py 检查 A 和 B。")
        return 2
    print(*lines, sep="\n")
    print(
        "仅比较静置文件。不能证明数据来源、安装朝向、真实控制或总线延迟。禁止据此使能。"
    )
    if notes:
        print(*notes, sep="\n")
        print("RECHECK  请查看各自 HTML 的警告并排查，保持同一配置重采。")
        return 1
    print("READY_FOR_REVIEW  仅可交人工复核，无校准写入或运动许可。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
