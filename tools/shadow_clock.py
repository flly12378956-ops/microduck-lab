"""100 Hz local timing comparison. Synthetic events, no sensor or actuator I/O."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "edge")]
try:
    from microduck_lab.shadow import LIMITS, Monitor, PERIOD_US, samples
    from task_control import TaskController
finally:
    del sys.path[:2]

NS = PERIOD_US * 1000
HZ = 100
DURATIONS = (5, 10, 15, 30)


class ShadowWork:
    """Replay ten-channel values with local wake times and a stationary mock target."""

    def __init__(self):
        self.frames = [json.dumps(f) for f in samples("nominal")]
        self.monitor = Monitor()
        self.task = TaskController().start("frame_person", "person:synthetic")
        self.task_calls = 0
        self.first_fault = None
        self.last_observation_us = None

    def __call__(self, slot, elapsed_ns):
        # Keep the library's nominal ten-channel wave, replacing its virtual timestamps.
        f = json.loads(self.frames[slot % len(self.frames)])
        stamp = 1_000_000 + elapsed_ns // 1000
        # Hold the last observed stamp between task ticks. Subtracting nominal
        # periods from a jittery wake time would fabricate a clock regression.
        new_observation = self.last_observation_us is None or slot % 5 == 0
        if new_observation:
            self.last_observation_us = stamp
        f.update(
            seq=slot,
            clock_us=stamp,
            imu_us=stamp - 2000,
            intent_us=self.last_observation_us,
        )
        decision = self.monitor.tick(f)
        json.dumps(decision.json(), allow_nan=False)  # in memory only
        if self.first_fault is None and decision.state == "STOP_LATCHED":
            self.first_fault = {"slot": slot, "reason": decision.reason}
        if new_observation:
            t = stamp / 1e6
            obs = dict(
                t=t,
                imu_t=t,
                tilt_deg=f["tilt_deg"],
                target_id="person:synthetic",
                x=0,
                confidence=0.95,
                head_yaw_deg=0,
                support="double",
                gait_state="idle",
            )
            intent = self.task.tick(t, obs)
            self.task_calls += 1
            if intent.get("intent_only") is not True or intent["action"] not in (
                "hold",
                "stop",
            ):
                raise ValueError("合成居中任务返回意外结果。请核对配套仓库版本。")
            if self.first_fault is None and intent["action"] == "stop":
                self.first_fault = {"slot": slot, "reason": intent["reason"]}


def quantiles(rows, key):
    items = [(r[key], r["slot"]) for r in rows if r[key] is not None]
    if not items:
        return None
    values = sorted(v for v, _ in items)
    result = {
        f"p{p}": values[math.ceil(len(values) * p / 100) - 1] / 1000
        for p in (50, 95, 99)
    }
    worst, slot = max(items, key=lambda pair: pair[0])
    return dict(n=len(items), **result, maximum=worst / 1000, worst_slot=slot)


def phase(label, seconds, clock=time.perf_counter_ns, sleep=time.sleep):
    if (
        PERIOD_US != 10_000
        or label not in ("A", "B")
        or type(seconds) is not int
        or seconds not in DURATIONS
    ):
        raise ValueError("需要仓库的 100 Hz 版本，时长请选择 5、10、15 或 30 秒。")
    work = ShadowWork() if label == "B" else None
    rows = []
    n = seconds * HZ
    slot = 0
    prev = None
    start = clock() + NS
    while slot < n:
        due = start + slot * NS
        wake = clock()
        while wake < due:
            sleep((due - wake) / 1e9)
            wake = clock()
        row = dict(
            slot=slot,
            wake_ns=wake - due,
            process_ns=None,
            completion_ns=None,
            gap_ns=None,
            result="expired",
            omitted_after=0,
        )
        end = wake
        if wake < due + NS:
            if work is not None:
                work(slot, wake - start)
            end = clock()
            if end < wake:
                raise ValueError("单调时钟异常，放弃本轮。")
            row.update(
                process_ns=end - wake,
                completion_ns=end - due,
                gap_ns=None if prev is None else wake - prev,
                result="late" if end >= due + NS else "on_time",
            )
            prev = wake
        # Do not replay old callbacks or rush to consume a slot already started.
        row["omitted_after"] = min(n - slot - 1, (end - due) // NS)
        rows.append(row)
        slot += 1 + row["omitted_after"]

    omitted = sum(r["omitted_after"] for r in rows)
    expired = sum(r["result"] == "expired" for r in rows)
    late = sum(r["result"] == "late" for r in rows)
    gaps = sum((r["gap_ns"] or 0) > LIMITS["period_max_us"] * 1000 for r in rows)
    stats = {
        k + "_us": quantiles(rows, k + "_ns")
        for k in ("wake", "process", "completion", "gap")
    }
    fault = work.first_fault if work else None
    result = dict(
        planned_slots=n,
        wakeups=len(rows),
        processed=len(rows) - expired,
        expired_wakeups=expired,
        late_completions=late,
        skipped_slots=omitted,
        deadline_misses=expired + late + omitted,
        over_period_limit=gaps,
        monitor_calls=work.monitor.count if work else 0,
        task_calls=work.task_calls if work else 0,
        first_fault=fault,
        recheck=bool(fault or expired or late or omitted or gaps),
        **stats,
    )
    return result, rows


def format_phase(label, r):
    title = "A 空循环" if label == "A" else "B 十轴影子判断与居中任务"
    print(
        f"{title}  按时 {r['planned_slots'] - r['deadline_misses']} / {r['planned_slots']}  "
        f"未按时 {r['deadline_misses']}（唤醒已过期 {r['expired_wakeups']}、处理晚完 {r['late_completions']}、跳过 {r['skipped_slots']}）"
    )
    for key, name in (
        ("wake", "唤醒延后"),
        ("process", "处理耗时"),
        ("completion", "完成用时"),
        ("gap", "相邻处理起点间隔"),
    ):
        v = r[key + "_us"]
        if v:
            print(
                f"  {name}  n={v['n']}   P99 {v['p99']:.3f} µs   最大 {v['maximum']:.3f} µs   时隙 {v['worst_slot']}"
            )
        else:
            print("  " + name + "  无数据")
    print(
        f"  间隔超过 {LIMITS['period_max_us'] / 1000:g} ms 共 {r['over_period_limit']} 次。"
    )
    if label == "B":
        print(
            f"  Monitor {r['monitor_calls']} 次，TaskController {r['task_calls']} 次。"
        )
        if r["first_fault"] is not None:
            print("  首次影子停止记录", r["first_fault"])


def main(argv=None):
    p = argparse.ArgumentParser(
        description="100 Hz 本机计时。A 是空循环，B 使用仓库算法和合成输入。"
    )
    p.add_argument(
        "--seconds",
        type=int,
        choices=DURATIONS,
        default=10,
        help="每段秒数，默认 10 秒。",
    )
    p.add_argument(
        "--order", choices=("AB", "BA"), default="AB", help="AB 先空闲，BA 先影子。"
    )
    p.add_argument(
        "--out", type=Path, help="可选，写入未用过的新目录。建议 private/clock01。"
    )
    args = p.parse_args(argv)
    out = args.out
    try:
        # Some Windows Python builds expose a 15.625 ms monotonic clock.
        timer = time.get_clock_info("perf_counter")
        if not timer.monotonic or not 0 < timer.resolution <= 0.0001:
            raise ValueError(
                "需要分辨率不大于 100 µs 的单调计时器，请换用 Jetson 本机的 Python 运行。"
            )
        resolution_ns = round(timer.resolution * 1e9, 3)
        print(f"本机 perf_counter 计时分辨率 {resolution_ns:g} ns。")
        if out is not None:
            out.mkdir(parents=True, exist_ok=False)
        data, records = {}, {}
        for label in args.order:
            print(f"开始 {label} 段，请等待约 {args.seconds} 秒。", flush=True)
            data[label], records[label] = phase(label, args.seconds)
        recheck = any(d["recheck"] for d in data.values())
        for label in "AB":
            format_phase(label, data[label])
        a, b = (data[k]["completion_us"] for k in "AB")
        delta = None if not a or not b else round(b["p99"] - a["p99"], 3)
        if delta is not None:
            print(
                f"B 减 A 的完成用时 P99 差 {delta:+.3f} µs。请反序复测，不能当作纯算法开销。"
            )
        status = "RECHECK" if recheck else "TIMING_SAMPLE_ONLY"
        if out is not None:
            for label, rows in records.items():
                with (out / f"{label}.csv").open("x", encoding="utf8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
            report = dict(
                source="local-clock-synthetic-shadow",
                clock="perf_counter_ns",
                resolution_ns=resolution_ns,
                period_us=PERIOD_US,
                gap_limit_us=LIMITS["period_max_us"],
                order=args.order,
                seconds_each=args.seconds,
                phases=data,
                completion_p99_delta_us=delta,
                status=status,
            )
            with (out / "summary.json").open("x", encoding="utf8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
            print("已在指定目录写入 A.csv、B.csv 和 summary.json。")
        print(
            "只测本机调度、内存和部分算法。没有采集硬件或推理时延，不能据此开机运动。"
        )
        print(
            status, "保留记录，排查后复测。" if recheck else "本轮未观察到超时或停止。"
        )
        return int(recheck)
    except FileExistsError:
        print("STOP  输出目录或文件已存在，保留原件，请换新目录。")
    except KeyboardInterrupt:
        print("STOP  已中断，忽略不完整目录，下次换新目录。")
    except (OSError, ValueError) as exc:
        print("STOP  运行或保存失败，请检查版本和输出位置。", exc)
    return 2


if __name__ == "__main__":
    sys.exit(main())
