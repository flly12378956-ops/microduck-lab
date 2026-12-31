"""100 Hz synthetic host scheduling exercise. Only timestamps, no device backend."""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import shadow_clock as shadow

MS = 1_000_000
PERIOD = shadow.NS
SLOTS = 1400
FLOOR = {"hold": 0, "gate1": MS, "gate2": 2 * MS}
MODES = tuple(FLOOR)
FIELDS = (
    "slot deadline_ns wake_ns late_ns skipped_after ready_ns planned_ns "
    "checked_ns release_ns result"
).split()
FLAGS = dict(
    hardware_output=False, authorizes_motion=False, command_rtt_ms=None,
    link_delay_ms=None, actuator_apply_ms=None,
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def integer(x):
    return type(x) is int and 0 <= x < 2**63


def resolution_ns():
    timer = time.get_clock_info("monotonic")
    require(
        timer.monotonic and not timer.adjustable and 0 < timer.resolution <= 0.0001,
        "需要分辨率不粗于 100 µs 的不可调单调时钟",
    )
    return math.ceil(timer.resolution * 1e9)


def plan(mode, deadline_ns, ready_ns):
    """Same lower bounds as stride_rate, continuous integer ns, no delay forecast."""
    require(
        mode in FLOOR and integer(deadline_ns) and integer(ready_ns)
        and deadline_ns <= ready_ns < deadline_ns + PERIOD,
        "非法或过期的时隙",
    )
    return max(ready_ns, deadline_ns + FLOOR[mode])


def row_for(mode, slot, deadline, wake, ready, checked):
    require(
        integer(wake) and integer(checked) and deadline <= wake <= checked
        and (ready is None or (integer(ready) and wake <= ready <= checked)),
        "时钟或阶段顺序异常",
    )
    end = deadline + PERIOD
    planned = release = None
    if wake >= end:
        require(ready is None and checked == wake, "过期唤醒不得执行")
        result = "expired_wake"
    else:
        require(ready is not None, "缺少备妥时刻")
        if ready >= end:
            require(checked == ready, "备妥过晚不得等待释放")
            result = "expired_ready"
        else:
            planned = plan(mode, deadline, ready)
            require(checked >= planned, "早于计划下界")
            if checked >= end:
                result = "expired_wait"
            else:
                result, release = "marked", checked
    skipped = min(SLOTS - slot - 1, (checked - deadline) // PERIOD)
    return dict(
        slot=slot, deadline_ns=deadline, wake_ns=wake, late_ns=wake - deadline,
        skipped_after=skipped, ready_ns=ready, planned_ns=planned, checked_ns=checked,
        release_ns=release, result=result,
    )


def phase(mode, clock=time.monotonic_ns, sleep=time.sleep):
    """Observe local times. No packet, no user callback and no catch-up loop."""
    require(mode in FLOOR and PERIOD == 10 * MS, "需要 100 Hz 版本")
    work = shadow.ShadowWork()
    latest = 0

    def now():
        nonlocal latest
        stamp = clock()
        require(integer(stamp) and stamp >= latest, "单调时钟倒退或无效")
        latest = stamp
        return stamp

    def wait_until(target):
        current = now()
        while current < target:
            sleep((target - current) / 1e9)
            previous, current = current, now()
            require(current > previous, "休眠后时钟未前进")
        return current

    rows = []
    origin = now() + PERIOD
    slot = 0
    while slot < SLOTS:
        due = origin + slot * PERIOD
        checked = wake = wait_until(due)
        ready = None
        if wake < due + PERIOD:
            work(slot, wake - origin)
            checked = ready = now()
            if ready < due + PERIOD:
                # This last monotonic read is the in-memory release marker.
                checked = wait_until(plan(mode, due, ready))
        row = row_for(mode, slot, due, wake, ready, checked)
        rows.append(row)
        slot += 1 + row["skipped_after"]
    return rows


def analyse(mode, rows):
    """Rebuild slot history and synthetic guard state without sleeping."""
    require(
        mode in FLOOR and isinstance(rows, list) and 0 < len(rows) <= SLOTS
        and all(type(row) is dict for row in rows),
        "缺少或多出时隙",
    )
    work = shadow.ShadowWork()
    samples = []
    expired = dict(expired_wake=0, expired_ready=0, expired_wait=0)
    marked = skipped = ready_over = release_over = ready_grid = off_grid = outside = 0
    prev = None
    slot = 0
    origin = rows[0].get("deadline_ns")
    require(integer(origin), "无效时间原点")
    for row in rows:
        require(
            set(row) == set(FIELDS) and slot < SLOTS
            and all(row[f] is None or integer(row[f]) for f in FIELDS[:-1]),
            "字段或时隙编号异常",
        )
        due = origin + slot * PERIOD
        wake, ready = row["wake_ns"], row["ready_ns"]
        expected = row_for(mode, slot, due, wake, ready, row["checked_ns"])
        require(row == expected, "原始时刻与判读不符")
        planned, release = row["planned_ns"], row["release_ns"]
        gap = None
        if ready is not None:
            work(slot, wake - origin)
            ready_over += int(ready - due > 2 * MS)
            ready_grid += int((ready - due) % MS != 0)
        if release is not None:
            marked += 1
            release_over += int(release - due > 2 * MS)
            off_grid += int((release - due) % MS != 0)
            if prev is not None:
                gap = release - prev
                outside += int(not 8 * MS <= gap <= 12 * MS)
            prev = release
        else:
            expired[row["result"]] += 1
        samples.append(dict(
            slot=slot, wake=wake - due,
            prepare=None if ready is None else ready - wake,
            ready=None if ready is None else ready - due,
            plan=None if planned is None else planned - due,
            # A failed wait still contributes its full delay. No mark is invented.
            wait=None if planned is None else row["checked_ns"] - ready,
            overshoot=None if planned is None else row["checked_ns"] - planned,
            release=None if release is None else release - due,
            release_gap=gap,
        ))
        skipped += row["skipped_after"]
        slot += 1 + row["skipped_after"]
    require(slot == SLOTS, "尾部时隙缺失")
    misses = skipped + sum(expired.values())
    require(marked + misses == SLOTS, "时隙记账错误")
    quantiles = {
        key + "_us": shadow.quantiles(samples, key) for key in samples[0] if key != "slot"
    }
    schedule_recheck = bool(misses or outside or work.first_fault)
    model_recheck = bool(ready_over or release_over)
    return dict(
        planned_slots=SLOTS, wakeups=len(rows), marked=marked, skipped_slots=skipped,
        deadline_misses=misses, outside_8_12ms=outside, ready_over_2ms=ready_over,
        release_over_2ms=release_over, off_ms_grid=off_grid, first_fault=work.first_fault,
        monitor_calls=work.monitor.count, task_calls=work.task_calls,
        ready_off_ms_grid=ready_grid, schedule_recheck=schedule_recheck,
        model_recheck=model_recheck, recheck=schedule_recheck or model_recheck,
        **expired, **quantiles,
    )


def order(number):
    require(type(number) is int and 1 <= number <= 3, "轮次须为 1、2 或 3")
    i = number - 1
    return list(MODES[i:] + MODES[:i])


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("ascii")


def read_file(path, limit):
    require(path.is_file() and not path.is_symlink(), "需要普通文件")
    with path.open("rb") as src:
        data = src.read(limit + 1)
    require(len(data) <= limit, "文件过大")
    return data


def parse(data):
    reader = csv.DictReader(io.StringIO(data.decode("ascii"), newline=""), strict=True)
    require(reader.fieldnames == FIELDS, "CSV 表头不符")
    rows = []
    for row in reader:
        require(
            len(rows) < SLOTS and set(row) == set(FIELDS) and None not in row.values(),
            "CSV 行缺失或溢出",
        )
        for key in FIELDS[:-1]:
            text = row[key]
            require(not text or (text.isdigit() and len(text) <= 19), "需要非负整数纳秒")
            row[key] = int(text) if text else None
        rows.append(row)
    require(csv_bytes(rows) == data, "CSV 格式变化")
    return rows


def encode(data):
    return (json.dumps(
        data, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ) + "\n").encode("ascii")


def summarize(number, resolution, version, traces):
    require(integer(resolution) and 0 < resolution <= 100_000, "时钟分辨率无效")
    require(
        isinstance(version, list) and len(version) == 3
        and all(integer(v) and v <= 999 for v in version),
        "缺少 Python 版本",
    )
    phases = {}
    previous = None
    for mode in order(number):
        rows = traces[mode]
        phases[mode] = analyse(mode, rows)
        require(previous is None or rows[0]["deadline_ns"] > previous, "阶段倒序或重叠")
        previous = rows[-1]["checked_ns"]
        phases[mode]["csv_sha256"] = sha256(csv_bytes(rows)).hexdigest()
    sources = {
        name: sha256(Path(path).read_bytes()).hexdigest()
        for name, path in (
            ("release_clock", __file__),
            ("shadow_clock", shadow.__file__),
            ("shadow", sys.modules[shadow.Monitor.__module__].__file__),
            ("task_control", sys.modules[shadow.TaskController.__module__].__file__),
        )
    }
    return dict(
        source="synthetic-shadow-release-v1", clock="monotonic_ns",
        resolution_ns=resolution, python=version, sources=sources, period_ns=PERIOD,
        round=number, order=order(number), phases=phases,
        status="RECHECK" if any(r["recheck"] for r in phases.values()) else "TIMING_ONLY",
        **FLAGS,
    )


def record(folder, number):
    sequence = order(number)
    resolution = resolution_ns()
    folder.mkdir(parents=True, exist_ok=False)
    traces = {mode: phase(mode) for mode in sequence}
    # Timing has ended. Save raw data first and the completion report last.
    for mode, rows in traces.items():
        with (folder / (mode + ".csv")).open("xb") as dest:
            dest.write(csv_bytes(rows))
    report = summarize(number, resolution, list(sys.version_info[:3]), traces)
    with (folder / "summary.json").open("xb") as dest:
        dest.write(encode(report))
    return report


def review(folder):
    require(folder.is_dir() and not folder.is_symlink(), "需要独立记录目录")
    saved = read_file(folder / "summary.json", 65536)
    data = json.loads(saved)
    require(isinstance(data, dict), "记录头错误")
    traces = {
        mode: parse(read_file(folder / (mode + ".csv"), 1048576)) for mode in MODES
    }
    rebuilt = summarize(data.get("round"), data.get("resolution_ns"), data.get("python"), traces)
    require(encode(rebuilt) == saved, "记录、程序版本或摘要不一致")
    return rebuilt


def compare(folders):
    records = [review(f) for f in folders]
    require(
        [r["round"] for r in records] == [1, 2, 3]
        and all(
            r["python"] == records[0]["python"]
            and r["resolution_ns"] == records[0]["resolution_ns"] for r in records
        ),
        "需要同版本、同分辨率且依次为 1、2、3 的记录",
    )
    result = {}
    for mode in MODES:
        runs = [r["phases"][mode] for r in records]
        result[mode] = {
            key: [x[key] for x in runs]
            for key in (
                "marked", "deadline_misses", "outside_8_12ms", "first_fault",
                "ready_over_2ms", "release_over_2ms", "ready_off_ms_grid", "off_ms_grid",
                "schedule_recheck", "model_recheck", "recheck",
            )
        }
        for key in ("ready_us", "release_us", "overshoot_us", "release_gap_us"):
            for rank in ("p99", "maximum"):
                result[mode][key + "_" + rank] = [
                    x[key][rank] if x[key] else None for x in runs
                ]
    return dict(
        status="RECHECK" if any(r["status"] == "RECHECK" for r in records) else "TIMING_ONLY",
        phases=result, resolution_ns=records[0]["resolution_ns"], **FLAGS,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description="合成 100 Hz 主机时序。无传感器或设备接口。")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--review", type=Path)
    action.add_argument("--compare", type=Path, nargs=3)
    p.add_argument("--round", type=int, choices=(1, 2, 3))
    args = p.parse_args(argv)
    if (args.out is None) != (args.round is None):
        p.error("--out 和 --round 需同时指定，复核时省略")
    try:
        if args.out:
            report = record(args.out, args.round)
        elif args.review:
            report = review(args.review)
        else:
            report = compare(args.compare)
        print(encode(report).decode("ascii"), end="")
        return int(report["status"] == "RECHECK")
    except FileExistsError:
        print("STOP 记录目录已存在，保留原件，请另选新目录。", file=sys.stderr)
    except KeyboardInterrupt:
        print("STOP 计时中断，不完整目录不能用于比较。", file=sys.stderr)
    except (ValueError, OSError, csv.Error, RecursionError) as error:
        print("STOP 无法完成计时或复核", error, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
