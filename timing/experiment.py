"""Deterministic, offline, scheduling-only stress tests for a synthetic 100 Hz source."""

import csv
import heapq
import json
import random
from collections import Counter
from pathlib import Path

from jetson_queue import Frame, Executor, PERIOD, TARGET, BUS, LEASE, WATCHDOG, WINDOW

N, SID = 1400, 1101

CASES = {
    "nominal": ("24 ms 单向延迟及 ±1.5 ms 抖动", None),
    "reorder": ("相邻帧提前到达", None),
    "replay": ("会话串入、重复及重放", None),
    "deadline": ("正好赶上 38 ms 发令时刻", None),
    "late": ("迟到 0.5 ms", "missing_slot"),
    "loss": ("丢失单帧", "missing_slot"),
    "burst": ("连续丢 6 帧", "missing_slot"),
    "disconnect": ("帧源断流", "missing_slot"),
    "lease": ("任务心跳中断，帧仍持续进入", "lease_expired"),
    "bus_late": ("末段耗时 2.5 ms", "late_bus"),
    "bus_lost": ("总线完成通知丢失", "bus_timeout"),
    "bus_timeout": ("总线耗时 12 ms", "bus_timeout"),
    "timer_late": ("调度线程错过 0.5 ms", "missed_wakeup"),
    "bad_stamp": ("发送时间戳与序号不符", "missing_slot"),
    "wrong_ack": ("错误会话和序号的完成通知", None),
    "mixed": ("综合随机故障", "variable"),
}


def simulate(name, seed, trace=False):
    rng = random.Random(seed)
    q = Executor(SID, 0, N)
    events, history = [], []
    idx = rng.randrange(200, 1200)
    serial = 0

    def schedule(now, priority, kind, token=None):
        nonlocal serial
        serial += 1
        heapq.heappush(events, (now, priority, serial, kind, token))

    for t in range(30_000, N * PERIOD + TARGET, 30_000):
        if name == "lease" and t >= idx * PERIOD:
            continue
        schedule(t, 0, "beat", t)
    for seq in range(N):
        t = seq * PERIOD
        due = t + TARGET - BUS
        # 0.5 ms quantization matches the offline physics clock.
        delay = 24_000 + round(rng.uniform(-3, 3)) * 500
        if name == "reorder":
            delay = 37_000 if seq % 2 == 0 else 9_000
        if name == "deadline" or (seq == idx and name == "late"):
            delay = 38_000 if name == "deadline" else 38_500
        missing = (
            (name == "loss" and seq == idx)
            or (name == "burst" and idx <= seq < idx + 6)
            or (name == "disconnect" and seq >= idx)
        )
        if name == "mixed":
            delay = rng.randrange(18, 76) * 500
            missing = rng.random() < 0.00035
            if rng.random() < 0.0005:
                delay += 35_000
        frame = Frame(SID, seq, t + int(seq == idx and name == "bad_stamp"))
        if not missing:
            schedule(t + delay, 1, "arrival", frame)
        if (name == "replay" and seq % 11 == 0) or (name == "mixed" and rng.random() < 0.03):
            schedule(t + 1_000, 1, "arrival", Frame(SID - 1, seq, t))
            schedule(t + delay + 500, 1, "arrival", frame)
            schedule(due + 8_000, 1, "arrival", frame)
        schedule(due + (500 if name == "timer_late" and seq == idx else 0), 2, "tick")
        schedule(due + WATCHDOG, 2, "check")
    issued, confirmed = [], []
    stopped = False
    while events:
        time, priority, _, event, token = heapq.heappop(events)
        if event == "beat":
            q.heartbeat(time, SID, token)
            schedule(token + LEASE, 2, "check")
        elif event == "arrival":
            q.receive(time, token)
        elif event == "ack":
            accepted = q.acknowledge(time, *token)
            if accepted:
                confirmed.append(time - (token[1] * PERIOD))
        else:
            frame = q.poll(time)
            if frame is not None:
                assert not stopped and frame.seq == len(issued)
                assert (
                    frame.generated == frame.seq * PERIOD and time - frame.generated == TARGET - BUS
                )
                assert frame.session == SID
                assert not issued or time - issued[-1] == PERIOD
                issued.append(time)
                cost = BUS
                if name == "wrong_ack" and frame.seq % 11 == 0:
                    schedule(time + 500, 0, "ack", (SID + 2, frame.seq))
                    schedule(time + 1_000, 0, "ack", (SID, frame.seq + 1))
                if frame.seq == idx:
                    cost = {"bus_late": 2500, "bus_lost": None, "bus_timeout": 12000}.get(name, BUS)
                if name == "mixed" and rng.random() < 0.00035:
                    cost = rng.choice([None, 2500, 12000])
                if cost is not None:
                    schedule(time + cost, 0, "ack", (SID, frame.seq))
        if trace and abs(time - (idx * PERIOD + TARGET)) < 46_000:
            history.append([time, event, q.completed, len(q.queue), q.reason or ""])
        if q.reason:
            stopped = True
            assert not q.queue
        if q.finished:
            break

    expected = CASES[name][1]
    assert expected == "variable" or q.reason == expected, (name, q.reason)
    assert q.finished != bool(q.reason)
    assert all(age == TARGET for age in confirmed)
    assert q.peak_buffer <= WINDOW
    assert len(issued) == q.next and len(confirmed) == q.completed
    assert len(issued) - len(confirmed) == int(q.pending is not None)
    if q.finished:
        assert q.completed == N
    if name in ["loss", "burst", "disconnect", "bad_stamp", "late"]:
        assert q.next == idx and q.stopped_at == idx * PERIOD + TARGET - BUS
    if name in ["bus_lost", "bus_timeout"]:
        assert q.next == idx + 1 and q.stopped_at == idx * PERIOD + TARGET - BUS + WATCHDOG
    if name == "lease":
        assert q.stopped_at == q.beat + LEASE
    if name == "reorder":
        assert q.reordered == N // 2
    if name == "replay":
        assert all(q.drops[k] for k in ("stale", "duplicate", "session"))
    if name == "wrong_ack":
        assert q.drops["wrong_ack"] > 0
    return dict(
        case=name,
        seed=seed,
        focus_seq=idx,
        issued=q.next,
        confirmed=q.completed,
        blocked=q.reason or "",
        stopped_us=q.stopped_at,
        unconfirmed=int(q.pending is not None),
        max_buffer=q.peak_buffer,
        restored_order=q.reordered,
        rejected=sum(q.drops.values()),
        drop_reasons=dict(q.drops),
    ), history


def main():
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    OUT = cli.parse_args().out
    OUT.mkdir(parents=True, exist_ok=False)
    rows, traces, summary = [], {}, {}
    for name in CASES:
        runs = 100 if name == "mixed" else 20
        records = []
        for i in range(runs):
            row, history = simulate(name, 2600 + i, trace=(i == 0))
            if history and name != "mixed":
                traces[name] = history
            rows.append(row)
            records.append(row)
        summary[name] = dict(
            label=CASES[name][0],
            seeds=runs,
            outcomes=dict(Counter(z["blocked"] or "completed" for z in records)),
            total_issued=sum(z["issued"] for z in records),
            total_confirmed=sum(z["confirmed"] for z in records),
        )
        print(name, summary[name]["outcomes"])
    with (OUT / "timing.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for row in rows:
            row["drop_reasons"] = json.dumps(row["drop_reasons"], sort_keys=True)
            w.writerow(row)
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "windows.json").write_text(
        json.dumps(
            {
                "columns": ["time_us", "event", "confirmed", "buffer", "stop_reason"],
                "first_seed": 2600,
                "windows": traces,
            },
            indent=1,
        ),
        encoding="utf8",
    )
    print(
        len(rows),
        "trials",
        sum(r["issued"] for r in rows),
        "issued",
        sum(r["confirmed"] for r in rows),
        "confirmed",
        sum(bool(r["blocked"]) for r in rows),
        "blocked",
    )


if __name__ == "__main__":
    main()
