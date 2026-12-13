"""Recompute aggregate timing statistics from the public R15.1 event table."""

from collections import Counter
import csv
import math
from pathlib import Path
import re
import statistics

WAVES = Path(__file__).resolve().parents[1] / "examples/simulation/waves.csv"
HEADER = (
    "工况,模板,动作结论,时序分类,抓地下降时刻ms,模型预警ms,首次支撑扭转大于0.5度ms,"
    "原记录停车计时起点ms,停车起点减首次超限ms,扭转峰值度,初始摩擦参数,变化后摩擦参数,"
    "有配对时仅时延噪声结论,配对扭转峰值度,原检查,附加检查,轨迹SHA256"
).split(",")


def number(x):
    value = float(x)
    if not math.isfinite(value):
        raise ValueError("non-finite CSV value")
    return value


def metrics(path=WAVES):
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        data = csv.reader(src, strict=True)
        if next(data, None) != HEADER:
            raise ValueError("invalid event header")
        results = Counter()
        detail = Counter()
        checks = Counter()
        seen = set()
        late = []
        pairs = 0
        for row in data:
            if len(row) != len(HEADER) or not re.fullmatch(r"W\d{2}_pulse", row[0]):
                raise ValueError("invalid event row")
            name = row[0]
            if name in seen or not re.fullmatch("[0-9a-f]{64}", row[16]):
                raise ValueError(f"duplicate case or invalid digest {name}")
            seen.add(name)
            status, reason = row[2:4]
            if status not in ("未达标", "受控停车", "行走通过"):
                raise ValueError(f"invalid outcome {name}")
            for i in (4, 9, 10, 11):
                if number(row[i]) < 0:
                    raise ValueError(f"negative measurement {name}")
            if bool(row[12]) != bool(row[13]):
                raise ValueError(f"missing control {name}")
            if row[12]:
                number(row[13])
                pairs += 1
            crossing, request, diff = [number(v) if v else None for v in row[6:9]]
            if (diff is not None) != (crossing is not None and request is not None):
                raise ValueError(f"timing fields disagree {name}")
            if diff is not None and abs(request - crossing - diff) > 1e-6:
                raise ValueError(f"timing mismatch {name}")
            if status == "未达标":
                expected = (
                    "步间隔未过"
                    if crossing is None
                    else "超限，无请求"
                    if request is None
                    else "先超限，后请求"
                    if diff > 0
                    else "先请求，后超限"
                )
                if reason != expected:
                    raise ValueError(f"timing category mismatch {name}")
                detail[expected] += 1
                if diff is not None and diff > 0:
                    late.append(diff)
            if status == "受控停车":
                checks[row[15]] += 1
            results[status] += 1
    if seen != {f"W{i:02d}_pulse" for i in range(1, 55)}:
        raise ValueError("expected exactly W01–W54")
    return {
        "source": "simulation_summary_r15.1",
        "cases": len(seen),
        "paired_clock_cases": pairs,
        "outcomes": dict(results),
        "stop_review": dict(checks),
        "failure_timing": dict(detail),
        "late_median_ms": statistics.median(late) if late else None,
    }
