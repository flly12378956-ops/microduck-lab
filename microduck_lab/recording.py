"""Non-overwriting offline runs with replayable decisions and bounded incident windows."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from pathlib import Path

from . import __version__
from .shadow import LIMITS, SCENARIOS, Monitor, TOTAL, samples

SCHEMA = "microduck.shadow/v1"
MAX_RECORDS = 60_000
MAX_LINE = 4096
MAX_BYTES = 48 * 1024 * 1024
PRE = POST = 200


def pack(v):
    return (
        json.dumps(v, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def parse_line(data):
    def invalid(_):
        raise ValueError("NaN and Infinity are invalid")

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=invalid)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc


def rows(file):
    if not file.is_file() or file.is_symlink() or file.stat().st_size > MAX_BYTES:
        raise ValueError(f"missing, linked or oversized input {file.name}")
    size = 0
    with file.open("rb") as src:
        for i in range(MAX_RECORDS + 1):
            line = src.readline(MAX_LINE + 1)
            if not line:
                if i == 0:
                    raise ValueError("empty run")
                return
            size += len(line)
            if len(line) > MAX_LINE or size > MAX_BYTES or i >= MAX_RECORDS:
                raise ValueError("input exceeds recording limits")
            if not line.endswith(b"\n"):
                raise ValueError("partial last line")
            yield parse_line(line)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def analyze(frames):
    monitor = Monitor()
    data = bytearray()
    raw = bytearray()
    counts = Counter()
    before = deque(maxlen=PRE)
    event = []
    first = None
    err = 0.0
    peak = 0.0
    graph = []
    for i, f in enumerate(frames):
        if i >= MAX_RECORDS:
            raise ValueError("run too long")
        decision = monitor.tick(f)
        d = decision.json()
        row = dict(index=i, input=f, decision=d)
        line = pack(f)
        if len(line) > MAX_LINE or len(raw) + len(line) > MAX_BYTES:
            raise ValueError("encoded stream too large")
        raw.extend(line)
        data.extend(pack(dict(index=i, **d)))
        counts[d["state"]] += 1
        err = max(err, d["error_deg"])
        peak = max(peak, abs(f["tilt_deg"]))
        graph.append((abs(f["tilt_deg"]), d["error_deg"], d["age_us"] / 1000))
        if first is None and decision.state == "STOP_LATCHED":
            first = {"index": i, "reason": decision.reason, "clock_us": f["clock_us"]}
            event = list(before)
        if first is None:
            before.append(row)
        elif i - first["index"] <= POST:
            event.append(row)
    if not raw:
        raise ValueError("empty run")
    record = {
        "frames.jsonl": bytes(raw),
        "decisions.jsonl": bytes(data),
        "incident.jsonl": b"".join(map(pack, event)),
    }
    stats = dict(
        frames=sum(counts.values()),
        states=dict(counts),
        first_fault=first,
        max_error_deg=err,
        max_abs_tilt_deg=peak,
        incident_rows=len(event),
        incident_range=[event[0]["index"], event[-1]["index"]] if event else [],
    )
    return record, stats, graph


def render(meta, graph):
    from html import escape

    s = meta["summary"]
    f = s["first_fault"]
    title = f"第 {f['index']} 帧触发锁定 · {f['reason']}" if f else "本次记录未触发锁定"
    n = s["frames"]
    colors = ["#d65030", "#03766e", "#3658b0"]

    def panel(index, name, unit, limit):
        series = [v[index] for v in graph]
        ceiling = max(max(series), limit) * 1.15
        floor = min(0, min(series))

        def x(i):
            return 65 + 905 * i / max(n - 1, 1)

        def y(v):
            return 122 - 100 * (v - floor) / (ceiling - floor)

        # Bin by extrema to keep single-frame issues visible in a long trace.
        step = max(1, n // 1000)
        ps = []
        for k in range(0, n, step):
            ix = range(k, min(k + step, n))
            for j in sorted({min(ix, key=series.__getitem__), max(ix, key=series.__getitem__)}):
                ps.append(f"{x(j):.2f},{y(series[j]):.2f}")
        cross = (
            f'<line x1="{x(f["index"])}" y1="8" x2="{x(f["index"])}" y2="123" stroke="#943516" stroke-width="2"/>'
            if f
            else ""
        )
        return f"""<section><b>{name}</b>　最大值 {max(series):.3f} {unit}　筛查线 {limit:g} {unit}
        <svg viewBox="0 0 1000 149" role="img" aria-label="{name}">
        <path d="M65 8V122H970" stroke="#a1b9bd" fill="none"/>
        <path d="M65 {y(limit)}H970" stroke="#bd6c30" stroke-dasharray="6 4"/>
        <text x="4" y="{y(limit) + 5}">{limit:g}</text>
        <polyline points="{" ".join(ps)}" stroke="{colors[index]}" stroke-width="2.5" fill="none"/>
        {cross}<text x="62" y="144">0</text><text x="475" y="144">记录序号</text>
        <text x="970" text-anchor="end" y="144">{n - 1}</text></svg></section>"""

    charts = "".join(
        [
            panel(0, "机身倾角绝对值", "°", LIMITS["tilt_max_deg"]),
            panel(1, "十轴最大跟踪误差", "°", LIMITS["error_max_deg"]),
            panel(2, "IMU 样本年龄", "ms", LIMITS["imu_age_max_us"] / 1000),
        ]
    )
    source = "合成波形" if meta["source"] == "synthetic" else "外部输入，来源未核实"
    detail = (
        f"事件保留第 {s['incident_range'][0]} 至 {s['incident_range'][-1]} 帧，共 {s['incident_rows']} 帧。"
        if f
        else "事件文件为空。"
    )
    return f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Microduck · 离线记录</title><style>
    body{{max-width:980px;margin:auto;background:#f3f6f5;padding:24px;color:#12353b;font:16px/1.6 system-ui,sans-serif}}
    small{{font-weight:bold;color:#06756c;letter-spacing:.08em}}h1{{font-size:clamp(23px,4vw,35px);line-height:1.3}}
    section{{background:white;border:1px solid #d7e1df;border-radius:14px;margin:16px 0;padding:16px}}
    svg{{display:block;width:100%;font-size:16px;fill:#4c666b}}code{{overflow-wrap:anywhere}}</style>
    <small>MICRODUCK LAB　/　SHADOW　/　{source}</small><h1>{escape(title)}</h1>
    <p>{escape(meta["scenario"])}　·　{n} 帧　·　零硬件输出。{detail}</p>
    <p>竖线表示首次锁定。跟踪误差须同一轴连续 3 帧超限。时序、丢目标和操作员停止等原因请查 decisions.jsonl。</p>
    {charts}<p>该报告只记录软件决定。筛查线用于演练，不提供实机运动许可。</p>
    <small>输入 SHA-256</small>　<code>{meta["sha256"]["frames.jsonl"]}</code></html>""".encode(
        "utf-8"
    )


def build(frames, scenario):
    rec, stats, graph = analyze(frames)
    src = "synthetic" if scenario in SCENARIOS else "external_unverified"
    meta = dict(
        schema=SCHEMA,
        software=__version__,
        source=src,
        scenario=scenario,
        limits=LIMITS,
        hardware_output=False,
        summary=stats,
        sha256={k: digest(v) for k, v in rec.items()},
    )
    rec["report.html"] = render(meta, graph)
    meta["sha256"]["report.html"] = digest(rec["report.html"])
    rec["manifest.json"] = pack(meta)
    return rec, meta


def record(folder: Path, scenario=None, input_file=None):
    if (scenario is None) == (input_file is None):
        raise ValueError("choose exactly one source")
    frames = samples(scenario) if scenario else rows(input_file)
    rec, meta = build(frames, scenario or "external")
    folder.mkdir(parents=True, exist_ok=False)
    # Write the manifest last. Aborted runs must never look complete.
    for name, content in rec.items():
        with (folder / name).open("xb") as out:
            out.write(content)
    return meta


def replay(folder: Path):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("expected a run directory")
    file = folder / "manifest.json"
    if file.is_symlink() or not file.is_file() or file.stat().st_size > 8192:
        raise ValueError("missing or invalid manifest")
    meta = parse_line(file.read_bytes())
    if not isinstance(meta, dict) or meta.get("scenario") not in (*SCENARIOS, "external"):
        raise ValueError("unsupported scenario")
    scenario = meta["scenario"]
    rec, computed = build(rows(folder / "frames.jsonl"), scenario)
    if scenario != "external":
        if computed["summary"]["frames"] != TOTAL or rec["frames.jsonl"] != b"".join(
            map(pack, samples(scenario))
        ):
            raise ValueError("synthetic input does not match the generator")
    for name, expected in rec.items():
        file = folder / name
        if (
            file.is_symlink()
            or not file.is_file()
            or file.stat().st_size != len(expected)
            or file.read_bytes() != expected
        ):
            raise ValueError(f"replay mismatch in {name}")
    return computed
