"""Finite, synthetic two-bus exercise. No device API, motor output or reset API.

Ticks and positions below are classroom units. This program cannot provide
deadman/estop functions, independent timing, safety certification or drive power.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from html import escape
import argparse
import json
import math

LEG = tuple(s + str(i) for s in "LR" for i in range(5))
DXL = ("N0", "N1", "H0", "H1", "H2")
AXES = LEG + DXL


@dataclass(frozen=True)
class Reading:
    key: str
    bus: str
    seq: int
    stamp: int
    value: float = 0.0
    error: bool = False


@dataclass(frozen=True)
class Frame:
    seq: int
    t: int
    imu_seq: int
    lease: int
    rows: tuple
    edge: bool = False
    cut: bool = False
    support: bool = True
    supervisor: bool = True
    power_ok: bool = True
    stop: bool = False
    imu_ok: bool = True
    epoch: int = 1


@dataclass(frozen=True)
class Decision:
    phase: str
    reason: str
    shadow_cycle: bool = False


def frame(i, edge=False):
    t = i * 10 + 4
    return Frame(
        i,
        t,
        i,
        t + 5,
        tuple(Reading(k, "LEG" if k in LEG else "DXL", i, t - 2) for k in AXES),
        edge,
    )


def integer(n):
    return type(n) is int and 0 <= n <= 10**12


def detect(f, prev):
    if type(f) is not Frame:
        return "schema"
    if f.cut is True:
        return "cut"
    if f.stop is True:
        return "stop"
    if any(
        type(v) is not bool
        for v in (f.cut, f.stop, f.edge, f.support, f.supervisor, f.power_ok, f.imu_ok)
    ):
        return "schema"
    if not f.support:
        return "support"
    if not f.supervisor:
        return "watchdog"
    if not f.power_ok:
        return "power"
    if not f.imu_ok:
        return "imu"
    if not all(map(integer, (f.t, f.lease, f.seq, f.imu_seq, f.epoch))):
        return "schema"
    if prev is not None:
        if f.epoch != prev.epoch:
            return "restart"
        if f.seq != prev.seq + 1:
            return "seq"
        if not 0 < f.t - prev.t <= 10:
            return "clock"
    if not 0 < f.lease - f.t <= 5:
        return "lease"
    if f.imu_seq != f.seq:
        return "imu_seq"
    if type(f.rows) is not tuple or len(f.rows) != len(AXES):
        return "missing"
    found = set()
    for a in f.rows:
        if (
            type(a) is not Reading
            or type(a.key) is not str
            or a.key not in AXES
            or a.key in found
        ):
            return "identity"
        found.add(a.key)
    for a in f.rows:
        if type(a.bus) is not str or a.bus != ("LEG" if a.key in LEG else "DXL"):
            return "bus"
        if not integer(a.seq) or a.seq != f.seq:
            return "axis_seq"
        if not integer(a.stamp) or not 0 <= f.t - a.stamp <= 4:
            return "age"
        if a.error is not False:
            return "status"
        if (
            type(a.value) not in (int, float)
            or not -1 <= a.value <= 1
            or not math.isfinite(a.value)
        ):
            return "range"
    if max(a.stamp for a in f.rows) - min(a.stamp for a in f.rows) > 2:
        return "skew"
    return ""


class Shadow:
    """After any error the object remains locked. Never yields setpoints."""

    def __init__(self):
        self.previous = None
        self.first = None
        self.n = 0
        self.state = Decision("IDLE", "")

    def apply(self, f):
        if self.first is not None:
            return self.state
        fail = detect(f, self.previous)
        if fail:
            self.first = self.n
            self.state = Decision("LOCKED", fail)
        elif self.previous is not None and not self.previous.edge and f.edge:
            self.state = Decision("WATCH", "", True)
        self.previous = f
        self.n += 1
        return self.state


TEXT = {
    "cut": "急停按下再释放",
    "stop": "操作者要求停止",
    "schema": "格式错误",
    "support": "支撑状态丢失",
    "watchdog": "独立监测失联",
    "power": "电源异常后恢复",
    "imu": "IMU 无效",
    "restart": "控制机重启，沿用上一会话",
    "seq": "重复帧或跳号",
    "clock": "周期超时或时钟倒退",
    "lease": "许可过期或异常延长",
    "imu_seq": "IMU 是旧帧",
    "missing": "缺少反馈",
    "identity": "重复或未知关节",
    "bus": "总线身份不符",
    "axis_seq": "关节反馈过期",
    "age": "关节时间超限",
    "status": "关节报警",
    "range": "关节值无效或越界",
    "skew": "两条总线采样相距过远",
    "": "正常输入",
}


def experiments():
    yield "正常输入", "", "", None
    f = frame(3)
    for name, expected, fields in [
        ("急停按下再释放", "cut", {"cut": True}),
        ("停止后继续输入", "stop", {"stop": True}),
        ("支撑故障", "support", {"support": False}),
        ("独立监测失联", "watchdog", {"supervisor": False}),
        ("掉电再恢复", "power", {"power_ok": False}),
        ("IMU 无效", "imu", {"imu_ok": False}),
        ("进程重启", "restart", {"epoch": 2}),
        ("重复帧", "seq", {"seq": 2}),
        ("跳号", "seq", {"seq": 4}),
        ("时钟倒退", "clock", {"t": 23}),
        ("运行超时", "clock", {"t": 35}),
        ("许可过期", "lease", {"lease": 34}),
        ("异常长许可", "lease", {"lease": 40}),
        ("IMU 旧帧", "imu_seq", {"imu_seq": 2}),
        ("一条总线超时", "missing", {"rows": f.rows[:10]}),
        ("腿部总线缺帧", "missing", {"rows": f.rows[10:]}),
        (
            "总线时差过大",
            "skew",
            {
                "rows": tuple(
                    replace(a, stamp=30 if a.key in LEG else 34) for a in f.rows
                )
            },
        ),
        ("急停优先", "cut", {"cut": True, "stop": True, "imu_seq": 2, "rows": ()}),
        ("状态缺失", "schema", {"power_ok": None}),
    ]:
        yield name, expected, "", replace(f, **fields)
    for i, key in enumerate(AXES):
        for reason, fields in [
            ("missing", None),
            ("identity", dict(key=AXES[(i + 1) % 15])),
            ("bus", dict(bus="LEG" if key in DXL else "DXL")),
            ("axis_seq", dict(seq=2)),
            ("age", dict(stamp=29)),
            ("age", dict(stamp=35)),
            ("status", dict(error=True)),
            ("range", dict(value=float("nan"))),
            ("range", dict(value=1.25)),
        ]:
            body = () if fields is None else (replace(f.rows[i], **fields),)
            why = TEXT[reason]
            if fields == dict(stamp=35):
                why = "来自未来的时间"
            if fields == dict(value=1.25):
                why = "无量纲值越界"
            yield (
                key + " · " + why,
                reason,
                key,
                replace(f, rows=f.rows[:i] + body + f.rows[i + 1 :]),
            )


def run():
    records = []
    for label, expected, key, change in experiments():
        process = Shadow()
        trace = [
            process.apply(
                change if i == 3 and change is not None else frame(i, edge=i in (1, 6))
            )
            for i in range(8)
        ]
        expected_i = 3 if expected else None
        match = (
            process.first == expected_i
            and trace[0].phase == "IDLE"
            and all(
                r
                == (
                    Decision("LOCKED", expected)
                    if i >= 3 and expected
                    else Decision("WATCH", "", True)
                )
                for i, r in enumerate(trace[1:], 1)
            )
        )
        records.append(
            dict(
                label=label,
                axis=key,
                expected=expected,
                reason=trace[-1].reason,
                observed=process.first,
                phases=[r.phase for r in trace],
                match=match,
            )
        )
    restart = Shadow()
    cold = [restart.apply(frame(i, edge=i != 2)).phase for i in range(4)]
    cold_ok = cold == ["IDLE", "IDLE", "IDLE", "WATCH"]
    return dict(
        kind="synthetic_only",
        device_access=False,
        authorizes_motion=False,
        cold_restart=cold,
        all_match=cold_ok and all(t["match"] for t in records),
        cases=records,
    )


def page(report):
    def label(x):
        return {"IDLE": "等待", "LOCKED": "锁定", "WATCH": "观察"}[x]

    parts = []
    for i, c in enumerate(report["cases"], 1):
        dots = "".join(
            f"<span class='{v}'><small>{j}</small>{label(v)}</span>"
            for j, v in enumerate(c["phases"])
        )
        parts.append(
            f"<article><b>{i:03}　{escape(c['label'])}</b><em>{'符合预期' if c['match'] else '需复查'}</em><div>{dots}</div>首因　{escape(c['reason'] or '无')}　·　{TEXT[c['reason']]}</article>"
        )
    return (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>双总线 · 15 轴只读演练</title><style>
body{max-width:740px;margin:2em auto;padding:0 4%;background:#f0f5f7;font:16px/1.6 system-ui,sans-serif;color:#173649}article{background:white;padding:1em;border-radius:12px;margin:1em 0}h1{font-size:1.6em}
section{padding:.7em;background:#fff1dc;border-left:4px solid #a94625}div{display:grid;grid-template-columns:repeat(8,1fr);gap:4px;margin:1em 0}em{display:block;color:#435169;font-size:.8em}
span{text-align:center;padding:.35em .1em;background:#edf3f6;border-radius:5px;font-size:.9em}small{display:block}.LOCKED{background:#ffeadf;color:#913418}.WATCH{background:#d6f1ed;color:#046960}
@media(max-width:440px){div{grid-template-columns:repeat(4,1fr)}}</style>
<h1>15 轴 · 双总线只读演练</h1>
<section>完全合成，没有设备连接。观察、锁定都只表示软件判断。无法测量掉电时间，无法制动。</section>
<p>每张卡的顶行是帧号。第 0 帧等待，第 1 帧模拟一次新的本地请求。除第 1 张外，第 3 帧都注入故障，第 4 帧恢复输入，第 6 帧再次请求，仍应锁定。</p>
<p>另测冷启动时已按住请求键的情形。要先松开再重新请求。模拟观察结果为 """
        + " → ".join(map(label, report["cold_restart"]))
        + f"。<br>总计 {len(parts)} 张卡　·　"
        + ("软件预期吻合" if report["all_match"] else "存在差异，请复查")
        + "</p>"
        + "".join(parts)
        + "</html>"
    )


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", required=True, type=Path)
    args = a.parse_args(argv)
    r = run()
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "report.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf8",
        )
        (args.out / "index.html").write_text(page(r), encoding="utf8")
    except OSError:
        print("请选择新的、可写入的目录。")
        return 2
    print(
        len(r["cases"]), "cases | matched", r["all_match"], "| authorizes_motion=false"
    )
    return int(not r["all_match"])


if __name__ == "__main__":
    raise SystemExit(main())
