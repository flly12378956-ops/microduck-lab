"""Local, read-only inventory. Never evaluate or display arbitrary record contents."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
import stat
import sys

# Template name, label, first heading, width, body rows, editable slice.
FORMS = {
    "shift": ("每轮笔记", "日期与批号", 12, None, 0, None),
    "parts": ("在机部件", "项目", 5, 13, 1, None),
    "axes": ("关节资料", "位置代号", 15, 15, 4, None),
    "d3": ("D3 裸线", "第一端", 5, 28, 2, None),
    "terminal": ("供电端点", "端点", 12, 18, 1, None),
    "mass01": ("单秤称量", "项目", 5, 6, 1, 4),
    "com01": ("四点平台 · 可选", "项目", 5, 13, 1, 4),
    "two": ("双点夹具", "position", 18, 15, 1, None),
    "feet01": ("四步录像", "event", 11, 4, 1, None),
    "gates": ("阶段证据", "编号", 6, 12, 2, None),
}
LAB = dict(
    demo="首次回放",
    bus="虚拟串口",
    axis="单轴与双点",
    safe="停止故障",
    interlock="虚拟整轮",
    sensors="合成采集",
    walk="落脚对照",
    stress="扰动对照",
    matrix="质量矩阵",
    trial="联合练习",
    candidate="参考比较",
    holdout="留出条件",
    inertia="惯量假设",
    brake="收步窗口",
    late="晚收步",
    match="角速度收步",
    veto="双监控复核",
    intent="文字指令",
    target="合成靶纸",
    vision="无相机巡检",
    verify="软件测试",
)
LOCAL = dict(
    axes="轴表",
    d3="裸线表",
    mass="净质量",
    com="四点平台",
    two="双点表",
    steps="录像表",
    review="双轮 IMU",
    gpu="本机图像",
    load="质量条件仿真",
    noise="残差条件仿真",
    combine="联合复算",
    fit="虚拟量规",
)
STAMP = re.compile(r"([a-z0-9]+)_([0-9]{8}_[0-9]{6}_[0-9]{6})")
ERRORS = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    OverflowError,
    RecursionError,
    csv.Error,
)
LIMIT = 256 * 1024


def require(ok):
    if not ok:
        raise ValueError


def plain(path, folder=False):
    st = path.lstat()
    require(
        not stat.S_ISLNK(st.st_mode)
        and not getattr(st, "st_file_attributes", 0) & 0x400
    )
    require(
        stat.S_ISDIR(st.st_mode)
        if folder
        else stat.S_ISREG(st.st_mode) and st.st_nlink == 1
    )
    return st


def read(path):
    st = plain(path)
    require(0 < st.st_size <= LIMIT)
    with path.open("rb") as f:
        raw = f.read(LIMIT + 1)
    require(len(raw) == st.st_size and b"\0" not in raw)
    return raw.decode("utf-8-sig")


def sheet(path, key):
    _, heading, width, count, a, b = FORMS[key]
    data = csv.reader(io.StringIO(read(path)), strict=True)
    first = next(data, [])
    require(len(first) == width and first[0] == heading)
    filled = total = 0
    for i, row in enumerate(data, 1):
        require(len(row) == width and i <= 2000)
        if key in ("mass01", "com01") and i == 1:
            require(row[1] == ("single" if key == "mass01" else "four"))
            continue
        cells = [c.strip() for c in row[a:b]]
        if key == "gates" and cells[0] == "未复核":
            cells[0] = ""
        total += 1
        filled += int(any(cells))
    require(count is None or total + int(key in ("mass01", "com01")) == count)
    return dict(state="noted" if filled else "blank", filled=filled, rows=total)


def unique(items):
    result = dict(items)
    require(len(items) == len(result))
    return result


def dossier(j):
    require(
        j["schema"] == "microduck-dossier-v1"
        and j["source"] == "local_records_unverified"
    )
    require(
        all(
            j[k] is False
            for k in (
                "writes_axis_table",
                "hardware_access",
                "physical_identity_verified",
            )
        )
    )
    positions = {
        s + str(i)
        for s, n in (("L", 5), ("R", 5), ("N", 2), ("H", 3))
        for i in range(n)
    }
    require(len(j["rows"]) == 15 and {x["position"] for x in j["rows"]} == positions)
    totals = Counter(r["state"] for r in j["rows"])
    counts = {k: j[k] for k in ("consistent", "incomplete", "hold")}
    require(
        sum(counts.values()) == 15
        and all(type(v) is int and v == totals[k.upper()] for k, v in counts.items())
    )
    return counts


def history(folder, allowed):
    records = []
    errors = 0
    is_book = allowed is None
    try:
        plain(folder, True)
    except FileNotFoundError:
        return [], 0
    except ERRORS:
        return [], 1
    try:
        with os.scandir(folder) as entries:
            for index, item in enumerate(entries):
                # An excessive directory is omitted instead of implying any order.
                if index >= 2048:
                    return [], errors + 1
                m = STAMP.fullmatch(item.name)
                if not m or (m[1] != "dossier" if is_book else m[1] not in allowed):
                    continue
                try:
                    t = datetime.strptime(m[2], "%Y%m%d_%H%M%S_%f")
                    path = folder / item.name
                    plain(path, True)
                    j = json.loads(
                        read(path / ("report.json" if is_book else "run.json")),
                        object_pairs_hook=unique,
                    )
                    require(j["authorizes_motion"] is False)
                    if is_book:
                        rec = dossier(j)
                    else:
                        require(
                            j["task"] == m[1]
                            and type(j["rc"]) is int
                            and j["rc"] in (0, 1, 2)
                        )
                        rec = dict(task=m[1], rc=j["rc"])
                    records.append((t, dict(when=t.strftime("%Y-%m-%d %H:%M"), **rec)))
                except ERRORS:
                    errors += 1
    except ERRORS:
        return [], errors + 1
    return [
        r for _, r in sorted(records, key=lambda pair: pair[0], reverse=True)
    ], errors


def checked_root(root):
    require(".." not in root.parts and not str(root).startswith(("//", "\\\\")))
    root = root.absolute()
    for parent in [*reversed(root.parents), root]:
        plain(parent, True)
    try:
        plain(root / "private", True)
    except FileNotFoundError:
        pass
    return root


def inventory(root):
    root = checked_root(root)
    src = root / "private"
    report = dict(
        schema="microduck-inventory-v1",
        authorizes_motion=False,
        verified_hardware=False,
        forms={},
        files={},
        issues=0,
    )
    for key in FORMS:
        try:
            entry = sheet(src / f"{key}.csv", key)
        except FileNotFoundError:
            entry = dict(state="missing")
        except ERRORS:
            entry = dict(state="invalid")
            report["issues"] += 1
        report["forms"][key] = entry
    for name in ("imu01", "imu02", "clock01", "clock02"):
        try:
            is_clock = name.startswith("clock")
            if is_clock:
                plain(src / name, True)
            path = src / name / "summary.json" if is_clock else src / (name + ".zip")
            require(plain(path).st_size > 0)
            value = "present"
        except FileNotFoundError:
            value = "missing"
        except ERRORS:
            value = "invalid"
            report["issues"] += 1
        report["files"][name] = value
    for dest, path, allowed in (
        ("lab", root / "runs", LAB),
        ("local", src / "reports", LOCAL),
        ("dossier", src, None),
    ):
        entries, errors = history(path, allowed)
        report[dest] = dict(
            count=len(entries),
            recent=entries[: 1 if allowed is None else 5],
            ignored=errors,
        )
        report["issues"] += errors
    report["status"] = "RECHECK" if report["issues"] else "INVENTORY_ONLY"
    return report


def page(r):
    labels = {
        "noted": "有填写",
        "missing": "未见",
        "invalid": "需核对",
        "blank": "空表",
        "present": "有文件",
    }
    forms = r["forms"]
    noted = sum(q["state"] == "noted" for q in forms.values())
    warn = "急停、双路硬切、防跌支架和再次上电保护仍须独立核验。保持动力断开。"

    def row(a, b):
        return f"<div><span>{a}</span><b>{b}</b></div>"

    html = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>Microduck · 本机资料盘点</title>
<style>
*{box-sizing:border-box}body{background:#eef3ee;color:#173d37;margin:0;font:15px/1.6 system-ui,sans-serif}
main{max-width:900px;margin:auto;padding:18px}header,article,aside{padding:18px;background:white;border-radius:16px}
header{background:#133e37;color:white}h1,h2,p{margin:0}h1{font-size:26px}h2{font-size:18px}
section{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
div{display:flex;justify-content:space-between;gap:9px;padding:6px 0;border-bottom:1px solid #edf1ec}
article p{color:#56695d;font-size:14px;margin:6px 0}aside{background:#fff0de;color:#78370f;margin-top:12px}
b{white-space:nowrap}small{color:#43655b} @media(max-width:710px){section{grid-template-columns:1fr}main{padding:10px}div{flex-wrap:wrap}}
</style><main><header><b>MICRODUCK · 本机资料盘点</b>""",
        f"<h1>{noted} / 10 张表有记录</h1><p>仅统计非空的填写栏。填满、勾选或旧报告均不能证明当前实物状态。</p></header>",
        f"<aside><b>此页没有运动许可</b><br>{warn} 异常条目 {r['issues']} 项。</aside>",
        "<section><article><h2>十张记录表</h2><p>一行只写备注也计入。未核对数值或行内完整性。</p>",
    ]
    for key, entry in forms.items():
        text = labels[entry["state"]]
        if entry["state"] == "noted":
            text += (
                f" {entry['filled']} 行"
                if key == "shift"
                else f" {entry['filled']} / {entry['rows']} 行"
            )
        html.append(row(FORMS[key][0], text))
    html.append(
        "</article><article><h2>实测文件 · 待核实</h2><p>仅查本机固定位置。未打开 ZIP 或计时摘要，文件存在不等同于独立采集。</p>"
    )
    for key, title in zip(
        ("imu01", "imu02", "clock01", "clock02"),
        ("静置包 A", "静置包 B", "影子计时 01", "影子计时 02"),
    ):
        html.append(row(title, labels[r["files"][key]]))
    html.append(f"<h2>十五轴交叉复核 · {r['dossier']['count']} 份</h2>")
    if r["dossier"]["ignored"]:
        html.append(f"<p>另有 {r['dossier']['ignored']} 项异常，未纳入统计。</p>")
    if r["dossier"]["recent"]:
        d = r["dossier"]["recent"][0]
        html.append(
            f"<p>最近可读的历史记录 · {d['when']}</p><strong>相容 {d['consistent']}　缺资料 {d['incomplete']}　暂停 {d['hold']}</strong>"
        )
    else:
        html.append("<p>未见可读交叉报告。先整理轴表、首读与双点证据。</p>")
    html.append(
        "<p>计时文件若还在另一台机器，这里会显示未见。资料更新后重新复核，再另存一份盘点。</p></article>"
    )
    for group, labels, title in (
        ("lab", LAB, "离线练习与仿真"),
        ("local", LOCAL, "本地复核与条件试验"),
    ):
        history = r[group]
        html.append(
            f"<article><h2>{title} · {history['count']} 份</h2><p>按目录时间列出最近可读的至多五条。</p>"
        )
        if history["ignored"]:
            html.append(f"<p>另有 {history['ignored']} 项异常，未纳入统计。</p>")
        for record in history["recent"]:
            html.append(
                row(
                    record["when"] + "　" + labels[record["task"]],
                    ("已运行", "需复核", "已中断")[record["rc"]],
                )
            )
        if not history["recent"]:
            html.append("<p>尚未见到可读记录。</p>")
        html.append("</article>")
    html.append(
        "</section><small>先查异常和暂停，再补确有证据的缺项。只读盘点无法区分文件复制、过期或手填错误。“已运行”只代表外层工具曾返回 0。旧报告不能替代当前核验。</small></main></html>"
    )
    return "".join(html)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="本机资料只读盘点，不访问设备。", allow_abbrev=False
    )
    p.add_argument("--root", required=True, type=Path, help="项目根目录")
    p.add_argument("--out", required=True, type=Path, help="新目录 private/desk01")
    args = p.parse_args(argv)
    try:
        root = checked_root(args.root)
        out = root / args.out
        require(
            out.parent == root / "private"
            and re.fullmatch(r"desk[A-Za-z0-9_-]{1,48}", out.name)
        )
        report = inventory(root)
        doc = page(report)
        out.parent.mkdir(exist_ok=True)
        plain(out.parent, True)
        out.mkdir(exist_ok=False)
        plain(out, True)
        for name, s in (
            ("index.html", doc),
            ("summary.json", json.dumps(report, ensure_ascii=False, indent=2)),
        ):
            with (out / name).open("x", encoding="utf8") as f:
                f.write(s)
        print(report["status"], "已生成本地盘点页。没有运动许可。")
        return int(bool(report["issues"]))
    except ERRORS:
        print("STOP  核对本地根目录和新目录 private/desk01。请勿使用链接或已有目录。")
        return 2


if __name__ == "__main__":
    sys.exit(main())
