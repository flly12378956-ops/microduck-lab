"""离线复核单圈直驱夹具的双点记录。只读单独的 CSV，不读轴表或硬件，不生成目标。"""

import argparse
import csv
import io
import json
import re
import sys
from collections import Counter
from fractions import Fraction as F
from html import escape
from pathlib import Path


POSITIONS = tuple(
    f"{p}{j}" for p, n in [("L", 5), ("R", 5), ("N", 2), ("H", 3)] for j in range(n)
)
FIELDS = (
    "position",
    "source",
    "mode",
    "cpr",
    "positive_ref",
    "a_deg",
    "a_u_deg",
    "a_raw",
    "a_repeat",
    "b_deg",
    "b_u_deg",
    "b_raw",
    "b_repeat",
    "count_u",
    "path",
    "proof_a",
    "proof_b",
    "proof_path",
)
PROOFS = ("proof_a", "proof_b", "proof_path")
REF = F(360, 4096)
SCREEN_PERCENT = 5
CODES = {
    "MISSING": "记录未齐，查看缺失列",
    "SOURCE": "来源不符，演示记录不能进入夹具表",
    "MODE": "未证明单圈位置模式、直驱与每圈 4096",
    "BASIS": "独立角度的正方向依据不明",
    "PATH": "行程连续性、间隙或漂移未排除",
    "PROOF": "证据标签无效、重复或属于演示",
    "NUMBER": "角度、计数或不确定度格式错误",
    "UNCERTAINTY": "误差界缺失、非正或未覆盖量化误差",
    "REPEAT": "同一外部基准的两次读数不一致",
    "EDGE": "测量区间触及单圈边缘或角度分支切口",
    "WRAP": "差值可能跨圈或达到半圈，禁止自动回绕",
    "SIGN": "计数或独立角度的差值区间包含零",
    "SCALE": "双点比例区间不含单圈直驱参考值",
    "WIDE": "区间过宽，无法分辨 5% 的比例误差",
    "SAME": "两点记录与同向关系相容",
    "OPPOSITE": "两点记录与反向关系相容",
}
COMPATIBLE = {"SAME", "OPPOSITE"}


def _read(path):
    if path.name.lower() == "axes.csv" or path.suffix.lower() != ".csv":
        raise ValueError("需要独立的双点 CSV，不能使用 axes.csv")
    if path.is_symlink() or not path.is_file():
        raise ValueError("请指定普通的本地 CSV 文件")
    with path.open("rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError("双点表过大，请使用空白模板")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, []) != list(FIELDS):
        raise ValueError("表头应与 template 一致，文件须为 UTF-8 逗号分隔表")
    entries = {}
    for line, cells in enumerate(reader, 2):
        if len(cells) != len(FIELDS):
            raise ValueError(f"第 {line} 行列数有误")
        row = dict(zip(FIELDS, (s.strip() for s in cells)))
        name = row["position"]
        if name not in POSITIONS or name in entries:
            raise ValueError(f"第 {line} 行位置未知或重复，禁止替换为 ID 或示例号")
        entries[name] = row
    if set(entries) != set(POSITIONS):
        raise ValueError("请保留原 15 个位置，未测处留空")
    return [entries[k] for k in POSITIONS]


def _template(path):
    if path.name.lower() == "axes.csv" or path.suffix.lower() != ".csv":
        raise ValueError("指定新 CSV 文件，不要命名为 axes.csv")
    if path.exists() or path.is_symlink():
        raise FileExistsError("模板目标已存在，原文件不会被覆盖")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({"position": p} for p in POSITIONS)


def _decimal(s):
    if not re.fullmatch(r"-?[0-9]{1,5}(?:\.[0-9]{1,8})?", s):
        raise ValueError("数字格式不符")
    return F(s)


def _ticks(s):
    if not re.fullmatch(r"[0-9]{1,4}", s) or int(s) > 4095:
        raise ValueError("计数须在 0 至 4095 之间")
    return int(s)


def _evaluate(row, proof_counts, demo):
    result = {"position": row["position"]}

    def finish(code, **data):
        state = (
            "COMPATIBLE"
            if code in COMPATIBLE
            else "INCOMPLETE"
            if code == "MISSING"
            else "HOLD"
        )
        return {
            **result,
            "state": state,
            "code": code,
            "description": CODES[code],
            **data,
        }

    missing = [k for k in FIELDS if not row[k]]
    if missing:
        return finish("MISSING", missing=missing)
    if row["source"] != ("DEMO" if demo else "LAB"):
        return finish("SOURCE")
    if row["mode"] != "DIRECT_SINGLE" or row["cpr"] != "4096":
        return finish("MODE")
    if row["positive_ref"] not in ("PX", "NX", "PY", "NY", "PZ", "NZ"):
        return finish("BASIS")
    if row["path"] != "CLEAR":
        return finish("PATH")
    for col in PROOFS:
        token = row[col]
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", token)
            or proof_counts[token.casefold()] != 1
            or token.upper().startswith("DEMO") != demo
        ):
            return finish("PROOF")
    try:
        a, b, ua, ub, uc = (
            _decimal(row[k])
            for k in ("a_deg", "b_deg", "a_u_deg", "b_u_deg", "count_u")
        )
        ca, ra, cb, rb = (
            _ticks(row[k]) for k in ("a_raw", "a_repeat", "b_raw", "b_repeat")
        )
    except ValueError:
        return finish("NUMBER")
    if min(ua, ub) <= 0 or uc < F(1, 2):
        return finish("UNCERTAINTY")
    # A new raw tick at the identical externally indexed mark is ambiguous.
    # Do not average two different readings and label them backlash-free.
    if ca != ra or cb != rb:
        return finish("REPEAT")
    if max(abs(a) + ua, abs(b) + ub) >= 180 or min(ca, cb, 4095 - ca, 4095 - cb) <= uc:
        return finish("EDGE")
    da = abs(b - a)
    dc = abs(cb - ca)
    angle_lo, angle_hi = da - ua - ub, da + ua + ub
    ticks_lo, ticks_hi = dc - 2 * uc, dc + 2 * uc
    if angle_hi >= 180 or ticks_hi >= 2048:
        return finish("WRAP")
    if angle_lo <= 0 or ticks_lo <= 0:
        return finish("SIGN")
    lo, hi = angle_lo / ticks_hi, angle_hi / ticks_lo
    result["abs_deg_per_tick"] = [round(float(v), 10) for v in (lo, hi)]
    if not lo <= REF <= hi:
        return finish("SCALE")
    deviation = 100 * max(REF - lo, hi - REF) / REF
    result["worst_scale_deviation_pct"] = round(float(deviation), 6)
    if deviation > SCREEN_PERCENT:
        return finish("WIDE")
    return finish("SAME" if (b - a) * (cb - ca) > 0 else "OPPOSITE")


def _demo():
    # Separate EX labels. No demo row is ever written to an axis table or a CSV.
    examples = [
        ("SAME", {}),
        ("OPPOSITE", {"b_raw": "1372", "b_repeat": "1372"}),
        ("MODE", {"mode": "UNKNOWN"}),
        ("BASIS", {"positive_ref": "UNKNOWN"}),
        ("PATH", {"path": "BACKLASH"}),
        ("REPEAT", {"b_repeat": "1629"}),
        (
            "WRAP",
            {"a_raw": "4030", "a_repeat": "4030", "b_raw": "62", "b_repeat": "62"},
        ),
        ("SIGN", {"b_deg": "4.07"}),
        ("SCALE", {"b_deg": "18.25"}),
        ("WIDE", {"b_u_deg": "0.6"}),
        ("MISSING", {"proof_b": ""}),
        ("EDGE", {"a_raw": "1", "a_repeat": "1"}),
    ]
    rows, expected = [], []
    for i, (code, changes) in enumerate(examples, 1):
        label = f"EX{i:02d}"
        row = dict(
            position=label,
            source="DEMO",
            mode="DIRECT_SINGLE",
            cpr="4096",
            positive_ref="PX",
            a_deg="4.0",
            a_u_deg="0.05",
            a_raw="1500",
            a_repeat="1500",
            b_deg="15.25",
            b_u_deg="0.05",
            b_raw="1628",
            b_repeat="1628",
            count_u="1",
            path="CLEAR",
            proof_a=f"DEMO_{label}_a",
            proof_b=f"DEMO_{label}_b",
            proof_path=f"DEMO_{label}_p",
        )
        row.update(changes)
        rows.append(row)
        expected.append(code)
    return rows, expected


def _review(rows, expected=None):
    simulated = expected is not None
    counts = Counter(row[k].casefold() for row in rows for k in PROOFS if row[k])
    checked = [_evaluate(row, counts, simulated) for row in rows]
    if simulated:
        for result, code in zip(checked, expected, strict=True):
            result["expected"] = code
            result["matched"] = result["code"] == code
    totals = Counter(r["state"] for r in checked)
    return {
        "schema": "microduck-two-point-v1",
        "source": "synthetic" if simulated else "user_entered_unverified",
        "authorizes_motion": False,
        "writes_axis_table": False,
        "hardware_access": False,
        "reference_abs_deg_per_tick": float(REF),
        "screen_width_pct": SCREEN_PERCENT,
        "rows": checked,
        "compatible": totals["COMPATIBLE"],
        "incomplete": totals["INCOMPLETE"],
        "hold": totals["HOLD"],
        "all_examples_matched": all(r["matched"] for r in checked)
        if simulated
        else None,
    }


def _page(data):
    demo = data["source"] == "synthetic"
    status = (
        "纯合成示例　/　EX 编号不对应实机"
        if demo
        else "个人记录　/　来源和夹具尚未独立核验"
    )
    title = "双点方向和比例复核"
    lines = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>双点方向和比例复核 · Microduck</title><style>
*{box-sizing:border-box}body{background:#edf3f8;color:#193348;font:16px/1.65 system-ui,sans-serif;margin:0}
main{max-width:960px;padding:20px;margin:auto}header,article,footer{background:white;margin:12px 0;
border-radius:10px;padding:18px 24px}header{border-top:5px solid #00685e}small{font-weight:700}
h1,h2,p{margin:.35em 0}h1{font-size:1.55rem}h2{font-size:1.1rem}code{overflow-wrap:anywhere}
.hold,.note{color:#863803}.ok{color:#00685e}.note{background:#fff3e6;padding:12px;border-left:4px solid #a14c0b}
article{display:grid;grid-template-columns:70px 1fr 210px;align-items:center;gap:14px;break-inside:avoid}
article strong{font-size:1.15rem}aside{font-size:14px;color:#496277}small,article p{font-size:14px}
@media(max-width:640px){main{padding:10px}article{grid-template-columns:1fr;gap:3px}
header,article,footer{padding:12px 16px}h1{font-size:1.3rem}}
@media print{body{background:white;font-size:10pt}main{padding:0}article{margin:0;border-bottom:1px solid #bbb;padding:6px}}
</style><main><header>"""
    ]
    lines.append(f"<small>MICRODUCK　/　{status}</small><h1>{title}</h1>")
    if demo:
        matches = sum(row["matched"] for row in data["rows"])
        lines.append(
            f"<p>预期相符 <strong>{matches} / {len(data['rows'])}</strong>。演示有意包含失败记录。</p>"
        )
    lines.append(
        f"<p>记录相容 {data['compatible']}　|　暂停 {data['hold']}　|　不完整 {data['incomplete']}</p>"
        '<p class="note">仅复核两处记录的一致性，不识别零位、不计算关节限位、不授权运动。'
        "不把这些数字写入轴表或发送给舵机。</p>"
        "<p>同向表示外部正角增大时计数也增大。反向表示两者一增一减。比例只比较绝对值。"
        "参考值为每计数 360 / 4096 度，约 0.087891。两点区间须包含它，"
        "且两端对参考值的相对偏离都不得超过本练习采用的 5%。</p></header>"
    )
    if demo:
        lines.append("""<header><h2>把 EX01 和 EX02 放在一起看</h2>
<p>两例均为虚构数据。独立角度增加 11.25°，计数变化量的绝对值均为 128。</p>
<p class="ok"><b>EX01　角度 ↑　计数 ↑　同向</b>　两次变化都为正。</p>
<p class="ok"><b>EX02　角度 ↑　计数 ↓　反向</b>　两次变化一正一负。</p>
<p>每个角度误差界 0.05°，每个计数误差界 1。角差范围 11.15° 至 11.35°，
计数差绝对值范围 126 至 130。用 11.15 除以 130 求下界，用 11.35 除以 126 求上界。
不可把这两个变动量当作测试行程或控制目标。</p></header>""")
    for row in data["rows"]:
        cls = "ok" if row["state"] == "COMPATIBLE" else "hold"
        detail = ""
        if "missing" in row:
            detail = (
                "<p>待填 <code>" + escape(", ".join(row["missing"])) + "</code></p>"
            )
        if demo:
            actual = "符合预期" if row["matched"] else "未达预期"
            detail += f"<p>预期 <code>{row['expected']}</code> · {actual}</p>"
        ratio = "停止在本项，未作比例判断。"
        if "abs_deg_per_tick" in row:
            lo, hi = row["abs_deg_per_tick"]
            ratio = f"比例区间 · 度 / 计数<br>{lo:.7f} 至 {hi:.7f}"
            if "worst_scale_deviation_pct" in row:
                ratio += f"<br>最大偏离 {row['worst_scale_deviation_pct']:.2f}%"
        lines.append(
            f"<article><strong>{escape(row['position'])}</strong><div>"
            f'<h2 class="{cls}">{row["description"]}</h2>'
            f"<code>{row['state']} · {row['code']}</code>{detail}</div><aside>{ratio}</aside></article>"
        )
    lines.append("""<footer><h2>下一步看哪里</h2>
<p>发现不相容，先查独立量具、标记方向、单位、单圈边界和重复观测。证据不齐就保留未测。
不要为通过复核强掰机构、增大行程、缩小误差界或调整供电。</p>
<p>即使两点相容，也无法从这里证明中途没有跨圈、空行程、漂移、打滑、碰撞或其他关节跟随。
需要独立的全程记录和实验室复查。</p></footer></main></html>""")
    return "\n".join(lines)


def _write(dest, data):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("输出目录已存在，请另选新目录")
    files = {
        "index.html": _page(data),
        "report.json": json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
        + "\n",
    }
    dest.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        with (dest / name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(content)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, desc in (
        ("demo", "合成演示"),
        ("template", "创建独立空表"),
        ("check", "复核夹具记录"),
    ):
        p = commands.add_parser(name, help=desc, allow_abbrev=False)
        if name == "check":
            p.add_argument("csv", type=Path, help="单独的双点 CSV")
        p.add_argument(
            "--out",
            type=Path,
            required=True,
            help="新 CSV" if name == "template" else "新目录",
        )
    args = parser.parse_args(argv)
    try:
        if args.action == "template":
            _template(args.out)
            print("BLANK | 15 positions | authorizes_motion=false |", args.out)
            return 0
        data = _review(*_demo()) if args.action == "demo" else _review(_read(args.csv))
        _write(args.out, data)
    except (OSError, csv.Error, ValueError) as exc:
        parser.error(str(exc))
    print(
        data["source"],
        f"compatible={data['compatible']} hold={data['hold']} incomplete={data['incomplete']}",
        "| authorizes_motion=false |",
        args.out / "index.html",
    )
    if args.action == "demo":
        print("DEMO MATCH" if data["all_examples_matched"] else "DEMO MISMATCH")
        return 0 if data["all_examples_matched"] else 1
    return int(data["compatible"] != len(POSITIONS))


if __name__ == "__main__":
    sys.exit(main())
