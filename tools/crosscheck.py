"""只核对本地已取得的档案。不会寻找设备、调用首读或输出运动参数。"""

import argparse
import csv
import json
import math
import os
import re
import stat
import sys
from collections import Counter, defaultdict
from datetime import datetime
from html import escape
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import check_axes as ca
from bench.tools import read_sts as sts
from tools import first_read as fr
from tools import two_point as tp

KEYS = {key: (label, family, bus) for key, label, family, bus in ca.AXES}
HEADINGS = {
    "single": "单机首读",
    "axes": "整机轴表",
    "pair": "双点夹具",
    "join": "交叉核对",
}
KINDS = {"STS3250": "LEG", "XL430": "NECK", "XL330": "HEAD"}
TWO_LABELS = (
    "位置",
    "来源",
    "模式",
    "每圈计数",
    "正方向",
    "A 角度",
    "A 角误差",
    "A 计数",
    "A 复测",
    "B 角度",
    "B 角误差",
    "B 计数",
    "B 复测",
    "计数误差",
    "全程核查",
    "A 证据",
    "B 证据",
    "全程证据",
)
LABEL = dict(zip(tp.FIELDS, TWO_LABELS, strict=True))
EXPECTED_FILES = {
    True: {"leg.metadata.json", "leg.csv", "review.json"},
    False: {"dxl.json", "review.json"},
}
ENTRY = re.compile(r"([LR][0-4]|N[01]|H[012])_([0-9]{8}_[0-9]{6}_[0-9]{6})")
KNOWN_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    ArithmeticError,
    AttributeError,
    RecursionError,
    csv.Error,
)


class Problem(ValueError):
    """Only fixed, nonprivate messages may be shown in reports."""


def require(test, message):
    if not test:
        raise Problem(message)


def plain(path, directory=False, limit=1024 * 1024):
    # Avoid following symlinks, Windows junctions, devices and named pipes.
    s = path.lstat()
    if (
        stat.S_ISLNK(s.st_mode)
        or getattr(s, "st_file_attributes", 0) & 0x400
        or not (
            stat.S_ISDIR(s.st_mode)
            if directory
            else stat.S_ISREG(s.st_mode) and s.st_size <= limit
        )
    ):
        raise Problem("请使用普通本地目录与完整的小文件，不接受链接或设备。")


def check_chain(path):
    for component in (*reversed(path.parents), path):
        if os.path.lexists(component):
            plain(component, True)


def object_only(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise Problem("JSON 字段重复，换回原始记录。")
    return obj


def strict_json(path):
    data = json.loads(path.read_bytes().decode("utf8"), object_pairs_hook=object_only)
    json.dumps(data, allow_nan=False)
    require(type(data) is dict, "JSON 结构不符，请选择完整原始记录。")
    require(
        not {"source", "synthetic", "demo", "test_pass", "simulated"}.intersection(
            data
        ),
        "来源标签与本版首读格式不符，禁止混入虚拟演示。",
    )
    return data


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


class Ledger:
    def __init__(self):
        self.fixture_proofs = set()
        self.rows = {
            key: dict(
                position=key,
                joint=label,
                state="CONSISTENT",
                notes={col: [] for col in HEADINGS},
            )
            for key, (label, _, _) in KEYS.items()
        }

    def mark(self, key, col, msg, hold=True):
        row = self.rows[key]
        if msg not in row["notes"][col]:
            row["notes"][col].append(msg)
        if hold:
            row["state"] = "HOLD"
        elif row["state"] == "CONSISTENT":
            row["state"] = "INCOMPLETE"

    def all(self, col, msg, hold=True):
        for key in KEYS:
            self.mark(key, col, msg, hold)

    def group(self, groups, col, msg):
        for keys in groups.values():
            if len(keys) > 1:
                for key in keys:
                    self.mark(key, col, msg)

    def rates(self, values, col):
        """Physical LEG and DXL are separate. Neither bus elects its first sample."""
        by_bus = defaultdict(dict)
        for key, rate in values.items():
            by_bus[KEYS[key][2]][key] = rate
        for members in by_bus.values():
            if len(set(members.values())) > 1:
                for key in members:
                    self.mark(
                        key,
                        col,
                        "同一总线记录的波特率不一致。逐台对照原件，不按首行推定。",
                    )

    def summary(self):
        totals = Counter(row["state"] for row in self.rows.values())
        return dict(
            schema="microduck-dossier-v1",
            source="local_records_unverified",
            hardware_access=False,
            authorizes_motion=False,
            writes_axis_table=False,
            physical_identity_verified=False,
            consistent=totals["CONSISTENT"],
            hold=totals["HOLD"],
            incomplete=totals["INCOMPLETE"],
            rows=list(self.rows.values()),
        )


def axes_table(path, book):
    if not os.path.lexists(path):
        book.all("axes", "缺 axes.csv。用原版 15 行空表，未知值留空。", False)
        return {}
    try:
        plain(path, limit=65536)
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            data = [
                r for r in csv.reader(stream, strict=True) if any(x.strip() for x in r)
            ]
        if not data or data[0] != ca.HEADER:
            raise ValueError
        rows = {}
        for raw in data[1:]:
            row = [v.strip() for v in raw]
            if len(row) != len(ca.HEADER) or row[0] not in KEYS or row[0] in rows:
                raise ValueError
            rows[row[0]] = row
        for key in KEYS.keys() - rows.keys():
            book.mark(key, "axes", "缺本行。恢复原表的关节行。", False)
        # The canonical checker validates range, per-bus IDs and position definitions.
        for message in ca.check(path):
            match = re.fullmatch(r"第 [0-9]+ 行 ([LRNH][0-4]) (.+)", message)
            if match and match[1] in rows:
                book.mark(match[1], "axes", match[2], not match[2].startswith("缺 "))
            elif not message.startswith("缺少 "):
                raise ValueError
        owners = defaultdict(set)
        for key, row in rows.items():
            if re.fullmatch(r"[+-]?[0-9]{1,9}", row[4]):
                owners[(KEYS[key][2], int(row[4]))].add(key)
        book.group(owners, "axes", "同一总线多个位置填了相同 ID。")
        book.rates(
            {
                key: int(row[5])
                for key, row in rows.items()
                if re.fullmatch(r"[+-]?[0-9]{1,9}", row[5])
            },
            "axes",
        )
        return rows
    except KNOWN_ERRORS:
        book.all(
            "axes", "轴表格式、位置或列数不符。用原版 CSV 表头，每个位置只保留一行。"
        )
        return {}


def pair_table(path, book):
    if not os.path.lexists(path):
        book.all("pair", "缺 two.csv。先建空表，勿用演示值。", False)
        return {}
    try:
        plain(path, limit=65536)
        rows = tp._read(path)
        reviewed = tp._review(rows)["rows"]
    except KNOWN_ERRORS:
        book.all("pair", "双点表格式不符。保留 two.csv 的 15 行，未测列留空。")
        return {}
    result = {}
    for row, check in zip(rows, reviewed, strict=True):
        key = row["position"]
        book.fixture_proofs.update(row[k].casefold() for k in tp.PROOFS if row[k])
        if check["state"] == "INCOMPLETE":
            fields = check["missing"]
            detail = (
                "缺本轴全部夹具记录。"
                if len(fields) == len(tp.FIELDS) - 1
                else "缺 " + "、".join(f"{LABEL[k]}({k})" for k in fields) + "。"
            )
            book.mark(key, "pair", detail, False)
        elif check["state"] == "HOLD":
            book.mark(key, "pair", check["description"] + "。")
        else:
            result[key] = (row, 1 if check["code"] == "SAME" else -1)
    return result


def capture_folders(root, book):
    selected = root / "selected"
    groups = defaultdict(list)
    if os.path.lexists(selected):
        try:
            plain(selected, True)
            for folder in selected.iterdir():
                match = ENTRY.fullmatch(folder.name)
                if not match:
                    raise ValueError
                datetime.strptime(match[2], "%Y%m%d_%H%M%S_%f")
                groups[match[1]].append(folder)
        except KNOWN_ERRORS:
            book.all(
                "single", "selected 含无法识别的条目。只放按原名复制的完整首读目录。"
            )
            return {}
    chosen = {}
    for key in KEYS:
        if not groups[key]:
            book.mark(key, "single", "缺 selected 中本轴的完整首读目录。", False)
        elif len(groups[key]) > 1:
            book.mark(key, "single", "同轴选了多次。每轴仅保留一个选定副本，勿改原件。")
        else:
            chosen[key] = groups[key][0]
    return chosen


def compare_copies(folder, leg):
    original = folder.parent.parent / "first_read" / folder.name
    names = EXPECTED_FILES[leg]
    plain(folder, True)
    for obj in folder.iterdir():
        require(obj.name in names, "目录内混有其他文件。请重新选取整份记录。")
    for name in sorted(names):
        if not os.path.lexists(folder / name):
            raise FileNotFoundError(name)
        plain(folder / name)
    plain(original.parent, True)
    plain(original, True)
    for name in sorted(names):
        a, b = original / name, folder / name
        plain(a)
        require(
            not a.samefile(b) and a.read_bytes() == b.read_bytes(),
            "原件与副本不独立或内容不同。勿手改汇总，核对原始存档。",
        )


def sts_raw(folder, ident, stamp):
    meta = strict_json(folder / "leg.metadata.json")
    cfg = meta["config"][str(ident)]
    require(
        meta["commanded_motion"] is False
        and meta["requested_hz"] == 5
        and fr.valid_port_name(meta["port"])
        and cfg["baud_requested"] == meta["baud"],
        "首读模式、来源或波特率不符。",
    )
    expected = sts.decode_config(bytes.fromhex(cfg["raw_hex"]))
    # Version before the explicit STS offset label still contained bytes 31..32.
    # Never backfill any field absent from the actual read, or edit a file.
    require(fr.sts_offset_matches(cfg), "STS 偏置编码越界或与寄存器原始字节不符。")
    cfg.setdefault("position_offset_raw", expected["position_offset_raw"])
    require(
        all(json.dumps(cfg[k]) == json.dumps(v) for k, v in expected.items()),
        "配置记录与原始字节不符。",
    )
    last = -1
    with (folder / "leg.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError
        for i, row in enumerate(reader):
            time = float(row["host_received_monotonic_s"])
            if i == 0:
                stamp(time)
            require(
                None not in row and math.isfinite(time) and time > last,
                "记录重复或时间戳无效。",
            )
            last = time
            raw = sts.decode_feedback(bytes.fromhex(row["feedback_hex"]), cfg)
            require(
                all(row[k] == ("" if v is None else str(v)) for k, v in raw.items()),
                "反馈列与原始字节不符。",
            )
            raw.update(
                {
                    k: int(row[k])
                    for k in (
                        "reply_error_raw",
                        "torque_enable_raw",
                        "torque_error_raw",
                        "torque_end_raw",
                        "torque_end_error_raw",
                    )
                }
            )
            require(not sts.idle_issues(raw, cfg), "首读原始值需停下复查。")
    return cfg["lower_count"], cfg["upper_count"]


def dxl_raw(folder, kind, stamp):
    meta = strict_json(folder / "dxl.json")
    stamp(meta["time_monotonic"])
    (row,) = meta["servos"]
    head = kind == "HEAD"
    fw = row["firmware"]
    drive = row["drive_mode_raw"]
    require(
        fr.homing_offset_matches(row),
        "缺 XL 偏置原始值、字节不符或超出位置模式有效范围。保留原件，复核后重新首读。",
    )
    require(
        all(
            type(row.get(k)) is int
            for k in (
                "firmware",
                "drive_mode_raw",
                "operating_mode",
                "secondary_id",
                "baud_index",
                "configured_temp_limit_C",
                "temp_C",
            )
        ),
        "头颈寄存器格式无效。检查首读原件。",
    )
    startup = fw >= (46 if head else 45)
    require(
        len(row["transactions_ms"]) == (14 if startup else 13),
        "本版单台完整快照的请求数与固件不符。检查是否漏读或混用旧记录。",
    )
    lower, upper = row["configured_voltage_range_V"]
    minimum, maximum = (3.1, 7.0) if head else (6.0, 14.0)
    require(
        type(fw) is int
        and 0 < fw < 255
        and row["operating_mode"] == 3
        and 253 <= row["secondary_id"] <= 255
        and not drive & ~5
        and not (not head and fw < 42 and drive & 4)
        and (
            type(row["startup_configuration"]) is int
            and row["startup_configuration"] == 0
            if startup
            else row["startup_configuration"] is None
        )
        and row["baud_index"] == sorted(fr.XL_RATES).index(meta["baud"]),
        "工作模式、固件、启动配置、第二 ID 或波特率不符。",
    )
    require(
        minimum <= lower < row["voltage_V"] < upper <= maximum
        and 0 < row["configured_temp_limit_C"] <= 100
        and 0
        <= row["temp_C"]
        < min(row["configured_temp_limit_C"], 70 if head else 72),
        "头颈电压或温度需复查。",
    )
    return row["configured_position_range"]


def read_record(folder, key, stamp):
    kind = KINDS[KEYS[key][1]]
    leg = kind == "LEG"
    compare_copies(folder, leg)
    review = strict_json(folder / "review.json")
    ident, baud, no_load = review["id_entered"], review["baud"], review["no_load_V"]
    require(
        review["axis"] == key and review["model_entered"] == fr.MODELS[kind],
        "目录、轴位或型号不符。",
    )
    # validate() uses membership only. No port enumeration or device calls.
    fr.validate(key, fr.MODELS[kind], ident, baud, no_load, {"OFFLINE"}, "OFFLINE")
    limits = sts_raw(folder, ident, stamp) if leg else dxl_raw(folder, kind, stamp)
    times, positions, measured = fr.summarize(kind, folder, ident, baud)
    require(
        all(number(v) and v >= 0 for v in times + measured)
        and all(type(p) is int for p in positions),
        "原始时间、电压或计数无效。",
    )
    flags = fr.review_flags(positions, measured, no_load)
    require(
        not flags and review["status"] == "READ_ONLY" and not review["review_flags"],
        "首读含待复核项目。先复查供电、静止和测量证据。",
    )
    times.sort()

    def pct(p):
        return round(times[math.ceil(p * len(times)) - 1], 3)

    expected = dict(
        axis=key,
        model_entered=fr.MODELS[kind],
        id_entered=ident,
        baud=baud,
        status="READ_ONLY",
        review_flags=[],
        identity_scope="STS revision only, SKU unverified"
        if leg
        else "DXL model number",
        voltage_scope="0.1 V display increment only. No transient or brownout test.",
        no_load_V=no_load,
        readback_minmax_V=[min(measured), max(measured)],
        raw_position_range=[min(positions), max(positions)],
        requests=len(times),
        host_rtt_ms=dict(p50=pct(0.5), p95=pct(0.95), max=pct(1)),
        timing_scope="STS feedback only" if leg else "one mixed DXL snapshot",
        authorizes_motion=False,
    )
    require(
        (folder / "review.json").read_bytes()
        == json.dumps(expected, indent=2, allow_nan=False).encode(),
        "review.json 与原始记录的复算不符。恢复首读原件。",
    )
    return ident, baud, limits


def singles(root, book):
    owners = defaultdict(set)
    stamps = defaultdict(set)
    result = {}
    for key, folder in capture_folders(root, book).items():
        bus = KEYS[key][2]

        def stamp(value, axis=key, b=bus):
            require(number(value) and value >= 0, "首读时间戳无效。")
            stamps[b, value].add(axis)

        try:
            result[key] = read_record(folder, key, stamp)
            owners[bus, result[key][0]].add(key)
        except FileNotFoundError as exc:
            msg = (
                str(exc)
                if str(exc) in EXPECTED_FILES[bus == "LEG"]
                else "first_read 同名原件"
            )
            book.mark(key, "single", f"缺 {msg}。保留选定副本和同名原始记录。", False)
        except Problem as exc:
            book.mark(key, "single", str(exc))
        except KNOWN_ERRORS:
            book.mark(
                key, "single", "首读记录缺字段、含错误或格式不符。检查原件和停机原因。"
            )
    book.group(stamps, "single", "多轴出现相同首读时间标记。排查复用或时间重置。")
    book.group(owners, "single", "同总线的首读记录出现重复 ID。")
    book.rates({k: v[1] for k, v in result.items()}, "single")
    return result


def link(book, axes, pairs, captures):
    # The unloaded fixture uses device coordinates, never assembled soft limits.
    # This comparison remains possible before any assembled photo or q0 exists.
    for key in pairs.keys() & captures.keys():
        pair, _ = pairs[key]
        lo, hi = captures[key][2]
        u = tp._decimal(pair["count_u"])
        if any(not lo + u <= int(pair[k]) <= hi - u for k in ("a_raw", "b_raw")):
            book.mark(
                key,
                "join",
                "夹具点含计数不确定度超出本轴已配置范围。核对设备、模式或原始证据，勿擅改限位。",
            )
    for key, row in axes.items():
        if row[11] and row[11].casefold() in book.fixture_proofs:
            book.mark(key, "join", "整机零位照片不能用任何轴的夹具记录替代。")
        kind = KINDS[KEYS[key][1]]
        if row[13]:
            compact = re.sub(r"[- _]", "", row[13].upper())
            official = fr.MODELS[kind].replace("-", "") + ("" if kind == "LEG" else "T")
            if compact != official:
                book.mark(key, "join", "完整型号需与本版首读一致。特殊后缀需另核。")
        tags = re.findall(r"(?:^|[\s,，;；])ref=([^\s,，;；]+)", row[14])
        if not tags:
            book.mark(key, "join", "备注缺 ref= 方向标签。按独立标记填写。", False)
        elif len(tags) != 1 or tags[0] not in ("PX", "NX", "PY", "NY", "PZ", "NZ"):
            book.mark(key, "join", "备注应有且只有一个有效的 ref= 方向。")
        if key in pairs:
            pair, sgn = pairs[key]
            if tags and tags != [pair["positive_ref"]]:
                book.mark(
                    key, "join", "轴表 ref 与双点 positive_ref 不同，先核角度基准。"
                )
            if (
                row[7]
                and re.fullmatch(r"[+-]?[0-9]{1,9}", row[7])
                and int(row[7]) != sgn
            ):
                book.mark(key, "join", "正向符号与独立角度和计数的变化方向矛盾。")
            if row[12] and row[12].casefold() != pair["proof_b"].casefold():
                book.mark(key, "join", "第二点日志编号与 proof_b 不同。核对同轴证据。")
        if key in captures:
            ident, baud, (lo, hi) = captures[key]
            for v, target, name in ((row[4], ident, "ID"), (row[5], baud, "波特率")):
                if v and re.fullmatch(r"[+-]?[0-9]{1,9}", v) and int(v) != target:
                    book.mark(key, "join", name + " 与首读不符。核对设备贴签和总线。")
            if all(re.fullmatch(r"[+-]?[0-9]{1,9}", row[k]) for k in [6, 8, 9]):
                if not lo <= int(row[8]) < int(row[6]) < int(row[9]) <= hi:
                    book.mark(
                        key,
                        "join",
                        "零位不在上下限之间，或轴表范围超出设备已配置的单圈范围。",
                    )
        # The fixture and the assembled machine have independent references.
        # In particular, neither fixture position is evidence of assembled q0.


def inspect(root):
    book = Ledger()
    axes = axes_table(root / "axes.csv", book)
    pairs = pair_table(root / "two.csv", book)
    captures = singles(root, book)
    link(book, axes, pairs, captures)
    return book.summary()


def page(report):
    out = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Microduck · 15 轴档案缺项表</title><style>
*{box-sizing:border-box}body{font:15px/1.55 system-ui,sans-serif;color:#172f44;background:#eef3f6;margin:0}
main{max-width:1240px;padding:24px;margin:auto}header,footer{background:white;padding:16px 22px;border-radius:12px}
header{border-top:5px solid #00736c}h1,h2,p{margin:.25em 0}h1{font-size:1.6rem}h2{font-size:1.08rem}
small{font-weight:bold;color:#456076}header h2{display:flex;flex-wrap:wrap;gap:3px 14px}
header span{white-space:nowrap;font-size:.94em}.warning{background:#fff3e0;color:#713900;border-left:4px solid #a35600;padding:12px}
table{width:100%;margin:14px 0;background:white;border-collapse:collapse;table-layout:fixed}
th,td{padding:11px;text-align:left;vertical-align:top;border-bottom:1px solid #dce4eb;overflow-wrap:anywhere}
thead th{background:#19374c;color:white}tr:nth-child(even){background:#f8fafb}
tr{break-inside:avoid}th:first-child{width:13%}th small{display:block}
.INCOMPLETE{color:#834707}.HOLD{color:#9e2431}.CONSISTENT{color:#006a5d}
td b{display:none}td p{font-size:14px}footer{font-size:14px}
@media(max-width:720px){main{padding:10px}header,footer{padding:12px}h1{font-size:1.35rem}
table,tbody,tr,th,td{display:block}thead{display:none}tr{margin-bottom:14px;border-left:4px solid #71919e}
th:first-child{width:auto}td b{display:block}th small{display:inline;margin-left:6px}
td,th{padding:8px 12px}table{background:transparent}tr{background:#fff}}
@media print{body{background:white;font-size:10pt}main{padding:0}td p{font-size:9pt}
thead th{background:#fff;color:#172f44}th,td{padding:5px}}
</style><main><header><small>MICRODUCK　/　个人档案　·　仅离线核对</small>
<h1>15 个关节，哪些资料还缺</h1>"""
    ]
    out.append(
        f"<h2><span>记录相容 {report['consistent']}</span><span>缺资料 {report['incomplete']}</span><span>暂停复核 {report['hold']}</span></h2>"
    )
    out.append("""<p class="warning">保持舵机动力断开。此表不能授权上电、使能或运动。没有防跌支撑、独立卸载夹具与物理急停时，先整理已有记录。</p>
<p>每行从左向右查看。缺项可留空。遇到矛盾，先查现场证据和原件，避免靠改数、强掰机构或上电复测消除提示。</p>
</header><table><thead><tr><th>关节与结论</th>""")
    out.extend(f"<th>{t}</th>" for t in HEADINGS.values())
    out.append("</tr></thead><tbody>")
    names = {"INCOMPLETE": "缺资料", "HOLD": "暂停复核", "CONSISTENT": "记录相容"}
    for row in report["rows"]:
        status = row["state"]
        out.append(
            f'<tr><th scope="row">{row["position"]} {row["joint"]}<small class="{status}">{names[status]}</small></th>'
        )
        for col, title in HEADINGS.items():
            notes = row["notes"][col]
            default = (
                "待资料齐全后核对"
                if col == "join" and status != "CONSISTENT"
                else "未发现表内冲突"
            )
            out.append(
                f"<td><b>{title}</b>"
                + "".join(f"<p>{escape(s)}</p>" for s in (notes or [default]))
                + "</td>"
            )
        out.append("</tr>")
    out.append("""</tbody></table><footer><h2>如何继续</h2>
<p>单机首读保留在 first_read，把每轴唯一选定的整份同名目录复制到 selected。轴表用 axes.csv，双点夹具用 two.csv。表间方向按备注中的 ref= 标签核对，第二点日志号对应 proof_b。</p>
<p>首读和夹具的位置均不能作为整机零位。这里只检查 q0 是否在轴表限位内，以及该范围是否落在寄存器配置范围内。可动角、机械干涉、承重、供电和零位照片仍需独立复核。</p>
<p>记录相容也无法证明来源。飞特版本字节不识别具体 SKU。工具不能验证被同时改动的两份档案、空载表值、独立量具和照片内容。原件与结果只保留在本机。</p>
</footer></main></html>""")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path, help="本机私人档案目录")
    parser.add_argument(
        "--out", required=True, type=Path, help="私人目录内全新的报告子目录"
    )
    args = parser.parse_args(argv)
    try:
        root = args.root.absolute()
        out = args.out.absolute()
        require(
            ".." not in root.parts
            and ".." not in out.parts
            and out.parent == root
            and out.name.casefold()
            not in ("selected", "first_read", "axes.csv", "two.csv"),
            "请将报告放在 --root 内单独的新一级子目录。",
        )
        check_chain(root)
        require(not os.path.lexists(out), "输出已存在，请换一个新目录。")
        result = inspect(root)
        html = page(result)
        out.mkdir(parents=True, exist_ok=False)
        for name, body in (
            ("report.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n"),
            ("index.html", html),
        ):
            with (out / name).open("x", encoding="utf-8", newline="") as stream:
                stream.write(body)
    except Problem as exc:
        print("CROSSCHECK |", exc, file=sys.stderr)
        return 2
    except KNOWN_ERRORS:
        print("CROSSCHECK | 无法检查或写入。核对目录权限和文件格式。", file=sys.stderr)
        return 2
    print(
        f"CROSSCHECK | consistent={result['consistent']}/15 incomplete={result['incomplete']} hold={result['hold']} | authorizes_motion=false"
    )
    print("请打开输出目录内的 index.html。仅核对文件，不能授权上电或运动。")
    return int(result["consistent"] != len(KEYS))


if __name__ == "__main__":
    sys.exit(main())
