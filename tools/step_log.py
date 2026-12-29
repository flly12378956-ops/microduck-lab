"""离线检查手机录像中的连续四次落脚。只评估可见的步距、间隔和顺序。"""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

COLUMNS = "event side frame fps prev_ms time_ms extra_ms left_mm right_mm point_error_mm scale_error_pct".split()
WITHIN = "WITHIN_VISIBLE"
OUTSIDE = "OUTSIDE"
RECHECK = "RECHECK"
SCOPE = "仅限四次可见落脚。不能判定足底力、扭转、滑移、舵机饱和、连续步行或急停。"
DECIMAL = re.compile(r"-?[0-9]{1,10}(?:\.[0-9]{1,9})?")
SIDES = {"R": "R", "L": "L", "左": "L", "右": "R"}


def template(path):
    if path.suffix.lower() != ".csv":
        raise ValueError("模板文件应以 .csv 结尾")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(COLUMNS)
        for idx in range(1, 5):
            writer.writerow([idx] + [""] * (len(COLUMNS) - 1))


def load_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.reader(fp, strict=True)
        if next(reader, None) != COLUMNS:
            raise ValueError("请使用原表头、英文逗号分隔和 UTF-8 编码")
        out = []
        for cells in reader:
            if len(cells) != len(COLUMNS) or len(out) >= 4:
                raise ValueError("只填四行，保留所有空列，不要增加说明行")
            out.append(dict(zip(COLUMNS, (c.strip() for c in cells))))
    return out


def num(row, key, low=None, high=None):
    text = row[key]
    if not DECIMAL.fullmatch(text):
        raise ValueError(f"{key} 须填普通十进制数字，不带单位")
    val = Fraction(text)
    if (low is not None and val < low) or (high is not None and val > high):
        raise ValueError(f"{key} 超出记录范围")
    return val


def parse(row, idx):
    if row["event"] != str(idx):
        raise ValueError("event 顺序必须为 1、2、3、4")
    side = SIDES.get(row["side"].upper())
    if side is None:
        raise ValueError("side 填本次落脚侧 L 或 R")
    if row["frame"] or row["fps"]:
        if row["prev_ms"] or row["time_ms"]:
            raise ValueError("恒帧和时间戳两种计时方式不可混填")
        if not re.fullmatch("[0-9]{1,10}", row["frame"]) or int(row["frame"]) < 1:
            raise ValueError("frame 须为大于零的帧号，必须能看到前一帧")
        rate = num(row, "fps", 1, 10000)
        t = 1000 * int(row["frame"]) / rate
        pre = t - 1000 / rate
        clock = "cfr"
    else:
        rate = None
        t = num(row, "time_ms", 0)
        pre = num(row, "prev_ms", 0)
        if not pre < t:
            raise ValueError("prev_ms 必须是落脚帧之前的相邻帧时间戳")
        clock = "pts"
    extra = num(row, "extra_ms", 0)
    point = num(row, "point_error_mm", 0)
    scale = num(row, "scale_error_pct", 0, 100)
    if not (extra > 0 and point > 0 and 0 < scale < 100):
        raise ValueError("时间、每脚读数和比例误差均填正数，比例小于 100，未知先复测")
    left, right = num(row, "left_mm"), num(row, "right_mm")
    length = (left - right) if side == "L" else (right - left)
    # Both point readings can err in opposite directions. Include the cross term.
    err = 2 * point + (abs(length) + 2 * point) * scale / 100
    return side, length, err, clock, rate, t, pre - extra, t + extra


def metric(value, low, high, *, length):
    if length:
        result = OUTSIDE if high < 20 else WITHIN if low > 20 else RECHECK
    else:
        result = OUTSIDE if low > 700 else WITHIN if 0 < low and high < 700 else RECHECK
    # Compare exact rationals first, then display conservative outward-rounded bounds.
    return {
        "nominal": round(float(value), 5),
        "bounds": [(low * 100 // 1) / 100, -(-high * 100 // 1) / 100],
        "result": result,
    }


def score(rows):
    if len(rows) != 4:
        raise ValueError("需要同一片段连续四次落脚，不可跳过失败步")
    events = []
    labels = []
    previous = None
    for idx, row in enumerate(rows, 1):
        try:
            side, length, err, clock, rate, t, lo, hi = parse(row, idx)
        except ValueError as exc:
            raise ValueError(f"第 {idx} 次落脚，{exc}") from exc
        step = metric(length, length - err, length + err, length=True)
        labels.append(step["result"])
        dt = None
        if previous is not None:
            old_clock, old_rate, start, start_lo, start_hi = previous
            if (old_clock, old_rate) != (clock, rate):
                raise ValueError(
                    "所有行必须用同一计时方式和恒定帧率，变帧视频改用时间戳"
                )
            if t <= start or (clock == "pts" and num(row, "prev_ms") < start):
                raise ValueError("相邻帧时间冲突，检查是否重号、倒序或错填时间戳")
            dt = metric(t - start, lo - start_hi, hi - start_lo, length=False)
            labels.append(dt["result"])
        events.append(dict(event=idx, side=side, step_mm=step, interval_ms=dt))
        previous = clock, rate, t, lo, hi
    sides = "".join(e["side"] for e in events)
    alternating = sides in ("RLRL", "LRLR")
    result = (
        OUTSIDE
        if not alternating or OUTSIDE in labels
        else RECHECK
        if RECHECK in labels
        else WITHIN
    )
    return dict(
        sides=sides,
        alternating=alternating,
        clock=clock,
        events=events,
        result=result,
        scope=SCOPE,
        hardware_output=False,
    )


def demo_rows():
    # 120 fps, +80 frames, +84 frames and +80 frames. Final step is only 18 mm.
    data = [
        ("R", 120, 0, 22),
        ("L", 200, 44, 22),
        ("R", 284, 44, 64),
        ("L", 364, 82, 64),
    ]
    return [
        dict(
            zip(
                COLUMNS,
                map(str, (i, side, frame, 120, "", "", 4, left, right, 0.5, 0.5)),
            )
        )
        for i, (side, frame, left, right) in enumerate(data, 1)
    ]


def describe(metric, unit):
    if metric is None:
        return "首步不计时"
    lo, hi = metric["bounds"]
    return f"{metric['nominal']:.2f} {unit} [{lo:.2f}, {hi:.2f}] {metric['result']}"


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    op = cli.add_mutually_exclusive_group(required=True)
    op.add_argument("--new", type=Path, help="新建四行空白 CSV，禁止覆盖")
    op.add_argument("--check", type=Path, help="只读分析 CSV")
    op.add_argument("--demo", action="store_true", help="只显示合成反例")
    cli.add_argument("--json", action="store_true", help="以 JSON 输出分析")
    args = cli.parse_args(argv)
    try:
        if args.new is not None:
            if args.json:
                cli.error("--json 仅与 --check 或 --demo 同用")
            template(args.new)
            print("已新建空表。请以 UTF-8 CSV 保存四行真实观测，勿上传。")
            return
        rows = demo_rows() if args.demo else load_rows(args.check)
        report = score(rows)
    except FileExistsError:
        cli.error("文件已存在，请另选新名字以保留原记录")
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        cli.error(str(exc))
    report["source"] = "synthetic_demo" if args.demo else "user_csv_unverified"
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return
    if args.demo:
        print("合成反例，仅示范填写。第 3 步临界，第 4 步过短。")
        w = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("落脚顺序", report["sides"], "交替" if report["alternating"] else "未交替")
    for e in report["events"]:
        print(
            e["event"],
            e["side"],
            describe(e["step_mm"], "mm"),
            "|",
            describe(e["interval_ms"], "ms"),
        )
    print("结果", report["result"])
    print(
        "OUTSIDE 有明确未达标项，RECHECK 处于误差边界须复测，WITHIN_VISIBLE 仅表示可见项满足。"
    )
    print(SCOPE)


if __name__ == "__main__":
    main()
