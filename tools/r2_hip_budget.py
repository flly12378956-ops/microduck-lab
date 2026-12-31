"""静态几何差额演算。仅覆盖 R2 各髋上盘的后螺头及外垫片对 F00A。"""

import argparse
import json
from math import isqrt
import re
import sys


SIDES = ("left", "right")
SIZES = ("head_diameter_mm", "head_top_mm", "washer_diameter_mm", "washer_top_mm")
FIELDS = (*SIZES, "xy_error_mm", "z_error_mm", "frame_error_mm", "index_error_deg")

# See docs/r2-m18-fit.md. Each tuple contains lower gap, radial-only and
# axial-only budgets, in nm. Envelopes extend down to the nominal seating plane.
# Extra angle buckets are in microdegrees above the fixed ±0.125 rad domain.
# Each column takes the running minimum so a wider range cannot improve a bound.
BOUNDS = (
    (0,         (336651, 369509, 349774), (999999, 1663294, 999999)),
    (1_000_000, (336247, 368764, 349772), (999999, 1650895, 999999)),
    (3_000_000, (335261, 366983, 349772), (999999, 1629673, 999999)),
    (5_000_000, (334021, 364846, 349772), (999999, 1609357, 999999)),
    (7_500_000, (326353, 351875, 348753), (999999, 1600070, 999999)),
)


def template():
    return {side: dict.fromkeys(FIELDS) for side in SIDES}


def _units(value):
    """Exact millionths. JSON numbers enter as strings to avoid binary rounding."""
    if type(value) is int:
        value = str(value)
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{1,6})?", value):
        raise ValueError("请输入非负十进制数，最多三位整数和六位小数，未知量写 null")
    whole, _, fraction = value.partition(".")
    return int(whole) * 1_000_000 + int(fraction.ljust(6, "0"))


def _show(value):
    whole, fraction = divmod(abs(value), 1_000_000)
    return f"{'-' if value < 0 else ''}{whole}.{fraction:06d}"


def _component(data, part, diameter, height, bounds):
    gap, radial, axial = bounds
    excess = max(0, data[part + "_diameter_mm"] - diameter)
    x = data["xy_error_mm"] + (excess + 1) // 2
    z = data["z_error_mm"] + max(0, data[part + "_top_mm"] - height)
    square = x * x + z * z
    # Round displacement up to the next nanometre.
    norm = isqrt(square - 1) + 1 if square else 0
    margin = gap - norm
    # For every supporting plane, the fractions of its nominal separation
    # consumed by x and z are at most x/radial and z/axial, respectively.
    remaining = radial * axial - x * axial - z * radial
    if remaining >= 0:
        margin = max(margin, gap * remaining // (radial * axial))
    margin -= data["frame_error_mm"]
    return dict(
        nominal_mm=_show(gap),
        radial_mm=_show(x),
        axial_mm=_show(z),
        margin_mm=_show(margin),
    ), margin


def _side(row):
    if not isinstance(row, dict) or set(row).difference(FIELDS):
        raise ValueError("请按模板填写单侧尺寸")
    d = {k: _units(v) for k, v in row.items() if v is not None}
    if any(d.get(k) == 0 for k in SIZES):
        raise ValueError("外径及顶面高度上界必须为正")
    if all(k in d for k in ("head_top_mm", "washer_top_mm")):
        if d["head_top_mm"] <= d["washer_top_mm"]:
            raise ValueError("螺头顶面高度上界应高于垫片顶面")
    missing = [k for k in FIELDS if k not in d]
    if missing:
        return dict(status="unknown", missing=missing)
    for maximum, head_bounds, washer_bounds in BOUNDS:
        if d["index_error_deg"] <= maximum:
            break
    else:
        return dict(status="uncovered_angle")
    head, h = _component(d, "head", 5_700_000, 2_150_000, head_bounds)
    washer, w = _component(d, "washer", 7_000_000, 500_000, washer_bounds)
    return dict(
        status="model_gap_only" if min(h, w) > 0 else "bound_exhausted",
        extra_angle_bucket_deg=_show(maximum),
        frame_error_mm=_show(d["frame_error_mm"]),
        head=head,
        washer=washer,
    )


def evaluate(data):
    """Compute a conditional model bound. Do not infer a physical clearance."""
    if not isinstance(data, dict) or set(data).difference(SIDES):
        raise ValueError("顶层仅接受 left 和 right")
    return dict(
        scope="r2_rear_screw_head_and_washer_vs_f00a",
        hardware_output=False,
        authorizes_motion=False,
        measurements_verified=False,
        **{s: _side(data.get(s, {})) for s in SIDES},
    )


def loads(text):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("请勿重复填写同一项")
        return result

    def invalid(_):
        raise ValueError("不接受非有限数")

    return json.loads(text, parse_int=str, parse_float=str, parse_constant=invalid, object_pairs_hook=unique)


def example():
    left = dict(
        head_diameter_mm="5.78",
        head_top_mm="2.20",
        washer_diameter_mm="7.00",
        washer_top_mm="0.50",
        xy_error_mm="0.020",
        z_error_mm="0.030",
        frame_error_mm="0.010",
        index_error_deg="1.0",
    )
    right = dict(left, head_diameter_mm="6.00", head_top_mm="2.42", frame_error_mm="0.060")
    return dict(left=left, right=right)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--template", action="store_true", help="空白 JSON 表，未知项保留 null")
    options.add_argument("--example", action="store_true", help="用两组虚构数字演示")
    options.add_argument("--stdin", action="store_true", help="从标准输入读取一份 JSON 表")
    args = parser.parse_args(argv)
    try:
        if args.template:
            result = template()
        elif args.example:
            result = dict(synthetic=True, inputs=example(), **evaluate(example()))
        else:
            result = evaluate(loads(sys.stdin.read()))
    except (ValueError, RecursionError):
        parser.error("输入不符合模板。只接受非负十进制数或 null，详见 docs/r2-m18-fit.md")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    # Zero means the calculation was produced, regardless of the reported status.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
