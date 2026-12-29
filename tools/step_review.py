"""Check paired offline summaries and render the trace explorer. No device access."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "step-retune.html"
FLAG = '<script id="pack" type="application/json">'
SUITES = {
    "core": 3,
    "original": 120,
    "challenge": 120,
    "reserve": 96,
    "fresh": 120,
    "final": 144,
    "blind": 144,
}
TERRAINS = ("level", "pulse", "strip")
FILES = (
    "gait_shape",
    "gyro_forecast",
    "forecast_scenarios",
    "gyro_veto",
    "gyro_match",
    "gait_candidate",
    "plant",
    "late_settle",
)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def hashes():
    out = {}
    for name in FILES:
        p = ROOT / ("sim" if name == "plant" else "tools") / (name + ".py")
        data = p.read_bytes()
        # Results and bank are produced on LF checkouts. Do not silently
        # treat an edited source as an unchanged published run.
        out[p.name] = hashlib.sha256(data).hexdigest()
    return out


def condensed(v, delay):
    sw = v["switch"]
    t, n = sw["trigger_ms"], sw["planned_steps"]
    require(v["hardware_output"] is False and n in (2, 3, 4), "wrong controller")
    require(v["sides"] == "".join(x["side"] for x in v["landings"]), "landing mismatch")
    land = [x["ms"] for x in v["landings"]]
    require(
        [x["length_mm"] for x in v["landings"]] == v["steps_mm"]
        and [b - a for a, b in zip(land, land[1:])] == v["intervals_ms"],
        "step mismatch",
    )
    filled, tail = v["filled"], v["rest_tail"]
    recovered = sw.get("late_recovery", False)
    check = v["screen"]
    require(
        set(check)
        == {
            "completed_14s",
            "four_alternating",
            "every_step_20mm",
            "interval_max_700ms",
            "twist_max_half_degree",
            "slip_max_2mm",
            "no_saturation",
        }
        and all(isinstance(x, bool) for x in check.values())
        and v["checks_pass"] == all(check.values()),
        "seven checks disagree",
    )
    require(
        t is None or (type(t) is int and t % 10 == 0 and 0 <= t < 14000),
        "invalid request time",
    )
    rescue_fork = 5420 if t is not None and t > 5370 else 5390
    expected_fork = rescue_fork if recovered else {2: 4350, 3: 5230, 4: None}[n]
    require(
        sw["fork_ms"] == v["planned_fork_ms"] == expected_fork
        and sw["switched"] == (n != 4)
        and sw["too_late"] == (n == 4 and t is not None),
        "inconsistent fork",
    )
    if n == 4:
        require(
            all(
                v[k] is None
                for k in (
                    "first_changed_goal_ms",
                    "first_applied_ms",
                    "first_float_goal_ms",
                    "first_float_applied_ms",
                )
            )
            and (t is None or t > 5210),
            "four-step plan cannot apply a shortened branch",
        )
    elif not recovered:
        require(
            t is not None and (t <= 4330 if n == 2 else 4330 < t <= 5210),
            "wrong request window",
        )
    if tail:
        quiet = (
            tail["min_load_left_N"] > 1
            and tail["min_load_right_N"] > 1
            and tail["max_xy_from_first_mm"] <= 1
            and tail["peak_com_speed_mm_s"] <= 5
            and tail["tilt_span_deg"] <= 0.5
            and tail["yaw_span_deg"] <= 0.5
        )
        require(quiet == tail["quiet_diagnostic"], "quiet tail mismatch")
    if recovered:
        require(
            sw.get("missed_earlier_window")
            and n == 3
            and t is not None
            and 5210 < t <= 5400
            and sw["fork_ms"] == rescue_fork,
            "recovery timing",
        )
    if v["branch_ok"]:
        require(
            not sw["too_late"]
            and v["physical_screen"]
            and v["sides"] == {2: "RL", 3: "RLR", 4: "RLRL"}[n]
            and min(v["steps_mm"]) >= 20
            and max(v["intervals_ms"]) <= 700
            and v["warnings"] == 0
            and not v["saturation_substeps"]
            and v["stop_s"] is None
            and v["samples"] == 1400
            and tail["quiet_diagnostic"]
            and min(tail["min_load_left_N"], tail["min_load_right_N"]) > 1
            and filled["within"]
            and max(v["joined_twist_deg"], filled["twist_deg"], v["peak_twist_deg"])
            <= 0.5
            and max(filled["slip_mm"], v["peak_slip_mm"]) <= 2,
            "inconsistent branch outcome",
        )
        if n != 4:
            goal = rescue_fork if recovered else {2: 4350, 3: 5250}[n]
            require(
                t is not None
                and t + 20 <= sw["fork_ms"]
                and goal == v["first_changed_goal_ms"]
                and v["first_applied_ms"] == goal + delay
                and v["first_float_goal_ms"] == expected_fork
                and v["first_float_applied_ms"] == expected_fork + delay,
                "actuation timing",
            )
            if recovered:
                require(
                    v["later_landings"] == 0 and max(land) < t,
                    "extra step after recovery request",
                )
    require(
        v["four_clean"]
        == (n == 4 and v["branch_ok"] and v["checks_pass"] and t is None),
        "clean four mismatch",
    )
    return dict(
        ok=v["branch_ok"],
        four=v["four_clean"],
        seven=v["checks_pass"],
        phys=v["physical_screen"],
        planned=n,
        late=sw["too_late"],
        rescue=recovered,
        advisory=sw["baseline_first_ms"],
        rawgoal=v["first_float_goal_ms"],
        sliptime=max(filled["intervals"], key=lambda x: x["slip_mm"], default={}).get(
            "max_slip_ms"
        ),
        req=t,
        fork=sw["fork_ms"],
        sent=v["first_changed_goal_ms"],
        applied=v["first_applied_ms"],
        sides=v["sides"],
        dist=v["steps_mm"],
        land=land,
        intervals=v["intervals_ms"],
        twist=[v["peak_twist_deg"], v["joined_twist_deg"], filled["twist_deg"]],
        slip=[v["peak_slip_mm"], filled["slip_mm"]],
        sat=v["saturation_substeps"],
        warn=v["warnings"],
        stop=v["stop_s"],
        torque=v["peak_abs_motor_Nm"],
        tilt=v["peak_tilt_deg"],
        axis=v["peak_axis"],
        feet=None if not tail else [tail["min_load_left_N"], tail["min_load_right_N"]],
        quiet=bool(tail and tail["quiet_diagnostic"]),
        dx=v["dx_mm"],
        dy=v["dy_mm"],
        after=v["later_landings"],
        move=v["max_post_request_xy_mm"],
        veto=sw["used_veto"],
    )


def compact(raw):
    tag = raw["suite"]
    require(
        raw["source"] == "offline_simulation"
        and raw["hardware_output"] is False
        and raw["authorizes_motion"] is False
        and tag in SUITES,
        "offline paired summaries only",
    )
    require(raw["sources"] == hashes(), "source files differ from the run")
    require(
        raw["gate_dps"] == 0.25
        and raw["history"] == 80
        and raw["decisions"] == [433, 521]
        and raw["recovery"]
        == dict(
            fork=539,
            start=537 if raw["short_window"] else 539,
            extension=None if raw["short_window"] else 542,
            end=528,
            duration=75,
            notice=2,
        ),
        "unexpected policy or gates",
    )
    records = raw["records"]
    require(len(records) == SUITES[tag], "incomplete suite")
    pairs = []
    for k in range(0, len(records), 3):
        part = records[k : k + 3]
        c = part[0]["case"]
        require(
            tuple(r["case"]["terrain"] for r in part) == TERRAINS
            and len({r["trace_sha256"] for r in part}) == 1
            and part[0]["signatures"] == part[1]["signatures"],
            "unpaired terrain history",
        )

        def shared(q):
            return {
                key: val
                for key, val in q.items()
                if key not in ("terrain", "pulse_shift_ms", "pulse_mu")
            }

        require(
            all(shared(q["case"]) == shared(c) for q in part),
            "different physical input",
        )
        p = part[1]["case"]
        modes = []
        for r in part:
            a, b = (condensed(r[name], c["delay_ms"]) for name in ("veto", "shaped"))
            if raw["short_window"]:
                require(b["fork"] != 5420, "unavailable recovery")
            if b["req"] is not None and b["planned"] == 4:
                require(
                    b["req"] > (5370 if raw["short_window"] else 5400),
                    "missed available window",
                )
            t = r["first_pair_difference_ms"]
            require(t is None or t >= 4530, "early command difference")
            require(
                (a["planned"] == 2) == (b["planned"] == 2), "two-step branch differs"
            )
            if a["planned"] == 2:
                require(
                    t is None and all(a[k] == b[k] for k in a if k != "advisory"),
                    "different two-step result",
                )
            modes.append([a, b])
        pairs.append(
            dict(
                row=k + 1,
                delay=c["delay_ms"],
                g=c.get("delta_g", 0),
                shift=c.get("trunk_shift_mm", [0, 0, 0]),
                seed=c["seed"],
                noise=c["noise_dps"],
                rho=c.get("rho", 0),
                pulse=4735 + p.get("pulse_shift_ms", 0),
                mu=p.get("pulse_mu", 0.619401),
                modes=modes,
            )
        )
    return pairs


def embedded(text):
    before, sep, tail = text.partition(FLAG)
    value, end, after = tail.partition("</script>")
    require(sep and end and FLAG not in after, "invalid template")
    return before + sep, json.loads(value), end + after


def generate(files, target, compare=False):
    head, published, tail = embedded(PAGE.read_text(encoding="utf8"))
    data = {}
    common = None
    for p in files:
        raw = json.loads(p.read_text(encoding="utf8"))
        sig = [
            raw[key]
            for key in (
                "numpy",
                "mujoco",
                "sources",
                "bank_sha",
                "shaped_sha",
                "previous",
                "short_window",
            )
        ]
        if common is None:
            common = sig
        require(sig == common, "mixed experiments")
        name = raw["suite"]
        require(name not in data, "duplicate suite")
        groups = compact(raw)
        data[name] = groups
        for i, key in enumerate(("旧", "新")):
            counts = []
            for j in range(3):
                rows = [x["modes"][j][i] for x in groups]
                counts.append(
                    "/".join(
                        str(sum(v[f] for v in rows)) for f in ("four", "late", "ok")
                    )
                )
            print(name, key, "四步/迟报/分支满足", *counts)
    require(bool(data), "no data")
    ref = dict(
        previous=common[5],
        short_window=common[6],
        version=common[:2],
        source=common[2],
        calibration=common[3:5],
        suites=data,
    )
    body = json.dumps(ref, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    same = all(published.get(k) == v for k, v in ref.items() if k != "suites") and all(
        published.get("suites", {}).get(k) == v for k, v in data.items()
    )
    with target.open("x", encoding="utf8", newline="\n") as f:
        f.write(head + body + tail)
    if compare:
        require(same, "output differs from published projection, inspect both locally")
        print("MATCH · 所选组的指标、版本和两份参考库摘要与发布页一致。")
    print("仅离线对照，无实机许可。", target)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "files", type=Path, nargs="+", help="summary.json paths from gait_shape.py"
    )
    ap.add_argument("--out", type=Path, required=True, help="unused HTML file")
    ap.add_argument(
        "--compare", action="store_true", help="require published projections"
    )
    args = ap.parse_args()
    if args.out.suffix.lower() != ".html":
        ap.error("choose a new HTML file")
    generate(args.files, args.out, args.compare)


if __name__ == "__main__":
    main()
