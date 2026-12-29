"""Audit the two offline comparisons and build a stand-alone lab page."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import landing_check as ankle, last_window as window, step_review as v

PAGE = v.ROOT / "docs" / "landing.html"
GRID_SHA = "09ebeadbf0571984b885323f565370d3a226a283595a7ba06021735acb08a1c1"


def digest(obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf8")).hexdigest()


def check_ankle(rec, a, b, delay):
    first = rec["first_difference_ms"]
    v.require(a["planned"] == b["planned"], "branch changed")
    if a["planned"] < 4:
        v.require(
            first is None and all(a[f] == b[f] for f in a if f != "advisory"),
            "early branch changed",
        )
    elif min(rec[x]["samples"] for x in ("before", "after")) > ankle.FIRST:
        v.require(first == 10 * ankle.FIRST, "wrong fourth landing onset")
    else:
        v.require(first is None, "unreachable change")
    terminal = min(
        1000 * q["stop_s"] if q["stop_s"] is not None else 10 * q["samples"]
        for q in (rec["before"], rec["after"])
    )
    applied = first + delay if first is not None and first + delay < terminal else None
    v.require(rec["application_ms"] == applied, "invalid delay")
    return first, applied


def check_window(rec, b, c, delay):
    val = rec["excess"]
    due = (
        b["advisory"] is not None
        and b["advisory"] < 5400
        and (b["req"] is None or b["req"] >= 5400)
    )
    if val is None:
        v.require(not due, "missing residual")
    else:
        v.require(
            due and type(val) in (float, int) and math.isfinite(val) and val >= 0,
            "unexpected residual",
        )
    active = due and val > window.LIMIT and b["req"] != 5400
    v.require(rec["active"] is active, "decision mismatch")
    if active:
        v.require(
            b["planned"] == 4
            and c["rescue"]
            and c["req"] == 5400
            and c["planned"] == 3
            and c["fork"] == c["sent"] == 5420
            and c["applied"] == 5420 + delay,
            "wrong decision timing",
        )
    else:
        v.require(rec["before"] == rec["after"], "unrequested change")
    return active, val


def display(score):
    return {
        k: score[k]
        for k in (
            "ok",
            "four",
            "phys",
            "planned",
            "late",
            "rescue",
            "advisory",
            "req",
            "applied",
            "sides",
            "dist",
            "land",
            "intervals",
            "twist",
            "slip",
            "sat",
            "warn",
            "stop",
            "torque",
            "tilt",
            "quiet",
            "dx",
            "dy",
            "after",
            "move",
        )
    }


def audit(raw, base):
    name = raw["suite"]
    guard = raw["source"] == "offline_last_window"
    v.require(
        raw["source"] in ("offline_landing_replay", "offline_last_window")
        and raw["authorizes_motion"] is False
        and raw["hardware_output"] is False,
        "requires a simulation",
    )
    code = {
        **v.hashes(),
        "landing_check.py": ankle.g.lab.digest(Path(ankle.__file__)),
    }
    if guard:
        code["last_window.py"] = ankle.g.lab.digest(Path(window.__file__))
        v.require(
            raw["limit"] == window.LIMIT == 0.40
            and raw["decision_ms"] == window.DECISION * 10 == 5400,
            "different controller",
        )
    v.require(raw["source_sha"] == code, "source mismatch")
    v.require(
        raw["reference_sha"] == [*base["calibration"], GRID_SHA]
        and raw["events"] == json.loads(json.dumps(ankle.EVENTS)),
        "wrong reference or plan",
    )
    v.require(
        name in ("quick", "all", "new", "mass") or (guard and name == "cross"),
        "unknown suite",
    )
    expected = list((window.tasks if guard else ankle.tests)(name))
    rows = raw["records"]
    v.require(len(rows) == len(expected), "missing trials")
    for start in range(0, len(rows), 3):
        ankle.verify_triple(rows[start : start + 3])
    for rec, (tag, number, case) in zip(rows, expected):
        v.require(
            rec["suite"] == tag and rec["row"] == number and rec["case"] == case,
            "wrong test input",
        )
        _, _, noise = ankle.g.fs.inputs(case)
        v.require(
            hashlib.sha256(noise.astype("<f8").tobytes()).hexdigest()
            == rec["noise_sha"],
            "wrong trace",
        )
        delay = case["delay_ms"]
        x, y = (v.condensed(rec[key], delay) for key in ("before", "after"))
        for score in (x, y):
            if score["late"]:
                v.require(score["req"] > 5400, "unhandled earlier request")
        if guard:
            check_window(rec, x, y, delay)
        else:
            check_ankle(rec, x, y, delay)
            if tag in base["suites"]:
                target = base["suites"][tag][(number - 1) // 3]["modes"][
                    (number - 1) % 3
                ][1]
                v.require(x == target, "baseline differs from walk explorer")
    return guard


def checksums(rows):
    return digest(rows) if rows else None


def assemble(files, base):
    reports = [{}, {}]
    info = None
    for path in files:
        raw = json.loads(path.read_text(encoding="utf8"))
        guard = audit(raw, base)
        sig = {k: raw[k] for k in ("numpy", "mujoco", "reference_sha", "events")}
        if info is None:
            info = sig
        v.require(info == sig, "mixed reports")
        target = reports[int(guard)]
        for i in range(0, len(raw["records"]), 3):
            block = raw["records"][i : i + 3]
            key = block[0]["suite"], block[0]["row"]
            v.require(key not in target, "duplicate trial")
            target[key] = block
    orig, later = reports
    v.require(bool(later) and orig.keys() <= later.keys(), "missing window comparison")
    groups = []
    for key, triple in later.items():
        tag, number = key
        first = orig.get(key)
        v.require(first or tag == "cross" or key == ("new", 1), "missing ankle replay")
        c, pulse = triple[0]["case"], triple[1]["case"]
        surfaces = []
        for i, row in enumerate(triple):
            delay = c["delay_ms"]
            b = display(v.condensed(row["before"], delay))
            h = display(v.condensed(row["after"], delay))
            fa = None
            onset, applied = None, None
            if first:
                old = first[i]
                v.require(old["after"] == row["before"], "middle experiment differs")
                fa = display(v.condensed(old["before"], delay))
                onset, applied = old["first_difference_ms"], old["application_ms"]
            surfaces.append(
                [
                    onset,
                    applied,
                    "=" if fa == b else fa,
                    b,
                    "=" if h == b else h,
                    row["active"],
                    row["excess"],
                ]
            )
        groups.append(
            dict(
                suite=tag,
                row=number,
                g=c.get("delta_g", 0),
                shift=c.get("trunk_shift_mm", [0, 0, 0]),
                delay=c["delay_ms"],
                noise=c["noise_dps"],
                seed=c["seed"],
                mu=pulse.get("pulse_mu", 0.619401),
                pulse=4735 + pulse.get("pulse_shift_ms", 0),
                hashes=[checksums(first), checksums(triple)],
                surfaces=surfaces,
            )
        )
    return {"meta": info, "groups": groups}


def compare(data, published):
    v.require(data["meta"] == published["meta"], "different metadata")
    expected = {(d["suite"], d["row"]): d for d in published["groups"]}
    for row in data["groups"]:
        key = row["suite"], row["row"]
        v.require(key in expected, "unknown trial")
        ref = expected[key]
        if row["hashes"][0] is None and ref["hashes"][0] is not None:
            # Quick includes the last window only for new row 1.
            ref = dict(
                ref,
                hashes=[None, ref["hashes"][1]],
                surfaces=[[None, None, None, *s[3:]] for s in ref["surfaces"]],
            )
        v.require(ref == row, f"results differ: {key}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", action="store_true")
    a = p.parse_args()
    if a.out.suffix.lower() != ".html" or a.out.exists():
        p.error("choose a new HTML file")
    _, base, _ = v.embedded(v.PAGE.read_text(encoding="utf8"))
    head, published, tail = v.embedded(PAGE.read_text(encoding="utf8"))
    data = assemble(a.files, base)
    if a.compare:
        compare(data, published)
    body = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    with a.out.open("x", encoding="utf8", newline="\n") as out:
        out.write(head + body + tail)
    count = sum(sum(x is not None for x in g["hashes"]) for g in data["groups"]) * 3
    print("MATCH" if a.compare else "NEW", count, "对仿真。仅供离线复核。", a.out)


if __name__ == "__main__":
    main()
