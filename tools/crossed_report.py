"""Read-only analysis of this frozen screen and its separate M34 diagnostic.

Only measurement summaries are exported. No physics, commands, device or
network. A missing crossing time is never interpreted as proof of safety.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def yaw(value):
    q = value["physical"]
    filled = q["filled"]
    peaks = (q["peak_twist_deg"], q["joined_twist_deg"], filled["twist_deg"])
    if value["twist"] != max(peaks) or (
        max(peaks) > 0.50 and "twist" not in value["errors"]
    ):
        raise ValueError("dropped yaw failure")
    peak = max(filled["intervals"], key=lambda a: a["twist_deg"], default={})
    only = peaks[2] > 0.5 and max(peaks[:2]) <= 0.5 and q["first_over_ms"] is None
    return only, q["first_over_ms"], peak.get("side"), peak.get("max_yaw_ms")


def earlier(a, b):
    """Additional retrospective diagnostic, not a change to frozen P0 rules."""

    def diff(i, j):
        return None if i is None or j is None else max(0, i - j)

    return dict(
        torque_ms=diff(a["first_sat"], b["first_sat"]),
        yaw_ms=diff(a["physical"]["first_over_ms"], b["physical"]["first_over_ms"]),
    )


def pairs(items, challenger):
    if challenger not in ("B", "T"):
        raise ValueError("fixed replays have no closed-loop denominator")
    groups = {}
    for item in items:
        row = groups.setdefault((item["stage"], item["index"]), {})
        if item["arm"] in row:
            raise ValueError("duplicate")
        row[item["arm"]] = item["outcome"]
    if any("A" not in row for row in groups.values()):
        raise ValueError("missing baseline")
    return dict(
        Counter(
            row["A"] + "->" + row[challenger]
            for row in groups.values()
            if challenger in row
        )
    )


def slack(delivery_ms, end_ns):
    if delivery_ms is None or end_ns is None:
        return None
    delta = delivery_ms * 1000000 - end_ns
    if delta < 0:
        raise ValueError("impossible simulated fork")
    return delta / 1e6


def rows(stage, raw):
    for r in raw:
        case = r["case"]
        run = case["job"]["run"]
        cfg = run["case"]
        hist = stage == "motion" and r["index"] <= 24
        timing = r["timing"]
        a = r["arms"]["direct"]["result"]
        for key, entry in r["arms"].items():
            v = entry["result"]
            q = v["physical"]
            clock = "host" if key == "host" else "direct"
            event = entry.get("timing", {})
            if event.get("ack_ns") is not None or event.get("position_ns") is not None:
                raise ValueError("invented feedback")
            only, first, side, peak = yaw(v)
            advance = earlier(a, v) if key != "direct" else {}

            def at(k, name):
                return next(
                    (
                        x["dps"]
                        for x in v.get("switch", {}).get("history_checks", [])
                        if (x["at"], x["source"]) == (k, name)
                    ),
                    None,
                )

            yield dict(
                stage=stage,
                index=r["index"],
                block=0 if hist else case["block"],
                background=cfg.get("cluster"),
                source=case["source"],
                row=case["row"],
                arm={"direct": "A", "host": "B"}.get(key, key),
                mode="fixed" if key == "K" else "closed",
                has_challenger=len(r["arms"]) > 1,
                terrain=cfg["terrain"],
                mu=cfg.get("mu", 0.8),
                delta_g=cfg["delta_g"],
                shift_x_mm=cfg["trunk_shift_mm"][0],
                noise_dps=cfg["noise_dps"],
                torque_scale=run["drive"]["torque_scale"],
                voltage_scale=run["drive"]["voltage_scale"],
                delay_ms=cfg.get("delay_ms"),
                condition=case["name"],
                send_p99_ms=timing[clock + "_send_p99_ms"],
                simulated_arrival_p99_ms=timing[clock + "_arrival_p99_ms"],
                outcome=v["outcome"],
                reference=a["outcome"],
                planned=v["planned"],
                landings=len(v["dist"]),
                errors="|".join(v["errors"]),
                stop_reason="|".join(r["regressions"].get(key, [])),
                min_step_mm=min(v["dist"], default=None),
                max_interval_ms=max(v["intervals"], default=None),
                twist_deg=v["twist"],
                slip_mm=v["slip"],
                continuous_deg=q["peak_twist_deg"],
                joined_deg=q["joined_twist_deg"],
                filled_deg=q["filled"]["twist_deg"],
                filled_only=only,
                first_continuous_over_ms=first,
                filled_side=side,
                filled_peak_ms=peak,
                earlier_yaw_ms=advance.get("yaw_ms"),
                first_sat_ms=v["first_sat"],
                sat=v["sat"],
                earlier_torque_ms=advance.get("torque_ms"),
                demand_Nm=v["torque"],
                knee_demand_Nm=entry["demand_Nm"][3] if "demand_Nm" in entry else None,
                request_ms=v.get("req"),
                trigger=v.get("reason"),
                raw_lead_ms=event.get("nominal_lead_ms"),
                float_slack_ms=slack(
                    event.get("first_effect_ns", 0) / 1e6
                    if event.get("first_effect_ns") is not None
                    else None,
                    event.get("decision_end_ns"),
                ),
                tick_slack_ms=slack(v.get("applied"), event.get("decision_end_ns")),
                support_500_dps=at(50, "support"),
                early_500_dps=at(50, "early_support"),
                support_2500_dps=at(250, "support"),
                warnings=q["warnings"],
                stop_s=q["stop_s"],
                quiet_tail=q["rest_tail"]["quiet_diagnostic"],
                ack_ns=None,
                position_ns=None,
                elapsed_ns=entry["elapsed_ns"],
            )


def contrast(fresh):
    """Two actual friction pairs; the terrain and drive copies are dependent."""
    changes = {}
    for start in (0, 36):
        delta = Counter()
        for a, b in zip(
            fresh[start : start + 12], fresh[start + 12 : start + 24], strict=True
        ):
            j, k = (r["case"]["job"] for r in (a, b))
            i, h = j["run"]["case"], k["run"]["case"]
            if (
                j["run"]["drive"] != k["run"]["drive"]
                or a["timing"] != b["timing"]
                or i["mu"] == h["mu"]
                or dict(i, mu=h["mu"], cluster=h["cluster"]) != h
            ):
                raise ValueError("not a friction-only contrast")
            delta[
                "->".join(r["arms"]["direct"]["result"]["outcome"] for r in (a, b))
            ] += 1
        changes[str(start // 36 + 1)] = dict(delta)
    return changes


def audit(root, out):
    from tools import support_reference as ref

    z = ref.z
    c = z.c
    d = root / "motion"
    h = c.review(c.Cross, root / "clock")
    m = c.review(z.Support, d)
    remain = ref.read(d)

    def lines(folder, file="rows.jsonl"):
        return [json.loads(x) for x in (folder / file).read_bytes().splitlines()]

    fresh = lines(d, "direct.jsonl")
    historic = lines(d)
    if len(fresh) != 72 or len(historic) > 24:
        raise ValueError("this analysis requires all 72 original A-only inputs")
    slots = [*rows("clock", lines(root / "clock")), *rows("motion", historic + fresh)]
    if len(slots) != h["integrations"] + remain["stage_integrations"]:
        raise ValueError("wrong overall denominator")
    events = [
        (x["stage"], x["index"], x["arm"], x["earlier_yaw_ms"])
        for x in slots
        if x["earlier_yaw_ms"]
    ]
    report = dict(
        integrations=len(slots),
        clock_transitions=pairs(slots, "B"),
        motion_transitions=pairs(slots, "T"),
        fixed=m["fixed_diagnostic"],
        frozen_T=m["failed_at"],
        frozen_K=m["fixed_failed_at"],
        earlier_twist=events,
        friction_contrasts=contrast(fresh),
        filled_only=[
            x["index"]
            for x in slots
            if x["stage"] == "motion"
            and x["arm"] == "A"
            and x["block"] != 0
            and x["filled_only"]
        ],
        new_motion_challenger_pairs=remain["paired_candidate_observations"],
        hardware_output=False,
        authorizes_motion=False,
    )
    out.mkdir(parents=True, exist_ok=False)
    with (out / "cases.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(slots[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(slots)
    (out / "findings.json").write_text(c.pack(report) + "\n", encoding="ascii")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.out), sort_keys=True))
