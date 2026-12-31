"""Read and re-score offline M30/M31/M32 trials. No device, camera or bus I/O."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from tools import hold_trial as tr, pitch_review as previous

ARMS = tr.ARM_NAMES
PAIRS = (("m30", "m31"), ("m30", "m32"), ("m31", "m32"))
require = tr.require


def compare(rows, a, b, balanced):
    """Count transitions and resample whole, paired physical backgrounds."""
    require(bool(rows) and (a, b) in PAIRS, "unknown trial comparison")
    diff = defaultdict(list)
    changes = dict(
        new_failures=[],
        lost_completions=[],
        resolved_to_short=[],
        resolved_to_complete=[],
        persistent_failures=[],
    )
    for idx, r in enumerate(rows, 1):
        old, new = (r["arms"][arm]["outcome"] for arm in (a, b))
        diff[(r["profile"], r["cluster"])].append(
            [
                int(new == outcome) - int(old == outcome)
                for outcome in ("complete", "failed")
            ]
        )
        if old == "complete" and new != "complete":
            changes["lost_completions"].append(idx)
        if old != "failed" and new == "failed":
            changes["new_failures"].append(idx)
        if old == "failed":
            if new == "complete":
                changes["resolved_to_complete"].append(idx)
            if new == "short":
                changes["resolved_to_short"].append(idx)
            if new == "failed":
                changes["persistent_failures"].append(idx)
    changes.update(rows=len(rows), backgrounds=len(diff))
    if balanced:
        require(len(set(map(len, diff.values()))) == 1, "uneven repetitions")
        pairs = np.array([np.mean(s, axis=0) for s in diff.values()])
        select = np.random.default_rng(previous.SEED).integers(
            0, len(pairs), size=(previous.DRAWS, len(pairs))
        )
        estimates = np.percentile(pairs[select].mean(axis=1) * 100, [2.5, 97.5], axis=0)
        changes["delta_pp"] = {
            k: dict(
                mean=round(float(100 * pairs[:, i].mean()), 6),
                interval=np.round(estimates[:, i], 6).tolist(),
            )
            for i, k in enumerate(("complete", "failed"))
        }
    return changes


def describe(items):
    ok = [s for s in items if s["outcome"] == "complete"]
    return dict(
        bounds=None
        if not ok
        else dict(
            min_mm=min(min(s["dist"]) for s in ok),
            max_ms=max(max(s["intervals"]) for s in ok),
            max_twist_deg=max(s["twist"] for s in ok),
            max_slip_mm=max(s["slip"] for s in ok),
            max_torque_Nm=max(s["torque"] for s in ok),
            min_dx_mm=min(s["physical"]["dx_mm"] for s in ok),
            max_abs_dy_mm=max(abs(s["physical"]["dy_mm"]) for s in ok),
            max_tilt_deg=max(s["physical"]["peak_tilt_deg"] for s in ok),
        ),
        causes=dict(Counter(s["reason"] for s in items if s["reason"])),
        failures=[i for i, s in enumerate(items, 1) if s["outcome"] == "failed"],
        first_sat_before_or_without_alarm=[
            i
            for i, s in enumerate(items, 1)
            if s["first_sat"] is not None
            and (s["req"] is None or s["first_sat"] <= s["req"])
        ],
        first_sat_ms=dict(
            Counter(str(s["first_sat"]) for s in items if s["first_sat"] is not None)
        ),
    )


def reference(now, before):
    for i, (current, ref) in enumerate(zip(now, before, strict=True), 1):
        require(
            current["id"] == ref["id"]
            and current["relay"] == ref["relay"]
            and current["arms"]["m30"] == ref["arms"]["m30"],
            f"M30 baseline mismatch at row {i}",
        )
    return len(now)


def report(folder, baseline=None):
    summary = tr.inspect(folder)
    head, rows = tr.review.read_log(folder)
    require(
        json.loads((folder / "summary.json").read_bytes()) == summary, "summary drift"
    )
    matched = None
    if baseline is not None:
        saved = previous.report(baseline)
        require(
            saved["cohort"] == head["suite"] and saved["clock"] == head["clock"],
            "mismatched baseline",
        )
        _, old = tr.review.read_log(baseline)
        matched = reference(rows, old)
    groups = defaultdict(list)
    for j, (job, row) in enumerate(zip(tr.panel(head["suite"]), rows, strict=True), 1):
        a, b, c = (row["arms"][k] for k in ARMS)
        groups["terrain/" + job.run.case["terrain"]].append(row)
        groups[
            "drive/"
            + (
                "reference"
                if job.run.drive.torque_scale == job.run.drive.voltage_scale == 1
                else "reduced"
            )
        ].append(row)
        groups[f"command_jitter/{job.jitter}"].append(row)
        groups[
            "noise/"
            + ("above_0.4" if job.run.case["noise_dps"] > 0.40 else "up_to_0.4")
        ].append(row)
        for v in (a, b, c):
            if v["outcome"] == "complete":
                require(
                    v["req"] is None
                    and v["reason"] is None
                    and not v["errors"]
                    and v["switch"]["issued"] == 1400
                    and v["switch"]["generated_samples"] == 2800,
                    "false full motion",
                )
    branch = [
        i
        for i, r in enumerate(rows, 1)
        if (r["arms"]["m32"]["switch"]["qualification"] or {}).get("approved")
    ]
    changes = {
        a + "_" + b: compare(rows, a, b, head["suite"] not in ("screen", "edge"))
        for a, b in PAIRS
    }
    return dict(
        **summary,
        cohort=head["suite"],
        clock=head["clock"],
        input_sha=head["input_sha"],
        checked_baseline_rows=matched,
        approved=branch,
        approved_failures=[
            i for i in branch if rows[i - 1]["arms"]["m32"]["outcome"] == "failed"
        ],
        strata={k: tr.counts(v) for k, v in sorted(groups.items())},
        pairs=changes,
        limits={k: describe([r["arms"][k] for r in rows]) for k in ARMS},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    data = report(a.folder, a.baseline)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(data["cohort"], data["counts"], data["qualified"])
    for k, c in data["pairs"].items():
        print(
            k,
            "lost",
            len(c["lost_completions"]),
            "new failures",
            c["new_failures"],
            c.get("delta_pp", {}),
        )


if __name__ == "__main__":
    main()
