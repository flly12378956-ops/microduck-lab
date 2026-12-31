"""Read the three frozen clock panels. A pilot result never enables motion."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from tools import r2_causality as probe

HASHES = {
    "fresh": "76e7ff52ebbc6cec62a751762d0e8288d3ae9af87a5b0e343644abfe561ae54b",
    "clock-a": "9afdf5d31937b2e2362c03941799f8ac40cb6f739e60ead6a32507c395b1fa84",
    "clock-b": "6857efad4de9615e107b23acb5aa7fd177c7afe122b2fcfee04aa0d864ed0093",
}
VALID = {"complete", "hold", "short", "failed"}
SEED = 804713


def paired(rows):
    """Resample entire backgrounds, never treat the twelve variants as independent."""
    groups = defaultdict(list)
    seen = set()
    new = []
    changes = Counter()
    for row in rows:
        index = row["index"]
        if type(index) is not int or index < 1 or index in seen:
            raise ValueError("invalid or duplicate trial index")
        seen.add(index)
        a = row["direct"]["outcome"]
        b = row["anchored"]["outcome"]
        if a not in VALID or b not in VALID:
            raise ValueError("unknown outcome")
        groups[row["cluster"]].append(int(b == "complete") - int(a == "complete"))
        changes[a + "->" + b] += 1
        if a != "failed" and b == "failed":
            new.append(index)
    if not groups or any(len(v) != 12 for v in groups.values()):
        raise ValueError("expected all twelve matched variants per background")
    delta = np.array([sum(groups[k]) for k in sorted(groups)], dtype=np.int64)
    draw = np.random.default_rng(SEED).choice(delta, (5000, len(delta)), replace=True)
    ci = np.quantile(100 * draw.mean(axis=1) / 12, [0.025, 0.975])
    return dict(
        pairs=len(rows),
        clusters=len(groups),
        gain=int(delta.sum()),
        gain_pp=round(100 * int(delta.sum()) / len(rows), 4),
        gain_ci_pp=ci.round(4).tolist(),
        positive_clusters=int((delta > 0).sum()),
        negative_clusters=int((delta < 0).sum()),
        net_complete_runs_per_cluster={
            str(k): sum(v) for k, v in sorted(groups.items())
        },
        transitions=dict(changes),
        new_failures=new,
    )


def decision(blocks):
    """The predeclared screen for the receiver experiment, not a deployment gate."""
    if set(blocks) != set(HASHES):
        raise ValueError("missing or unexpected comparison")
    rejected = [
        k
        for k, v in blocks.items()
        if v["new_failures"] or (k in probe.SEEDS and v["gain"] <= 0)
    ]
    return dict(
        pilot_only=not rejected,
        rejected=rejected,
        hardware_output=False,
        authorizes_motion=False,
        real_motion_data=False,
        changed_default=False,
    )


def inspect(folder):
    reports = {}
    for name, fingerprint in HASHES.items():
        path = folder / name
        summary = probe.review(path)
        if summary != json.loads((path / "summary.json").read_bytes()):
            raise ValueError("summary does not reproduce")
        header, rows = probe.t.review.read_log(path)
        if header["suite"] != name or header["inputs"] != fingerprint:
            raise ValueError("wrong panel")
        reports[name] = paired([r for r in rows if r["anchored"] is not None])
        if reports[name]["pairs"] != (192 if name == "fresh" else 96):
            raise ValueError("incomplete comparison")
        if (
            reports[name]["transitions"] != summary["clock_transitions"]
            or reports[name]["new_failures"] != summary["new_failures"]
        ):
            raise ValueError("inconsistent transitions")
    return dict(groups=reports, bootstrap_seed=SEED, draws=5000, **decision(reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(inspect(parser.parse_args().folder), indent=2, allow_nan=False))
