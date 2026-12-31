"""Strict four-way comparison. Never choose a receiver after seeing results."""

import argparse
from pathlib import Path
from tools import relay_trial as relay, caution_trial as trial, stride_trial as protocol

CELLS = (("m23", "direct"), ("m23", "anchored"), ("m26", "direct"), ("m26", "anchored"))
CONTRASTS = {"direct": (0, 2), "anchored": (1, 3), "m23": (0, 1), "m26": (2, 3)}


def compare(cells):
    require = relay.require
    require(len(cells) == 4, "expected two policies and two receivers")
    h0 = cells[0][0]
    for i, ((p, k), (h, r)) in enumerate(zip(CELLS, cells, strict=True)):
        require((p, k) == (h["policy"], h["relay"]), "wrong policy or receiver")
        require(h["expected"] == len(r) and h["mixed_drive"] is True, "unpaired drive")
        require(
            all(
                h[field] == h0[field]
                for field in ("input_sha", "families", "expected", "groups")
            ),
            "different panel",
        )
        prior = cells[i - i % 2][0]
        require(
            all(
                h[field] == prior[field]
                for field in ("reference", "primary", "secondary")
            ),
            "calibration changed",
        )
        require(len({q["id"] for q in r}) == len(r), "duplicate case")
    result = {}
    for name, (x, y) in CONTRASTS.items():
        left, right = cells[x][1], cells[y][1]
        result[name] = trial.groups(left, right)
    return dict(
        input_sha=h0["input_sha"],
        pairs=result,
        unresolved={
            p + "_" + k: [q for q in rows if q["outcome"] == "failed"]
            for (p, k), (_, rows) in zip(CELLS, cells, strict=True)
        },
        hardware_output=False,
        authorizes_motion=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for p, k in CELLS:
        parser.add_argument(f"--{p}-{k}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("output must be new")
    report = compare([relay.verified(getattr(a, p + "_" + k)) for p, k in CELLS])
    with a.out.open("x", encoding="ascii") as out:
        print(protocol.pack(report), file=out)
    for name, result in report["pairs"].items():
        print(name, result["all"]["transitions"], result["all"]["complete_ci"])


if __name__ == "__main__":
    main()
