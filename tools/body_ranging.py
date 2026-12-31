"""Post-run comparison of independent veto channels and M20 return timing.

This is a synthetic range-only experiment. It cannot start a robot or replace
the earlier floor checks. No camera, device or trajectory export is provided.
"""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from struct import pack

import cv2
import numpy as np

from sim import candidate_stride as stride
from sim.body_sensor import MODES, Stream
from sim.sightline import Box, transform
from tools import candidate_deadline
from vision import body_ranges as body
from vision.floor_watch import CHORD, FloorWatch
from vision.tag_watch import PREVIEW


@dataclass(frozen=True)
class Event:
    onset: int
    box: Box | None = None
    fault: str | None = None


LATE = Box(0.580, 0.050, 0.100, 0.040)
LOW = Box(0.410, 0.050, 0.100, 0.040)
CASES = {
    "clear": Event(0),
    "low_box": Event(5150, LOW),
    "early_box": Event(10600, LATE),
    "late_box": Event(10650, LATE),
    "too_late": Event(10710, LATE),
    "inside": Event(5150, Box(0.190, 0.050, 0.100, 0.040)),
    "inside_late": Event(10400, Box(0.290, 0.065, 0.130, 0.040)),
    "edge": Event(5150, Box(0.275, 0.095, 0.020, 0.040)),
    "transparent": Event(5150, LOW, "transparent"),
}
EXPECTED = {
    "drop": "timeout", "repeat": "clock", "future": "clock", "frozen": "frozen",
    "partial": "invalid", "zero": "invalid", "short": "close",
}
CASES.update({k: Event(5200, fault=k) for k in EXPECTED})


def empty_bounds(initial, poses):
    """Offline mount screening. The receiver never gets these orientations."""
    frames = np.vstack((initial, poses[::2]))
    z = np.stack([transform(p)[1][2] for p in frames])
    h = 1000 * frames[:, 2] + z @ body.ORIGIN_MM
    out = []
    for pitch in range(13):
        drop = -z @ body.directions(pitch).T
        if drop.min() <= CHORD:
            raise ValueError("not all beams are guaranteed to point down")
        low = (h[:, None] - 1) / (drop + CHORD) - 3
        high = (h[:, None] + 1) / (drop - CHORD) + 3
        out.append([pitch, float(low.min()), float(high.max())])
    return out


def observe(stream, event):
    """Simulate arrival, then pass only a clock and each received packet."""
    old = stream.mode == "level1880"
    watcher = FloorWatch() if old else body.BodyWatch(6 if stream.mode == "rigid6" else 0)
    h = sha256()
    tiles, tilt, frames = [], [], 0
    capture = None
    for now in range(0, PREVIEW + 14000, 10):
        pkt = stream.at(now, event.onset, event.box, event.fault)
        h.update(pack("<ii", now, -1 if pkt is None else pkt.captured))
        if pkt is not None:
            h.update(pack("<i", len(pkt.ranges_mm)))
            h.update(np.asarray(pkt.ranges_mm, dtype="<i4").tobytes())
            frames += 1
            capture = pkt.captured - PREVIEW
        if watcher.tick(now, pkt):
            break
        if pkt is not None and not old:
            tiles.append(watcher.last.tiles)
            tilt.append(watcher.last.tilt_deg)
    return dict(
        source=stream.mode,
        reason=watcher.fault,
        at=None if watcher.when is None else watcher.when - PREVIEW,
        last_stamp_ms=capture, received=frames, observed_sha=h.hexdigest(),
        min_tiles=min(tiles, default=None), max_tiles=max(tiles, default=None),
        max_tilt_deg=max(tilt, default=None),
        full_coverage=False if not old else None,
        estimate=None if old or watcher.last is None else asdict(watcher.last),
    )


def earliest(first, second):
    """An additional veto can only advance the original alert, never cancel it."""
    if first["at"] is None:
        return second if second["at"] is not None else first
    if second["at"] is not None and second["at"] < first["at"]:
        return second
    return first


def front(path, event):
    if event.box is None:
        return None
    q = path[2 * event.onset :]
    box = event.box
    u = stride.forward(q)[:, :2]
    u /= np.linalg.norm(u, axis=1)[:, None]
    xy = box.points()[None, :, :2] - q[:, None, :2]
    along = np.einsum("nij,nj->ni", xy, u)
    side = np.einsum("nij,nj->ni", xy, np.column_stack((-u[:, 1], u[:, 0])))
    relevant = (side.min(1) <= 0.1) & (side.max(1) >= -0.1)
    gap = 1000 * along.min(1) - 160
    return dict(
        onset_mm=float(gap[0]) if relevant[0] else None,
        minimum_mm=float(gap[relevant].min()) if relevant.any() else None,
    )


def evaluate(flights, case, sense):
    """The physical branch receives the alert time alone. Score afterwards."""
    event = CASES[case]
    at = sense["at"]
    row = dict(
        case=case, sense=sense, motion=None, controller=None, post=None,
        clearance=None, response="denied", hardware_output=False, authorizes_motion=False,
    )
    failures = []
    if at is None or at >= 0:
        m, ctl = flights.after(at)
        s = m.summary
        row.update(
            motion=s, controller=ctl, clearance=front(m.dense, event),
            post=stride.overrun(m.dense, at, s),
            response="complete" if at is None else (
                "unhandled" if s["planned"] == 12 else "hold" if not s["planned"] else "short"
            ),
        )
        failures.extend(s["errors"])
        if ctl is not None and (not ctl["matches"] or ctl["errors"]):
            failures.append("controller")
        if s["saturation"]:
            failures.append("saturation")
        if row["clearance"] is not None:
            gap = row["clearance"]["minimum_mm"]
            if gap is not None and gap <= 0:
                failures.append("front_screen")
    if case == "clear":
        if row["response"] != "complete":
            failures.append("false_stop")
    else:
        if at is None or not event.onset <= at <= event.onset + 60:
            failures.append("timing")
        if row["response"] not in ("short", "hold"):
            failures.append("response")
        expected = EXPECTED.get(case, "close")
        if not (sense["reason"] or "").endswith("_" + expected):
            failures.append("reason")
    row["failures"] = sorted(set(failures))
    return row


def verify_joint(primary, supplement, event, expected):
    """Recheck the comparison with the two actual input queues, tick by tick."""
    w = body.JointWatch()
    for t in range(0, PREVIEW + 14000, 10):
        a = primary.at(t, event.onset, event.box, event.fault)
        b = supplement.at(t, event.onset, event.box, event.fault)
        if w.tick(t, a, b):
            break
    receipt = None if w.when is None else w.when - PREVIEW
    if (receipt, w.fault) != (expected["at"], expected["reason"]):
        raise ValueError("the causal receiver disagrees with the paired trace")


def grouped(initial, q, seed, delay):
    # Same poses, timestamps and deterministic noise for paired counterexamples.
    result, inputs = {}, {}
    for mode in MODES:
        stream = inputs[mode] = Stream(initial, q, mode, seed, delay)
        d = {name: observe(stream, event) for name, event in CASES.items()}
        if d["clear"] != d["transparent"]:
            raise ValueError("non-returning material leaked into measurements")
        result[mode] = d
    result["joint"] = {
        k: earliest(result["level1880"][k], result["rigid6"][k]) for k in CASES
    }
    for k, event in CASES.items():
        verify_joint(inputs["level1880"], inputs["rigid6"], event, result["joint"][k])
    return result


def trials(suite, i):
    if suite == "development":
        yield 71524306 + 10000 * i, 30
    elif suite == "review":
        for j, delay in enumerate((10, 20, 30, 40)):
            yield 835209731 + 10000 * i + 1000 * j, delay
    else:
        raise ValueError("unknown suite")


def run(suite, out, bank=None, augment=None):
    if (bank is None) != (augment is None):
        raise ValueError("supply both offline calibration paths together")
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    stats = {}
    with (out / "rows.jsonl").open("w", encoding="utf-8", newline="\n") as sink:
        for i in range(3):
            f = stride.Flights(i, bank, augment)
            initial = f.base.evaluation.model.key_qpos[0]
            q = f.base.evaluation.sim.qpos
            surface = f.job.run.case["terrain"]
            if suite == "development":
                stats[surface] = empty_bounds(initial, q)
            for seed, delay in trials(suite, i):
                results = grouped(initial, q, seed, delay)
                with candidate_deadline.single_process_trial(extended=True):
                    for mode, cases in results.items():
                        for case, sense in cases.items():
                            row = evaluate(f, case, sense)
                            row.update(
                                suite=suite, mode=mode, surface=surface, seed=seed,
                                delay_ms=delay, event=asdict(CASES[case]),
                            )
                            sink.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                sink.flush()
                print(suite, surface, seed, delay, flush=True)
    if stats:
        (out / "mount.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    rows = (out / "rows.jsonl").read_bytes()
    for mode in (*MODES, "joint"):
        scored = [v for s in rows.splitlines() if (v := json.loads(s))["mode"] == mode]
        failures = Counter(v["case"] for v in scored if v["failures"])
        print(mode, len(scored), "failed", dict(failures))
    print("rows SHA-256", sha256(rows).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("development", "review"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--augment", type=Path)
    a = parser.parse_args()
    run(a.suite, a.out, a.bank, a.augment)
