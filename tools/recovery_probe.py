"""Force two stop requests on simulator copies. No device, no detector claims."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import gait_shape as g, step_review as ui


class Requested:
    """Isolate a precomputed braking template with an external timed request."""

    def __init__(self, request_ms):
        if request_ms not in (5370, 5400):
            raise ValueError("unexpected request")
        self.request = request_ms
        self.walk = g.gm.frozen.plans(g.plant.model())[0]
        g.shape(self.walk)
        self.fork = 539 if request_ms == 5370 else 542
        self.brake = g.recover_three(self.walk, self.fork)
        self.seen = False
        self.counter = 0

    def tick(self, sample, gyro, nominal):
        if self.counter != sample:
            raise ValueError("wrong clock")
        self.counter += 1
        if sample * 10 == self.request:
            self.seen = True
        return (self.brake if self.seen else self.walk)[sample].copy()

    def status(self):
        return dict(
            externally_requested=True,
            planned_steps=3 if self.seen else 4,
            trigger_ms=self.request if self.seen else None,
            switched=self.seen,
            too_late=False,
            late_recovery=self.seen,
            missed_earlier_window=self.seen,
            fork_ms=10 * self.fork if self.seen else None,
            baseline_first_ms=None,
            used_veto=False,
        )


def run(test):
    tag, i, row, request = test
    policy = Requested(request)
    _, _, trace = g.fs.inputs(row)
    v, _, _ = g.lab.run_one(row, policy, trace, policy.walk)
    return dict(suite=tag, row=i, request=request, case=row, score=v)


def jobs(raw):
    ui.compact(raw)
    ui.require(
        not raw["previous"] and not raw["short_window"],
        "current paired summaries required",
    )
    for idx, r in enumerate(raw["records"], 1):
        if r["case"]["terrain"] != "level":
            continue
        # Filter by the first fork only, including both failures and successes.
        if r["shaped"]["switch"]["planned_steps"] == 2:
            continue
        for stamp in (5370, 5400):
            yield raw["suite"], idx, r["case"], stamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("files", type=Path, nargs="+")
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower() != ".json":
        p.error("choose a new JSON file")
    cases = []
    seen = set()
    for f in a.files:
        raw = json.loads(f.read_text(encoding="utf8"))
        if raw["suite"] in seen:
            p.error("duplicate suite")
        seen.add(raw["suite"])
        cases.extend(jobs(raw))
    if not cases:
        p.error("no eligible cases")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(run, cases))
    ok = sum(
        v["score"]["branch_ok"] and v["score"]["later_landings"] == 0 for v in results
    )
    with a.out.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                source="offline_forced_request",
                hardware_output=False,
                authorizes_motion=False,
                tests=results,
                passed=ok,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
    print("仿真定时请求后按三步收住", ok, "/", len(results))
    print("仅测缓停轨迹，不能据此判断自动检测效果或允许实物运动。")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
