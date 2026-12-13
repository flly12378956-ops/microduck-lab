"""Real watchdog processes and a real monotonic clock, using labelled synthetic camera frames."""

from pathlib import Path
import argparse
import json
import tempfile
import time
from rehearse import measured, scene
from inspect_route import run
from guard_watch import publish


def exercise(output):
    from rehearse import background

    pic = background()
    frames = {tag: scene(tag, pic) for tag in (7, 12)}

    def generator(freeze=False):
        started = time.monotonic()
        for i in range(65):
            remaining = started + i * 0.05 - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            now = time.monotonic()
            tag = 7 if i < 17 else 12
            if freeze and i == 5:
                time.sleep(0.25)
            yield frames[tag], now, None, measured(now)

    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        ok = run(generator(), root / "ok", [7, 12], "synthetic_watchdog_bench")
        failed = run(generator(True), root / "bad", [7, 12], "synthetic_watchdog_bench")
        cancel = root / "stop_now"

        def cancelled():
            for k, (image, stamp, now, sensors) in enumerate(generator()):
                if k == 6:
                    cancel.touch()
                    # Disrupt feedback on the very same new frame; explicit stop must win.
                    sensors["support"] = "swing"
                yield image, stamp, now, sensors

        stopped = run(cancelled(), root / "cancelled", [7, 12], "synthetic_watchdog_bench", cancel)
        final_packet = json.loads((root / "cancelled/events.jsonl").read_text().splitlines()[-1])
        abnormal = json.loads((root / "bad/watch/watchdog.json").read_text())
        normal_events = [json.loads(l) for l in (root / "ok/events.jsonl").read_text().splitlines()]
        captures = [r["guard"] for r in normal_events if r["guard"]["action"] == "capture"]
        summary = dict(
            source="Real independent processes, synthetic pixels/telemetry, no motor or camera hardware",
            complete=ok["complete"],
            visits=len(ok["visits"]),
            approved_capture_sequences=[c["seq"] for c in captures],
            frozen_complete=failed["complete"],
            frozen_guard_reason=failed["reason"],
            receiver_terminal=abnormal,
            operator_stop_reason=stopped["reason"],
            operator_cancelled_captures=len(stopped["visits"]),
            last_operator_request=final_packet["intent"],
        )
        assert (
            ok["complete"] and [v["tag"] for v in ok["visits"]] == [7, 12] and len(captures) == 2
        ), summary
        assert (
            not failed["complete"]
            and abnormal["action"] == "stop"
            and abnormal["reason"] == "lease_expired"
        ), summary
        assert (
            not stopped["complete"]
            and not stopped["visits"]
            and final_packet["intent"]["reason"] == "operator_stop_file"
            and final_packet["guard"]["action"] == "stop"
        ), summary
        publish(output, summary)
        print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    exercise(p.parse_args().out)
