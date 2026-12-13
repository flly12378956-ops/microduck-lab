"""Replay the two supplied MuJoCo traces against the local incident recorder."""

import csv
import json
import tempfile
from pathlib import Path
from motion_recorder import IncidentRecorder

HERE = Path(__file__).resolve().parent


def read_rows(name):
    with (HERE / name).open() as fp:
        yield from csv.DictReader(fp)


def test(out):
    out = Path(out)
    air = IncidentRecorder(out / "flat")
    for row in read_rows("four_steps.csv"):
        t = float(row["t"])
        assert air.sample(t, t, float(row["tilt_deg"])) is None
    assert air.finish() is None
    fall = IncidentRecorder(out / "fall")
    for row in read_rows("fall_pitch.csv"):
        t = float(row["time_s"])
        fall.sample(t, t, float(row["tilt_deg"]))
    trace = fall.finish()
    assert trace
    event = json.loads((trace / "event.json").read_text())
    assert event["trigger_s"] - event["begin_s"] >= 1.90
    assert event["end_s"] - event["trigger_s"] >= 1.95 and event["reason"] == "complete"
    assert event["unique_time_matched_images"] == 0
    # Host fixture: same tiny JPEG twice, with two distinct synthetic acquisition timestamps.
    jpeg = __import__("base64").b64decode(
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAABP/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AO//Z"
    )
    pairs = IncidentRecorder(out / "fixture")
    for i in range(90):
        t = 0.05 * i
        valid = i in (12, 14, 15)
        frame_t = 14 * 0.05 if i == 15 else t if valid else t - 0.20
        pairs.sample(t, t, 22 if 0.6 < t < 0.8 else 1, frame_t=frame_t, jpeg=jpeg)
    record = json.loads((pairs.saved / "event.json").read_text())
    assert record["unique_time_matched_images"] == 2
    assert all(f.read_bytes() == jpeg for f in pairs.saved.glob("*.jpg"))
    clip = IncidentRecorder(out / "early")
    clip.sample(0.0, 0.0, 22)
    p = clip.sample(0.4, 0.0, 21)
    assert json.loads((p / "event.json").read_text())["reason"] == "imu_feed_interrupted"
    return {
        "nominal_gait_events": 0,
        "fall_event": event,
        "sync_fixture_images_saved": 2,
        "stale_imu_flush": True,
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    opts = p.parse_args()
    if opts.out:
        r = test(opts.out)
    else:
        with tempfile.TemporaryDirectory() as d:
            r = test(d)
    print(json.dumps(r, indent=2))
