"""Exercise the CLI as a subprocess with prior physics records and duplicate frames."""

import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from blackbox import run

HERE = Path(__file__).resolve().parent
EDGE = HERE.parent / "edge"


def test():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "test_pixel.jpg").write_bytes(
            __import__("base64").b64decode(
                "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAABP/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AO//Z"
            )
        )

        def cli(src, sub):
            result = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "blackbox.py"),
                    "--replay",
                    "--out",
                    str(folder / sub),
                    "--image-root",
                    str(folder),
                ],
                input="".join(json.dumps(x) + "\n" for x in src),
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(result.stdout)

        with (EDGE / "four_steps.csv").open() as f:
            flat = [
                dict(now=float(r["t"]), imu_t=float(r["t"]), tilt_deg=float(r["tilt_deg"]))
                for r in csv.DictReader(f)
            ]
        assert cli(flat, "flat")["saved"] is None
        with (EDGE / "fall_pitch.csv").open() as f:
            wobble = [
                dict(now=float(r["time_s"]), imu_t=float(r["time_s"]), tilt_deg=float(r["tilt_deg"]))
                for r in csv.DictReader(f)
            ]
        # The two synchronized JPEGs are software test fixtures, independent of the simulated fall data.
        wobble[200].update(frame_t=wobble[200]["imu_t"], jpeg_rel="test_pixel.jpg")
        wobble[300].update(frame_t=wobble[300]["imu_t"], jpeg_rel="test_pixel.jpg")
        wobble[320].update(frame_t=0.0, jpeg_rel="test_pixel.jpg")
        # Repeated/regressive source times simulate a broker replaying previously delivered samples.
        stream = []
        for row in wobble:
            stream.extend([row, row, {**row, "imu_t": row["imu_t"] - 0.01}])
        output = cli(stream, "fall")
        path = Path(output["saved"])
        log = json.loads((path / "event.json").read_text())
        assert (
            len(list((folder / "fall").glob("tilt_*"))) == 1
            and output["duplicates_or_reordered"] > 500
        )
        assert log["reason"] == "complete" and log["unique_time_matched_images"] == 2
        assert abs(log["trigger_s"] - 2.8805) < 1e-6
        with (path / "imu.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(set(r["imu_t_s"] for r in rows)) == len(rows)
        now = time.monotonic()
        live = run(io.StringIO(json.dumps({"imu_t": now, "tilt_deg": 23})), folder / "live")
        assert live["saved"] and live["mode"] == "local_monotonic_imu"
        invalid = cli([{"now": 1, "imu_t": 0, "tilt_deg": 42}], "stale")
        assert invalid["saved"] is None and invalid["stale"] == 1
        return dict(
            nominal_fourstep_events=0,
            fall_events=1,
            ignored_duplicate_or_old=output["duplicates_or_reordered"],
            saved_matching_test_jpegs=2,
            trigger_s=log["trigger_s"],
            imu_samples=len(rows),
            live_clock_partial_event_verified=True,
            stale_input_did_not_trigger=True,
        )


if __name__ == "__main__":
    print(json.dumps(test(), indent=2))
