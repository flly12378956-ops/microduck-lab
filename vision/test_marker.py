"""Render a planar tag through known synthetic intrinsics, then detect it from its pixels."""

import json, sys
from pathlib import Path
import cv2
import numpy as np
from marker import DICTIONARY, read_tag, write_marker

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "edge"))
from task_control import TaskController
from station import process


def render(x, z, yaw, mat, id=7):
    tile = cv2.aruco.generateImageMarker(DICTIONARY, id, 300)
    square = np.array(
        [[-0.04, 0.04, 0], [0.04, 0.04, 0], [0.04, -0.04, 0], [-0.04, -0.04, 0]], float
    )
    angle = np.deg2rad(yaw)
    turn = np.array(
        [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    )
    r = cv2.Rodrigues(turn @ np.diag([1.0, -1.0, -1.0]))[0]
    pts = (
        cv2.projectPoints(square, r, np.array([x, 0.0, z]), mat, np.zeros(5))[0]
        .reshape(4, 2)
        .astype("float32")
    )
    src = np.array([[0, 0], [299, 0], [299, 299], [0, 299]], dtype="float32")
    return cv2.warpPerspective(
        tile, cv2.getPerspectiveTransform(src, pts), (960, 540), borderValue=245
    )


def test(P):
    mat = np.array([[665.0, 0, 479.5], [0, 665.0, 269.5], [0, 0, 1.0]])
    cal = dict(
        resolution_px=[960, 540],
        K=mat.tolist(),
        dist=[0.0] * 5,
        tag_black_width_m=0.08,
        validated_z_interval_m=[0.35, 1.4],
        validated_error_m=0.025,
    )
    samples = []
    for x in [-0.08, 0.0, 0.08]:
        for z in [0.45, 0.6, 0.85, 1.15]:
            for yaw in [0.0, 18.0, -25.0]:
                im = render(x, z, yaw, mat)
                v = read_tag(im, 7, cal)
                assert v, (x, z, yaw)
                if z <= 0.6:
                    assert v["range_m"] is not None, (x, z, yaw)
                samples.append(
                    dict(
                        x=x,
                        z=z,
                        yaw=yaw,
                        estimate=v["range_m"],
                        abs_error_m=None if v["range_m"] is None else abs(v["range_m"] - z),
                    )
                )
    mid = render(0.0, 0.65, 0, mat)
    assert read_tag(mid, 7)["range_m"] is None and read_tag(mid, 8, cal) is None
    assert read_tag(np.full_like(mid, 255), 7, cal) is None
    assert read_tag(mid, 7, dict(cal, resolution_px=[640, 480]))["range_m"] is None
    for bad in (
        {},
        dict(cal, dist=[0.0] * 3),
        dict(cal, validated_z_interval_m=[0.5, float("nan")]),
    ):
        assert read_tag(mid, 7, bad)["range_m"] is None
    assert read_tag(mid, 7, cal) is not None
    ctl = TaskController().start("inspect_tag", "tag:7")
    frames = []
    for i in range(12):
        stamp = 0.1 * i
        image = render(0.0, 0.65, 0.0, mat)
        sensor = dict(
            imu_t=stamp,
            head_t=stamp,
            gait_t=stamp,
            tilt_deg=0.0,
            head_yaw_deg=0.0,
            support="double",
            gait_state="idle",
        )
        cmd = process("inspect_tag", ctl, stamp, stamp + 0.01, image, 7, cal, sensor)["intent"]
        if cmd["action"] == "capture":
            assert abs(cmd["frame_t"] - stamp) < 1e-6
            cv2.imwrite(str(P / "synthetic_station_capture.png"), image)
        frames.append(cmd)
    assert sum(f["action"] == "capture" for f in frames) == 1
    assert (
        process(
            "inspect_tag",
            ctl,
            1.2,
            1.21,
            mid,
            7,
            cal,
            dict(sensor, imu_t=1.2, head_t=0.5, gait_t=1.2),
        )["intent"]["action"]
        == "stop"
    )
    accepted = [s for s in samples if s["estimate"] is not None]
    largest = max(row["abs_error_m"] for row in accepted)
    assert largest <= cal["validated_error_m"], largest
    (P / "tag_results.json").write_text(
        json.dumps(
            dict(
                kind="synthetic images / assumed intrinsics; not OV2735 calibration",
                tests=samples,
                max_error_m=largest,
                capture_sequence=frames,
            ),
            indent=2,
        )
    )
    write_marker(P / "巡检标记7_黑边80mm.svg")
    print("synthetic poses", len(samples), "range accepted", len(accepted), "max error m", largest)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        test(Path(d))
