"""Microduck local ArUco check. The synthetic mode never enters a camera context."""

import argparse
import errno
import json
import math
from pathlib import Path
import re
import stat
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
N = 24
NEEDED = (
    "getPredefinedDictionary",
    "DICT_4X4_50",
    "generateImageMarker",
    "ArucoDetector",
    "DetectorParameters",
    "CORNER_REFINE_SUBPIX",
)


class CheckError(ValueError):
    """Only prespecified public messages, never a device identifier."""


def stack():
    try:
        import cv2
        import numpy as np

        if not all(hasattr(getattr(cv2, "aruco", None), k) for k in NEEDED):
            raise CheckError("OpenCV 缺少所需的 ArUco 接口。请检查当前虚拟环境。")
        sys.path.insert(0, str(ROOT / "vision"))
        try:
            import camera_source as source
            import marker
        finally:
            del sys.path[0]
        return cv2, np, source, marker
    except (ImportError, AttributeError, OSError) as error:
        raise CheckError(
            "当前 Python 无法加载 OpenCV、NumPy 或项目 vision 模块。请核对环境。"
        ) from error


def target_svg(api):
    """Print A4 portrait, 100%. Re-read the actual rendered cell geometry."""
    cv, np, _, marker = api
    cells = cv.aruco.generateImageMarker(marker.DICTIONARY, 7, 6)
    black = []
    for y, x in zip(*np.where(cells == 0)):
        black.append(
            f'<rect x="{65 + x * 80 / 6:.6f}" y="{82 + y * 80 / 6:.6f}" width="13.33334" height="13.33334"/>'
        )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">'
        '<rect width="210" height="297" fill="white"/><g fill="black" shape-rendering="crispEdges">'
        + "".join(black)
        + '</g><g text-anchor="middle" font-family="sans-serif" fill="#143e36">'
        '<text x="105" y="27" font-size="5">MICRODUCK   /   VISION</text>'
        '<text x="105" y="46" font-size="10" font-weight="bold">ArUco 4x4-50   /   ID 07</text>'
        '<text x="105" y="192" font-size="5">Black square   80 &#215; 80 mm</text>'
        '<text x="105" y="205" font-size="4">A4 portrait   /   actual size 100%</text>'
        '<path d="M80 228v6m0-3h50m0-3v6" fill="none" stroke="#143e36" stroke-width=".3"/>'
        '<text x="105" y="243" font-size="4">50 mm</text>'
        '<text x="105" y="272" font-size="4">Detection test only   /   No range calibration</text>'
        "</g></svg>"
    )
    image = np.full((297 * 4, 210 * 4), 255, np.uint8)
    for rect in ET.fromstring(svg).findall(".//{*}g/{*}rect"):
        x, y, w, h = [float(rect.attrib[k]) for k in ("x", "y", "width", "height")]
        image[round(y * 4) : round((y + h) * 4), round(x * 4) : round((x + w) * 4)] = 0
    if marker.read_tag(image, 7) is None or marker.read_tag(image, 12) is not None:
        raise CheckError("靶纸回读失败。请核对 OpenCV 版本。")
    return svg


def synthetic(api):
    cv, np, source, marker = api
    # Constructor only. Do not enter, open, or read a device in this branch.
    decoder = source.StampedCamera()
    for i in range(N):
        gray = np.full((540, 960), 235, np.uint8)
        if i not in (10, 11):
            tile = cv.aruco.generateImageMarker(
                marker.DICTIONARY, 12 if i in (8, 9) else 7, 180
            )
            for x in (190, 590) if i in (12, 13) else (320 + 6 * i,):
                gray[180:360, x : x + 180] = tile
        # Unique synthetic corner stripe, including in the two frames with no marker.
        gray[:24, : 16 * (i + 1)] = 100
        ok, raw = cv.imencode(".jpg", gray)
        if not ok:
            raise CheckError("模拟 MJPG 编码失败。")
        seq = i + (2 if i >= 12 else 0)
        us = 1_000_000 + round(seq * 1_000_000 / 30)
        meta = source.Meta(
            960,
            540,
            source.MJPG,
            0,
            seq,
            source.MONOTONIC,
            raw.size,
            us // 1_000_000,
            us % 1_000_000,
        )
        pic, _ = decoder.consume(meta, raw.tobytes(), us / 1e6 + 0.012)
        yield pic, decoder.last_meta


def from_device(cam):
    for _ in range(N):
        pic, _ = cam.read()
        yield pic, cam.last_meta


def quantiles(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {
        k: round(ordered[math.ceil(q * len(ordered)) - 1], 4)
        for k, q in (("p50", 0.50), ("p99", 0.99), ("maximum", 1.0))
    }


def evaluate(frames, marker, *, demo):
    """Same uncalibrated marker detector for both paths. Store scalar aggregates only."""
    stamps, arrival, detect, results, hits = [], [], [], [], []
    skipped = 0
    shape = None
    for image, meta in frames:
        current = (meta["width"], meta["height"], meta["capture_point"])
        if shape and shape != current:
            raise CheckError("分辨率或时间戳含义发生改变。")
        shape = current
        stamp = meta["source_t"]
        dt = meta["dequeue_t"] - stamp
        if not 0 <= dt <= 0.250 or (stamps and stamp <= stamps[-1]):
            raise CheckError("帧时刻倒退、过期或无效。")
        stamps.append(stamp)
        arrival.append(dt * 1000)
        skipped += meta["skipped_driver_buffers"]
        t0 = time.perf_counter_ns()
        found = marker.read_tag(image, 7)
        detect.append((time.perf_counter_ns() - t0) / 1e6)
        if not demo:
            age = (time.monotonic() - stamp) * 1000
            if not math.isfinite(age) or age < 0:
                raise CheckError("主机与视频时间戳无法比较。")
            results.append(age)
        hits.append(found is not None and found["target_id"] == "tag:7")
    if len(stamps) != N:
        raise CheckError("记录不完整，请另开目录复测。")
    if demo:
        if hits != [i < 8 or i >= 14 for i in range(N)] or skipped != 2:
            raise CheckError("模拟正例、反例或跳号计数与预期不符。")
        status = "DEMO_OK"
    else:
        status = (
            "RECHECK"
            if skipped
            or not all(hits)
            or max(results) > 250
            or any(b - a > 0.250 for a, b in zip(stamps, stamps[1:]))
            else "SAMPLE_ONLY"
        )
    return dict(
        status=status,
        source="synthetic_mjpg" if demo else "local_v4l2",
        frames=N,
        tag07_hits=sum(hits),
        tag07_misses=N - sum(hits),
        skipped_driver_buffers=skipped,
        width=shape[0],
        height=shape[1],
        capture_point=shape[2],
        delivered_hz=round((N - 1) / (stamps[-1] - stamps[0]), 3),
        source_interval_ms=quantiles(
            [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
        ),
        source_to_dequeue_ms=quantiles(arrival),
        local_detection_ms=quantiles(detect),
        source_to_result_ms=quantiles(results),
        saves_camera_images=False,
        calibrated_distance=False,
    )


def authorize(args):
    if args.demo:
        if args.allow_capture:
            raise CheckError("模拟不需要授权，请去掉 --allow-capture。")
        return None
    if not args.allow_capture:
        raise CheckError("未同意采集，不访问相机。离线练习请使用 --demo。")
    match = re.fullmatch(r"/dev/video(0|[1-9][0-9]{0,2})", args.device)
    if not match:
        raise CheckError(
            "必须指定一个已确认的 /dev/videoN 节点，不接受文件、链接或网址。"
        )
    if not sys.platform.startswith("linux"):
        raise CheckError("设备检查仅在相机所属的 Linux 主机上运行。")
    return int(match.group(1))


def device_sample(index, api):
    _, _, source, marker = api
    if not source.library_path().is_file():
        raise CheckError(
            "请先在相机所属的 Linux 电脑运行 python3 -B vision/camera_source.py --build。"
        )
    if not stat.S_ISCHR(Path(f"/dev/video{index}").lstat().st_mode):
        raise CheckError("指定路径不是直接视频设备节点，停止。")
    with source.StampedCamera(index) as camera:
        return evaluate(from_device(camera), marker, demo=False)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="只检查本机视频时间戳和 ArUco 七号。禁止用于控制。",
        allow_abbrev=False,
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true", help="纯合成演练，生成 A4 纸靶。")
    group.add_argument("--device", help="仅选一个已确认的 Linux /dev/videoN 节点。")
    p.add_argument(
        "--allow-capture",
        action="store_true",
        help="明确同意从指定视频节点采集 24 帧到内存。",
    )
    p.add_argument(
        "--out", type=Path, required=True, help="新目录，实测建议放 private/。"
    )
    args = p.parse_args(argv)
    try:
        index = authorize(args)
        if args.out.exists() or args.out.is_symlink():
            raise CheckError("输出目录已存在，请换一个新目录。")
        api = stack()
        args.out.mkdir(parents=True, exist_ok=False)
        if index is None:
            svg = target_svg(api)
            report = evaluate(synthetic(api), api[3], demo=True)
            with (args.out / "tag07_A4.svg").open("x", encoding="utf8") as f:
                f.write(svg)
        else:
            report = device_sample(index, api)
        with (args.out / "quality.json").open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        print(
            f"七号唯一检出 {report['tag07_hits']} / {N} 帧，序号缺口 {report['skipped_driver_buffers']} 帧。"
        )
        print(
            f"检出计算 P99 {report['local_detection_ms']['p99']} ms。未保存相机画面，未估距。"
        )
        if args.demo:
            print(
                "DEMO_OK  6 帧反例、2 个缺号是预设。图像和相机时钟均为模拟，已生成 A4 靶纸。"
            )
        else:
            print(
                report["status"],
                "仅为短样本。序号缺口、漏检、长间隔或结果过期请重新排查。",
            )
        return int(report["status"] == "RECHECK")
    except CheckError as exc:
        print("STOP ", exc)
    except KeyboardInterrupt:
        print("STOP  已中断。弃用不完整目录。")
    except OSError as exc:
        if exc.errno in (errno.EPERM, errno.EACCES):
            print("STOP  无访问权限。核对本地用户、设备和输出目录权限。")
        elif exc.errno in (errno.ETIMEDOUT, errno.EIO, errno.EBUSY):
            print("STOP  取帧超时、设备忙或流中断。关闭占用程序并核对节点。")
        else:
            print("STOP  检查设备格式、节点、动态库和输出目录。")
    except RuntimeError:
        print("STOP  时间戳、序号、重复画面或解码检查失败。换目录复测，勿放宽检查。")
    except Exception:
        print("STOP  视觉环境或图像处理失败。请先用 --demo 自检。")
    return 2


if __name__ == "__main__":
    sys.exit(main())
