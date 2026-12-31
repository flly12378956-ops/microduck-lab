#!/usr/bin/env python3
"""S6 PC import, offline. Never executes files from the data ZIP. No motor interfaces."""

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import zipfile
import duck as d

MODELPIN = "3dd00889d8123d84c0f692a5e6ca8a7d5a4d429630304e58a4755f43b841fbc5"
FILES = {
    "report.json",
    "report.html",
    "imu_raw.csv",
    "imu_units.csv",
    "imu_estimated.csv",
    "clock_with_imu.csv",
    "clock_idle.csv",
    "README.txt",
    "sha256.json",
}


def _decode(content):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            d.check(key not in obj, "报告或清单中有重复字段。请使用原始 ZIP。")
            obj[key] = value
        return obj

    def invalid(_):
        raise d.Stop("报告或清单含非有限数值。")

    return json.loads(content, object_pairs_hook=unique, parse_constant=invalid)


def readzip(file):
    d.check(file.stat().st_size <= 24 * 1024**2, "ZIP 大小异常。")
    with zipfile.ZipFile(file) as z:
        names = z.namelist()
        d.check(
            len(set(names)) == len(names) and set(names) <= FILES,
            "ZIP 文件名列表错误，可能选错了文件。",
        )
        d.check({"report.json", "sha256.json"} <= set(names), "文件不完整。")
        d.check(sum(v.file_size for v in z.infolist()) < 40 * 1024**2, "展开体积异常。")
        d.check(
            z.getinfo("report.json").file_size < 300000
            and z.getinfo("sha256.json").file_size < 4000,
            "元数据异常。",
        )
        files = {k: z.read(k) for k in names}
    want = _decode(files.pop("sha256.json"))
    d.check(
        {k: d.digest(b) for k, b in files.items()} == want, "数据内容校验失败，请从原机重新复制。"
    )
    return files


def csvrows(data, cols):
    seq = csv.reader(io.StringIO(data.decode("utf-8-sig")))
    d.check(next(seq, []) == cols, "原始记录表头不同。")
    rows = []
    for row in seq:
        d.check(len(row) == len(cols) and len(rows) < 16000, "原始记录超出格式范围。")
        rows.append(tuple(None if x == "" else int(x) for x in row))
    return rows


def compatible(a, b):
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(compatible(v, b[k]) for k, v in a.items())
        )
    if isinstance(a, list):
        return (
            isinstance(b, list) and len(a) == len(b) and all(compatible(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, float):
        return type(b) in (int, float) and math.isclose(a, b, abs_tol=0.000002, rel_tol=1e-8)
    return type(a) == type(b) and a == b


def tickscheck(raw, seconds):
    d.check(raw and raw[0][0] == 0, "定时首帧缺失。")
    for i, (idx, due, arrival, late, skipped) in enumerate(raw):
        d.check(
            due == raw[0][1] + idx * d.PERIOD and arrival >= due > 0 and late == arrival - due,
            "唤醒时间与期望不一致。",
        )
        d.check(
            skipped == min(late // d.PERIOD, seconds * 100 - idx - 1) and skipped >= 0,
            "跳过时隙数不一致。",
        )
        if i:
            d.check(idx == raw[i - 1][0] + 1 + raw[i - 1][4], "定时时隙有缺口。")
    t = d.timing(raw, seconds)
    d.check(t["covered_slots"] == seconds * 100, "定时探测提前结束。")
    return t


def _source(data, h, allow_fixture):
    source = h["source"]
    synthetic = source == "fixture"
    if synthetic:
        d.check(allow_fixture, "这是合成测试数据，不能当实机数据导入。")
    else:
        info = h["info"]
        expected = "jetson-clock" if h["mode"] == "clock" else "jetson-i2c"
        d.check(
            source == expected
            and isinstance(info, dict)
            and all(isinstance(info.get(k), str) and info[k] for k in ("board", "kernel", "python"))
            and d.jetson(info)
            and not h.get("test_only")
            and "emulat" not in info["board"].lower()
            and all(info[k].lower() != "fixture" for k in ("kernel", "python")),
            "来源、采集模式或板型不符。合成记录不能作为实测。",
        )
    # Never execute the report. Check only the S6.1 origin markers.
    page = data.get("report.html")
    d.check(
        page
        and ("合成自检样例 · 非实机记录".encode() in page) == synthetic
        and data.get("README.txt", b"").startswith(f"Microduck S6 · {source}\n".encode()),
        "缺少原始说明或报告，或来源标签不一致。请使用完整原包。",
    )


def _units(data, raw, mode):
    # S6.1 writes one derived row per raw packet. Missing rows must not go unnoticed.
    d.check("imu_units.csv" in data, "缺少单位换算表，请复查原包。")
    rows = csv.reader(io.StringIO(data["imu_units.csv"].decode("utf-8-sig")), strict=True)
    header = "seq receive_ms ax_g ay_g az_g gx_dps gy_dps gz_dps temp_c".split()
    d.check(next(rows, None) == header, "单位换算表头不符。")
    for i, sample in enumerate(raw):
        t = "%.6f" % ((sample[5] - raw[0][1]) / 1e6)
        expected = [str(i), t, *["%.9f" % v for v in d.signals(sample, mode)]]
        d.check(next(rows, None) == expected, "单位换算表缺样或与原始数据不符。")
    d.check(next(rows, None) is None, "单位换算表多出样本。")


def validation(data, allow_fixture=False):
    h = _decode(data["report.json"])
    d.check(
        isinstance(h, dict) and h.get("version") == d.VERSION,
        "版本不对应。请用同一版的采集和复核程序。",
    )
    d.check(
        h.get("motors_opened") is False
        and all(h.get(k) is None for k in ("servo_bus_ms", "encoder_ms", "frame_ms")),
        "发现采集范围外的声明。",
    )
    if h["failure"] is not None:
        raise d.Stop("这是一份故障记录。请直接查看采集时生成的 HTML，保留原包。")
    _source(data, h, allow_fixture)
    if h["mass_g"] is not None:
        d.check(d.inrange(h["mass_g"], 500, 20000), "整机质量单位或数值异常。")
    idle = csvrows(data["clock_idle.csv"], d.TICKS)
    t = tickscheck(idle, 30)
    d.check(compatible(t, h["idle"]), "定时结果复核不一致。")
    d.check(h["mode"] in ("clock", "direct", "fifo"), "未知采集模式。")
    if h["mode"] == "clock":
        d.check(
            h["imu"] is None and not any(k.startswith("imu_") for k in data),
            "定时文件混有传感器数据。",
        )
        return h, None
    d.check(
        h["source"] in ("fixture", "jetson-i2c") and h["static_confirmed"] is True,
        "缺少手动静止确认。",
    )
    dev = h["device"]
    d.check(dev["before"] == dev["after"] and dev.get("restored") is True, "没有通过恢复检查。")
    d.check(dev["address"] in ("0x68", "0x69") and dev["who_am_i"] == "0x47", "芯片身份不匹配。")
    sec = h["seconds_requested"]
    d.check(isinstance(sec, int) and 35 <= sec <= 60, "采集时长无效。")
    if h["mode"] == "fifo":
        d.check(dev.get("lost_counter_zero") is True, "芯片丢帧检查缺失。")
    ticks = csvrows(data["clock_with_imu.csv"], d.TICKS)
    q = tickscheck(ticks, sec)
    d.check(compatible(q, h["during"]), "同步定时复核不一致。")
    if "fifo_start" in dev or "first_tick_deadline_ns" in dev:
        d.check(
            h["mode"] == "fifo"
            and dev.get("fifo_start") == "immediate"
            and type(dev.get("first_tick_deadline_ns")) is int
            and dev["first_tick_deadline_ns"] == ticks[0][1],
            "立即轮询的首拍与同步定时表不符。请检查是否混用其他轮次。",
        )
    r = csvrows(data["imu_raw.csv"], d.RAW)
    metrics, est = d.analyse(r, h["mode"], sec)
    if h["source"] != "fixture":
        d.check(idle[-1][2] < min(ticks[0][1], r[0][1]), "空闲定时与采集时间重叠。")
    _units(data, r, h["mode"])
    d.check(compatible(metrics, h["imu"]), "静态分析与原始值不符，请保留 ZIP 并核对版本。")
    d.check(est == data.get("imu_estimated.csv"), "重算的静置输入不同。")
    return h, est


def axes(s):
    tokens = s.lower().split(",")
    if len(tokens) != 3 or not all(re.fullmatch("[-+]?[xyz]", k) for k in tokens):
        raise argparse.ArgumentTypeError("按机器人前、左、上三个方向填写传感器轴。")
    i = ["xyz".index(k[-1]) for k in tokens]
    signs = [-1 if k.startswith("-") else 1 for k in tokens]
    swaps = sum(a > b for n, a in enumerate(i) for b in i[n + 1 :])
    if len(set(i)) != 3 or (-1) ** swaps * math.prod(signs) != 1:
        raise argparse.ArgumentTypeError("三根轴必须互相独立并满足右手坐标系。")
    return list(zip(i, signs))


def rotate(v, orientation):
    return [v[i] * k for i, k in orientation]


def model_test(path, root, target, orient, source):
    """Use actual gyro values only. Packet delay remains the original A01 model."""
    # The existing bundled controller measures a joint/IMU packet on a modeled link.
    # Do not feed it a timing measurement that is only from a local FIFO.
    import copy

    d.check(
        (root / "sensor_replay.py").is_file(), "找不到 R15.1。请检查 --model 指定的是完整仿真目录。"
    )
    d.check(
        d.digest((root / "sensor_replay.py").read_bytes()) == MODELPIN,
        "请使用已复核的 R15.1 原目录。",
    )
    d.check(not (target / "physics").exists(), "请选择新的结果目录。")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(root))
    from sensor_replay import trace

    block = trace(path, 0.0)
    from replay import verify, status
    from tables import category, reasons, instructions, read
    import guard151  # noqa: F401 - installs scenario hooks for the external R15.1 project
    import moving15, run, links
    import numpy as np

    verify()
    gyro = np.array([rotate(a[1:], orient) for a in block["rows"]], float)
    d.check(gyro.shape == (2800, 3) and np.all(np.isfinite(gyro)), "未能形成 14 秒的角速度输入。")
    item = copy.deepcopy(instructions("joint151")["A01_stock"])
    opts = item["options"]
    d.check(
        opts["delay"] == 0.02 and not opts.get("changes") and not opts.get("jitter"),
        "对照场景的时序假设变动。",
    )
    opts.update(noise=0.0, bias=0.0)
    moving15.R.integrated.verify_options(opts)
    base = links.Buffered
    result = []
    for name, series in [("clean", gyro * 0), ("imu", gyro)]:

        class Gyroscope(base):
            def __init__(self, cfg, dt, seconds):
                super().__init__(cfg, dt, seconds)
                d.check(
                    dt == 0.0005 and seconds == 14 and self.local and self.scheduled, "场景已改变。"
                )
                self.index = 0

            def gyro(self, raw):
                v = raw + np.deg2rad(series[self.index])
                self.index += 1
                return v

            def stats(self):
                z = super().stats()
                z["s6"] = dict(
                    variant=name,
                    n=self.index,
                    source=source,
                    axes=orient,
                    raw_sha256=block["log_sha256"],
                    gyro_only=True,
                    nominal_ms=20,
                    measured_bus=False,
                    measured_mass_used=False,
                )
                z["imu_bias_dps"] = series.mean(axis=0).tolist()
                return z

        folder = target / "physics" / name
        folder.parent.mkdir(parents=True, exist_ok=True)
        meta = copy.deepcopy(item)
        meta["title"] = "S6 对照 / " + name
        links.Buffered = Gyroscope
        try:
            run.simulate(("original-f00", folder, meta["options"]))
        finally:
            links.Buffered = base
        a = read(folder / "physics.json")["transport_test"]["s6"]
        d.check(a["n"] == 2800 and a["variant"] == name, "仿真读入的样本数异常。")
        g = status(folder, meta, "custom")
        result.append(
            dict(
                scenario=name,
                status=category(g),
                details=reasons(g),
                steps=g["events"],
                dx_mm=g["dx"],
                twist_deg=g["twist"],
                yaw_deg=g["yaw"],
                input=a,
            )
        )
    out = {
        "paired": result,
        "scope": "同一 A01 平地、20 ms 反馈模型，比较零附加角速度误差与静置陀螺数据。没有引入实测总线、加速度误差、实际质量或动态振动。",
    }
    (target / "compare.json").write_text(d.dump(out), encoding="utf8")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="电脑端离线复核 S6 ZIP。仅指定文件时不启动模拟器。")
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--model", type=Path, help="仅使用你已审查过的本地 R15.1 Python 工程目录")
    p.add_argument(
        "--simulate", action="store_true", help="使用当前 Python 的 MuJoCo 执行 R15.1 同条件对照"
    )
    p.add_argument(
        "--axes", type=axes, help="已核对的传感器到机身 XYZ 映射，按前、左、上依次填写传感器轴"
    )
    p.add_argument("--test-fixture", action="store_true", help="仅开发自检，结果始终标为合成")
    cfg = p.parse_args(argv)
    if cfg.simulate and cfg.model is None:
        p.error("--simulate 会执行本地 Python 代码，请用 --model 指定你信任的 R15.1 目录。")
    if cfg.simulate and cfg.axes is None:
        p.error("做仿真前，需用 --axes 明确核对 IMU 到机身的三轴方向。")
    try:
        d.check(__debug__, "不要禁用 Python 断言。")
        files = readzip(cfg.input)
        rep, trace = validation(files, cfg.test_fixture)
        if cfg.test_fixture:
            d.check(rep["source"] == "fixture", "开发自检只接受测试包。")
        if cfg.out:
            folder = cfg.out.resolve()
            folder.mkdir(exist_ok=False, parents=True)
        else:
            folder = Path(tempfile.mkdtemp(prefix="s6_recheck_", dir=Path.cwd()))
        (folder / "review.json").write_text(d.dump(rep), encoding="utf8")
        d.say("校验与复算完成。数据来源", rep["source"], "。输出目录", folder)
        if rep["source"] == "fixture":
            d.say("合成样本，只验证程序。")
        if rep["imu"]:
            q = rep["imu"]
            d.say("样本数", q["samples"], "频率", q["rate_hz"], "Hz")
            for x in q["warnings"] + q["blocked"]:
                d.say("需查看", x)
        if trace is not None:
            launch = folder / "imu_estimated.csv"
            launch.write_bytes(trace)
        if cfg.simulate:
            d.check(trace is not None, "未通过静置或时间检查。保留复核结果，不进行仿真。")
            g = rotate(rep["imu"]["gravity_g"], cfg.axes)
            d.check(
                g[2] > 0.8 and max(abs(g[0]), abs(g[1])) < 0.25,
                "静态重力方向与指定坐标不符。请在机身竖直时复采并核对安装方向。",
            )
            d.say(
                "静置只可检查竖直方向，水平轴须通过实际安装核对。将仅注入角速度，保留模型原有 20 ms 反馈假设。"
            )
            r = model_test(launch, cfg.model.resolve(), folder, cfg.axes, rep["source"])
            for x in r:
                d.say(
                    x["scenario"],
                    x["status"],
                    "落脚",
                    x["steps"],
                    "次",
                    "最大扭转 %.4f°" % x["twist_deg"],
                )
        d.say("没有向机器人发送指令。结果不构成运动许可。")
        return 0
    except (
        d.Stop,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        ImportError,
        OSError,
        zipfile.BadZipFile,
        OverflowError,
        csv.Error,
    ) as exc:
        d.say("无法继续复核。", str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
