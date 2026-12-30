#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Microduck S6. Jetson Orin Nano Super J12 pins 3/5, ICM-42688-P only.
No networking, shell, GPIO, motor, serial or USB servo access. Python 3.8+.
The capture path temporarily configures an idle IMU and restores it on exit.
DS-000347 rev 1.7 sections 6, 12.7, 12.9 and 14. See the accompanying guide.
"""

import argparse
import contextlib
import csv
import ctypes as ct
import datetime
import errno
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import statistics as st
import struct
import sys
import threading
import time
import zipfile

VERSION = "S6.1"
# Windows can run the offline fixture without defining this Linux I2C errno.
# Keep an absent errno distinct from integers and from an OSError with no code.
REMOTE_IO_ERRNO = getattr(errno, "EREMOTEIO", object())
ID, BANK, PWR = 0x75, 0x76, 0x4E
GYR, ACC, FC, FC1, TS, IF0, IF1, SR = 0x4F, 0x50, 0x16, 0x5F, 0x54, 0x4C, 0x4D, 0x4B
COUNT, DATA, LOST, STATUS, DIRECT = 0x2E, 0x30, 0x6C, 0x2D, 0x1D
SAVED = (PWR, FC, FC1, TS, GYR, ACC, IF0, IF1)
ID_OK = 0x47
HERE = Path(__file__).resolve().parent
NSEC = 1000000000
PERIOD = 10000000
LEGACY = "stream seq sample_ms receive_ms gx_dps gy_dps gz_dps quiet".split()


class Stop(Exception):
    """An expected refusal or data error."""


def check(ok, msg):
    if not ok:
        raise Stop(msg)


def say(*s):
    print(*s, flush=True)


def readstr(path):
    try:
        return Path(path).read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        return ""


def dump(v):
    return json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def inrange(x, low, high):
    return isinstance(x, (float, int)) and math.isfinite(x) and low <= x <= high


def mass(string):
    try:
        g = float(string)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("请按克填写秤的读数，只输入数字。")
    if not inrange(g, 500, 20000):
        raise argparse.ArgumentTypeError("按克输入完整机身的秤读数，单位 g。缺少部件时不要填。")
    return g


def system_info():
    model = readstr("/proc/device-tree/model")
    dt = Path("/proc/device-tree/aliases")
    buses = []
    for p in sorted(Path("/sys/class/i2c-dev").glob("i2c-*")):
        if not re.fullmatch("i2c-[0-9]+", p.name):
            continue
        no = int(p.name[4:])
        of = p / "device" / "of_node"
        path = str(of.resolve()) if of.exists() else ""
        alias = readstr(dt / ("i2c" + str(no)))
        name = readstr(p / "name")[:100]
        node = str((p / "device").resolve())
        evidence = " ".join([path, node, name, alias]).lower()
        buses.append(
            dict(
                number=no,
                name=name,
                alias=alias,
                of_node=path,
                is_j12=bool(re.search(r"(?<![a-f0-9])0?c250000(?![a-f0-9])", evidence)),
                has_addr=bool(re.search(r"(?:@|/|\s)0?[0-9a-f]{7,8}(?:\.i2c|$|/|\s)", evidence)),
            )
        )
    return dict(
        board=model,
        arch=platform.machine(),
        kernel=platform.release(),
        python=platform.python_version(),
        system=sys.platform,
        buses=buses,
    )


def jetson(info):
    m = info["board"].lower()
    return (
        info["system"] == "linux"
        and info["arch"] in ("aarch64", "arm64")
        and "jetson" in m
        and "orin" in m
        and ("nano" in m or "p3768" in m)
    )


def choose_bus(info, number=None):
    check(
        jetson(info),
        "没有认出 Orin Nano 开发套件。这份工具只在目标板上操作 I²C。可运行 python3 duck.py --list 查看板名与总线。",
    )
    bs = info["buses"]
    check(bs, "没有 /sys/class/i2c-dev 设备。检查系统 I²C 接口可用性，勿猜总线号。")
    known = [x for x in bs if x["is_j12"]]
    if number is not None:
        matches = [x for x in bs if x["number"] == number]
        check(len(matches) == 1, "没有指定的 I²C 设备。")
        check(not known or matches[0] in known, "所选总线与 J12 的 3、5 号脚映射冲突，未访问。")
        check(
            matches[0]["is_j12"] or not matches[0]["has_addr"],
            "这条总线有其他控制器地址，不能用于这组接线。",
        )
        return number
    if len(known) == 1:
        return known[0]["number"]
    raise Stop(
        "不能唯一确认 3、5 脚的 c250000 控制器。先运行 python3 duck.py --list。只有核实总线号后才使用 --bus。"
    )


def show_info(info):
    say(
        "设备",
        info["board"] or "未读到 Jetson 设备树",
        "·",
        info["arch"],
        "· Python",
        info["python"],
    )
    for b in info["buses"]:
        say(
            "  /dev/i2c-%d" % b["number"],
            b["name"],
            b["alias"],
            ("  ← J12 3/5 候选" if b["is_j12"] else ""),
        )


class Msg(ct.Structure):
    _fields_ = [
        ("addr", ct.c_uint16),
        ("flags", ct.c_uint16),
        ("length", ct.c_uint16),
        ("buf", ct.c_void_p),
    ]


class Rdwr(ct.Structure):
    _fields_ = [("msgs", ct.POINTER(Msg)), ("nmsgs", ct.c_uint32)]


class Adapter:
    """Linux i2c-dev combined reads. No I2C_SLAVE_FORCE or general scanning."""

    def __init__(self, number):
        self.number = number
        self.path = "/dev/i2c-%d" % number
        self.addr = None
        self.fd = None

    def __enter__(self):
        import fcntl

        try:
            self.fd = os.open(self.path, os.O_RDWR | os.O_CLOEXEC)
        except PermissionError:
            raise Stop(
                "没有访问 "
                + self.path
                + " 的权限。先运行 ls -l "
                + self.path
                + " 并查看手册中的「权限不足」。"
            )
        try:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Stop("另一份采集程序正在运行，请先关掉它。")
            self.lib = ct.CDLL(None, use_errno=True)
            self.call = self.lib.ioctl
            self.call.argtypes = [ct.c_int, ct.c_ulong, ct.c_void_p]
            self.call.restype = ct.c_int
        except BaseException:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *exc):
        os.close(self.fd)

    def select(self, a):
        import fcntl

        check(a in (0x68, 0x69), "只允许 ICM-42688 的两个候选地址。")
        link = Path("/sys/bus/i2c/devices") / ("%d-%04x" % (self.number, a)) / "driver"
        check(not link.exists(), "检测到内核驱动已占用 0x%02X。请保留该驱动，勿强制访问。" % a)
        fcntl.ioctl(self.fd, 0x0703, a)
        self.addr = a

    def transfer(self, b, n):
        check(self.addr in (0x68, 0x69) and 0 <= n <= 2080, "没有选择芯片地址或请求长度异常。")
        a = ct.create_string_buffer(b, len(b))
        size = 2 if n else 1
        msgs = (Msg * size)()
        msgs[0] = Msg(self.addr, 0, len(b), ct.addressof(a))
        if n:
            out = ct.create_string_buffer(n)
            msgs[1] = Msg(self.addr, 1, n, ct.addressof(out))
        packet = Rdwr(msgs, size)
        ret = self.call(self.fd, 0x0707, ct.byref(packet))
        if ret < 0:
            code = ct.get_errno()
            raise OSError(code, os.strerror(code))
        if ret != size:
            raise Stop("I²C 只完成了部分事务，已停止。")
        return out.raw if n else b""

    def read(self, r, n=1):
        check(r in (ID, BANK, *SAVED, COUNT, DATA, LOST, STATUS, DIRECT, 0x70), "未授权的读取寄存器")
        return self.transfer(bytes([r]), n)

    def put(self, r, v):
        check(r in (PWR, FC, FC1, GYR, ACC, TS, SR) and (r != SR or v == 2), "写入范围错误。")
        self.transfer(bytes([r, v]), 0)


def reg(dev, r):
    return dev.read(r)[0]


def identify(dev, requested=None):
    found = []
    details = []
    for a in [requested] if requested is not None else [0x68, 0x69]:
        try:
            dev.select(a)
            first = reg(dev, ID)
            if first != ID_OK:
                details.append("0x%02X 身份值为 0x%02X" % (a, first))
                continue
            check(reg(dev, ID) == ID_OK, "两次芯片身份读取不一致，请检查连接。")
            check(reg(dev, BANK) & 7 == 0, "芯片不在寄存器组 0，可能正在使用。未改动。")
            found.append(a)
        except OSError as ex:
            if ex.errno not in (errno.ENXIO, REMOTE_IO_ERRNO, errno.EIO):
                raise
            details.append("0x%02X 无应答或读出错" % a)
    check(
        found,
        "未找到身份值 0x47 的 ICM-42688-P。"
        + "，".join(details)
        + "。确认已关机断电再核对接线、CS、AD0 及模块型号。",
    )
    check(len(found) == 1, "两个地址都有相同芯片。核实接线并显式指定 --addr 0x68 或 --addr 0x69。")
    dev.select(found[0])
    check(reg(dev, ID) == ID_OK, "芯片身份发生变化。")
    return found[0], details


def snapshot(dev):
    check(reg(dev, ID) == ID_OK and reg(dev, BANK) & 7 == 0, "芯片 ID 或寄存器组异常。")
    state = {r: reg(dev, r) for r in SAVED}
    check(
        (state[PWR] & 0xF) == 0 and (state[FC] & 0xC0) == 0,
        "IMU 传感器或 FIFO 已经在运行。请关闭其他读取程序并正常断电重启后再试，程序没有接管设备。",
    )
    check(
        state[IF0] & 0xF0 == 0x30 and not (state[IF1] & 4),
        "只支持默认大端、按字节计数、内部时钟和未启用重复填样的接口。",
    )
    check(reg(dev, 0x70) & 0x7F == 0, "芯片处于自测模式，无法采集。")
    return state


def check_set(dev, r, v):
    dev.put(r, v)
    check(reg(dev, r) == v, "写入寄存器 0x%02X 后回读不一致。" % r)


def count(dev):
    return int.from_bytes(dev.read(COUNT, 2), "big")


def lost(dev):
    return int.from_bytes(dev.read(LOST, 2), "little")


def hexmap(d):
    return {"0x%02X" % r: "0x%02X" % v for r, v in d.items()}


class RealClock:
    now = staticmethod(time.monotonic_ns)
    sleep = staticmethod(time.sleep)


CLOCK = RealClock()


def ensure_identity(dev):
    check(
        reg(dev, ID) == ID_OK and (reg(dev, BANK) & 7) == 0,
        "芯片或寄存器组已变化，为避免碰错寄存器而停止。",
    )


@contextlib.contextmanager
def configured(dev, meta, mode, clock=CLOCK):
    state = snapshot(dev)
    meta["before"] = hexmap(state)
    meta["restored"] = False
    check(count(dev) == 0, "FIFO 中存在旧数据，不能替其他程序清空。请先关闭占用程序并重启。")
    # Keep interface configuration untouched. Only enable an idle IMU.
    work = {GYR: (state[GYR] & 16) | 0x67, ACC: (state[ACC] & 16) | 0x47}
    if mode == "fifo":
        work.update(
            {TS: (state[TS] & 0xE0) | 1, FC1: (state[FC1] & 0x80) | 7, FC: (state[FC] & 0x3F) | 0x80}
        )
    p = (state[PWR] & 0xD0) | 0x0F
    changed = []
    power_started = False
    try:
        if mode == "fifo":
            dev.put(SR, 2)
            clock.sleep(0.003)
        for r, v in work.items():
            changed.append(r)
            check_set(dev, r, v)
        power_started = True
        dev.put(PWR, p)
        clock.sleep(0.070)
        check(reg(dev, PWR) == p, "未能启动 IMU 低噪声模式。")
        meta["during"] = hexmap({**work, PWR: p})
        yield
        ensure_identity(dev)
        check(
            reg(dev, PWR) == p and all(reg(dev, r) == v for r, v in work.items()),
            "采集中寄存器发生变化，结果不能用于标定。",
        )
    finally:
        # The exit path also runs on a read failure, Ctrl+C or normal termination.
        previous = None
        if threading.current_thread() is threading.main_thread() and hasattr(
            signal, "pthread_sigmask"
        ):
            previous = signal.pthread_sigmask(
                signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
            )
        try:
            try:
                if power_started:
                    # Include the case in which the power-on transaction raised after the write.
                    clock.sleep(0.051)
                ensure_identity(dev)
                if power_started:
                    check_set(dev, PWR, state[PWR])
                    clock.sleep(0.010)
                for r in reversed(changed):
                    if reg(dev, r) != state[r]:
                        check_set(dev, r, state[r])
                if mode == "fifo":
                    dev.put(SR, 2)
                    clock.sleep(0.003)
                end = {k: reg(dev, k) for k in state}
                meta["after"] = hexmap(end)
                check(state == end, "部分寄存器未恢复。")
                meta["restored"] = True
            except (OSError, Stop) as ex:
                meta["restore_issue"] = str(ex)
                raise Stop(
                    "无法确认原始 IMU 设置已恢复。请停止采集，先正常关机再断电检查。" + str(ex)
                ) from ex
        finally:
            if previous is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def percentile(v, p):
    a = sorted(v)
    return a[max(0, math.ceil(p * len(a)) - 1)]


def summary(values):
    x = list(values)
    return (
        None
        if not x
        else dict(
            n=len(x),
            minimum=round(min(x), 6),
            median=round(st.median(x), 6),
            p95=round(percentile(x, 0.95), 6),
            p99=round(percentile(x, 0.99), 6),
            maximum=round(max(x), 6),
        )
    )


def tickloop(rows, start, seconds, clock=CLOCK, halt=None, verbose=False):
    # Sleep to absolute deadlines. Skip expired slots without sending catch-up commands.
    slot, slots = 0, seconds * 100
    nextnote = 10
    while slot < slots and not (halt and halt.is_set()):
        due = start + slot * PERIOD
        wake = clock.now()
        while wake < due:
            clock.sleep((due - wake) / NSEC)
            wake = clock.now()
        late = wake - due
        missed = min(late // PERIOD, slots - slot - 1)
        rows.append((slot, due, wake, late, missed))
        slot += 1 + missed
        if verbose and slot >= (nextnote * 100):
            say("  定时探测", nextnote, "/", seconds, "秒")
            nextnote += 10


def timing(rows, seconds):
    if not rows:
        return None
    return dict(
        planned_slots=seconds * 100,
        wakeups=len(rows),
        skipped_slots=sum(r[4] for r in rows),
        covered_slots=rows[-1][0] + 1 + rows[-1][4],
        over_500us=sum(r[3] > 500000 for r in rows),
        over_10ms=sum(r[3] >= PERIOD for r in rows),
        lateness_us=summary(r[3] * 0.001 for r in rows),
        interval_ms=summary((b[2] - a[2]) / 1e6 for a, b in zip(rows, rows[1:])),
        meaning="单调时钟下 Python 定时唤醒。没有执行控制器或访问舵机总线。",
    )


def warm(dev, mode, clock):
    # Discard startup data, including possible short packets while the gyro starts.
    start = clock.now()
    total = 0
    while clock.now() - start < 3 * NSEC:
        prev = clock.now()
        if mode == "fifo":
            n = count(dev)
            check(n <= 2048, "FIFO 预热计数异常。")
            if n:
                dev.read(DATA, n)
                total += n
        elif reg(dev, STATUS) & 8:
            dev.read(DIRECT, 14)
            total += 14
        clock.sleep(0.004)
    check(total > 1000, "没有持续出现新数据。核对 IMU，若 FIFO 不可用可尝试 --direct 诊断。")
    if mode == "fifo":
        check(lost(dev) == 0, "预热期间芯片报告丢包，停止并保留诊断结果。")
    return total, prev


# A sample stores the actual Linux timestamps for the FIFO-count query and transfer.
# lo is the start of the previous count query. At that query all previously reported
# packets were drained, so new FIFO visibility is bracketed by [lo, count_done].
# This says nothing about the unknown internal filtering/ADC delay.
RAW = "seq prev_query_ns count_start_ns count_done_ns read_start_ns read_done_ns batch_n batch_index header tick16 temp_raw ax_raw ay_raw az_raw gx_raw gy_raw gz_raw".split()
TICKS = "slot deadline_ns wake_ns late_ns skipped_after".split()


def decode_packet(packet):
    h, ax, ay, az, gx, gy, gz, t, stamp = struct.unpack(">BhhhhhhbH", packet)
    check(h & 0xFC == 0x68, "FIFO 包头 0x%02X 与 16 字节双通道时间戳格式不符。" % h)
    return h, stamp, t, ax, ay, az, gx, gy, gz


def decode_direct(payload):
    t, ax, ay, az, gx, gy, gz = struct.unpack(">hhhhhhh", payload)
    return None, None, t, ax, ay, az, gx, gy, gz


def sample(dev, mode, rows, seconds, start, clock=CLOCK, verbose=True, prior=None):
    prev = start if prior is None else prior
    heartbeat = start
    next_note = start + 5 * NSEC
    while clock.now() < start + seconds * NSEC:
        a = clock.now()
        if mode == "fifo":
            n = count(dev)
        else:
            n = 14 if reg(dev, STATUS) & 8 else 0
        b = clock.now()
        if n:
            check(
                n <= 2048 and (mode == "direct" or n % 16 == 0),
                "FIFO 字节数异常 %d，未拼接或补齐数据。" % n,
            )
            c = clock.now()
            buf = dev.read(DATA if mode == "fifo" else DIRECT, n)
            d = clock.now()
            check(len(buf) == n, "传输长度异常。")
            k = n // 16 if mode == "fifo" else 1
            for j in range(k):
                packet = (
                    decode_packet(buf[j * 16 : (j + 1) * 16])
                    if mode == "fifo"
                    else decode_direct(buf)
                )
                rows.append((len(rows), prev, a, b, c, d, k, j, *packet))
            heartbeat = d
        if b - heartbeat > 1 * NSEC:
            raise Stop("超过 1 秒没有新数据。请确认电源、芯片和接线。")
        prev = a
        if verbose and b >= next_note:
            say("  静置中 %2d / %d 秒，已读 %d 组" % (round((b - start) / NSEC), seconds, len(rows)))
            next_note += 5 * NSEC
        clock.sleep(0.001)
    if mode == "fifo":
        check(lost(dev) == 0, "芯片记录到 FIFO 丢包，不能生成复测输入。")


def collect(dev, cfg, rows, ticks, meta, clock=CLOCK, live=True):
    with configured(dev, meta, cfg.mode, clock):
        if live:
            say("IMU 已启动，丢弃最初 3 秒的数据。请保持桌面和机身静止。")
        meta["discarded_bytes"], prior = warm(dev, cfg.mode, clock)
        # Do not leave the FIFO undrained while waiting for the first 100 Hz wake.
        # Both modes retain every packet after the final warm-up read.
        immediate = cfg.mode == "fifo" and getattr(cfg, "immediate_fifo", False)
        sample_start = clock.now()
        start = sample_start + 5000000
        if immediate:
            meta.update(fifo_start="immediate", first_tick_deadline_ns=start)
        done = threading.Event()
        errors = []

        def tick():
            try:
                tickloop(ticks, start, cfg.seconds, clock, done)
            except Exception as error:
                errors.append(error)

        task = threading.Thread(target=tick, daemon=True)
        if live:
            task.start()
        try:
            if not immediate:
                clock.sleep(max(0, start - clock.now()) / NSEC)
            sample(
                dev, cfg.mode, rows, cfg.seconds, sample_start if immediate else start,
                clock, live, prior,
            )
            if live:
                task.join(1.0)
                check(not task.is_alive() and not errors, "并行定时检测未完成。")
        finally:
            done.set()
            if live:
                task.join(1.0)
        if cfg.mode == "fifo":
            meta["lost_counter_zero"] = True


def to_csv(columns, rows, bom=False):
    f = io.StringIO(newline="")
    w = csv.writer(f, lineterminator="\n")
    w.writerow(columns)
    w.writerows(rows)
    return f.getvalue().encode("utf-8-sig" if bom else "utf-8")


def signals(r, mode):
    return (
        tuple(v / 8192.0 for v in r[11:14])
        + tuple(v * 250.0 / 32768 for v in r[14:17])
        + (25 + r[10] / (2.07 if mode == "fifo" else 132.48),)
    )


def sequence_checks(rows, mode):
    previous = None
    last = None
    for i, r in enumerate(rows):
        check(len(r) == len(RAW) and r[0] == i, "原始样本序号异常。")
        check(
            0 <= r[1] <= r[2] <= r[3] <= r[4] <= r[5] and 1 <= r[6] <= 128 and 0 <= r[7] < r[6],
            "时钟顺序或批次编号异常。",
        )
        if r[7]:
            check(previous and previous[1:7] == r[1:7] and previous[7] + 1 == r[7], "批次断裂。")
        elif previous:
            check(
                previous[7] + 1 == previous[6] and r[1] >= previous[2] and r[2] >= previous[5],
                "接收时间或批次先后关系异常。",
            )
        if mode == "fifo":
            check(
                0 <= r[8] < 256 and (r[8] & 0xFC) == 0x68 and 0 <= r[9] < 65536,
                "FIFO 头或芯片时钟异常。",
            )
            check(not i or r[8] & 3 == 0, "采集中出现传感器输出频率切换。")
            check(-128 <= r[10] <= 127, "FIFO 温度原始值异常。")
        else:
            check(r[8] is None and r[9] is None and r[6] == 1, "直读格式异常。")
        check(all(-32768 <= x <= 32767 for x in r[10:]), "传感器原始值越界。")
        previous = r
        last = r
    check(last and last[7] + 1 == last[6], "最后一批数据不完整。")


def alignment(rows):
    # DS-000347 12.7. With internal clock and TMST_RES=0, scale intervals by 32/30.
    # The hardware clock wraps every 65536 ticks. Never fabricate an absent sample.
    t = [0.0]
    for x, y in zip(rows, rows[1:]):
        us = ((y[9] - x[9]) & 65535) * 32.0 / 30.0
        check(
            4250.0 <= us <= 5750.0,
            "芯片时钟间隔不连续，第 %d 个样本前约 %.3f ms。未补帧。" % (y[0] + 1, us / 1000),
        )
        t.append(t[-1] + us * 0.001)
    zero = rows[0][1]
    # Two host-clock observations bracket when a packet became visible in the FIFO.
    # Use only rolling hardware ticks for spacing. Estimate offset and drift from
    # overlapping observation intervals. This is not an ADC timestamp or bus RTT.
    lo = [(r[1] - zero) * 1.0e-6 for r in rows]
    hi = [(r[3] - zero) * 1.0e-6 for r in rows]
    head = [(lo[i] + hi[i]) / 2 - t[i] for i in range(len(t))]
    anchors = []
    for a in range(0, len(t), 200):
        b = min(a + 200, len(t))
        selected = [head[j] for j in range(a, b) if rows[j][6] == 1 and hi[j] - lo[j] < 4.0]
        if len(selected) >= 25:
            anchors.append(((t[a] + t[b - 1]) / 2, st.median(selected)))
    check(len(anchors) >= 3, "单包时钟锚点太少，无法对齐芯片时间。")
    k = 0
    est = []
    nclip = 0
    for i, u in enumerate(t):
        while k + 2 < len(anchors) and anchors[k + 1][0] < u:
            k += 1
        x0, a = anchors[k]
        x1, b = anchors[k + 1]
        candidate = u + a + (b - a) * (u - x0) / (x1 - x0)
        if not lo[i] <= candidate <= hi[i]:
            nclip += 1
        est.append(min(hi[i], max(lo[i], candidate)))
    periods = [b - a for a, b in zip(est, est[1:])]
    check(min(periods) > 0, "芯片时间与主机计时不一致。")
    arrival = [(r[5] - zero) * 1.0e-6 for r in rows]
    age = [a - b for a, b in zip(arrival, est)]
    check(min(age) >= -1e-7 and max(age) <= 250.0, "估计 FIFO 时间差超出分析范围。")
    return (
        est,
        arrival,
        dict(
            method="FIFO availability bracket, on-chip deltas x32/30, host drift from 1 s blocks. Estimated, not ADC acquisition latency.",
            anchors=len(anchors),
            clipped=nclip,
            origin_monotonic_ns=zero,
            visibility_uncertainty_ms=summary(b - a for a, b in zip(lo, hi)),
            estimated_gap_ms=summary(periods),
            chip_period_ms=summary(b - a for a, b in zip(t, t[1:])),
            estimated_buffer_age_ms=summary(age),
            age_low_ms=summary(a - b for a, b in zip(arrival, hi)),
            age_high_ms=summary(a - b for a, b in zip(arrival, lo)),
        ),
    )


def stats_axis(v):
    n = max(1, len(v) // 4)
    return dict(
        mean=round(st.fmean(v), 7),
        std=round(st.stdev(v), 7),
        drift=round(st.fmean(v[-n:]) - st.fmean(v[:n]), 7),
        peak_abs=round(max(map(abs, v)), 7),
    )


def analyse(rows, mode, seconds):
    sequence_checks(rows, mode)
    check(len(rows) >= 50, "有效数据太少。")
    faults = []
    hints = []
    n = len(rows)
    batch = [r for r in rows if not r[7]]
    if any(v == -32768 for r in rows for v in r[11:17]):
        faults.append("出现无效的加速度或角速度样本。")
    if any(r[10] == (-128 if mode == "fifo" else -32768) for r in rows):
        hints.append("温度通道出现无效值，请忽略相关温度。")
    physical = [signals(r, mode) for r in rows]
    acc, gyro = {}, {}
    for k, axis in enumerate("xyz"):
        acc[axis] = stats_axis([r[k] for r in physical])
        q = gyro[axis] = stats_axis([r[k + 3] for r in physical])
        if abs(q["mean"]) > 0.15:
            hints.append(axis.upper() + " 轴静止均值超出旧模型的 ±0.15 °/s 偏置范围。")
        if q["std"] > 0.165:
            hints.append(axis.upper() + " 轴标准差超过原平地模型的 0.165 °/s。")
        if abs(q["drift"]) > 0.08:
            hints.append(axis.upper() + " 轴前后均值变化较大。预热后再采一份对照。")
    if (
        any(abs(a["mean"]) > 2 or a["std"] > 1 or a["peak_abs"] > 12 for a in gyro.values())
        or max(a["std"] for a in acc.values()) > 0.045
    ):
        faults.append("存在明显运动或振动，未认定为静置段。")
    if len(set(r[11:17] for r in rows)) <= 2 or any(
        len(set(r[k] for r in rows)) < 2 for k in range(11, 17)
    ):
        faults.append("至少一条轴的数据不变化，需排除卡死或无效输出。")
    norm = [math.sqrt(sum(x * x for x in r[:3])) for r in physical]
    gravity = [st.median(a[i] for a in physical) for i in (0, 1, 2)]
    worst = max(math.dist(gravity, r[:3]) for r in physical)
    if not 0.83 <= st.median(norm) <= 1.17 or worst > 0.24:
        faults.append("加速度不接近静止重力或板子发生位移。")
    elapsed = (rows[-1][5] - rows[0][5]) / NSEC
    check(elapsed > 0, "接收时钟没有推进。")
    rate = (n - 1) / elapsed
    if (
        n < 6001
        or elapsed < 30
        or not 195 <= rate <= 205
        or not 0.96 * seconds < elapsed < 1.04 * seconds
    ):
        faults.append("实际持续时间、数据量或频率偏离本轮 200 Hz 目标。")
    result = dict(
        samples=n,
        seconds_by_rx=round(elapsed, 6),
        rate_hz=round(rate, 5),
        mode=mode,
        accel_g=acc,
        gyro_dps=gyro,
        norm_g=summary(norm),
        temperature_c=summary(v[6] for v in physical),
        gravity_g=gravity,
        max_deviation_g=round(worst, 5),
        payload_transactions=len(batch),
        largest_batch=max(r[6] for r in rows),
        read_call_ms=summary((r[5] - r[4]) / 1e6 for r in batch),
        payload_query_ms=summary((r[3] - r[2]) / 1e6 for r in batch),
        warnings=hints,
        blocked=faults,
        estimated_trace_ready=False,
    )
    if mode == "direct":
        hints.append("直读模式仅供诊断，无法证明逐帧连续，不生成仿真输入。")
        return result, None
    try:
        est, arrival, sync = alignment(rows)
        result["fifo_clock"] = sync
    except Stop as error:
        faults.append(str(error))
        return result, None
    if sync["visibility_uncertainty_ms"]["p99"] > 5:
        hints.append("FIFO 可见时刻的范围较宽，接收时间的估计误差可能较大。")
    # Same first 6001-sample clock requirements as the R15.1 trace reader.
    if not faults:
        if (
            any(abs((a - b) - 5.0) > 0.74999 for a, b in zip(est[1:6001], est[:6000]))
            or abs(est[6000] - est[0] - 30000) > 99.999
        ):
            hints.append("前 6001 个样本超出 R15.1 时钟容差。保留原始数据，不改写时间凑频率。")
        else:
            result["estimated_trace_ready"] = True
            # zero is the first monotonic query bracket, not the CPU wall clock.
            content = to_csv(
                LEGACY,
                (
                    ["imu", i, "%.6f" % a, "%.6f" % b, *["%.9f" % x for x in v[3:6]], 1]
                    for i, (a, b, v) in enumerate(zip(est, arrival, physical))
                ),
            )
            return result, content
    return result, None


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f0f4f4;color:#10353c;font:16px/1.65 'Noto Sans CJK SC','Microsoft YaHei',sans-serif}
main{max-width:1040px;margin:auto;padding:24px}header{padding:30px 34px;color:white;background:#0d313a;border-radius:17px}
h1,h2,h3,p{margin:0 0 12px}h1{font-size:clamp(25px,4vw,37px);line-height:1.35;margin-top:12px}h2{font-size:22px}
header b,.tag{letter-spacing:.1em;font-size:13px;color:#f9cf74}header p{color:#d7e4e6;margin:0}
section,.box{padding:23px;background:white;border:1px solid #d6e2e1;border-radius:15px;margin:16px 0}
.box{margin:0;min-width:0}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px}
.box strong{font-size:26px;display:block;color:#007567}.hint{border-left:4px solid #cf8615;background:#fff6e7;color:#8b480f;padding:12px 16px;overflow-wrap:anywhere;margin:10px 0}
.bad{background:#ffeded;color:#8f2927;border-color:#cf5351}.ok{background:#edf8f3;color:#006553;border-color:#1d987d}small{color:#49626a;font-size:14px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:10px;border-bottom:1px solid #e6ecec;white-space:nowrap}th{background:#eef4f4;font-size:14px}
th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}svg{width:100%;display:block;margin:6px 0;background:#fafcfc}
.line{display:flex;justify-content:space-between;font-size:13px}code{background:#e5efee;color:#124a4f;padding:3px 6px;overflow-wrap:anywhere}
@media(max-width:630px){main{padding:12px}header,section,.box{padding:15px}.grid{grid-template-columns:1fr}.box strong{font-size:23px}td,th{padding:6px}body{font-size:15px}}
@media print{body{background:white}header{color:#143039;border:2px solid #12333a}header b,header p{color:inherit}main{padding:0}section,.box{break-inside:avoid}*{print-color-adjust:exact}}
"""


def esc(s):
    return html.escape(str(s))


def chart(values, color):
    if not values:
        return ""
    low = min(values)
    high = max(values)
    step = max(1, math.ceil(len(values) / 620))

    def plot_y(value):
        return 80 - 70 * (value - low) / max(1e-8, high - low)

    path = []
    for j in range(0, len(values), step):
        y = values[j : j + step]
        x = j / len(values) * 900
        path.append("M%.1f %.1fV%.1f" % (x, plot_y(max(y)), plot_y(min(y)) + 0.7))
    return (
        '<svg viewBox="0 0 900 90" role="img" aria-label="分段极值"><path stroke="%s" stroke-width="1.5" fill="none" d="%s"/></svg>'
        % (color, "".join(path))
    )


def hint(s, level=""):
    return '<div class="hint ' + level + '">' + esc(s) + "</div>"


def table(c, rr):
    return (
        "<div class=scroll><table><tr>"
        + "".join("<th>" + esc(x) + "</th>" for x in c)
        + "</tr>"
        + "".join("<tr>" + "".join("<td>" + esc(x) + "</td>" for x in r) + "</tr>" for r in rr)
        + "</table></div>"
    )


def cards(items):
    return (
        '<div class="grid">'
        + "".join(
            "<div class=box>"
            + esc(a)
            + "<strong>"
            + esc(b)
            + "</strong><small>"
            + esc(c)
            + "</small></div>"
            for a, b, c in items
        )
        + "</div>"
    )


def render(rep, raw, ticks):
    result = rep.get("imu") or {}
    fail = rep.get("failure")
    ok = result.get("estimated_trace_ready") and not fail
    title = (
        "本次没有完成"
        if fail
        else (
            "定时探测已完成"
            if rep["mode"] == "clock"
            else ("已记录静置数据" if ok else "数据已保存，请复核")
        )
    )
    if rep["source"] == "fixture":
        title = "合成自检样例 · 非实机记录"
    subtitle = rep["info"]["board"] or rep["info"]["arch"]
    parts = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Microduck · 采集报告</title><style>'
        + STYLE
        + "</style><main><header><b>MICRODUCK　/　"
        + VERSION
        + "　设备采集</b><h1>"
        + esc(title)
        + "</h1><p>"
        + esc(subtitle)
        + "　·　"
        + esc(rep["started"])
        + "</p></header>"
    ]
    if fail:
        parts.append(hint(fail, "bad"))
    if rep["device"].get("restored") is not None:
        parts.append(
            hint(
                "已核对 IMU 配置恢复。"
                if rep["device"]["restored"]
                else "无法确认配置已恢复，检查前不要重复操作。",
                "ok" if rep["device"]["restored"] else "bad",
            )
        )
    if result:
        q = result
        parts.append(
            cards(
                [
                    ("原始样本", str(q["samples"]), "已保留芯片原始读数"),
                    ("平均到达频率", "%.3f Hz" % q["rate_hz"], "按主机首末接收时间计算"),
                    ("静置记录时长", "%.2f s" % q["seconds_by_rx"], "预热段未计入"),
                ]
            )
        )
        parts.append("<section><h2>IMU　·　角速度与重力</h2>")
        parts.append(
            "<p>读数使用传感器自身 XYZ 坐标。漂移取最后四分之一均值减去最初四分之一均值。角速度单位为 °/s，加速度单位为 g。</p>"
        )
        parts.append(
            table(
                ["轴", "角速度均值", "标准差", "前后漂移", "绝对峰值", "加速度均值"],
                [
                    [
                        axis.upper(),
                        *[
                            "%.5f" % q["gyro_dps"][axis][k]
                            for k in ("mean", "std", "drift", "peak_abs")
                        ],
                        "%.5f" % q["accel_g"][axis]["mean"],
                    ]
                    for axis in "xyz"
                ],
            )
        )
        parts.append(
            "<p>加速度模长中位数 %.4f g。芯片温度中位数 %.2f °C。</p>"
            % (q["norm_g"]["median"], q["temperature_c"]["median"])
        )
        for line in q["blocked"]:
            parts.append(hint(line, "bad"))
        for line in q["warnings"]:
            parts.append(hint(line))
        v = [signals(r, q["mode"]) for r in raw]
        for k, col in enumerate(["#007c71", "#2b69b3", "#bf6813"]):
            z = [i[3 + k] for i in v]
            parts.append(
                "<div class=line><b>%s 轴</b><span>%.4f 至 %.4f °/s</span></div>"
                % ("XYZ"[k], min(z), max(z))
                + chart(z, col)
            )
        parts.append(
            "<small>横轴按采样顺序排列，竖线保留每段最小值和最大值。各轴独立缩放。</small></section>"
        )
    clockrows = []
    for name, k in [("单测定时", "idle"), ("同步采集 IMU", "during")]:
        t = rep.get(k)
        if t:
            p = t["lateness_us"]
            clockrows.append(
                [
                    name,
                    t["wakeups"],
                    t["skipped_slots"],
                    p["median"],
                    p["p99"],
                    p["maximum"],
                    t["over_500us"],
                ]
            )
    if clockrows:
        parts.append(
            "<section><h2>本机　·　100 Hz 定时</h2><p>目标间隔 10 ms。表中延后时间单位为 µs。仅反映本机唤醒，真实控制代码执行时间和舵机串口延迟另测。</p>"
        )
        parts.append(
            table(
                ["阶段", "实际唤醒", "跳过时隙", "中位", "P99", "最长", "超过 500 µs 次数"],
                clockrows,
            )
        )
        if any(r[2] for r in clockrows):
            parts.append(hint("已发生跳过时隙。保留当前记录，关闭无关程序后再做一组对照。"))
        else:
            parts.append("<p>这次定时记录没有跳过时隙。加上视觉推理等负载以后仍需复查。</p>")
        parts.append("</section>")
    if result:
        parts.append(
            "<section><h2>I²C　·　主机观测时间</h2><p>读取整批数据的系统调用 P99 为 %.3f ms，每批最多 %d 个样本。此值包含主机调度开销。</p>"
            % (q["read_call_ms"]["p99"], q["largest_batch"])
        )
        m = q.get("fifo_clock")
        if m:
            parts.append(
                table(
                    ["时间项 / ms", "中位", "P99", "最大值"],
                    [
                        [a, *["%.4f" % m[b][k] for k in ("median", "p99", "maximum")]]
                        for a, b in [
                            ("芯片采样间隔", "chip_period_ms"),
                            ("FIFO 可见至收包 · 估计", "estimated_buffer_age_ms"),
                            ("可见时刻的区间宽度", "visibility_uncertainty_ms"),
                        ]
                    ],
                )
            )
            parts.append(
                "<p>用芯片时间戳和相邻两次 FIFO 查询估计数据进入缓冲区的时间。观测中没有传感器内部滤波延迟，无法据此得到精确端到端延迟。</p>"
            )
        parts.append("</section>")
    g = rep.get("mass_g")
    parts.append(
        "<section><h2>还有哪些没测</h2><p>含电池总质量　"
        + ("未填写" if g is None else esc(g) + " g，人手录入的秤读数")
        + "<br>舵机反馈、控制队列与串口事务　未测<br>整机重心、动态振动、脚垫抓地力　未测</p>"
    )
    if ok:
        parts.append(
            hint(
                "静置段格式适合 R15.1 的估计时序回放。请保留原始 ZIP，完成传感器坐标核对后再在电脑上分析。",
                "ok",
            )
        )
    parts.append(
        "<p>请把同名 ZIP 发回电脑。本程序没有发送运动指令，采集结果不能作为真机行走许可。</p></section></main></html>"
    )
    return "".join(parts).encode("utf8")


def write_result(folder, rep, raw, idle, ticks, trace):
    folder.mkdir(parents=True, exist_ok=True)
    mark = (
        "DEMO"
        if rep["source"] == "fixture"
        else ("ERROR" if rep.get("failure") else rep["mode"].upper())
    )
    stem = "S6_" + mark + "_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = folder / (stem + ".zip")
    web = folder / (stem + ".html")
    data = {"report.json": dump(rep).encode("utf8"), "report.html": render(rep, raw, ticks)}
    if raw:
        data["imu_raw.csv"] = to_csv(RAW, raw)
        data["imu_units.csv"] = to_csv(
            "seq receive_ms ax_g ay_g az_g gx_dps gy_dps gz_dps temp_c".split(),
            (
                [
                    i,
                    "%.6f" % ((r[5] - raw[0][1]) / 1e6),
                    *["%.9f" % v for v in signals(r, rep["mode"])],
                ]
                for i, r in enumerate(raw)
            ),
        )
    if idle:
        data["clock_idle.csv"] = to_csv(TICKS, idle)
    if ticks:
        data["clock_with_imu.csv"] = to_csv(TICKS, ticks)
    if trace is not None and not rep.get("failure") and rep["imu"]["estimated_trace_ready"]:
        data["imu_estimated.csv"] = trace
    data["README.txt"] = (
        "Microduck S6 · " + rep["source"] + "\n先打开 report.html。详见 report.json。\n"
        "imu_raw.csv 是整数原始读数，时间使用本机单调时钟纳秒。tick16 为芯片的循环时间戳。\n"
        "imu_units.csv 单位为 g、°/s、℃。只记录主机接收时间，起点是首批数据上一轮计数查询。\n"
        "imu_estimated.csv 仅在静置和时序初筛通过时提供。sample_ms 估计的是数据进入 FIFO 的时刻。"
        "与 receive_ms 共用同一起点。接收时间直接读自主机单调时钟。\n"
        "数据以 IMU 轴为准。未测 ADC 延迟、控制队列、舵机串口与编码器。没有补齐缺帧。"
        "定时 CSV 单位 ns。报告中空白或 null 表示未测。禁止直接当作舵机指令。\n"
    ).encode("utf8")
    data["sha256.json"] = dump({k: digest(v) for k, v in data.items()}).encode("utf8")
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for name, b in data.items():
            z.writestr(name, b)
    with zipfile.ZipFile(out) as z:
        check(
            z.testzip() is None and all(z.read(k) == b for k, b in data.items()),
            "保存的 ZIP 校验不一致。",
        )
    with web.open("xb") as f:
        f.write(data["report.html"])
    return out, web


def error_text(e):
    if isinstance(e, KeyboardInterrupt):
        return "用户中止了本次采集。"
    if isinstance(e, OSError):
        return ("系统错误 %s，%s。" % (e.errno, e.strerror)) + {
            errno.ENXIO: "没有设备应答，请断电检查地址和接线。",
            REMOTE_IO_ERRNO: "I²C 传输未完成，请断电检查接线。",
            errno.EBUSY: "驱动正在使用，不能强制打开设备。",
            errno.ETIMEDOUT: "I²C 事务超时，请先检查总线和接线。",
            errno.ENOENT: "设备节点或目录不存在。",
            errno.EACCES: "请检查设备或目录的访问权限。",
        }.get(e.errno, "")
    return str(e) or type(e).__name__


def options(argv=None):
    p = argparse.ArgumentParser(description="Microduck · Jetson 本机 IMU 静置采集。直接运行即可。")
    x = p.add_mutually_exclusive_group()
    x.add_argument("--list", action="store_true", help="只列本机板型和总线，不访问芯片")
    x.add_argument("--probe", action="store_true", help="只读候选地址的设备身份和状态，不配置传感器")
    x.add_argument(
        "--clock-only", action="store_true", help="仅测本机 100 Hz 定时 30 秒，不访问 I²C"
    )
    p.add_argument("--bus", type=int, help="仅在独立确认 3/5 脚的映射后指定")
    p.add_argument(
        "--addr", type=lambda x: int(x, 0), choices=[104, 105], help="指定已核实的 0x68 或 0x69"
    )
    p.add_argument("--seconds", type=int, default=45, help="采集 35 到 60 秒，默认 45 秒")
    p.add_argument(
        "--direct", action="store_true", help="仅诊断，改用状态寄存器直读，不生成仿真输入"
    )
    p.add_argument(
        "--immediate-fifo", action="store_true",
        help="预热后立即开始轮询 FIFO，定时线程仍在 5 ms 后首次唤醒",
    )
    p.add_argument("--mass-g", type=mass, help="手填含电池整机实测质量，单位克，未称重则省略")
    p.add_argument("--out", type=Path, default=Path.cwd(), help="输出目录，默认为当前文件夹")
    p.add_argument(
        "--static", action="store_true", help="明确确认静置、接线、独占和临时配置后免按回车"
    )
    cfg = p.parse_args(argv)
    if cfg.immediate_fifo and (cfg.list or cfg.probe or cfg.direct or cfg.clock_only):
        p.error("--immediate-fifo 只用于静置 FIFO 采集。")
    if not 35 <= cfg.seconds <= 60:
        p.error("请设置为 35 至 60 秒。")
    cfg.mode = (
        "clock"
        if cfg.clock_only
        else ("probe" if cfg.probe else ("direct" if cfg.direct else "fifo"))
    )
    return cfg


def new_report(info, cfg, source):
    return dict(
        version=VERSION,
        started=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        source=source,
        mode=cfg.mode,
        info=info,
        seconds_requested=(cfg.seconds if cfg.mode in ("fifo", "direct") else None),
        mass_g=cfg.mass_g,
        device={},
        static_confirmed=False,
        idle=None,
        during=None,
        imu=None,
        servo_bus_ms=None,
        encoder_ms=None,
        frame_ms=None,
        motors_opened=False,
        failure=None,
    )


def main(argv=None):
    cfg = options(argv)
    info = system_info()
    say("MICRODUCK  /  " + VERSION + "　·　只做采集，不驱动舵机")
    if cfg.list:
        show_info(info)
        return 0
    say("当前设备", info["board"] or info["arch"])
    rep = new_report(
        info,
        cfg,
        ("jetson-clock" if jetson(info) else "other-clock") if cfg.clock_only else "jetson-i2c",
    )
    raw, idle, ticks = [], [], []
    trace = None
    out = cfg.out.expanduser().resolve()
    try:
        out.mkdir(parents=True, exist_ok=True)
        import tempfile

        with tempfile.TemporaryFile(dir=out) as f:
            f.write(b"OK")
            f.flush()
    except OSError as e:
        say("当前目录不能写入，请先把 duck.py 复制到自己的文件夹或加 --out ~", error_text(e))
        return 2

    def cancel(signum, frame):
        raise KeyboardInterrupt

    if sys.platform == "linux":
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, cancel)
    try:
        if cfg.clock_only:
            say("仅测本机 100 Hz 定时，30 秒。")
            if not jetson(info):
                say("目前不是目标 Orin Nano，结果仅供本机流程检查。")
            tickloop(idle, time.monotonic_ns() + PERIOD, 30, verbose=True)
        else:
            bus = choose_bus(info, cfg.bus)
            meta = rep["device"]
            meta.update(bus=bus, pins="J12 3 SDA, 5 SCL")
            say("本次只访问 /dev/i2c-%d 的 IMU 候选地址。" % bus)
            with Adapter(bus) as dev:
                addr, other = identify(dev, cfg.addr)
                meta.update(address=hex(addr), who_am_i="0x47", other_addresses=other)
                say("芯片身份匹配　设备地址 0x%02X　WHO_AM_I 0x47" % addr)
                state = snapshot(dev)
                if cfg.probe:
                    say("只读检查完成，未改配置。IMU 处于空闲状态。")
                    return 0
                say("确认 IMU 和机身已静置，舵机电源断开，已关闭其他 IMU 程序。")
                say(
                    "将先测 30 秒定时，再临时配置 IMU 为 200 Hz，丢弃 3 秒预热数据并记录 %d 秒。"
                    % cfg.seconds
                )
                say("结束会尝试恢复并核对设置。不需要接舵机板或电池。")
                if not cfg.static:
                    try:
                        choice = input("已确认请按回车开始，输入 q 回车退出。 ").strip().lower()
                    except EOFError:
                        raise Stop("请在 Jetson 终端中运行并确认。")
                    if choice:
                        say("已取消。未改芯片配置。")
                        return 0
                rep["static_confirmed"] = True
                say("1 / 2　单独测定时。请不要移动机身。")
                tickloop(idle, time.monotonic_ns() + PERIOD, 30, verbose=True)
                check(snapshot(dev) == state, "等待期间传感器状态已改变，取消配置。")
                say("2 / 2　同步记录 IMU 与定时。")
                collect(dev, cfg, raw, ticks, meta)
                say("寄存器恢复核对已完成，正在检查数据。")
                rep["imu"], trace = analyse(raw, cfg.mode, cfg.seconds)
    except (Stop, KeyboardInterrupt, OSError, ValueError, struct.error, RuntimeError) as e:
        rep["failure"] = error_text(e)
        say("未完成。", rep["failure"])
    rep["idle"] = timing(idle, 30)
    rep["during"] = timing(ticks, cfg.seconds)
    if rep["idle"]:
        say(
            "本机定时 P99 延后",
            rep["idle"]["lateness_us"]["p99"],
            "µs，跳过",
            rep["idle"]["skipped_slots"],
            "个时隙。",
        )
    if rep["imu"]:
        u = rep["imu"]
        say("收到", u["samples"], "组，平均", u["rate_hz"], "Hz。")
        for key in ("blocked", "warnings"):
            for s in u[key]:
                say("需要查看", s)
        if u["estimated_trace_ready"]:
            say("已附带估计时间的静置 CSV。真实控制和舵机通信仍未测。")
        else:
            say("本次只保存原始记录与诊断，未生成仿真输入。")
    try:
        archive, web = write_result(out, rep, raw, idle, ticks, trace)
    except (OSError, ValueError, Stop, zipfile.BadZipFile) as e:
        say("保存结果时出错。", error_text(e))
        return 2
    say("直接打开报告", web)
    say("请带回电脑的一个文件", archive)
    return 2 if rep["failure"] or (rep["imu"] and rep["imu"]["blocked"]) else 0


if __name__ == "__main__":
    sys.exit(main())
