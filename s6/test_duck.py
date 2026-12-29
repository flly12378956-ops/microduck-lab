"""S6 virtual-device tests. No physical adapters or bus traffic."""

from pathlib import Path
import argparse
import ctypes as ct
import errno
import json
import random
import struct
import tempfile
import unittest
import zipfile
import duck as d


def board(n=7):
    return dict(
        board="NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super (emulated)",
        system="linux",
        arch="aarch64",
        python="fixture",
        kernel="fixture",
        buses=[
            dict(name="tegra", number=n, is_j12=True, has_addr=True, alias="i2c@c250000", of_node="")
        ],
    )


class Clock:
    def __init__(self):
        self.n = 1000 * 10**9
        self.j = 0

    def now(self):
        return self.n

    def sleep(self, v):
        self.n += round(v * 10**9)
        self.j += 1
        self.n += 40000 + (self.j * 317 % 25000)
        if self.j % 653 == 0:
            self.n += 13400000


class Sensor:
    """Virtual bus with a timestamp-wrapping 200 Hz IMU and realistic-sized reads."""

    def __init__(self, clock, available=(0x68,), seed=1234, period=5000000):
        self.addresses = available
        self.addr = None
        self.clock = clock
        self.period = period
        self.s = {
            d.ID: 71,
            d.BANK: 0,
            d.IF0: 0x30,
            d.IF1: 0x91,
            d.PWR: 0,
            d.FC: 0,
            d.FC1: 0,
            d.TS: 0x23,
            d.GYR: 6,
            d.ACC: 6,
            0x70: 0,
        }
        self.initial = dict(self.s)
        self.records = []
        self.data = bytearray()
        self.next = 0
        self.n = 0
        self.gen = random.Random(seed)
        self.gap = None
        self.mov = None
        self.bad_header = None
        self.lost = 0
        self.fault = None
        self.start_power = None
        self.blockwrite = None
        self.direct = None

    def select(self, a):
        self.addr = a

    def tick(self):
        now = self.clock.now()
        while self.s[d.PWR] & 15 and now >= self.next:
            self.n += 1
            seq = self.n
            self.next += self.period
            if seq == self.gap:
                continue
            gx = int(self.gen.gauss(3, 4))
            gy = int(self.gen.gauss(-1, 3.5))
            gz = int(self.gen.gauss(6, 6))
            if self.mov == seq:
                gx = 6800
            a = (
                self.gen.randrange(7, 25),
                self.gen.randrange(-20, -9),
                self.gen.randrange(8185, 8201),
            )
            if self.s[d.FC]:
                h = 0x48 if seq == self.bad_header else 0x68
                stamp = round(seq * 4687.5) & 65535
                self.data += struct.pack(">BhhhhhhbH", h, *a, gx, gy, gz, 11, stamp)
                if len(self.data) > 2048:
                    raise AssertionError("fake FIFO overflow")
            else:
                self.direct = struct.pack(">hhhhhhh", 650, *a, gx, gy, gz)

    def put(self, r, v):
        self.tick()
        if self.addr not in self.addresses:
            raise OSError(getattr(errno, "EREMOTEIO", errno.ENXIO), "fake no response")
        if r == self.blockwrite:
            self.blockwrite = None
            raise OSError(errno.EIO, "write failed")
        if self.s[d.PWR] & 15:
            assert r == d.PWR and self.clock.now() - self.start_power >= 45000000
        self.records.append((r, v))
        if r == d.SR:
            assert v == 2
            self.data.clear()
        else:
            self.s[r] = v
        if r == d.PWR and v & 15:
            self.start_power = self.clock.now()
            self.next = self.start_power + self.period

    def read(self, r, n=1):
        self.tick()
        if self.addr not in self.addresses:
            raise OSError(getattr(errno, "EREMOTEIO", errno.ENXIO), "fake no response")
        self.clock.sleep((n + 3) * 0.000039)
        if self.n > 980 and self.fault and r == d.DATA:
            f = self.fault
            self.fault = None
            raise f
        if r == d.COUNT:
            return len(self.data).to_bytes(2, "big")
        if r == d.DATA:
            out = bytes(self.data[:n])
            self.data = self.data[n:]
            return out
        if r == d.STATUS:
            return bytes([8 if self.direct else 0])
        if r == d.DIRECT:
            out = self.direct
            self.direct = None
            return out
        if r == d.LOST:
            return struct.pack("<H", self.lost)
        return bytes([self.s[r]])


def run(s, mode="fifo", duration=35, active=False):
    cfg = d.options(
        ["--static", "--seconds", str(duration)] + (["--direct"] if mode == "direct" else [])
    )
    a, _ = d.identify(s)
    capture = d.new_report(board(), cfg, "fixture")
    capture["static_confirmed"] = True
    raw, ticks = [], []
    dev = capture["device"]
    dev.update(bus=7, address=hex(a), who_am_i="0x47")
    d.collect(s, cfg, raw, ticks, dev, s.clock, active)
    assert s.s == s.initial and dev["restored"]
    if not active:
        c = Clock()
        d.tickloop(ticks, c.now() + 5000000, duration, c)
    capture["during"] = d.timing(ticks, duration)
    q, trace = d.analyse(raw, mode, duration)
    capture["imu"] = q
    return capture, raw, ticks, trace


def fixture(folder, mode="fifo", duration=45, active=False, motion=False, seed=1234):
    s = Sensor(d.CLOCK if active else Clock(), seed=seed)
    if motion:
        s.mov = 3407
    rep, raw, ticks, trace = run(s, mode, duration, active)
    idle = []
    c = Clock()
    d.tickloop(idle, c.now() + 10000000, 30, c)
    rep["idle"] = d.timing(idle, 30)
    return d.write_result(folder, rep, raw, idle, ticks, trace)


class Check(unittest.TestCase):
    def setUp(self):
        self.s = Sensor(Clock())

    def test_linux_ioctl(self):
        self.assertEqual((ct.sizeof(d.Msg), ct.sizeof(d.Rdwr)), (16, 16))
        self.assertEqual((d.Msg.buf.offset, d.Rdwr.nmsgs.offset), (8, 8))
        x = d.Adapter(7)
        x.fd = 41
        x.addr = 104

        def call(fd, number, ptr):
            self.assertEqual((fd, number), (41, 0x707))
            c = ct.cast(ptr, ct.POINTER(d.Rdwr)).contents
            self.assertEqual(c.msgs[0].addr, 104)
            if c.nmsgs == 2:
                self.assertEqual((c.msgs[0].length, c.msgs[0].flags), (1, 0))
                self.assertEqual(ct.string_at(c.msgs[0].buf, 1), b"\x75")
                self.assertEqual((c.msgs[1].addr, c.msgs[1].flags, c.msgs[1].length), (104, 1, 1))
                ct.memmove(c.msgs[1].buf, b"\x47", 1)
            else:
                self.assertEqual(c.nmsgs, 1)
                self.assertEqual(ct.string_at(c.msgs[0].buf, 2), b"\x4e\x0f")
            return c.nmsgs

        x.call = call
        self.assertEqual(x.read(d.ID), b"G")
        x.put(d.PWR, 15)
        self.assertRaises(d.Stop, x.put, 1, 1)
        x.call = lambda *args: 1
        self.assertRaises(d.Stop, x.read, d.ID)

    def test_bus(self):
        self.assertEqual(d.choose_bus(board()), 7)
        self.assertEqual(d.choose_bus(board(12)), 12)
        self.assertRaises(d.Stop, d.choose_bus, dict(board(), arch="x86_64"))
        self.assertRaises(d.Stop, d.choose_bus, board(), 2)
        b = board()
        b["buses"][0]["is_j12"] = False
        self.assertRaises(d.Stop, d.choose_bus, b, 7)
        self.assertRaises(d.Stop, d.choose_bus, b)
        b["buses"][0]["has_addr"] = False
        self.assertEqual(d.choose_bus(b, 7), 7)

    def test_probe(self):
        self.assertEqual(d.identify(self.s)[0], 104)
        self.s.addresses = [105]
        self.assertEqual(d.identify(self.s)[0], 105)
        self.s.addresses = [104, 105]
        self.assertRaises(d.Stop, d.identify, self.s)
        self.assertEqual(d.identify(self.s, 105)[0], 105)
        self.s.s[d.ID] = 0x42
        self.assertRaises(d.Stop, d.identify, self.s)
        self.s.addresses = []
        self.assertRaises(d.Stop, d.identify, self.s)
        self.assertFalse(self.s.records)

    def test_busy(self):
        for r, v in (
            (d.BANK, 2),
            (d.FC, 0x40),
            (d.IF0, 0x70),
            (d.IF1, 0x95),
            (0x70, 1),
            (d.PWR, 15),
        ):
            s = Sensor(Clock())
            s.s[r] = v
            s.select(104)
            if r == d.PWR:
                s.next = s.clock.now() + 10**10
            self.assertRaises(d.Stop, d.snapshot, s)
            self.assertFalse(s.records)

    def test_cancel(self):
        for e in (KeyboardInterrupt(), OSError(errno.EIO, "test")):
            s = Sensor(Clock())
            s.fault = e
            self.assertRaises(type(e), run, s)
            self.assertEqual(s.s, s.initial)

    def test_write_failure(self):
        for r in (d.FC, d.ACC, d.PWR, d.FC1, d.TS):
            s = Sensor(Clock())
            s.blockwrite = r
            self.assertRaises(OSError, run, s)
            self.assertEqual(s.s, s.initial)

    def test_finish(self):
        rep, raw, ticks, trace = run(self.s)
        self.assertTrue(rep["imu"]["estimated_trace_ready"])
        self.assertGreater(len(raw), 6950)
        self.assertAlmostEqual(rep["imu"]["gyro_dps"]["x"]["mean"], 3 * 250 / 32768, places=2)
        self.assertGreater(rep["imu"]["largest_batch"], 1)
        self.assertEqual(len(raw) + 1, len(trace.splitlines()))
        self.assertEqual(rep["during"]["covered_slots"], 3500)
        self.assertGreater(rep["during"]["skipped_slots"], 0)
        self.assertTrue(rep["device"]["restored"])
        self.assertTrue(any(x[9] > y[9] for x, y in zip(raw, raw[1:])))
        self.assertTrue(all(ticks[i][0] > v[0] for i, v in enumerate(ticks[:-1], 1)))
        aligned, rx, m = d.alignment(raw)
        for j, r in enumerate(raw):
            self.assertLessEqual(aligned[j], rx[j])
            self.assertLessEqual(aligned[j], (r[3] - raw[0][1]) * 1.0e-6)
            self.assertGreaterEqual(aligned[j], (r[1] - raw[0][1]) * 1.0e-6)

    def test_direct(self):
        r, raw, ticks, trace = run(self.s, "direct")
        self.assertIsNone(trace)
        self.assertFalse(r["imu"]["estimated_trace_ready"])
        self.assertNotIn(d.FC, dict(self.s.records))

    def test_gap(self):
        self.s.gap = 1204
        r, raw, ticks, trace = run(self.s)
        self.assertIsNone(trace)
        self.assertTrue(any("不连续" in v for v in r["imu"]["blocked"]))

    def test_motion(self):
        self.s.mov = 2808
        r, raw, ticks, trace = run(self.s)
        self.assertIsNone(trace)
        self.assertTrue(r["imu"]["blocked"])

    def test_clock_error(self):
        self.s.period = 5040000
        r, raw, ticks, trace = run(self.s)
        self.assertIsNone(trace)
        self.assertTrue(any("时钟容差" in v for v in r["imu"]["warnings"]))

    def test_bad_packet(self):
        self.s.bad_header = 1300
        self.assertRaises(d.Stop, run, self.s)
        self.assertEqual(self.s.s, self.s.initial)

    def test_lost(self):
        self.s.lost = 1
        self.assertRaises(d.Stop, run, self.s)
        self.assertEqual(self.s.s, self.s.initial)

    def test_signed(self):
        data = struct.pack(">BhhhhhhbH", 0x68, 0, 0, -8192, 16384, -8192, 0, -2, 65520)
        r = (0, 1, 2, 3, 4, 5, 1, 0, *d.decode_packet(data))
        self.assertEqual(d.signals(r, "fifo")[:6], (0.0, 0.0, -1.0, 125.0, -62.5, 0.0))
        self.assertEqual(r[9], 65520)

    def test_mass(self):
        for z in ("0", "nan", "2.85", "-100", "3100g", "inf"):
            self.assertRaises(argparse.ArgumentTypeError, d.mass, z)
        self.assertEqual(d.mass("2991.7"), 2991.7)
        self.assertIsNone(d.options([]).mass_g)

    def test_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, report = fixture(Path(tmp), duration=35)
            with zipfile.ZipFile(out) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(z.read("report.html"), report.read_bytes())
                self.assertTrue("合成自检" in report.read_text())
                self.assertIn("imu_estimated.csv", z.namelist())
                self.assertIsNone(json.loads(z.read("report.json"))["servo_bus_ms"])
                for k, v in json.loads(z.read("sha256.json")).items():
                    self.assertEqual(v, d.digest(z.read(k)))


if __name__ == "__main__":
    unittest.main()
