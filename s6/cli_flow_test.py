"""Offline-only proof of the complete timed CLI. Stub all hardware and brand the output."""

import duck as d
import ctypes as ct
from test_duck import Sensor, board
from unittest import mock
import sys
from pathlib import Path
import back as pc
from contextlib import ExitStack
import time


class HardwareStub(d.Adapter):
    def __enter__(self):
        self.fd = 9999
        self.v = Sensor(d.CLOCK, available=(0x69,))
        self.call = self.ioctl
        self.n = 0
        return self

    def select(self, a):
        self.v.select(a)
        self.addr = a

    def __exit__(self, *exc):
        print("Simulated I2C transfers", self.n)
        assert self.v.s == self.v.initial

    def ioctl(self, fd, no, ptr):
        assert fd == 9999 and no == 0x707
        req = ct.cast(ptr, ct.POINTER(d.Rdwr)).contents
        m = req.msgs[0]
        assert m.addr == self.addr and m.flags == 0
        b = ct.string_at(m.buf, m.length)
        try:
            if req.nmsgs == 2:
                n = req.msgs[1]
                assert m.length == 1 and n.addr == m.addr and n.flags == 1
                data = self.v.read(b[0], n.length)
                assert len(data) == n.length
                ct.memmove(n.buf, data, n.length)
            elif req.nmsgs == 1:
                assert m.length == 2
                self.v.put(*b)
            else:
                raise ValueError(req.nmsgs)
        except OSError as e:
            ct.set_errno(e.errno)
            return -1
        self.n += 1
        return req.nmsgs


def check(target):
    start = time.monotonic()
    old = d.new_report
    with ExitStack() as ctx:
        ctx.enter_context(mock.patch("duck.Adapter", HardwareStub))
        ctx.enter_context(mock.patch("duck.system_info", side_effect=board))
        ctx.enter_context(
            mock.patch(
                "duck.new_report", side_effect=lambda info, cfg, source: old(info, cfg, "fixture")
            )
        )
        ctx.enter_context(mock.patch("builtins.input", return_value=""))
        status = d.main(["--out", str(target)])
    print("wall seconds", time.monotonic() - start)
    assert status == 0
    pack = next(target.glob("S6_DEMO_*.zip"))
    rep, trace = pc.validation(pc.readzip(pack), True)
    print(
        "samples",
        rep["imu"]["samples"],
        "restored",
        rep["device"]["restored"],
        "trace eligible",
        bool(trace),
    )
    print(
        "first slots", rep["idle"]["covered_slots"], "second slots", rep["during"]["covered_slots"]
    )
    print("flags", rep["imu"]["warnings"], rep["imu"]["blocked"])
    assert trace is not None
    assert rep["device"]["address"] == "0x69" and rep["device"]["restored"]
    assert rep["source"] == "fixture"
    assert rep["idle"]["covered_slots"] == 3000 and rep["during"]["covered_slots"] == 4500
    print("FULL CLI FIXTURE OK")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
