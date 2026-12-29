"""Commissioning exercise for Linux, with a new private PTY pair per case.

The test replaces USB discovery and permits only its own open PTY. The reader
process is real, but gets no external port name. Results use a temporary root.
The separate SDK loopbacks run in verify.py before this front-end exercise.
"""

import contextlib
import io
import json
import os
from pathlib import Path
import pty
import re
import select
import subprocess
import sys
import tempfile
import threading
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import first_read as fr  # noqa: E402


def crc(buf):
    x = 0
    for b in buf:
        x ^= b << 8
        for _ in range(8):
            x = ((x << 1) ^ (0x8005 if x & 0x8000 else 0)) & 0xFFFF
    return x.to_bytes(2, "little")


def check(axis, model, num, mv, fault=False):
    master, client = pty.openpty()
    path = os.ttyname(client)
    if not (
        path.startswith("/dev/pts/")
        and os.isatty(client)
        and os.path.samefile(path, client)
    ):
        raise RuntimeError("missing test PTY")
    done = threading.Event()
    leg = model == "STS3250"
    baud = "1000000" if leg else "57600"
    reg = bytearray(150)
    if leg:
        reg[:7] = bytes([1, 2, 0, 3, 4, num, 0])
        reg[11:13] = (4095).to_bytes(2, "little")
        reg[13:16] = bytes([70, 120, 60])
        reg[30] = 1
        reg[56:58] = (2034).to_bytes(2, "little")
        reg[62:64] = bytes([mv, 29])
        reg[40] = int(fault)
    else:
        dxl = 1200 if model == "XL330-M288" else 1060
        reg[6:9] = bytes([46, num, 1])
        reg[11:14] = bytes([3, 255, 2])
        reg[31] = 70
        reg[32:34] = (60 if dxl == 1200 else 120).to_bytes(2, "little")
        reg[34:36] = (37 if dxl == 1200 else 65).to_bytes(2, "little")
        reg[48:52] = (4095).to_bytes(4, "little")
        reg[64] = int(fault)
        reg[132:136] = (2048).to_bytes(4, "little")
        reg[144:146] = mv.to_bytes(2, "little")
        reg[146] = 31
    packets = []
    errors = []

    def server():
        buf = bytearray()
        try:
            while not done.is_set():
                if not select.select([master], [], [], 0.05)[0]:
                    continue
                buf.extend(os.read(master, 512))
                while len(buf) >= 7:
                    length = 8 if leg else 7 + int.from_bytes(buf[5:7], "little")
                    if len(buf) < length:
                        break
                    pkt = bytes(buf[:length])
                    del buf[:length]
                    if leg:
                        assert (
                            pkt[:5] == bytes([255, 255, num, 4, 2])
                            and sum(pkt[2:]) % 256 == 255
                        )
                        addr, count = pkt[5:7]
                        assert (addr, count) in [(0, 40), (40, 1), (56, 15)]
                        packets.append((2, addr, count))
                        inner = bytes([num, count + 2, 0]) + reg[addr : addr + count]
                        reply = b"\xff\xff" + inner + bytes([~sum(inner) & 255])
                    else:
                        assert (
                            pkt[:4] == bytes([255, 255, 253, 0])
                            and pkt[4] == num
                            and crc(pkt[:-2]) == pkt[-2:]
                        )
                        code = pkt[7]
                        assert code in (1, 2)
                        addr = count = 0
                        if code == 1:
                            payload = dxl.to_bytes(2, "little") + reg[6:7]
                        else:
                            addr = int.from_bytes(pkt[8:10], "little")
                            count = int.from_bytes(pkt[10:12], "little")
                            payload = reg[addr : addr + count]
                        packets.append((code, addr, count))
                        body = bytes([85, 0]) + payload
                        h = pkt[:5] + (2 + len(body)).to_bytes(2, "little") + body
                        reply = h + crc(h)
                    os.write(master, reply)
        except BaseException as e:
            errors.append(repr(e))

    thread = threading.Thread(target=server, daemon=True)
    thread.start()
    real_run = subprocess.run
    statements = []

    def guarded(args, **kwargs):
        flag = "--port" if leg else "--device"
        if (
            args[args.index(flag) + 1] != path
            or not os.path.samefile(path, client)
            or os.ttyname(client) != path
        ):
            raise RuntimeError("test mismatch")
        statements.append(flag)
        name = "read_sts.py" if leg else "head_health.py"
        if (
            args.count(flag) != 1
            or args[len(start[0])] != str(fr.TOOLS / name)
            or args[: len(start[0])] != start[0]
        ):
            raise RuntimeError("unexpected reader")
        return real_run(args, **kwargs, capture_output=True)

    try:
        start = fr.runtime()
        with tempfile.TemporaryDirectory(prefix="only_simulated_") as tmp:
            stdout = io.StringIO()
            answers = ["ONE", path, axis, model, str(num), baud, str(mv / 10), "READ"]
            with (
                mock.patch.object(fr, "ROOT", Path(tmp)),
                mock.patch.object(fr, "self_test", return_value={}),
                mock.patch.object(fr, "runtime", return_value=start),
                mock.patch.object(fr, "list_ports", return_value={path: path}),
                mock.patch.object(fr, "SERIAL_TTY", re.compile(re.escape(path))),
                mock.patch.object(fr.sys.stdin, "isatty", return_value=True),
                mock.patch.object(fr.subprocess, "run", side_effect=guarded),
                mock.patch.object(fr.sys, "argv", ["first_read.py", "--single"]),
                mock.patch("builtins.input", side_effect=answers),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stdout),
            ):
                status = fr.main()
            assert not errors, errors
            assert statements == ["--port" if leg else "--device"] and packets, (
                statements,
                stdout.getvalue(),
            )
            assert all(x[0] in (1, 2) for x in packets)
            readings = list(Path(tmp).glob("private/first_read/*/review.json"))
            if fault:
                assert status == 2 and not readings and "STOP" in stdout.getvalue(), (
                    stdout.getvalue()
                )
                assert any(addr == (40 if leg else 64) for _, addr, _ in packets)
                if leg:
                    details = json.loads(
                        next(Path(tmp).rglob("leg.metadata.json")).read_text(
                            encoding="utf8"
                        )
                    )
                    assert "torque_not_confirmed_off" in details["stop_reason"]
                else:
                    details = json.loads(
                        next(Path(tmp).rglob("dxl.json")).read_text(encoding="utf8")
                    )
                    assert any(
                        "torque" in issue for issue in details["servos"][0]["issues"]
                    )
            else:
                assert status == 0 and len(readings) == 1, stdout.getvalue()
                rev = json.loads(readings[0].read_text())
                assert (
                    rev["status"] == "READ_ONLY" and rev["authorizes_motion"] is False
                )
                assert (
                    rev["axis"] == axis
                    and rev["id_entered"] == num
                    and rev["model_entered"] == model
                )
                pos = 2034 if leg else 2048
                assert (
                    rev["raw_position_range"] == [pos, pos]
                    and rev["readback_minmax_V"] == [mv / 10] * 2
                )
            print(
                model,
                "unexpected_torque" if fault else "nominal",
                status,
                len(packets),
                "OPs",
                sorted(set(p[0] for p in packets)),
                "register-writes 0; no hardware",
                flush=True,
            )
    finally:
        done.set()
        thread.join(1)
        os.close(client)
        os.close(master)


if __name__ == "__main__":
    if len(sys.argv) != 1 or not __debug__ or not sys.platform.startswith("linux"):
        raise RuntimeError("Linux test only")
    for bad in (False, True):
        for args in [
            ("R1", "STS3250", 7, 90),
            ("H1", "XL330-M288", 10, 50),
            ("N1", "XL430-W250", 11, 90),
        ]:
            check(*args, fault=bad)
