"""Linux pseudo-terminal with three synthetic Protocol 2 servos. No physical ports."""

import argparse, json, os, pty, select, tempfile, threading
from pathlib import Path
from head_health import main


def crc(data):
    v = 0
    for b in data:
        v ^= b << 8
        for _ in range(8):
            v = ((v << 1) ^ (0x8005 if v & 0x8000 else 0)) & 65535
    return v.to_bytes(2, "little")


def test():
    master, slave = pty.openpty()
    port = os.ttyname(slave)
    events = []
    stop = threading.Event()
    registers = {}
    for i, model, voltage, hot in [
        (10, 1200, 50, False),
        (11, 1060, 111, False),
        (12, 1200, 70, True),
    ]:
        data = bytearray(147)
        data[31] = 70
        data[32:34] = (60 if model == 1200 else 120).to_bytes(2, "little")
        data[34:36] = (37 if model == 1200 else 65).to_bytes(2, "little")
        data[70] = 4 if hot else 0
        data[132:136] = (2048).to_bytes(4, "little")
        data[144:146] = voltage.to_bytes(2, "little")
        data[146] = 72 if hot else 31
        registers[i] = (model, data)

    def emulator():
        buf = bytearray()
        while not stop.is_set():
            if not select.select([master], [], [], 0.05)[0]:
                continue
            buf.extend(os.read(master, 512))
            while len(buf) >= 7:
                count = 7 + int.from_bytes(buf[5:7], "little")
                if len(buf) < count:
                    break
                frame = bytes(buf[:count])
                del buf[:count]
                assert frame[:4] == b"\xff\xff\xfd\x00" and frame[-2:] == crc(frame[:-2])
                i, op = frame[4], frame[7]
                events.append((i, op))
                if i not in registers:
                    continue
                model, data = registers[i]
                if op == 1:
                    value = model.to_bytes(2, "little") + b"\x01"
                elif op == 2:
                    addr = int.from_bytes(frame[8:10], "little")
                    n = int.from_bytes(frame[10:12], "little")
                    value = data[addr : addr + n]
                else:
                    raise AssertionError("Unexpected write or other instruction")
                body = bytes([0x55, 0x80 if i == 12 else 0]) + value
                msg = frame[:5] + (len(body) + 2).to_bytes(2, "little") + body
                os.write(master, msg + crc(msg))

    thread = threading.Thread(target=emulator)
    thread.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:

            def shot(tag, ids):
                dest = Path(tmp) / tag
                args = ["--device", port, "--baud", "57600", "--out", str(dest)]
                for item in ids:
                    args += ["--servo", item]
                code = main(args)
                return code, json.loads(dest.read_text())["servos"]

            ok, healthy = shot("healthy", ["10=XL330-M288", "11=XL430-W250"])
            assert ok == 0 and [r["voltage_V"] for r in healthy] == [5.0, 11.1]
            bad, alarms = shot("bad", ["12=XL330-M288", "11=XL330-M288", "13=XL430-W250"])
            assert bad == 1 and set(alarms[0]["issues"]) == {
                "device_alert",
                "hardware_error",
                "voltage_outside_limits",
                "temperature_limit",
            }
            assert alarms[1]["issues"] == ["model_number_mismatch"] and alarms[2]["issues"]
            assert {op for _, op in events} == {1, 2}
            return dict(
                scope="Linux pseudo-terminal, synthetic servos, real ROBOTIS SDK/serial protocol",
                packets=len(events),
                ping=sum(o == 1 for _, o in events),
                read=sum(o == 2 for _, o in events),
                writes=0,
                healthy=healthy,
                unhealthy=alarms,
                test_pass=True,
            )
    finally:
        stop.set()
        thread.join(timeout=1)
        os.close(master)
        os.close(slave)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    r = test()
    a.output.write_text(json.dumps(r, indent=2))
    print("verified packets:", r["packets"])
