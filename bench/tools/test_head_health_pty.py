"""Linux pseudo-terminal with three synthetic Protocol 2 servos. No physical ports."""

import argparse
import json
import os
import pty
import select
import tempfile
import threading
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
    fault = {"kind": "", "torque_reads": 0}
    errors = []
    for i, model, voltage, hot in [
        (10, 1200, 50, False),
        (11, 1060, 111, False),
        (12, 1200, 70, True),
    ]:
        data = bytearray(147)
        data[6] = 46 if model == 1200 else 45
        data[7] = i
        data[8] = 1  # 57,600 bps on both models.
        data[11] = 3
        data[12] = 255
        data[13] = 2
        data[48:52] = (4095).to_bytes(4, "little")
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
                assert frame[:4] == b"\xff\xff\xfd\x00" and frame[-2:] == crc(
                    frame[:-2]
                )
                i, op = frame[4], frame[7]
                events.append((i, op))
                if i not in registers:
                    continue
                model, data = registers[i]
                if op == 1:
                    value = model.to_bytes(2, "little") + data[6:7]
                elif op == 2:
                    addr = int.from_bytes(frame[8:10], "little")
                    n = int.from_bytes(frame[10:12], "little")
                    value = data[addr : addr + n]
                    if addr == 64:
                        fault["torque_reads"] += 1
                        if (
                            fault["kind"] == "late_torque"
                            and fault["torque_reads"] == 2
                        ):
                            value = b"\x01"
                        elif fault["kind"] == "extra":
                            value += b"\x01"  # Correct CRC, one byte too long.
                    if addr == 6 and fault["kind"] == "short":
                        value = value[:-1]  # Correct CRC, one byte too short.
                else:
                    raise AssertionError("Unexpected write or other instruction")
                body = bytes([0x55, 0x80 if i == 12 else 0]) + value
                msg = frame[:5] + (len(body) + 2).to_bytes(2, "little") + body
                os.write(master, msg + crc(msg))

    def guarded_emulator():
        try:
            emulator()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=guarded_emulator)
    thread.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:

            def shot(tag, ids, baud=57600):
                fault["torque_reads"] = 0
                dest = Path(tmp) / tag
                args = ["--device", port, "--baud", str(baud), "--out", str(dest)]
                for item in ids:
                    args += ["--servo", item]
                code = main(args)
                if errors:
                    raise errors[0]
                return code, json.loads(dest.read_text())["servos"]

            ok, healthy = shot("healthy", ["10=XL330-M288", "11=XL430-W250"])
            assert ok == 0 and [r["voltage_V"] for r in healthy] == [5.0, 11.1]
            assert all(len(r["transactions_ms"]) == 14 for r in healthy)
            for i, name in ((10, "XL330-M288"), (11, "XL430-W250")):
                data = registers[i][1]
                for value in (-1025, -1024, -5, 1024, 1025):
                    raw = value.to_bytes(4, "little", signed=True)
                    data[20:24] = raw
                    rc, result = shot(f"offset_{i}_{value}", [f"{i}={name}"])
                    assert result[0]["homing_offset_raw"] == value
                    assert result[0]["homing_offset_hex"] == raw.hex()
                    assert rc == int(abs(value) > 1024)
                    assert result[0]["issues"] == (
                        ["homing_offset_review"] if rc else []
                    )
                data[20:24] = bytes(4)
            bad, alarms = shot(
                "bad", ["12=XL330-M288", "11=XL330-M288", "13=XL430-W250"]
            )
            assert bad == 1 and set(alarms[0]["issues"]) == {
                "device_alert",
                "hardware_error",
                "voltage_outside_limits",
                "temperature_limit",
            }
            assert (
                alarms[1]["issues"] == ["model_number_mismatch"] and alarms[2]["issues"]
            )
            for kind, reason in (
                ("late_torque", "torque_changed_during_snapshot"),
                ("extra", "unexpected_status_length"),
                ("short", "unexpected_status_length"),
            ):
                fault["kind"] = kind
                rc, rows = shot(kind, ["10=XL330-M288"])
                assert rc == 1 and reason in rows[0]["issues"], (kind, rows)
            fault["kind"] = ""
            for code, baud in enumerate(
                (9600, 57600, 115200, 1000000, 2000000, 3000000, 4000000)
            ):
                for ident in (10, 11):
                    registers[ident][1][8] = code
                rc, rows = shot(
                    f"rate_{baud}", ["10=XL330-M288", "11=XL430-W250"], baud
                )
                assert rc == 0 and all(row["baud_readback"] == baud for row in rows)
            for ident in (10, 11):
                registers[ident][1][8] = 1
            for addr, value, expected in (
                (64, 1, "torque_enabled"),
                (60, 1, "startup_torque_enabled"),
                (60, 2, "startup_restore_ram"),
                (10, 8, "torque_on_goal"),
                (11, 1, "not_single_turn_position_mode"),
                (12, 0, "secondary_id_configured"),
                (12, 252, "secondary_id_configured"),
                (69, 1, "registered_instruction_pending"),
                (7, 6, "id_mismatch"),
                (6, 0, "firmware_unknown"),
                (8, 0, "baud_mismatch"),
                (8, 7, "baud_mismatch"),
                (10, 2, "unexpected_drive_bits"),
                (13, 20, "protocol_review"),
                (13, 1, "protocol_review"),
                (31, 200, "temperature_limit"),
                (32, 50, "voltage_margin_review"),
                (34, 50, "voltage_margin_review"),
                (34, 20, "configured_voltage_range_invalid"),
                (49, 7, "position_outside_configured_limits"),
                (53, 9, "position_outside_configured_limits"),
                (49, 20, "configured_position_range_invalid"),
                (98, 255, "bus_watchdog_error"),
                (98, 128, "bus_watchdog_invalid"),
                (122, 1, "motion_review"),
                (128, 1, "velocity_review"),
                (144, 60, "voltage_margin_review"),
            ):
                raw = registers[10][1]
                previous = raw[addr]
                raw[addr] = value
                rc, rows = shot(f"{addr}_{value}_{expected}", ["10=XL330-M288"])
                assert rc == 1 and expected in rows[0]["issues"]
                raw[addr] = previous
            raw[34] = raw[32] = 50
            rc, rows = shot("equal_bounds", ["10=XL330-M288"])
            assert rc == 1 and "configured_voltage_range_invalid" in rows[0]["issues"]
            raw[34], raw[32] = (
                35,
                70,
            )  # Factory settings differ from rated voltage limits.
            raw[6] = 52
            raw[13] = 21  # RC fallback can still answer a protocol 2.0 query.
            rc, rows = shot("fallback", ["10=XL330-M288"])
            assert rc == 1 and "protocol_review" in rows[0]["issues"]
            raw[13] = 2
            raw[6] = 45
            registers[10][1][60] = 3  # Unsupported on this firmware.
            rc, old = shot("older", ["10=XL330-M288"])
            assert rc == 0 and old[0]["startup_configuration"] is None
            assert len(old[0]["transactions_ms"]) == 13
            for fw, drive, expected in [
                (41, 4, 1),
                (42, 4, 0),
                (44, 0, 0),
                (44, 8, 1),
                (45, 8, 1),
            ]:
                raw = registers[11][1]
                raw[6], raw[10] = fw, drive
                rc, rows = shot(f"neck_{fw}_{drive}", ["11=XL430-W250"])
                assert rc == expected and (
                    rows[0]["startup_configuration"] is None
                ) == (fw < 45)
                if drive == 8 and fw >= 45:
                    assert "torque_on_goal" in rows[0]["issues"]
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
    if not __debug__:
        p.error("Enable assertions")
    r = test()
    with a.output.open("x", encoding="utf8") as dest:
        json.dump(r, dest, indent=2)
    print("verified packets:", r["packets"])
