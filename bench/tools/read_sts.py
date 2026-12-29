"""Read-only STS TTL telemetry. The only transmitted instruction is READ (0x02).

No motion, torque enable, EEPROM write, calibration, PID change or broadcast.
Protocol: https://ftservo.github.io/ftservo-wiki/reference/protocol/ft-scs/
Registers: https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

# FEETECH STS register 6, in the order of encoded values, not speed order.
BAUDS = (1000000, 500000, 250000, 128000, 115200, 76800, 57600, 38400)


def read_packet(ident, address, count):
    if type(ident) is not int or not 0 <= ident <= 253:
        raise ValueError("A single device ID 0..253 is required; no broadcast")
    if (
        type(address) is not int
        or type(count) is not int
        or not (0 <= address <= 255 and 1 <= count <= 64 and address + count <= 256)
    ):
        raise ValueError("Invalid read range")
    body = bytes((ident, 4, 2, address, count))
    return b"\xff\xff" + body + bytes((~sum(body) & 255,))


def decode_response(frame, ident, count):
    if (
        len(frame) != count + 6
        or frame[:2] != b"\xff\xff"
        or frame[2] != ident
        or frame[3] != count + 2
    ):
        raise ValueError("Response ID or length mismatch")
    if (sum(frame[2:]) & 255) != 255:
        raise ValueError("Response checksum mismatch")
    return frame[4], frame[5:-1]


def read_registers(port, ident, address, count, timeout=0.15):
    request = read_packet(ident, address, count)
    port.reset_input_buffer()
    start = time.monotonic()
    if port.write(request) != len(request):
        raise OSError("Incomplete READ transmission")
    buf = bytearray()
    deadline = start + timeout
    while time.monotonic() < deadline:
        buf.extend(port.read(1))
        if len(buf) > 1024:
            raise ValueError("Unbounded serial noise rejected")
        while len(buf) >= 4:
            if buf[:2] != b"\xff\xff":
                del buf[0]
                continue
            length = buf[3]
            if not 2 <= length <= 66:
                del buf[0]
                continue
            if len(buf) < length + 4:
                break
            frame = bytes(buf[: length + 4])
            del buf[: length + 4]
            if frame[2] != ident:
                raise ValueError("Unexpected reply ID on dedicated bus")
            error, data = decode_response(frame, ident, count)
            return error, data, (time.monotonic() - start) * 1000
    raise TimeoutError(f"ID {ident}: no valid READ reply")


def u16(data, i):
    return int.from_bytes(data[i : i + 2], "little")


def signed_magnitude(value, bit):
    magnitude = value & ((1 << bit) - 1)
    return -magnitude if value & (1 << bit) else magnitude


def decode_config(data):
    if len(data) != 40:
        raise ValueError("Expected configuration bytes 0..39")
    if data[2] != 0:
        raise ValueError("Not little-endian STS configuration; decoder refused")
    return dict(
        firmware=[data[0], data[1]],
        # Bytes 3..4 are revision fields. The legacy model_word is not a SKU.
        model_word=u16(data, 3),
        servo_revision=[data[3], data[4]],
        model_confirmed=False,
        baud_index=data[6],
        baud_readback=BAUDS[data[6]] if data[6] < len(BAUDS) else None,
        id=data[5],
        phase=data[18],
        p_register=data[21],
        d_register=data[22],
        i_register=data[23],
        resolution=data[30],
        # FEETECH STS address 31..32. Keep the encoded word. Do not infer
        # the shift direction, part number or assembled zero from these bytes.
        position_offset_raw=u16(data, 31),
        mode=data[33],
        lower_count=u16(data, 9),
        upper_count=u16(data, 11),
        temp_limit_C=data[13],
        max_voltage_V=data[14] / 10,
        min_voltage_V=data[15] / 10,
        raw_hex=data.hex(),
        gain_units="register values, NOT MuJoCo Nm/rad",
        model_angle_calibrated=False,
    )


def decode_feedback(data, config):
    if len(data) != 15:
        raise ValueError("Expected feedback bytes 56..70")
    position = signed_magnitude(u16(data, 0), 15)
    velocity = signed_magnitude(u16(data, 2), 15)
    phase = config["phase"]
    return dict(
        position_raw=position,
        encoder_degrees=position * 360 / 4096
        if (
            config["mode"] == 0
            and config["resolution"] == 1
            and not phase & 16
            and 0 <= config["lower_count"] < config["upper_count"] <= 4095
            and 0 <= position <= 4095
        )
        else None,
        velocity_raw=velocity,
        velocity_rpm=velocity * (0.0146 if phase & 4 else 0.732),
        load_raw=signed_magnitude(u16(data, 4), 10),
        voltage_V=data[6] / 10,
        temperature_C=data[7],
        pending_write_raw=data[8],
        status_raw=data[9],
        moving_raw=data[10],
        goal_raw=signed_magnitude(u16(data, 11), 15),
        current_raw=signed_magnitude(u16(data, 13), 15),
        current_mA=None if phase & 32 else signed_magnitude(u16(data, 13), 15) * 6.5,
        feedback_hex=data.hex(),
    )


def idle_issues(row, config):
    """First assembly only. Model/revision, bus identity and safe power are checked separately."""
    issues = []
    if config["reply_error_raw"] or row["reply_error_raw"] or row["status_raw"]:
        issues.append("device_error")
    if (
        row["torque_enable_raw"]
        or row["torque_error_raw"]
        or row["torque_end_raw"]
        or row["torque_end_error_raw"]
    ):
        issues.append("torque_not_confirmed_off")
    if config["baud_readback"] != config["baud_requested"]:
        issues.append("baud_mismatch")
    if config["phase"] & 16:
        issues.append("full_angle_feedback_review")
    if config["position_offset_raw"] > 8191:
        issues.append("position_offset_review")
    # Reg. 66 can remain zero without a new goal even if the shaft turns.
    if row["velocity_raw"]:
        issues.append("velocity_review")
    if row["pending_write_raw"] or row["moving_raw"]:
        issues.append("pending_write_or_motion")
    if not (
        config["mode"] == 0
        and config["resolution"] == 1
        and 0 <= config["lower_count"] < config["upper_count"] <= 4095
        and config["lower_count"] <= row["position_raw"] <= config["upper_count"]
    ):
        issues.append("review_mode_or_limits")
    vmin, vmax, v = config["min_voltage_V"], config["max_voltage_V"], row["voltage_V"]
    if not (0 <= vmin < vmax <= 25.4 and 6 <= v <= 12 and vmin <= v <= vmax):
        issues.append("voltage_outside_limits")
    elif v in (6, 12, vmin, vmax):
        issues.append("voltage_margin_review")
    if (
        not 0 < config["temp_limit_C"] <= 100
        or row["temperature_C"] >= config["temp_limit_C"]
    ):
        issues.append("temperature_limit")
    return issues


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--port",
        required=True,
        help="Explicit existing adapter port, e.g. COM5 or /dev/ttyUSB0",
    )
    ap.add_argument(
        "--ids",
        required=True,
        help="Your existing IDs, comma-separated; no automatic scan",
    )
    ap.add_argument("--baud", type=int, default=1000000)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--hz", type=float, default=5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--stationary",
        action="store_true",
        help="First assembly: read torque (40) on each cycle and stop on issues",
    )
    a = ap.parse_args(argv)
    try:
        ids = [int(x) for x in a.ids.split(",")]
    except ValueError:
        ap.error("--ids must be comma-separated integers")
    if (
        not ids
        or len(set(ids)) != len(ids)
        or len(ids) > 32
        or any(not 0 <= i <= 253 for i in ids)
    ):
        ap.error("Invalid IDs")
    if not math.isfinite(a.seconds) or not 0 < a.seconds <= 3600:
        ap.error("seconds must be 0..3600")
    if not math.isfinite(a.hz) or not 0.1 <= a.hz <= 20:
        ap.error("hz must be .1..20; achieved cadence is logged")
    if a.baud not in BAUDS:
        ap.error("Unsupported configured baud")
    meta_path = a.out.with_suffix(".metadata.json")
    if (
        a.out.exists()
        or meta_path.exists()
        or a.out.is_symlink()
        or meta_path.is_symlink()
        or a.out == meta_path
        or not a.out.parent.is_dir()
    ):
        ap.error("Output already exists; choose a new name")
    import serial  # Optional dependency, imported only for an explicitly requested capture.

    metadata = dict(
        scope="Read-only diagnostics; no motion, calibration or real joint-angle mapping",
        port=a.port,
        baud=a.baud,
        ids=ids,
        requested_hz=a.hz,
        config={},
        records=0,
        errors=0,
        commanded_motion=False,
        authorizes_motion=False,
        stationary_screen=a.stationary,
        source_registers="https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/",
    )
    with serial.Serial(a.port, a.baud, timeout=0.01, write_timeout=0.15) as port:
        for ident in ids:
            error, data, latency = read_registers(port, ident, 0, 40)
            config = decode_config(data)
            if config["id"] != ident:
                raise ValueError("Configuration ID mismatch")
            config.update(
                reply_error_raw=error, transaction_ms=latency, baud_requested=a.baud
            )
            metadata["config"][str(ident)] = config
        fields = [
            "host_received_monotonic_s",
            "elapsed_s",
            "id",
            "transaction_ms",
            "reply_error_raw",
            "position_raw",
            "encoder_degrees",
            "velocity_raw",
            "velocity_rpm",
            "load_raw",
            "voltage_V",
            "temperature_C",
            "status_raw",
            "moving_raw",
            "goal_raw",
            "current_raw",
            "current_mA",
            "feedback_hex",
            "error",
        ]
        if a.stationary:
            fields += [
                "torque_enable_raw",
                "torque_error_raw",
                "torque_ms",
                "pending_write_raw",
                "torque_end_raw",
                "torque_end_error_raw",
                "torque_end_ms",
                "issues",
            ]
        else:
            fields.append("pending_write_raw")
        started = time.monotonic()
        next_cycle = started
        try:
            with a.out.open("x", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                while time.monotonic() - started < a.seconds:
                    for ident in ids:
                        row = dict(id=ident)
                        try:
                            if a.stationary:
                                ter, tq, dt = read_registers(port, ident, 40, 1)
                                row.update(
                                    torque_enable_raw=tq[0],
                                    torque_error_raw=ter,
                                    torque_ms=dt,
                                )
                                if ter or tq[0]:
                                    raise ValueError("torque_not_confirmed_off")
                            error, data, latency = read_registers(port, ident, 56, 15)
                            row.update(
                                decode_feedback(data, metadata["config"][str(ident)]),
                                reply_error_raw=error,
                                transaction_ms=latency,
                            )
                            if a.stationary:
                                ter, tq, dt = read_registers(port, ident, 40, 1)
                                row.update(
                                    torque_end_raw=tq[0],
                                    torque_end_error_raw=ter,
                                    torque_end_ms=dt,
                                )
                                issues = idle_issues(
                                    row, metadata["config"][str(ident)]
                                )
                                row["issues"] = ",".join(issues)
                                if issues:
                                    raise ValueError(row["issues"])
                            elif (
                                error
                                or row["status_raw"]
                                or metadata["config"][str(ident)]["reply_error_raw"]
                            ):
                                raise ValueError("device_error")
                        except (TimeoutError, ValueError, OSError) as e:
                            row["error"] = str(e)
                            metadata["errors"] += 1
                        now = time.monotonic()
                        row.update(
                            host_received_monotonic_s=now, elapsed_s=now - started
                        )
                        writer.writerow(row)
                        metadata["records"] += 1
                        if a.stationary and row.get("error"):
                            metadata["stop_reason"] = row["error"]
                            break
                    f.flush()
                    if metadata.get("stop_reason"):
                        break
                    next_cycle += 1 / a.hz
                    time.sleep(max(0.0, next_cycle - time.monotonic()))
        except KeyboardInterrupt:
            metadata["interrupted"] = True
        finally:
            metadata["elapsed_s"] = time.monotonic() - started
            with meta_path.open("x", encoding="utf-8") as stream:
                json.dump(metadata, stream, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            dict(
                csv=str(a.out),
                metadata=str(meta_path),
                records=metadata["records"],
                errors=metadata["errors"],
                stop_reason=metadata.get("stop_reason"),
                interrupted=metadata.get("interrupted", False),
                stationary_screen=a.stationary,
                authorizes_motion=False,
            ),
            ensure_ascii=False,
        )
    )
    return int(
        bool(
            metadata["errors"] or not metadata["records"] or metadata.get("interrupted")
        )
    )


if __name__ == "__main__":
    sys.exit(main())
