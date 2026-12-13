"""Read-only STS TTL telemetry. The only transmitted instruction is READ (0x02).

No motion, torque enable, EEPROM write, calibration, PID change or broadcast.
Protocol: https://ftservo.github.io/ftservo-wiki/reference/protocol/ft-scs/
Registers: https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/
"""

from pathlib import Path
import argparse, csv, json, math, time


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
                continue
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
        model_word=u16(data, 3),
        id=data[5],
        phase=data[18],
        p_register=data[21],
        d_register=data[22],
        i_register=data[23],
        resolution=data[30],
        mode=data[33],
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
        if config["mode"] == 0 and config["resolution"] == 1
        else None,
        velocity_raw=velocity,
        velocity_rpm=velocity * (0.0146 if phase & 4 else 0.732),
        load_raw=signed_magnitude(u16(data, 4), 10),
        voltage_V=data[6] / 10,
        temperature_C=data[7],
        status_raw=data[9],
        moving_raw=data[10],
        goal_raw=signed_magnitude(u16(data, 11), 15),
        current_raw=signed_magnitude(u16(data, 13), 15),
        current_mA=None if phase & 32 else signed_magnitude(u16(data, 13), 15) * 6.5,
        feedback_hex=data.hex(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--port", required=True, help="Explicit existing adapter port, e.g. COM5 or /dev/ttyUSB0"
    )
    ap.add_argument(
        "--ids", required=True, help="Your existing IDs, comma-separated; no automatic scan"
    )
    ap.add_argument("--baud", type=int, default=1000000)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--hz", type=float, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    try:
        ids = [int(x) for x in a.ids.split(",")]
    except ValueError:
        ap.error("--ids must be comma-separated integers")
    if not ids or len(set(ids)) != len(ids) or len(ids) > 32 or any(not 0 <= i <= 253 for i in ids):
        ap.error("Invalid IDs")
    if not math.isfinite(a.seconds) or not 0 < a.seconds <= 3600:
        ap.error("seconds must be 0..3600")
    if not math.isfinite(a.hz) or not 0.1 <= a.hz <= 20:
        ap.error("hz must be .1..20; achieved cadence is logged")
    if a.baud not in [38400, 57600, 76800, 115200, 128000, 250000, 500000, 1000000]:
        ap.error("Unsupported configured baud")
    meta_path = a.out.with_suffix(".metadata.json")
    if a.out.exists() or meta_path.exists():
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
        source_registers="https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/",
    )
    with serial.Serial(a.port, a.baud, timeout=0.01, write_timeout=0.15) as port:
        for ident in ids:
            error, data, latency = read_registers(port, ident, 0, 40)
            config = decode_config(data)
            if config["id"] != ident:
                raise ValueError("Configuration ID mismatch")
            config.update(reply_error_raw=error, transaction_ms=latency)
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
                            error, data, latency = read_registers(port, ident, 56, 15)
                            row.update(
                                decode_feedback(data, metadata["config"][str(ident)]),
                                reply_error_raw=error,
                                transaction_ms=latency,
                            )
                        except (TimeoutError, ValueError, OSError) as e:
                            row["error"] = str(e)
                            metadata["errors"] += 1
                        now = time.monotonic()
                        row.update(host_received_monotonic_s=now, elapsed_s=now - started)
                        writer.writerow(row)
                        metadata["records"] += 1
                    f.flush()
                    next_cycle += 1 / a.hz
                    time.sleep(max(0.0, next_cycle - time.monotonic()))
        except KeyboardInterrupt:
            metadata["interrupted"] = True
        finally:
            metadata["elapsed_s"] = time.monotonic() - started
            meta_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    print(
        json.dumps(
            dict(
                csv=str(a.out),
                metadata=str(meta_path),
                records=metadata["records"],
                errors=metadata["errors"],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
