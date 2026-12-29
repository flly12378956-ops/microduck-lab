"""Read one preflight snapshot from known XL330/XL430 IDs on a dedicated U2D2 port."""

import argparse
import json
import sys
import time
from pathlib import Path

MODELS = {"XL330-M288": (1200, 3.7, 6.0, 70), "XL430-W250": (1060, 6.5, 12.0, 72)}


# Both models share indices 0..6. XL430 index 7 is a documented 4.5 Mbps
# option, but the pinned Python SDK 3.8.4 port handler cannot select that rate.
BAUDS = (9600, 57600, 115200, 1000000, 2000000, 3000000, 4000000)
VOLTAGE_REG_LIMITS = {"XL330-M288": (31, 70), "XL430-W250": (60, 140)}


def snapshot(handler, port, servo_id, name):
    report = dict(id=servo_id, expected=name, issues=[])
    issues = report["issues"]

    samples = []
    report["transactions_ms"] = samples

    def transaction(call, *args):
        before = time.monotonic_ns()
        value, comm, err = call(port, servo_id, *args)
        samples.append((time.monotonic_ns() - before) / 1_000_000)
        if comm != 0 or err & 0x7F:
            raise IOError(f"communication={comm}, device_error={err}")
        if err & 0x80 and "device_alert" not in issues:
            issues.append("device_alert")
        return value

    try:
        model, low, high, temp_max = MODELS[name]
        report["model_number"] = transaction(handler.ping)
        if report["model_number"] != model:
            issues.append("model_number_mismatch")
            return report

        def read(address, count):
            data = transaction(handler.readTxRx, address, count)
            if len(data) != count:
                raise IOError("short register read")
            return bytes(data)

        # Commissioning expects torque OFF. Reading doesn't disable a running servo.
        torque = read(64, 1)[0]
        report["torque_enable_raw"] = torque
        if torque:
            issues.append(
                "torque_enabled" if torque == 1 else "invalid_torque_readback"
            )
            return report
        firmware, ident, rate = read(6, 3)
        drive, mode, shadow_id, protocol = read(10, 4)
        baud = BAUDS[rate] if rate < len(BAUDS) else None
        if name == "XL430-W250" and rate == 7:
            baud = 4500000
        report.update(baud_index=rate, baud_readback=baud, protocol_type=protocol)
        if baud != port.getBaudRate() or baud not in BAUDS:
            issues.append("baud_mismatch")
        # An XL330 configured for RC can answer Protocol 2.0 after startup.
        if protocol != 2:
            issues.append("protocol_review")
        report.update(
            firmware=firmware,
            id_readback=ident,
            drive_mode_raw=drive,
            operating_mode=mode,
        )
        report["secondary_id"] = shadow_id
        if shadow_id <= 252:
            issues.append("secondary_id_configured")
        if ident != servo_id:
            issues.append("id_mismatch")
        if firmware in (0, 255):
            issues.append("firmware_unknown")
            return report
        if mode != 3:
            issues.append("not_single_turn_position_mode")
        if (drive & ~0x0D) or (name == "XL430-W250" and firmware < 42 and drive & 4):
            issues.append("unexpected_drive_bits")
        # ROBOTIS e-manual: XL330 from FW 46, XL430 from FW 45.
        if firmware >= (46 if name == "XL330-M288" else 45):
            startup = read(60, 1)[0]
            report["startup_configuration"] = startup
            if startup & 1:
                issues.append("startup_torque_enabled")
            if startup & 2:
                issues.append("startup_restore_ram")
            if startup & ~3:
                issues.append("unknown_startup_bits")
            if drive & 8:
                issues.append("torque_on_goal")
        else:
            report["startup_configuration"] = None
            if drive & 8 and "unexpected_drive_bits" not in issues:
                issues.append("unexpected_drive_bits")
        # ROBOTIS XL330/XL430 control table 20..23. Do not invert the
        # configured value in reverse mode or apply it to position a second time.
        offset_bytes = read(20, 4)
        offset = int.from_bytes(offset_bytes, "little", signed=True)
        report.update(homing_offset_hex=offset_bytes.hex(), homing_offset_raw=offset)
        if mode == 3 and not -1024 <= offset <= 1024:
            # Outside the effective joint-mode range this setting is ignored.
            issues.append("homing_offset_review")
        limits = read(31, 5)
        tlimit = limits[0]
        vmax = int.from_bytes(limits[1:3], "little")
        vmin = int.from_bytes(limits[3:5], "little")
        floor, ceiling = VOLTAGE_REG_LIMITS[name]
        if not floor <= vmin < vmax <= ceiling:
            issues.append("configured_voltage_range_invalid")
        positions = read(48, 8)
        pmax = int.from_bytes(positions[:4], "little")
        pmin = int.from_bytes(positions[4:], "little")
        report["configured_position_range"] = [pmin, pmax]
        if not 0 <= pmin < pmax <= 4095:
            issues.append("configured_position_range_invalid")
        pending, alarm = read(69, 2)
        report["registered_instruction"] = pending
        if pending:
            issues.append("registered_instruction_pending")
        watchdog = read(98, 1)[0]
        report["bus_watchdog_raw"] = watchdog
        if watchdog == 255:
            issues.append("bus_watchdog_error")
        elif watchdog > 127:
            issues.append("bus_watchdog_invalid")
        # A zero movement flag does not rule out slow motion below the threshold.
        moving = read(122, 1)[0]
        obs = read(128, 8)
        velocity = int.from_bytes(obs[:4], "little", signed=True)
        position = int.from_bytes(obs[4:], "little", signed=True)
        report.update(moving_raw=moving, velocity_raw=velocity)
        if moving:
            issues.append("motion_review")
        if velocity:
            issues.append("velocity_review")
        supply = read(144, 3)
        v = int.from_bytes(supply[:2], "little")
        temp = supply[2]
        report.update(
            temp_C=temp,
            voltage_V=v / 10,
            configured_voltage_range_V=[vmin / 10, vmax / 10],
            configured_temp_limit_C=tlimit,
            torque_enable_raw=torque,
            position_ticks=position,
            hardware_error_raw=alarm,
        )
        if alarm:
            issues.append("hardware_error")
        if not (low <= v / 10 <= high and vmin <= v <= vmax):
            issues.append("voltage_outside_limits")
        elif v / 10 in (low, high) or v in (vmin, vmax):
            issues.append("voltage_margin_review")
        if not 0 < tlimit <= 100 or temp >= min(tlimit, temp_max):
            issues.append("temperature_limit")
        if not 0 <= position < 4096:
            issues.append("position_outside_single_turn_review_offset")
        elif not pmin <= position <= pmax:
            issues.append("position_outside_configured_limits")
        report["torque_end_raw"] = read(64, 1)[0]
        if report["torque_end_raw"] != 0:
            issues.append("torque_changed_during_snapshot")
    except (OSError, ValueError) as err:
        issues.append(str(err))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True)
    p.add_argument("--baud", type=int, required=True)
    p.add_argument("--servo", action="append", required=True, metavar="ID=MODEL")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    wanted = {}
    for item in a.servo:
        try:
            idx, model = item.split("=")
            idx = int(idx)
        except ValueError:
            p.error("Use ID=XL330-M288 or ID=XL430-W250")
        if not 0 <= idx <= 252 or idx in wanted or model not in MODELS:
            p.error("Unknown model or duplicate/invalid ID")
        wanted[idx] = model
    if a.baud not in BAUDS:
        p.error(
            "Unsupported baud for these models or the pinned Python SDK. Maximum 4 Mbps."
        )
    if a.out.exists() or a.out.is_symlink() or not a.out.parent.is_dir():
        p.error("Use a new output in an existing directory")
    from dynamixel_sdk import PortHandler
    from dynamixel_sdk.protocol2_packet_handler import Protocol2PacketHandler

    class ReadOnlyProtocol2(Protocol2PacketHandler):
        def txRxPacket(self, port, txpacket):
            # The SDK's readTxRx slices requested bytes before returning. Check
            # the de-stuffed Status length first to avoid padding or truncation.
            if txpacket[4] not in wanted or txpacket[7] not in (1, 2):
                raise OSError("unexpected_request")
            expected = (
                3 if txpacket[7] == 1 else int.from_bytes(txpacket[10:12], "little")
            )
            reply, result, error = super().txRxPacket(port, txpacket)
            if result == 0 and not (error & 0x7F):
                if (
                    len(reply) < expected + 11
                    or int.from_bytes(reply[5:7], "little") != expected + 4
                ):
                    raise OSError("unexpected_status_length")
            return reply, result, error

    port = PortHandler(a.device)
    handler = ReadOnlyProtocol2()
    try:
        # In the pinned SDK setBaudRate opens the port at the selected rate.
        if not port.setBaudRate(a.baud):
            raise OSError("Cannot open the specified U2D2 port and baud")
        results = [snapshot(handler, port, i, m) for i, m in wanted.items()]
    finally:
        if port.is_open:
            port.closePort()
    output = dict(
        time_monotonic=time.monotonic(),
        snapshot_only=True,
        baud=a.baud,
        authorizes_motion=False,
        servos=results,
    )
    with a.out.open("x", encoding="utf8") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output, ensure_ascii=False))
    return int(any(r["issues"] for r in results))


if __name__ == "__main__":
    sys.exit(main())
