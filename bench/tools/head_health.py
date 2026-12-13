"""Read one preflight snapshot from known XL330/XL430 IDs on a dedicated U2D2 port."""

import argparse, json, sys, time
from pathlib import Path

MODELS = {"XL330-M288": (1200, 3.7, 6.0, 70), "XL430-W250": (1060, 6.5, 12.0, 72)}


def snapshot(handler, port, servo_id, name):
    report = dict(id=servo_id, expected=name, issues=[])
    issues = report["issues"]

    def transaction(call, *args):
        value, comm, err = call(port, servo_id, *args)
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

        limits = read(31, 5)
        tlimit = limits[0]
        vmax = int.from_bytes(limits[1:3], "little") * 0.1
        vmin = int.from_bytes(limits[3:5], "little") * 0.1
        torque = read(64, 1)[0]
        alarm = read(70, 1)[0]
        position = int.from_bytes(read(132, 4), "little", signed=True)
        supply = read(144, 3)
        v = int.from_bytes(supply[:2], "little") * 0.1
        temp = supply[2]
        report.update(
            temp_C=temp,
            voltage_V=round(v, 1),
            configured_voltage_range_V=[round(vmin, 1), round(vmax, 1)],
            configured_temp_limit_C=tlimit,
            torque_enable_raw=torque,
            position_ticks=position,
            hardware_error_raw=alarm,
        )
        if alarm:
            issues.append("hardware_error")
        if not (low - 1e-6 <= v <= high + 1e-6 and vmin - 1e-6 <= v <= vmax + 1e-6):
            issues.append("voltage_outside_limits")
        if not tlimit or temp >= min(tlimit, temp_max):
            issues.append("temperature_limit")
        if torque not in (0, 1):
            issues.append("invalid_torque_readback")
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
    if a.baud <= 0:
        p.error("Use the baud rate already configured on your head bus")
    if a.out.exists():
        p.error("Use a new output file")
    from dynamixel_sdk import PacketHandler, PortHandler

    port = PortHandler(a.device)
    handler = PacketHandler(2.0)
    try:
        if not port.openPort() or not port.setBaudRate(a.baud):
            raise OSError("Cannot open the specified U2D2 port and baud")
        results = [snapshot(handler, port, i, m) for i, m in wanted.items()]
    finally:
        port.closePort()
    output = dict(
        time_monotonic=time.monotonic(), snapshot_only=True, authorizes_motion=False, servos=results
    )
    with a.out.open("x", encoding="utf8") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output, ensure_ascii=False))
    return int(any(r["issues"] for r in results))


if __name__ == "__main__":
    sys.exit(main())
