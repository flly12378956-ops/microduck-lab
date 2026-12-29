"""Exercise the actual stationary STS reader over an isolated Linux pseudo-terminal."""

import argparse
import io
import json
import os
import pty
import select
import tempfile
import threading
from contextlib import redirect_stdout
from pathlib import Path

import read_sts


def run():
    master, client = pty.openpty()
    seen = []
    stop = threading.Event()
    mem = bytearray(72)
    mem[:7] = bytes([1, 2, 0, 3, 4, 7, 0])  # Synthetic firmware/revision, 1 Mbps.
    mem[11:13] = (4095).to_bytes(2, "little")
    mem[13:16] = bytes([70, 120, 60])
    mem[30] = 1
    mem[31:33] = bytes.fromhex("3412")
    mem[56:58] = (2034).to_bytes(2, "little")
    mem[62:64] = bytes([90, 29])
    errors = []
    config = {"reply": 0, "torque_reads": 0, "flip": False}

    def serve():
        buf = bytearray()
        try:
            while not stop.is_set():
                if not select.select([master], [], [], 0.05)[0]:
                    continue
                buf.extend(os.read(master, 512))
                while len(buf) >= 8:
                    frame = bytes(buf[:8])
                    del buf[:8]
                    seen.append((frame[4], frame[5], frame[6]))
                    if (
                        frame[:5] != bytes.fromhex("ffff070402")
                        or sum(frame[2:]) % 256 != 255
                    ):
                        raise AssertionError("not the expected unicast READ")
                    addr, count = frame[5:7]
                    if (addr, count) not in ((0, 40), (40, 1), (56, 15)):
                        raise AssertionError("unexpected address")
                    if config["reply"] == -1 and addr == 56:
                        continue
                    status = config["reply"] if addr == 56 else 0
                    payload = mem[addr : addr + count]
                    if addr == 40:
                        config["torque_reads"] += 1
                        if config["flip"] and config["torque_reads"] == 2:
                            payload[0] = 1
                    body = bytes((7, count + 2, status)) + payload
                    os.write(master, b"\xff\xff" + body + bytes([~sum(body) & 255]))
        except BaseException as e:
            errors.append(type(e).__name__)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    cases = {}
    try:
        with tempfile.TemporaryDirectory() as root:

            def take(name, reason="", address=None, value=1):
                path = Path(root) / (name + ".csv")
                config["torque_reads"] = 0
                if address is not None:
                    previous = mem[address]
                    mem[address] = value
                try:
                    with redirect_stdout(io.StringIO()):
                        rc = read_sts.main(
                            [
                                "--stationary",
                                "--port",
                                os.ttyname(client),
                                "--baud",
                                "1000000",
                                "--ids",
                                "7",
                                "--seconds",
                                "0.04",
                                "--hz",
                                "20",
                                "--out",
                                str(path),
                            ]
                        )
                    meta = json.loads(
                        path.with_suffix(".metadata.json").read_text(encoding="utf8")
                    )
                    assert (
                        meta["authorizes_motion"] is False and meta["stationary_screen"]
                    )
                    assert meta["records"] == 1 and rc == int(bool(reason)), (
                        name,
                        meta,
                    )
                    if name in ("baseline", "offset"):
                        assert meta["config"]["7"][
                            "position_offset_raw"
                        ] == int.from_bytes(mem[31:33], "little")
                    why = meta.get("stop_reason", "")
                    assert reason in why if reason else not why, (name, why)
                    cases[name] = why or "read_only"
                finally:
                    if address is not None:
                        mem[address] = previous

            take("baseline")
            take("offset", "position_offset_review", 32, 32)
            take("torque", "torque_not_confirmed_off", 40)
            take("damping", "torque_not_confirmed_off", 40, 2)
            take("mode", "review_mode_or_limits", 33, 3)
            take("resolution", "review_mode_or_limits", 30, 4)
            take("status", "device_error", 65, 8)
            take("temperature", "temperature_limit", 63, 70)
            take("low_voltage", "voltage_outside_limits", 62, 40)
            take("pending", "pending_write_or_motion", 64)
            take("motion", "pending_write_or_motion", 66)
            take("hidden_speed", "velocity_review", 58)
            take("full_angle", "full_angle_feedback_review", 18, 16)
            take("wrong_baud", "baud_mismatch", 6, 6)
            take("invalid_baud", "baud_mismatch", 6, 8)
            take("low_boundary", "voltage_margin_review", 62, 60)
            take("high_boundary", "voltage_margin_review", 62, 120)
            take("equal_limits", "voltage_outside_limits", 15, 120)
            take("invalid_setting", "voltage_outside_limits", 14, 255)
            take("illegal_temp_limit", "temperature_limit", 13, 255)
            config["flip"] = True
            take("late_torque", "torque_not_confirmed_off")
            config["flip"] = False
            config["reply"] = 4
            take("alarm_frame", "device_error")
            config["reply"] = -1
            take("lost_packet", "no valid READ reply")
    finally:
        stop.set()
        thread.join(timeout=1)
        os.close(client)
        os.close(master)
    assert not errors and seen and {op for op, _, _ in seen} == {2}
    return dict(
        source="synthetic_pty",
        reads=len(seen),
        writes=0,
        cases=cases,
        authorizes_motion=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if not __debug__:
        cli.error("Enable assertions")
    results = run()
    with args.output.open("x", encoding="utf8") as dst:
        json.dump(results, dst, indent=2)
    print("STS PTY |", len(results["cases"]), "cases | READ only")
