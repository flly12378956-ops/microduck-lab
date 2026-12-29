"""Offline protocol tests, including an official READ example. No serial import."""

import json

import read_sts as s


def raises(call):
    try:
        call()
    except (ValueError, TimeoutError):
        return
    raise AssertionError("Expected invalid packet to be rejected")


def main():
    assert s.read_packet(1, 56, 2) == bytes.fromhex("ffff0104023802be")
    assert s.decode_response(bytes.fromhex("ffff0104001805dd"), 1, 2) == (
        0,
        bytes.fromhex("1805"),
    )
    raises(lambda: s.read_packet(254, 56, 2))
    raises(lambda: s.decode_response(bytes.fromhex("ffff0104001805dc"), 1, 2))
    raises(lambda: s.decode_response(bytes.fromhex("ffff0104001805dd"), 2, 2))
    raises(lambda: s.decode_response(bytes.fromhex("ffff0104001805"), 1, 2))
    conf = bytearray(40)
    conf[5] = 1
    conf[11:13] = (4095).to_bytes(2, "little")
    conf[30] = 1
    for i, baud in enumerate(
        (1000000, 500000, 250000, 128000, 115200, 76800, 57600, 38400)
    ):
        conf[6] = i
        assert s.decode_config(conf)["baud_readback"] == baud
    conf[6] = 8
    assert s.decode_config(conf)["baud_readback"] is None
    conf[6] = 0
    config = s.decode_config(conf)
    assert config["model_confirmed"] is False
    data = bytearray(15)
    data[0:2] = (2048).to_bytes(2, "little")
    data[6] = 110
    data[7] = 31
    data[13:15] = (0x8002).to_bytes(2, "little")
    decoded = s.decode_feedback(data, config)
    assert (
        decoded["encoder_degrees"] == 180
        and decoded["voltage_V"] == 11
        and decoded["current_mA"] == -13
    )
    config["phase"] = 32
    assert s.decode_feedback(data, config)["current_mA"] is None
    config["phase"] = 16
    assert s.decode_feedback(data, config)["encoder_degrees"] is None
    config["phase"] = 0
    config["upper_count"] = 0
    assert s.decode_feedback(data, config)["encoder_degrees"] is None
    config["upper_count"] = 4095
    config["mode"] = 3
    assert s.decode_feedback(data, config)["encoder_degrees"] is None

    class Fake:
        def __init__(self):
            self.response = bytearray.fromhex("ffff0104001805dd")
            self.sent = []

        def reset_input_buffer(self):
            pass

        def write(self, b):
            self.sent.append(b)
            return len(b)

        def read(self, n):
            b = bytes(self.response[:n])
            del self.response[:n]
            return b

    port = Fake()
    assert s.read_registers(port, 1, 56, 2)[:2] == (0, bytes.fromhex("1805"))
    assert all(packet[4] == 2 for packet in port.sent)
    noise = Fake()
    noise.response[:0] = bytearray.fromhex("ffff0204001805dc")
    raises(lambda: s.read_registers(noise, 1, 56, 2))
    output = dict(
        passed=True,
        real_hardware_tested=False,
        hardware_commands_sent=0,
        scope="Official packet example, corruption/ID/length rejection, decoding and fake transport; no real serial device",
    )
    print(json.dumps(output))


if __name__ == "__main__":
    main()
