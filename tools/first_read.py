"""One isolated, supervised, unloaded servo. Default is an offline exercise, never a scan."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
from datetime import datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "bench" / "tools"
RATES = {38400, 57600, 76800, 115200, 128000, 250000, 500000, 1000000}
XL_RATES = {9600, 57600, 115200, 1000000, 2000000, 3000000, 4000000}
MODELS = {"LEG": "STS3250", "NECK": "XL430-W250", "HEAD": "XL330-M288"}
RATED_V = {"LEG": (6, 12), "NECK": (6.5, 12), "HEAD": (3.7, 6)}
REVIEW_ISSUES = {
    "motion_review",
    "homing_offset_review",
    "position_offset_review",
    "velocity_review",
    "voltage_margin_review",
    "full_angle_feedback_review",
    "position_outside_single_turn_review_offset",
    "position_outside_configured_limits",
}


class Recheck(ValueError):
    """Pause for manual review. No fault diagnosis or automatic retry."""


WHEELS = {
    "dynamixel_sdk-3.8.4-py3-none-any.whl": "e5e837dad3a4cf497cd59fcd9d16396aec0013aa938e3f9c7cfba18e28b1828a",
    "pyserial-3.5-py2.py3-none-any.whl": "c4451db6ba391ca6ca299fb3ec7bae67a5c55dde170964c7a14ceefec02f2cf0",
}


def runtime(folder=None):
    """A portable edition may contain two pinned upstream wheels. No installation."""
    folder = ROOT / "wheels" if folder is None else Path(folder)
    cmd = [sys.executable, "-B"]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE", None)
    if folder.exists() or folder.is_symlink():
        paths = []
        for name, sha in WHEELS.items():
            path = folder / name
            if (
                not path.is_file()
                or path.is_symlink()
                or hashlib.sha256(path.read_bytes()).hexdigest() != sha
            ):
                raise ValueError("离线依赖不完整或校验失败。请核对原始压缩包。")
            paths.append(str(path))
        env["PYTHONPATH"] = os.pathsep.join(paths)
        cmd.append("-S")
    return cmd, env


def self_test():
    if not sys.platform.startswith("linux"):
        raise ValueError("虚拟串口演练需要 Linux。请使用 WSL 或 Jetson 本机。")
    cmd, env = runtime()
    summary = {"source": "synthetic_pty", "authorizes_motion": False}
    with tempfile.TemporaryDirectory(prefix="duck_pty_") as temp:
        for short, name in (
            ("LEG", "test_sts_loopback.py"),
            ("DXL", "test_head_health_pty.py"),
        ):
            path = Path(temp) / (short + ".json")
            res = subprocess.run(
                [*cmd, str(TOOLS / name), str(path)],
                env=env,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=25,
                encoding="utf-8",
                errors="replace",
            )
            if res.returncode or not path.is_file():
                raise ValueError(
                    short
                    + " 虚拟测试未完成。检查依赖及 Linux PTY。"
                    + res.stdout[-480:]
                )
            data = json.loads(path.read_text(encoding="utf-8"))
            reads = data["reads"] if short == "LEG" else data["read"]
            ping = 0 if short == "LEG" else data["ping"]
            if (
                data["writes"] != 0
                or not reads
                or (short == "DXL" and not data["test_pass"])
            ):
                raise ValueError(short + " 意外的指令统计。")
            summary[short] = {"read": reads, "ping": ping, "writes": 0}
    print(json.dumps(summary, ensure_ascii=False))
    print("PTY_OK | 仅虚拟串口。没有访问实体设备。")
    return summary


SERIAL_TTY = re.compile(r"/dev/tty(?:USB|ACM|CH343USB)[0-9]+")
SERIAL_ALIAS = re.compile(
    r"/dev/serial/by-(?:id|path)/[a-zA-Z0-9][a-zA-Z0-9_.:+@-]{0,254}"
)


def valid_port_name(s):
    """Accept one Linux serial node or one alias, never arbitrary descendants."""
    return isinstance(s, str) and bool(
        SERIAL_TTY.fullmatch(s) or SERIAL_ALIAS.fullmatch(s)
    )


def list_ports():
    """List filenames and links only. Never open device files."""
    entries = {}
    for pat in (
        "ttyUSB*",
        "ttyACM*",
        "ttyCH343USB*",
        "serial/by-id/*",
        "serial/by-path/*",
    ):
        for path in Path("/dev").glob(pat):
            try:
                end = path.resolve()
            except (OSError, RuntimeError):
                continue
            if (
                valid_port_name(str(path))
                and SERIAL_TTY.fullmatch(str(end))
                and end.is_char_device()
            ):
                entries[str(path)] = str(end)
    return entries


def port_token(port, end):
    """Catch common access errors without opening a UART. Not device identity."""
    if not valid_port_name(port) or not SERIAL_TTY.fullmatch(end):
        raise ValueError("端口格式异常。")
    try:
        target = Path(port).resolve(strict=True)
    except RuntimeError as exc:
        raise ValueError("端口链接异常。") from exc
    if str(target) != end:
        raise ValueError("端口目标改变。")
    meta = target.stat()
    if not stat.S_ISCHR(meta.st_mode):
        raise ValueError("目标不是字符设备。")
    if not os.access(port, os.R_OK | os.W_OK):
        raise ValueError("当前账号无读写权限，保持断电，请管理员核对端口权限。")
    return meta.st_dev, meta.st_ino, meta.st_rdev, meta.st_ctime_ns


def show_ports(ports):
    """Print each path separately. Never use a different alias on failure."""
    tokens = {}
    for name, end in sorted(ports.items()):
        try:
            tokens[name] = port_token(name, end)
        except (OSError, ValueError) as exc:
            print(name, "→", end, "｜暂停。", exc)
        else:
            print(name, "→", end, "｜权限初查可用。未打开，仍需核对占用和实物。")
    return tokens


def check_again(port, end, initial):
    if list_ports().get(port) != end or port_token(port, end) != initial:
        raise ValueError("USB 端口或节点变化。核对接线和端口后另开一轮。")


def validate(axis, model, ident, baud, volts, ports, port):
    if not re.fullmatch(r"[LR][0-4]|N[01]|H[012]", axis) or port not in ports:
        raise ValueError("轴位或端口不在本次清单内。")
    kind = "LEG" if axis[0] in "LR" else ("NECK" if axis[0] == "N" else "HEAD")
    if model != MODELS[kind]:
        raise ValueError("型号与机械位置不一致。")
    if type(ident) is not int or not 0 <= ident <= (253 if kind == "LEG" else 252):
        raise ValueError("只读一个已知 ID，禁止广播。")
    if type(baud) is not int or baud not in (RATES if kind == "LEG" else XL_RATES):
        if kind == "NECK" and baud == 4500000:
            raise ValueError(
                "XL430 有此档，随包 Python SDK 3.8.4 不支持 4.5 Mbps。保持断电，不改舵机配置。"
            )
        raise ValueError("波特率不在本工具支持的集合内。")
    lo, hi = RATED_V[kind]
    if (
        type(volts) not in (float, int)
        or not math.isfinite(volts)
        or not lo <= volts <= hi
    ):
        raise ValueError("实测电压超出型号范围。不要接电，复查实际版本和接线。")
    if volts in (lo, hi):
        raise Recheck("空载电压恰在额定边界，无法确认余量。保持断电，复核电源。")
    return kind


def read_args(kind, ident, baud, port, dest):
    if kind == "LEG":
        return [
            str(TOOLS / "read_sts.py"),
            "--stationary",
            "--port",
            port,
            "--ids",
            str(ident),
            "--baud",
            str(baud),
            "--seconds",
            "3",
            "--hz",
            "5",
            "--out",
            str(dest / "leg.csv"),
        ]
    if kind not in ("HEAD", "NECK"):
        raise ValueError("未知支路")
    return [
        str(TOOLS / "head_health.py"),
        "--device",
        port,
        "--baud",
        str(baud),
        "--servo",
        str(ident) + "=" + MODELS[kind],
        "--out",
        str(dest / "dxl.json"),
    ]


def review_only(kind, dest):
    """A missing file or an unrecognized/mixed failure must keep STOP."""
    if kind == "LEG":
        path = dest / "leg.metadata.json"
        if not path.is_file():
            return False
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("interrupted"):
            return False
        issues = meta.get("stop_reason", "").split(",")
    else:
        path = dest / "dxl.json"
        if not path.is_file():
            return False
        (row,) = json.loads(path.read_text(encoding="utf-8"))["servos"]
        issues = row["issues"]
    return bool(issues) and set(issues) <= REVIEW_ISSUES


def review_flags(positions, measured, no_load):
    """Display resolution only. Neither instrument accuracy nor a permitted voltage drop."""
    if not positions or not measured:
        raise ValueError("缺少位置或电压。")
    flags = []
    if min(positions) != max(positions):
        flags.append("position_drift_review")
    levels = [Decimal(str(v)) for v in measured]
    if max(levels) - min(levels) > Decimal("0.1"):
        flags.append("voltage_change_review")
    if any(abs(v - Decimal(str(no_load))) > Decimal("0.1") for v in levels):
        flags.append("meter_discrepancy_review")
    return flags


def homing_offset_matches(row):
    """DXL position mode. Compare stored signed value to the four bytes exactly."""
    value = row.get("homing_offset_raw")
    return (
        type(value) is int
        and -1024 <= value <= 1024
        and row.get("homing_offset_hex")
        == value.to_bytes(4, "little", signed=True).hex()
    )


def sts_offset_matches(config):
    """Older STS snapshots already include the two raw bytes in the config dump."""
    data = config.get("raw_hex")
    if not isinstance(data, str) or not re.fullmatch(r"[0-9a-f]{80}", data):
        return False
    value = int.from_bytes(bytes.fromhex(data[62:66]), "little")
    stored = config.get("position_offset_raw", value)
    return type(stored) is int and stored == value and 0 <= value <= 8191


def summarize(kind, dest, ident, baud=None):
    lo, hi = RATED_V[kind]
    if kind == "LEG":
        meta = json.loads((dest / "leg.metadata.json").read_text(encoding="utf-8"))
        with (dest / "leg.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f, strict=True))
        config = meta.get("config", {}).get(str(ident), {})
        zero = (
            "torque_enable_raw",
            "torque_error_raw",
            "torque_end_raw",
            "torque_end_error_raw",
            "reply_error_raw",
            "pending_write_raw",
            "status_raw",
            "moving_raw",
            "velocity_raw",
        )
        if not (
            meta["stationary_screen"] is True
            and meta["authorizes_motion"] is False
            and all(
                type(config.get(k)) is int
                for k in (
                    "id",
                    "baud_readback",
                    "mode",
                    "resolution",
                    "reply_error_raw",
                    "phase",
                    "lower_count",
                    "upper_count",
                )
            )
            and all(type(meta.get(k)) is int for k in ("baud", "errors", "records"))
            and sts_offset_matches(config)
            and config.get("id") == ident
            and config.get("baud_readback") == meta.get("baud")
            and meta.get("baud") in RATES
            and (baud is None or baud == meta["baud"])
            and config.get("mode") == 0
            and config.get("resolution") == 1
            and config.get("reply_error_raw") == 0
            and not config.get("phase", 16) & 16
            and 0 <= config["lower_count"] < config["upper_count"] <= 4095
            and meta["ids"] == [ident]
            and type(meta["ids"][0]) is int
            and meta["errors"] == 0
            and meta["records"] == len(rows)
            and not meta.get("interrupted")
            and not meta.get("stop_reason")
            and len(rows) >= 2
            and all(
                r["id"] == str(ident)
                and not r["error"]
                and not r["issues"]
                and all(r.get(k) == "0" for k in zero)
                and lo < float(r["voltage_V"]) < hi
                and config["lower_count"]
                <= int(r["position_raw"])
                <= config["upper_count"]
                for r in rows
            )
        ):
            raise ValueError("腿部记录缺少样本、被中断或出现异常。")
        return (
            [float(r["transaction_ms"]) for r in rows],
            [int(r["position_raw"]) for r in rows],
            [float(r["voltage_V"]) for r in rows],
        )
    report = json.loads((dest / "dxl.json").read_text(encoding="utf-8"))
    (r,) = report["servos"]
    pmin, pmax = r["configured_position_range"]
    zero = (
        "torque_enable_raw",
        "torque_end_raw",
        "registered_instruction",
        "hardware_error_raw",
        "moving_raw",
        "velocity_raw",
    )
    if (
        report["authorizes_motion"] is not False
        or report.get("snapshot_only") is not True
        or type(report.get("baud")) is not int
        or not all(
            type(r.get(k)) is int
            for k in (
                "id",
                "id_readback",
                "model_number",
                "baud_readback",
                "protocol_type",
                "position_ticks",
                "bus_watchdog_raw",
                *zero,
            )
        )
        or type(pmin) is not int
        or type(pmax) is not int
        or not homing_offset_matches(r)
        or r["id"] != ident
        or r["expected"] != MODELS[kind]
        or r.get("id_readback") != ident
        or r.get("model_number") != {"HEAD": 1200, "NECK": 1060}[kind]
        or r.get("baud_readback") != report.get("baud")
        or report.get("baud") not in XL_RATES
        or (baud is not None and baud != report["baud"])
        or r.get("protocol_type") != 2
        or not (0 <= pmin < pmax <= 4095 and pmin <= r["position_ticks"] <= pmax)
        or not lo < r["voltage_V"] < hi
        or not 0 <= r["bus_watchdog_raw"] <= 127
        or r["issues"] != []
        or any(r[k] != 0 for k in zero)
        or not isinstance(r["transactions_ms"], list)
        or not r["transactions_ms"]
        or not all(
            type(t) in (float, int) and math.isfinite(t) and t >= 0
            for t in r["transactions_ms"]
        )
    ):
        raise ValueError("头颈读数异常。")
    return r["transactions_ms"], [r["position_ticks"]], [r["voltage_V"]]


def live():
    if not sys.stdin.isatty() or not sys.platform.startswith("linux"):
        raise ValueError("仅支持本机 Linux 交互终端。不接受管道输入。")
    self_test()
    cmd, env = runtime()
    print("仅供独立脱载的单台舵机。先由实验室验过防护和硬切断，断电接线。")
    print("若已挂机构、无保护、端口被占用、设备不明或仍有其余舵机相连，按回车退出。")
    if (
        input("确认独立脱载、两人在场、可切动力、线序和电压已验，输入 ONE：").strip()
        != "ONE"
    ):
        raise ValueError("未确认前提，未发送查询。")
    ports = list_ports()
    if not ports:
        raise ValueError("当前没有可识别的 USB 串口，保持断电。")
    tokens = show_ports(ports)
    if not tokens:
        raise ValueError("无权限初查可用的端口。保持断电，核对账号和 USB。")
    port = input("填写本轮已核对的完整 USB 端口：").strip()
    if port not in tokens:
        raise ValueError("所选端口未通过权限初查。保持断电。")
    axis = input("位置标签，如轴表第一列：").strip().upper()
    model = input("按铭牌填写 STS3250、XL330-M288 或 XL430-W250：").strip().upper()
    ident = int(input("此前单独确认的 ID，十进制："))
    baud = int(input("此前确认的波特率："))
    volts = float(input("分支末端空载实测电压（V）："))
    kind = validate(axis, model, ident, baud, volts, ports, port)
    check_again(port, ports[port], tokens[port])
    dst = (
        ROOT
        / "private"
        / "first_read"
        / (axis + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    dst.mkdir(parents=True)
    print(
        "即将单台查询",
        axis,
        model,
        ident,
        baud,
        port,
        volts,
        "V。只读不会关断已经开启的动力。",
    )
    if (
        input(
            "完成独立台架复核后，按方案给该单台供电，异常立即硬切。无异常才输入 READ："
        ).strip()
        != "READ"
    ):
        raise ValueError("已取消。")
    check_again(port, ports[port], tokens[port])
    print("保存到", dst, flush=True)
    rc = subprocess.run(
        [*cmd, *read_args(kind, ident, baud, port, dst)], cwd=ROOT, env=env, timeout=10
    ).returncode
    print("请先按台架方案断动力，确认末端无电后才换线。")
    if rc:
        if rc == 1 and review_only(kind, dst):
            raise Recheck(
                "见错误行或 issues。非零速度、位置或边界读数需核对，不能据此判定损坏。"
            )
        raise ValueError("只读异常或资料不全，查看错误行或 issues，不要继续。")
    times, positions, measured = summarize(kind, dst, ident, baud)
    flags = review_flags(positions, measured, volts)
    if any(not math.isfinite(val) or val < 0 for val in times + measured):
        raise ValueError("读数或计时无效。")
    times.sort()

    def pt(p):
        return round(times[math.ceil(p * len(times)) - 1], 3)

    result = dict(
        axis=axis,
        model_entered=model,
        id_entered=ident,
        baud=baud,
        status="RECHECK" if flags else "READ_ONLY",
        review_flags=flags,
        identity_scope="STS revision only, SKU unverified"
        if kind == "LEG"
        else "DXL model number",
        voltage_scope="0.1 V display increment only. No transient or brownout test.",
        no_load_V=volts,
        readback_minmax_V=[min(measured), max(measured)],
        raw_position_range=[min(positions), max(positions)],
        requests=len(times),
        host_rtt_ms=dict(p50=pt(0.5), p95=pt(0.95), max=pt(1)),
        timing_scope="STS feedback only" if kind == "LEG" else "one mixed DXL snapshot",
        authorizes_motion=False,
    )
    with (dst / "review.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, ensure_ascii=False))
    print(
        "0.1 V 只表示回读步进，不能据此推断精度或允许压降。采样无法排除瞬间掉电和尖峰。"
    )
    if kind == "LEG":
        print("STS 只读到固件和版本字节，不能凭它们确认实际型号或批次。")
    if flags:
        raise Recheck(
            "查看 review.json。位置变动、回读变化或与空载表值相差超过一格需复核。不能据此判定损坏。"
        )
    print("READ_ONLY | 请人工对照铭牌、角度和电压。一次记录不能证明响应延迟或身份。")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--self-test",
        action="store_true",
        help="exercise both protocols on virtual ports only",
    )
    group.add_argument("--list", action="store_true", help="only list USB filenames")
    group.add_argument(
        "--single",
        action="store_true",
        help="supervised physical query of one unloaded unit",
    )
    a = ap.parse_args()
    if a.list:
        ports = list_ports()
        show_ports(ports)
        print(len(set(ports.values())), "个独立串口。枚举和权限初查均不打开串口。")
        return 0
    if not a.single and not a.self_test:
        print(
            "OFFLINE | 没有打开设备。使用 --list 只列 USB 端口。未完成防护和独立台架验收不接舵机。"
        )
        return 0
    try:
        if a.self_test:
            self_test()
        else:
            live()
    except Recheck as exc:
        print(
            "RECHECK | 若动力已接，先按独立台架方案切断，暂停复核。",
            exc,
            file=sys.stderr,
        )
        return 1
    except (
        KeyboardInterrupt,
        EOFError,
        ValueError,
        OSError,
        KeyError,
        TypeError,
        csv.Error,
        subprocess.TimeoutExpired,
    ) as exc:
        print("STOP | 若动力已接，先按独立台架方案切断。", exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
