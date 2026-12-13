"""Independent, local, read-only motion watchdog. Uses the same monotonic clock as the camera process."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from safety_guard import LEASE_S, LeaseReceiver


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".duck-", delete=False, mode="w", encoding="utf8"
    ) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, allow_nan=False, ensure_ascii=False)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    until = time.monotonic() + 0.025
    try:
        while True:
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if os.name != "nt" or time.monotonic() >= until:
                    raise
                time.sleep(0.001)
    finally:
        tmp.unlink(missing_ok=True)


def read(path):
    until = time.monotonic() + 0.025
    while True:
        try:
            return json.loads(path.read_text(encoding="utf8"))
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= until:
                raise
            time.sleep(0.001)


def monitor(inbox, status, session):
    receiver = LeaseReceiver(session)
    start = time.monotonic()
    while True:
        try:
            packet = read(inbox)
        except FileNotFoundError:
            packet = None
        except (OSError, ValueError, TypeError) as error:
            receiver.fault = (
                f"unreadable_command_{type(error).__name__}_{getattr(error, 'errno', None)}"
            )
            packet = None
        now = time.monotonic()
        if packet is not None:
            receiver.accept(now, packet)
        if not receiver.packet and now - start > 5.0:
            receiver.fault = receiver.fault or "producer_never_started"
        verdict = receiver.poll(now)
        publish(
            status,
            dict(
                session=session,
                action=verdict["action"],
                reason=verdict.get("reason"),
                checked_at=now,
                valid_until=now + LEASE_S,
                last_seq=receiver.packet["seq"] if receiver.packet else 0,
                accepted_action=receiver.packet["action"] if receiver.packet else None,
            ),
        )
        if receiver.fault:
            return
        time.sleep(0.01)


class Watchdog:
    """Launch before live task dispatch. Reading the result never extends a producer lease."""

    def __init__(self, directory, session):
        self.folder = Path(directory)
        self.inbox = self.folder / "intent.json"
        self.status = self.folder / "watchdog.json"
        self.session = session
        self.process = None
        self.fault = None
        self.stop_sent = False

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=False)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            str(self.inbox),
            str(self.status),
            "--session",
            self.session,
        ]
        self.process = subprocess.Popen(
            cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        until = time.monotonic() + 4.0
        try:
            while time.monotonic() < until:
                if self.process.poll() is not None:
                    raise RuntimeError("Independent watchdog stopped at startup")
                if self.status.exists():
                    return self
                time.sleep(0.01)
            raise RuntimeError("Independent watchdog did not start")
        except BaseException:
            self.process.terminate()
            self.process.wait(timeout=3)
            raise

    def send(self, packet):
        # This is a simulation/observer boundary. A future actuator must independently run the
        # receiver at control rate and reject out-of-date watchdog health on the same clock.
        try:
            if self.fault is not None:
                raise RuntimeError(self.fault)
            state = read(self.status)
            now = time.monotonic()
            if (
                state.get("session") != self.session
                or state.get("action") == "stop"
                or self.process.poll() is not None
                or not state["checked_at"] <= now < state["valid_until"]
            ):
                reason = state.get("reason") if state.get("action") == "stop" else "watchdog_offline"
                raise RuntimeError(reason)
            publish(self.inbox, packet)
            if packet["action"] == "stop":
                self.stop_sent = True
                return packet
            while time.monotonic() < packet["expires_at"]:
                ack = read(self.status)
                now = time.monotonic()
                if (
                    ack.get("action") == "stop"
                    or ack.get("session") != self.session
                    or self.process.poll() is not None
                    or now >= ack["valid_until"]
                ):
                    raise RuntimeError(ack.get("reason") or "watchdog_offline")
                if (
                    ack["last_seq"] == packet["seq"]
                    and ack["accepted_action"] == packet["action"]
                    and now < packet["expires_at"]
                ):
                    return packet
                time.sleep(0.002)
            raise RuntimeError("watchdog_ack_timeout")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
            self.fault = self.fault or str(e)
            return dict(action="stop", reason="watchdog:" + self.fault, intent_only=True)

    def __exit__(self, *exc):
        if self.process is None:
            return
        now = time.monotonic()
        try:
            if self.process.poll() is None:
                # A same-session stop cancels pending targets even on clean exit.
                if not self.stop_sent:
                    publish(
                        self.inbox,
                        dict(
                            session=self.session,
                            seq=2**62,
                            issued_at=now,
                            expires_at=now + LEASE_S,
                            action="stop",
                            reason="session_closed",
                            intent_only=True,
                        ),
                    )
                self.process.wait(timeout=1.0)
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inbox", type=Path)
    parser.add_argument("status", type=Path)
    parser.add_argument("--session", required=True)
    args = parser.parse_args()
    if args.inbox.resolve() == args.status.resolve():
        parser.error("Separate command and status files are required")
    if args.status.exists():
        parser.error("Use a fresh status file for each session")
    monitor(args.inbox, args.status, args.session)
