"""Review tracked or staged text only. No network access or secret values printed."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAX_ITEM = 2 * 1024 * 1024
TEXT = {".md", ".py", ".c", ".xml", ".txt", ".yml", ".yaml", ".html", ".svg", ".csv"}
ALLOWED_CSV = {
    "bench/records/axes.csv",
    "edge/fall_pitch.csv",
    "edge/four_steps.csv",
    "examples/simulation/waves.csv",
    "examples/simulation/sensitivity.csv",
    *(
        f"sim/profiles/{name}{suffix}.csv"
        for name in ("level", "strip", "pulse")
        for suffix in ("", "_state")
    ),
}
RULES = {
    "local user path": r"(?i)(?:[a-z]:[\\/]+(?:users|documents and settings)[\\/]|/mnt/[a-z]/users/|/home/[a-z0-9_.-]+/|/Users/[a-z0-9_.-]+/|file://[a-zA-Z/])",
    "private key": r"-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----",
    "token-like string": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{36,}|sk-[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16})\b",
    "embedded URL credentials": r"https?://[^/\s@]+:[^/\s@]+@",
    "credential assignment": r"""(?i)\b(?:password|api_key|access_token|client_secret)\b\s*[=:]\s*['"][^'"\s]{6,}['"]""",
    "address-like literal": r"(?<![\d.])(?:192\.168|172\.(?:1[6-9]|2\d|3[01])|10\.\d{1,3})\.\d{1,3}\.\d{1,3}(?![\d.])",
    "personal email": r"\b[A-Za-z0-9.%_+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "unreviewed embedded binary": r"(?i)data:(?:image|application|audio|video)/[^;\s]+;base64,",
}
PATTERNS = {k: re.compile(v) for k, v in RULES.items()}


def reasons(name, data):
    p = PurePosixPath(name)
    if (
        p.is_absolute()
        or ".." in p.parts
        or any(
            part.lower()
            in {
                "private",
                "local",
                "runs",
                "logs",
                "captures",
                ".env",
                ".ssh",
                ".git",
                "downloads",
                "recordings",
                "node_modules",
                "__pycache__",
            }
            for part in p.parts
        )
    ):
        yield "non-public path"
    if p.suffix not in TEXT and name not in {".gitignore", ".gitattributes"}:
        yield "file type outside public list"
    if len(data) > MAX_ITEM or b"\0" in data:
        yield "large or binary file"
        return
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        yield "invalid text encoding"
        return
    for reason, pattern in PATTERNS.items():
        if pattern.search(content):
            yield reason
    if p.suffix == ".csv" and name not in ALLOWED_CSV:
        yield "unknown data table"
    if name == "bench/records/axes.csv":
        rows = list(csv.reader(io.StringIO(content)))
        if len(rows) != 16 or any(len(row) != 15 or any(row[4:]) for row in rows[1:]):
            yield "axis template is not blank"
    if name.endswith(".html") and re.search(
        r"(?i)<(?:script|iframe|img)[^>]*\bsrc\s*=\s*['\"]https?://", content
    ):
        yield "remote content in offline page"


def staged():
    def git(*args, stdin=None):
        return subprocess.run(
            ["git", *args], input=stdin, check=True, capture_output=True, cwd=ROOT
        ).stdout

    manifest = git("ls-files", "--stage", "-z").split(b"\0")
    files = []
    for record in manifest:
        if not record:
            continue
        header, raw = record.split(b"\t", 1)
        mode, oid, stage = header.split()
        if mode not in (b"100644", b"100755") or stage != b"0":
            raise ValueError("resolve index conflicts or non-regular files first")
        files.append((raw.decode("utf8"), oid))

    def batch(flag):
        return io.BytesIO(git("cat-file", flag, stdin=b"".join(oid + b"\n" for _, oid in files)))

    checks = batch("--batch-check")

    def header(src, oid):
        found, kind, length = src.readline().split()
        if found != oid or kind != b"blob" or int(length) > MAX_ITEM:
            raise ValueError("oversized or unexpected Git object")
        return int(length)

    for _, oid in files:
        header(checks, oid)
    data = batch("--batch")
    for name, oid in files:
        n = header(data, oid)
        raw = data.read(n)
        if len(raw) != n or data.read(1) != b"\n":
            raise ValueError("invalid git batch output")
        yield name, raw


def extracted(folder):
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError("refusing symbolic link")
        if p.is_file():
            if p.stat().st_size > MAX_ITEM:
                raise ValueError("file exceeds size limit")
            yield p.relative_to(folder).as_posix(), p.read_bytes()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extracted", type=Path, help="clean release folder without .git")
    a = cli.parse_args()
    total = size = bad = 0
    for name, data in extracted(a.extracted) if a.extracted else staged():
        total += 1
        size += len(data)
        for issue in reasons(name, data):
            bad += 1
            print(name, "|", issue)
    print("files", total, "bytes", size, "flagged", bad)
    return 1 if bad or not total else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError, csv.Error) as err:
        print("audit incomplete", type(err).__name__, file=sys.stderr)
        sys.exit(2)
