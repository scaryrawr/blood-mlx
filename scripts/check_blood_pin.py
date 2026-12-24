#!/usr/bin/env python3
"""Keep staged workspace toolchains, CI compiler pins and docs in agreement."""

import argparse
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VERSION = r"[0-9]+\.[0-9]+\.[0-9]+"
COMPILER = ".github/blood-compiler.env"
WORKSPACES = ("workspace.blood", "stream-example/workspace.blood")
DOCS = ("README.md", "stream-example/README.md")
CHECKSUMS = {
    "BLOOD_SHA256_LINUX_X86_64",
    "BLOOD_SHA256_LINUX_ARM64",
    "BLOOD_SHA256_MACOS_ARM64",
}
FILES = (COMPILER, *WORKSPACES, *DOCS)


def check(files):
    pins = {}
    for line in files[COMPILER].splitlines():
        match = re.fullmatch(r"(BLOOD_[A-Z0-9_]+)=([a-z0-9.]+)", line)
        if not match or match.group(1) in pins:
            raise ValueError(f"invalid or duplicate compiler pin: {line!r}")
        pins[match.group(1)] = match.group(2)
    if pins.keys() != CHECKSUMS | {"BLOOD_VERSION"}:
        raise ValueError(f"{COMPILER}: missing or extra compiler pins")
    version = pins["BLOOD_VERSION"]
    if not re.fullmatch(VERSION, version):
        raise ValueError(f"{COMPILER}: invalid Blood version {version!r}")
    for name in sorted(CHECKSUMS):
        if not re.fullmatch(r"[0-9a-f]{64}", pins[name]):
            raise ValueError(f"invalid SHA-256 for {name}")

    for path in WORKSPACES:
        # Ignore line comments so a commented-out pin cannot satisfy the check.
        manifest = re.sub(r"//[^\n]*", "", files[path])
        toolchains = re.findall(r'\btoolchain\s*:\s*"([^"\n]*)"', manifest)
        declarations = re.findall(r"\btoolchain\s*:", manifest)
        if toolchains != [version] or len(declarations) != 1:
            raise ValueError(f'{path}: expected exactly one toolchain: "{version}" to match CI')
    for path in DOCS:
        versions = re.findall(rf"\bBlood ({VERSION})\b", files[path])
        if not versions or any(value != version for value in versions):
            raise ValueError(f"{path}: Blood requirement must match CI ({version})")


def staged(path):
    result = subprocess.run(
        ["git", "show", f":{path}"], cwd=ROOT, capture_output=True, text=True
    )
    if result.returncode:
        raise ValueError(f"cannot read staged {path}: {result.stderr.strip()}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", action="store_true", help="check disk edits instead of staged files")
    args = parser.parse_args()
    try:
        files = {
            path: (ROOT / path).read_text() if args.worktree else staged(path)
            for path in FILES
        }
        check(files)
    except (OSError, ValueError) as error:
        print(f"Blood pin check: {error}", file=sys.stderr)
        return 1
    print("Blood workspace, CI compiler and documentation pins match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
