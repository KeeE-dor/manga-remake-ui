#!/usr/bin/env python3
"""Run one real Koharu/RoMa worker request on the CI runner and surface worker stderr."""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import time
from pathlib import Path

from PIL import Image


def run_probe(python: str, repo: Path, raw_path: Path, top_path: Path, log_path: Path) -> None:
    base = Image.open(raw_path).convert("RGB")
    top = Image.open(top_path).convert("RGB").resize(base.size)
    width, height = base.size
    env = os.environ.copy()
    env.update(
        {
            "MANGA_KOHARU_WEIGHTS": str((repo / "models" / "koharu.safetensors").resolve()),
            "MANGA_ROMA_WEIGHTS": str((repo / "models" / "roma.pt").resolve()),
            "MANGA_MODELS_DIR": str((repo / "models").resolve()),
        }
    )
    command = [python, "-I", "-u", str(repo / "scripts" / "koharu_layout.py")]
    stderr_path = log_path.resolve()
    with open(stderr_path, "wb") as err_file:
        child = subprocess.Popen(
            command,
            cwd=repo,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_file,
        )
        started = time.time()
        try:
            child.stdin.write(struct.pack("<III", width, height, 1))
            child.stdin.write(base.tobytes())
            child.stdin.write(top.tobytes())
            child.stdin.write(bytes(width * height))
            child.stdin.flush()
            header = child.stdout.read(16)
            if len(header) != 16:
                raise RuntimeError(f"worker exited early (code={child.poll()})")
            magic, gpu, raw_objs, top_objs = struct.unpack("<4sIII", header)
            if magic != b"KHL1":
                raise RuntimeError(f"bad magic: {magic!r}")
            for size in (width * height * 3, width * height, width * height):
                if len(child.stdout.read(size)) != size:
                    raise RuntimeError("truncated worker response")
            elapsed_ms = int((time.time() - started) * 1000)
            print(f"KHL1 OK gpu={gpu} raw_objs={raw_objs} top_objs={top_objs} elapsed_ms={elapsed_ms}")
            if not gpu:
                raise RuntimeError("Koharu/RoMa worker did not run on MPS")
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
            print(f"----- worker stderr ({stderr_path}) -----")
            print(stderr_path.read_text(encoding="utf-8", errors="replace")[-8000:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--top", required=True, type=Path)
    parser.add_argument("--log", type=Path, default=Path("koharu_worker_probe.stderr.log"))
    args = parser.parse_args()
    run_probe(args.python, args.repo.resolve(), args.raw, args.top, args.log)


if __name__ == "__main__":
    main()
