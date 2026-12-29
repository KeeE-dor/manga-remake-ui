"""Standalone Python benchmark driver (run under bundled `<pkg>/python/python.exe -I -B -X utf8`).

Synthetic pages only. Measures:
- Cold startup (when invoked with `--cold-only` in a fresh process)
- Warmup + N hot rounds separating decode, compute, and write times
- Full-page cache hit and TextOnly <-> PlainBubble mode-switch cache latency
- Process peak RSS and PyTorch peak GPU allocated/reserved bytes
"""

from __future__ import annotations

import time

_PROC_START = time.perf_counter()

import argparse
import ctypes
from dataclasses import replace
import json
import os
from pathlib import Path
import runpy
import sys


def _peak_rss_bytes() -> int:
    stats = (ctypes.c_size_t * 16)()
    stats[0] = 72
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(stats), 72):
        return 0
    return int(stats[1])


def _parse_args() -> argparse.Namespace:
    cli = argparse.ArgumentParser()
    cli.add_argument("--package", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), required=True)
    cli.add_argument("--rounds", type=int, default=3)
    cli.add_argument("--cold-only", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    return cli.parse_args()


def main() -> int:
    args = _parse_args()
    pkg = args.package.resolve()
    fixture = args.fixture.resolve()
    force_cpu = args.device == "cpu"
    runpy.run_path(str(pkg / "boot.py"))["setup"](force_cpu=force_cpu)

    from manga_remake.application.flow import decode
    from manga_remake.application.workflow import Workspace
    from manga_remake.domain.config import ConfigV2, MaskCoverageMode
    from manga_remake.pipeline import CancelToken
    from manga_remake.storage.files import image_bytes
    import torch

    cfg = ConfigV2()
    cfg = replace(
        cfg,
        resource=replace(cfg.resource, use_gpu_directml=not force_cpu),
        mask=replace(cfg.mask, koharu_layout=True, roma_refine=True, tiled_inference=False),
    )
    work = Workspace(cfg)
    pairs, _ = work.match(fixture / "base", fixture / "translation", "name")
    startup_s = time.perf_counter() - _PROC_START

    if args.cold_only:
        payload = {
            "cold_only": True,
            "device_requested": args.device,
            "startup_s": startup_s,
            "pages_scanned": len(pairs),
            "peak_rss": _peak_rss_bytes(),
        }
        work.close()
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    out_dir = fixture / f"python_{args.device}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force_cpu and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 1 warmup page so model loading is excluded from timed hot rounds.
    work.runner.recompute = "align.geometry"
    work.render_inputs(pairs[0], CancelToken(), decode(pairs[0]))

    samples = []
    observed_devices: set[str] = set()
    for rnd in range(args.rounds):
        for idx, pair in enumerate(pairs):
            work.runner.recompute = "align.geometry"
            t0 = time.perf_counter()
            pixels = decode(pair)
            t1 = time.perf_counter()
            out = work.render_inputs(pair, CancelToken(), pixels)
            t2 = time.perf_counter()
            dest = out_dir / f"r{rnd}_p{idx}.png"
            dest.write_bytes(image_bytes(out.layers.flattened))
            t3 = time.perf_counter()
            observed_devices.update(r.device for r in out.reports)
            samples.append({
                "round": rnd,
                "page_index": idx,
                "decode_s": t1 - t0,
                "compute_s": t2 - t1,
                "write_s": t3 - t2,
                "total_s": t3 - t0,
                "width": int(out.layers.flattened.shape[1]),
                "height": int(out.layers.flattened.shape[0]),
            })

    # Full-page cache hit timings (3 rounds x all pages).
    cache_hit_ms = []
    work.runner.recompute = None
    for _ in range(args.rounds):
        for pair in pairs:
            pixels = decode(pair)
            t0 = time.perf_counter()
            out = work.render_inputs(pair, CancelToken(), pixels)
            t1 = time.perf_counter()
            assert all(r.cache_hit for r in out.reports), "Expected full cache hit"
            cache_hit_ms.append((t1 - t0) * 1000.0)

    # Mode-switch cache latency (TextOnly <-> PlainBubble on page 0).
    mode_switch_ms = []
    pixels0 = decode(pairs[0])
    for i in range(6):
        mode = MaskCoverageMode.PLAIN_BUBBLE if i % 2 == 0 else MaskCoverageMode.TEXT_ONLY
        work.runner.config = replace(work.runner.config, mask=replace(work.runner.config.mask, mask_coverage=mode))
        t0 = time.perf_counter()
        out = work.render_inputs(pairs[0], CancelToken(), pixels0)
        t1 = time.perf_counter()
        assert out.reports[0].cache_hit and out.reports[1].cache_hit, "Align/layout must hit cache on mode switch"
        mode_switch_ms.append((t1 - t0) * 1000.0)

    gpu_peak_alloc = int(torch.cuda.max_memory_allocated()) if (not force_cpu and torch.cuda.is_available()) else 0
    gpu_peak_reserved = int(torch.cuda.max_memory_reserved()) if (not force_cpu and torch.cuda.is_available()) else 0
    work.close()
    gpu_after_close = int(torch.cuda.memory_allocated()) if (not force_cpu and torch.cuda.is_available()) else 0

    payload = {
        "device_requested": args.device,
        "observed_devices": sorted(observed_devices),
        "startup_s": startup_s,
        "page_count": len(pairs),
        "rounds": args.rounds,
        "samples": samples,
        "cache_hit_ms": cache_hit_ms,
        "mode_switch_ms": mode_switch_ms,
        "peak_rss": _peak_rss_bytes(),
        "gpu_peak_allocated": gpu_peak_alloc,
        "gpu_peak_reserved": gpu_peak_reserved,
        "gpu_after_close": gpu_after_close,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
