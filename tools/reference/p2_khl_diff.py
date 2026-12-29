"""P2 differential comparator: legacy KHL1 worker / `scripts/layout` vs `manga_remake.layout`."""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

import numpy as np

from tools.reference.comparator import blend_soft_alpha_exact, compare_masks
from tools.reference.khl_capture import (
    FLAG_ALIGN_OPTIONS,
    FLAG_NATIVE_TOP,
    FLAG_NATIVE_TOP_PRIOR,
    FLAG_ROMA,
    _load_legacy_mask_module,
    _pack_khl_request,
)
from tools.reference.synthetic_gen import (
    COVERAGE_MODES,
    build_grayscale_matrix_cases,
    build_synthetic_scenarios,
)

KHL_MAGIC = b"KHL1"


def _load_new_mask_module() -> Any:
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from manga_remake.layout import mask as new_mask

    return new_mask


def run_function_level_replay_diff(rs_root: Path) -> dict[str, Any]:
    """Compare legacy `$R/scripts/layout/mask.py::compose` vs `manga_remake.layout.mask::compose`."""
    old_mask = _load_legacy_mask_module(rs_root)
    new_mask = _load_new_mask_module()
    scenarios = build_synthetic_scenarios()
    gray_cases = build_grayscale_matrix_cases()

    mismatches: list[dict[str, Any]] = []
    checked = 0
    for name, sample in sorted(scenarios.items()):
        for mode, mode_name in COVERAGE_MODES:
            checked += 1
            m_old, t_old = old_mask.compose(
                sample.base,
                sample.top,
                sample.raw_objs,
                sample.top_objs,
                sample.prior,
                valid_bounds=sample.valid_bounds,
                mask_coverage=mode,
            )
            m_new, t_new = new_mask.compose(
                sample.base,
                sample.top,
                sample.raw_objs,
                sample.top_objs,
                sample.prior,
                valid_bounds=sample.valid_bounds,
                mask_coverage=mode,
            )
            md = compare_masks(m_old, m_new)["diff_pixels"]
            td = compare_masks(t_old, t_new)["diff_pixels"]
            if md != 0 or td != 0:
                mismatches.append(
                    {"case": f"{name}:{mode_name}", "mask_diff_px": md, "text_diff_px": td}
                )

    for idx, case in enumerate(gray_cases):
        checked += 1
        m_old, t_old = old_mask.compose(
            case.base, case.top, case.raw_objs, case.top_objs, case.prior, mask_coverage=case.mode
        )
        m_new, t_new = new_mask.compose(
            case.base, case.top, case.raw_objs, case.top_objs, case.prior, mask_coverage=case.mode
        )
        md = compare_masks(m_old, m_new)["diff_pixels"]
        td = compare_masks(t_old, t_new)["diff_pixels"]
        if md != 0 or td != 0:
            mismatches.append(
                {"case": f"gray_{idx}_{case.gray}_{case.mode_name}", "mask_diff_px": md, "text_diff_px": td}
            )

    return {
        "passed": len(mismatches) == 0 and checked > 0,
        "checked_cases": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:10],
    }


def _decode_khl_response(raw_bytes: bytes, w: int, h: int) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]:
    if len(raw_bytes) < 16:
        raise ValueError(f"truncated KHL1 response header: {len(raw_bytes)}")
    magic, gpu_flag, raw_objs, top_objs = struct.unpack("<4sIII", raw_bytes[:16])
    if magic != KHL_MAGIC:
        raise ValueError(f"bad KHL1 magic: {magic!r}")
    top_size = w * h * 3
    mask_size = w * h
    offset = 16
    top = np.frombuffer(raw_bytes[offset:offset + top_size], dtype=np.uint8).reshape(h, w, 3).copy()
    offset += top_size
    mask = np.frombuffer(raw_bytes[offset:offset + mask_size], dtype=np.uint8).reshape(h, w).copy()
    offset += mask_size
    text = np.frombuffer(raw_bytes[offset:offset + mask_size], dtype=np.uint8).reshape(h, w).copy()
    return int(gpu_flag), int(raw_objs), int(top_objs), top, mask, text


def run_khl1_vs_direct_diff(
    rs_root: Path,
    models_dir: Path,
    base_rgb: np.ndarray,
    top_rgb: np.ndarray,
    prior: np.ndarray,
    top_prior: np.ndarray | None,
    options_bytes: bytes,
    *,
    use_roma: bool = True,
    py_exe: str | None = None,
    service: Any | None = None,
) -> dict[str, Any]:
    """Send identical request to legacy KHL1 worker and direct `LayoutInferenceService`."""
    import os

    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from manga_remake.inference.layout_service import LayoutInferenceService

    h, w = int(base_rgb.shape[0]), int(base_rgb.shape[1])
    th, tw = int(top_rgb.shape[0]), int(top_rgb.shape[1])
    flags = FLAG_NATIVE_TOP | FLAG_ALIGN_OPTIONS | (FLAG_ROMA if use_roma else 0)
    if top_prior is not None:
        flags |= FLAG_NATIVE_TOP_PRIOR

    payload = _pack_khl_request(base_rgb, top_rgb, prior, options_bytes, use_roma=use_roma, top_prior=top_prior)
    worker_script = rs_root / "scripts" / "koharu_layout.py"
    env = dict(**os.environ)
    env["MANGA_MODELS_DIR"] = str(models_dir)
    env["MANGA_KOHARU_WEIGHTS"] = str(models_dir / "koharu.safetensors")
    env["MANGA_ROMA_WEIGHTS"] = str(models_dir / "roma.pt")
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [py_exe or sys.executable, str(worker_script)],
        input=payload,
        capture_output=True,
        env=env,
        timeout=180,
    )
    if proc.returncode != 0:
        return {
            "passed": False,
            "error": f"legacy KHL1 worker failed rc={proc.returncode}",
            "stderr_tail": proc.stderr.decode("utf-8", errors="replace")[-600:],
        }
    khl_gpu, khl_raw_objs, khl_top_objs, khl_top, khl_mask, khl_text = _decode_khl_response(proc.stdout, w, h)

    own_service = service is None
    active_service = LayoutInferenceService(models_dir=models_dir) if own_service else service
    try:
        direct = active_service.run_layout_page(
            base_rgb,
            top_rgb,
            prior,
            top_prior=top_prior,
            flags=flags,
            options_bytes=options_bytes,
        )
        detector_load_count = int(active_service.detector_load_count)
        roma_load_count = int(active_service.roma_load_count)
    finally:
        if own_service:
            active_service.release_all()

    blended = blend_soft_alpha_exact(base_rgb, direct.top, direct.mask)
    changed_px = int(np.count_nonzero(np.any(blended != base_rgb, axis=2)))
    top_diff_px = int(np.count_nonzero(np.any(khl_top != direct.top, axis=2)))
    mask_diff_px = int(compare_masks(khl_mask, direct.mask)["diff_pixels"])
    text_diff_px = int(compare_masks(khl_text, direct.text)["diff_pixels"])
    passed = (
        khl_gpu == direct.gpu_flag
        and khl_raw_objs == direct.raw_objs
        and khl_top_objs == direct.top_objs
        and top_diff_px == 0
        and mask_diff_px == 0
        and text_diff_px == 0
    )
    return {
        "passed": passed,
        "flags": flags,
        "native_top_hw": [th, tw],
        "options_hex": options_bytes.hex(),
        "gpu_flag": {"khl1": khl_gpu, "direct": direct.gpu_flag},
        "raw_objs": {"khl1": khl_raw_objs, "direct": direct.raw_objs},
        "top_objs": {"khl1": khl_top_objs, "direct": direct.top_objs},
        "top_diff_px": top_diff_px,
        "mask_diff_px": mask_diff_px,
        "text_diff_px": text_diff_px,
        "changed_px": changed_px,
        "detector_load_count": detector_load_count,
        "roma_load_count": roma_load_count,
        "direct_route": direct.route,
        "direct_device": direct.actual_device,
    }
