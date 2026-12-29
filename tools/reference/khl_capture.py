"""Read-only adapter for legacy scripts/layout/mask.py and KHL1 worker capture."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Iterator

import cv2
import numpy as np

from tools.reference.comparator import blend_soft_alpha_exact, compare_masks
from tools.reference.synthetic_gen import (
    COVERAGE_MODES,
    build_grayscale_matrix_cases,
    build_synthetic_scenarios,
)

TARGET_PAGE_IDS: tuple[str, ...] = ("005", "006", "017", "023", "025", "045", "120")
FLAG_ROMA = 1
FLAG_NATIVE_TOP = 4
FLAG_ALIGN_OPTIONS = 8
FLAG_NATIVE_TOP_PRIOR = 1 << 4
KHL_MAGIC = b"KHL1"
KHL_HEADER_SIZE = 16
KHL_LOG_PREFIX = "@KHL_LOG "
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
KHL_LOG_FIELDS: tuple[str, ...] = (
    "raw_ms", "roma_ms", "top_ms", "compose_ms", "total_ms",
    "mode", "p90_res", "grad_before", "grad_after", "in_bounds_pct",
    "panel_hits", "rim_trim_px", "recovered_ink_px", "oob_plain_px",
    "tone_status", "device",
)


@contextmanager
def _legacy_scripts_path(rs_root: Path) -> Iterator[None]:
    scripts_dir = str((rs_root / "scripts").resolve())
    inserted = scripts_dir not in sys.path
    if inserted:
        sys.path.insert(0, scripts_dir)
    try:
        yield
    finally:
        if inserted and scripts_dir in sys.path:
            sys.path.remove(scripts_dir)


def _load_legacy_mask_module(rs_root: Path) -> Any:
    with _legacy_scripts_path(rs_root):
        return importlib.import_module("layout.mask")


def run_grayscale_matrix_reference(rs_root: Path) -> dict[str, Any]:
    """Run all 88 grayscale matrix cases against legacy layout.mask.compose()."""
    mask_mod = _load_legacy_mask_module(rs_root)
    cases = build_grayscale_matrix_cases()
    t0 = time.perf_counter()
    core_ok = 0
    core_total = 0
    boundary_records: list[dict[str, Any]] = []
    core_failures: list[dict[str, Any]] = []
    for case in cases:
        mask, _ = mask_mod.compose(
            case.base, case.top, case.raw_objs, case.top_objs, case.prior, mask_coverage=case.mode
        )
        blank_any = bool(mask[case.blank_paper_slice].any())
        raw_all = bool(mask[case.glyph_mask].all())
        top_all = bool(mask[case.top_glyph_slice].all())
        rec = {
            "group": case.group,
            "gray": case.gray,
            "source": case.source,
            "mode": case.mode_name,
            "blank_paper_covered": blank_any,
            "raw_glyph_all_covered": raw_all,
            "top_glyph_all_covered": top_all,
        }
        if case.group == "core":
            core_total += 1
            if (not blank_any) and raw_all and top_all:
                core_ok += 1
            else:
                core_failures.append(rec)
        else:
            boundary_records.append(rec)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "passed": core_ok == core_total and core_total == 76 and len(boundary_records) == 12,
        "core_passed": core_ok,
        "core_total": core_total,
        "boundary_total": len(boundary_records),
        "total_cases": core_total + len(boundary_records),
        "elapsed_ms": elapsed_ms,
        "core_failures": core_failures,
        "boundary_results": boundary_records,
    }


def _replay_once(mask_mod: Any, sample: Any, mode: int) -> tuple[np.ndarray, np.ndarray]:
    mask, _ = mask_mod.compose(
        sample.base,
        sample.top,
        sample.raw_objs,
        sample.top_objs,
        sample.prior,
        valid_bounds=sample.valid_bounds,
        mask_coverage=mode,
    )
    blended = blend_soft_alpha_exact(sample.base, sample.top, mask)
    return mask, blended


def run_synthetic_replay_determinism(rs_root: Path, repeats: int = 3) -> dict[str, Any]:
    """Replay text_shift synthetic fixture in TextOnly & PlainBubble modes and verify 0px drift."""
    mask_mod = _load_legacy_mask_module(rs_root)
    sample = build_synthetic_scenarios()["text_shift"]
    results: dict[str, Any] = {}
    all_ok = True
    for mode, mode_name in COVERAGE_MODES:
        ref_mask, ref_blend = _replay_once(mask_mod, sample, mode)
        max_mask_diff = 0
        max_blend_diff = 0
        for _ in range(repeats - 1):
            m, b = _replay_once(mask_mod, sample, mode)
            max_mask_diff = max(max_mask_diff, compare_masks(ref_mask, m)["diff_pixels"])
            max_blend_diff = max(max_blend_diff, int(np.count_nonzero(ref_blend != b)))
        ok = max_mask_diff == 0 and max_blend_diff == 0
        all_ok = all_ok and ok
        results[mode_name] = {
            "repeats": repeats,
            "mask_nonzero_px": int(np.count_nonzero(ref_mask)),
            "max_mask_diff_px": max_mask_diff,
            "max_blend_diff_px": max_blend_diff,
            "passed": ok,
        }
    return {"passed": all_ok, "scenario": "text_shift", "modes": results}


def _natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    import re

    parts = re.split(r"(\d+)", path.name.lower())
    return [(0, int(p)) if p.isdigit() else (1, p) for p in parts if p]


def _scan_dir_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=_natural_sort_key,
    )


def _sha256_prefix(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()[:n]


def _read_rgb_in_memory(path: Path) -> np.ndarray:
    buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("failed_to_decode_image_in_memory")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _pack_khl_request(
    base_rgb: np.ndarray,
    top_rgb: np.ndarray,
    prior: np.ndarray,
    opts_bytes: bytes,
    use_roma: bool = True,
    top_prior: np.ndarray | None = None,
) -> bytes:
    h, w = base_rgb.shape[:2]
    th, tw = top_rgb.shape[:2]
    flags = FLAG_NATIVE_TOP | FLAG_ALIGN_OPTIONS | (FLAG_ROMA if use_roma else 0)
    if top_prior is not None:
        flags |= FLAG_NATIVE_TOP_PRIOR
    parts = [
        struct.pack("<III", w, h, flags),
        struct.pack("<II", tw, th),
        opts_bytes,
        base_rgb.tobytes(),
        top_rgb.tobytes(),
        prior.tobytes(),
    ]
    if top_prior is not None:
        parts.append(top_prior.tobytes())
    return b"".join(parts)


def _extract_log_metrics(event: dict[str, Any]) -> dict[str, Any]:
    return {k: event.get(k) for k in KHL_LOG_FIELDS if k in event}


def _parse_khl_logs(stderr_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stderr_text.splitlines():
        if line.startswith(KHL_LOG_PREFIX):
            events.append(json.loads(line[len(KHL_LOG_PREFIX):]))
    return events


def parse_khl_response_frames(
    stdout_bytes: bytes,
    base_rgbs: list[np.ndarray],
    return_masks: bool = False,
) -> list[dict[str, Any]]:
    """Parse KHL1 response frames with 16-byte `<4sIII` headers and payload hashes."""
    offset = 0
    total = len(stdout_bytes)
    frames: list[dict[str, Any]] = []
    for base in base_rgbs:
        h, w = base.shape[:2]
        if offset + KHL_HEADER_SIZE > total:
            raise ValueError("khl_header_truncated")
        magic, gpu_flag, raw_objs, top_objs = struct.unpack_from("<4sIII", stdout_bytes, offset)
        offset += KHL_HEADER_SIZE
        if magic != KHL_MAGIC:
            raise ValueError(f"khl_invalid_magic:{magic!r}")
        top_len = h * w * 3
        plane_len = h * w
        if offset + top_len + plane_len * 2 > total:
            raise ValueError("khl_payload_truncated")
        top_bytes = stdout_bytes[offset:offset + top_len]
        offset += top_len
        mask_bytes = stdout_bytes[offset:offset + plane_len]
        offset += plane_len
        text_bytes = stdout_bytes[offset:offset + plane_len]
        offset += plane_len
        top_arr = np.frombuffer(top_bytes, dtype=np.uint8).reshape(h, w, 3)
        mask_arr = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(h, w)
        text_arr = np.frombuffer(text_bytes, dtype=np.uint8).reshape(h, w)
        blended = blend_soft_alpha_exact(base, top_arr, mask_arr)
        rec: dict[str, Any] = {
            "gpu_flag": int(gpu_flag),
            "raw_objs": int(raw_objs),
            "top_objs": int(top_objs),
            "mask_nonzero_px": int(np.count_nonzero(mask_arr)),
            "text_nonzero_px": int(np.count_nonzero(text_arr)),
            "mask_sha16": hashlib.sha256(mask_bytes).hexdigest()[:16],
            "text_sha16": hashlib.sha256(text_bytes).hexdigest()[:16],
            "top_sha16": hashlib.sha256(top_bytes).hexdigest()[:16],
            "blended_sha16": hashlib.sha256(blended.tobytes()).hexdigest()[:16],
        }
        if return_masks:
            rec["_mask_arr"] = mask_arr.copy()
        frames.append(rec)
    if offset != total:
        raise ValueError(f"khl_trailing_bytes:{total - offset}")
    return frames


def _build_worker_env(models_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["MANGA_KOHARU_WEIGHTS"] = str(models_dir / "koharu.safetensors")
    env["MANGA_ROMA_WEIGHTS"] = str(models_dir / "roma.pt")
    env["MANGA_MODELS_DIR"] = str(models_dir)
    env["PYTHONUTF8"] = "1"
    return env


def _run_khl_worker_once(
    rs_root: Path,
    models_dir: Path,
    py_exe: str,
    requests: list[bytes],
    base_rgbs: list[np.ndarray],
    timeout_sec: int = 600,
    return_masks: bool = False,
) -> dict[str, Any]:
    script = rs_root / "scripts" / "koharu_layout.py"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [py_exe, "-I", "-u", str(script)],
        input=b"".join(requests),
        capture_output=True,
        env=_build_worker_env(models_dir),
        timeout=timeout_sec,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logs = _parse_khl_logs(proc.stderr.decode("utf-8", errors="replace"))
    page_logs = [_extract_log_metrics(ev) for ev in logs if ev.get("event") == "page_done"]
    frames: list[dict[str, Any]] = []
    parse_error: str | None = None
    if proc.returncode == 0:
        try:
            frames = parse_khl_response_frames(proc.stdout, base_rgbs, return_masks=return_masks)
        except ValueError as exc:
            parse_error = str(exc)
    ok = proc.returncode == 0 and parse_error is None and len(frames) == len(base_rgbs)
    return {
        "passed": ok,
        "exit_code": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "parse_error": parse_error,
        "frames": frames,
        "page_logs": page_logs,
        "log_event_count": len(logs),
    }


def _rust_round_half_away(x: float) -> int:
    """Match Rust f32::round() for non-negative values."""
    return int(math.floor(x + 0.5))


def _ctd_predict_prob(session: Any, img_rgb: np.ndarray) -> np.ndarray:
    """ComicTextDetector ONNX preprocessing matching Rust segment.rs (anti-aliased bilinear)."""
    from PIL import Image

    h, w = img_rgb.shape[:2]
    side = 1024
    scale = side / float(max(w, h))
    rw = max(1, min(side, _rust_round_half_away(w * scale)))
    rh = max(1, min(side, _rust_round_half_away(h * scale)))
    if rw == w and rh == h:
        resized = img_rgb
    else:
        resized = np.asarray(
            Image.fromarray(img_rgb).resize((rw, rh), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    buf = np.zeros((1, 3, side, side), dtype=np.float32)
    buf[0, :, :rh, :rw] = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    inp_name = session.get_inputs()[0].name
    seg = session.run(["seg"], {inp_name: buf})[0]
    prob = np.clip(seg[0, 0, :rh, :rw], 0.0, 1.0)
    mask = np.clip(np.floor(prob * 255.0 + 0.5), 0.0, 255.0).astype(np.uint8)
    if rw == w and rh == h:
        return mask
    return np.asarray(
        Image.fromarray(mask, mode="L").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def _ctd_tiled_inference_prob(
    session: Any,
    img_rgb: np.ndarray,
    tile_size: int = 1024,
    tile_overlap: int = 192,
) -> np.ndarray:
    """Tiled CTD inference strictly matching Rust segment.rs:211-333."""
    h, w = img_rgb.shape[:2]
    if w == 0 or h == 0:
        return np.zeros((h, w), dtype=np.uint8)
    tile_w = min(max(tile_size, 64), w)
    tile_h = min(max(tile_size, 64), h)
    overlap = min(tile_overlap, tile_w // 2, tile_h // 2)
    stride_x = max(1, tile_w - overlap)
    stride_y = max(1, tile_h - overlap)

    xs: list[int] = []
    x = 0
    while True:
        start = max(0, w - tile_w) if x + tile_w >= w else x
        if not xs or xs[-1] != start:
            xs.append(start)
        if start + tile_w >= w:
            break
        x += stride_x

    ys: list[int] = []
    y = 0
    while True:
        start = max(0, h - tile_h) if y + tile_h >= h else y
        if not ys or ys[-1] != start:
            ys.append(start)
        if start + tile_h >= h:
            break
        y += stride_y

    accum_val = np.zeros((h, w), dtype=np.float32)
    accum_weight = np.zeros((h, w), dtype=np.float32)
    for ty in ys:
        for tx in xs:
            cw = min(tile_w, w - tx)
            ch = min(tile_h, h - ty)
            tile = img_rgb[ty:ty + ch, tx:tx + cw]
            pred = _ctd_predict_prob(session, tile).astype(np.float32)
            has_left = tx > 0
            has_right = tx + cw < w
            has_top = ty > 0
            has_bottom = ty + ch < h
            if cw > 1 and overlap > 0:
                px = np.arange(cw, dtype=np.float32)
                left_w = np.minimum((px + 1.0) / float(overlap), 1.0) if has_left else np.ones(cw, dtype=np.float32)
                right_w = np.minimum((float(cw - 1) - px + 1.0) / float(overlap), 1.0) if has_right else np.ones(cw, dtype=np.float32)
                wx_lut = np.minimum(left_w, right_w)
            else:
                wx_lut = np.ones(cw, dtype=np.float32)
            if ch > 1 and overlap > 0:
                py = np.arange(ch, dtype=np.float32)
                top_w = np.minimum((py + 1.0) / float(overlap), 1.0) if has_top else np.ones(ch, dtype=np.float32)
                bot_w = np.minimum((float(ch - 1) - py + 1.0) / float(overlap), 1.0) if has_bottom else np.ones(ch, dtype=np.float32)
                wy_lut = np.minimum(top_w, bot_w)
            else:
                wy_lut = np.ones(ch, dtype=np.float32)
            weight = np.maximum(wy_lut[:, None] * wx_lut[None, :], 1e-3).astype(np.float32)
            accum_val[ty:ty + ch, tx:tx + cw] += pred * weight
            accum_weight[ty:ty + ch, tx:tx + cw] += weight

    out = np.zeros((h, w), dtype=np.uint8)
    valid = accum_weight > 0.0
    out[valid] = np.clip(np.floor(accum_val[valid] / accum_weight[valid] + 0.5), 0.0, 255.0).astype(np.uint8)
    return out


def _ctd_predict_prob_rust_exact(
    session: Any,
    img_rgb: np.ndarray,
    *,
    tiled_inference: bool = True,
    tile_size: int = 1024,
    tile_overlap: int = 192,
) -> np.ndarray:
    """Faithfully replicate Rust ComicTextDetectorOnnx::predict_prob_map."""
    h, w = img_rgb.shape[:2]
    if max(h, w) > 1024:
        global_map = _ctd_predict_prob(session, img_rgb)
        local_map = _ctd_tiled_inference_prob(session, img_rgb, tile_size=1024, tile_overlap=192)
        return np.maximum(global_map, local_map)
    if tiled_inference:
        return _ctd_tiled_inference_prob(session, img_rgb, tile_size=tile_size, tile_overlap=tile_overlap)
    return _ctd_predict_prob(session, img_rgb)


def _ctd_predict_prob_tiled(
    session: Any,
    img_rgb: np.ndarray,
    tile_size: int = 1024,
    tile_overlap: int = 192,
) -> np.ndarray:
    """Backward-compatible wrapper around exact Rust CTD predictor."""
    return _ctd_predict_prob_rust_exact(
        session, img_rgb, tiled_inference=True, tile_size=tile_size, tile_overlap=tile_overlap
    )


def _sha256_file_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def evaluate_calibration_diffs(diffs: list[int], error_budget_px: int = 0) -> dict[str, Any]:
    """Validate cold/warm mask diff list against strict pixel error budget."""
    has_diffs = bool(diffs)
    max_diff = max(diffs) if has_diffs else None
    min_diff = min(diffs) if has_diffs else None
    passed = has_diffs and max_diff is not None and max_diff <= error_budget_px
    return {
        "passed": passed,
        "min_px": min_diff,
        "max_px": max_diff,
        "error_budget_px": error_budget_px,
        "diff_count": len(diffs),
    }


def _build_synthetic_matcher_rgb() -> np.ndarray:
    y, x = np.mgrid[0:100, 0:140]
    r = ((y * 3 + x) % 256).astype(np.uint8)
    g = ((y + x * 2) % 256).astype(np.uint8)
    b = ((y * 5 + x * 3) % 256).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _git_head_sha(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        sha = proc.stdout.strip()
        return sha if proc.returncode == 0 and sha else "unknown"
    except Exception:
        return "unknown"


def _write_temp_probe_manifest(tmp_dir: Path, rs_root: Path, main_rs: Path) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    manga_core_dir = (rs_root / "crates" / "manga-core").resolve().as_posix()
    xattr_dir = (rs_root / "vendor" / "xattr").resolve().as_posix()
    main_rs_posix = main_rs.resolve().as_posix()
    cargo_toml = (
        '[package]\n'
        'name = "rust_ref_probe"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n\n'
        '[[bin]]\n'
        'name = "rust_ref_probe"\n'
        f'path = "{main_rs_posix}"\n\n'
        '[dependencies]\n'
        f'manga-core = {{ path = "{manga_core_dir}" }}\n'
        'serde = { version = "1", features = ["derive"] }\n'
        'serde_json = "1"\n'
        'image = "0.25"\n'
        'sha2 = "0.10.9"\n\n'
        '[patch.crates-io]\n'
        f'xattr = {{ path = "{xattr_dir}" }}\n'
    )
    manifest_path = tmp_dir / "Cargo.toml"
    manifest_path.write_text(cargo_toml, encoding="utf-8")
    return manifest_path


def run_rust_reference_probe(
    rs_root: Path,
    models_dir: Path,
    raw_dir: Path,
    top_dir: Path,
    run_dir: Path,
    *,
    use_gpu: bool = False,
    ctd_priors_dir: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Invoke standalone read-only Rust reference probe and return (json_dict, tensor_bin_path)."""
    py_root = Path(__file__).resolve().parents[2]
    probe_dir = py_root / "tools" / "reference" / "rust_ref_probe"
    default_manifest = probe_dir / "Cargo.toml"
    default_core_dir = (probe_dir / "../../../../manga-remake-rs/crates/manga-core").resolve()
    target_core_dir = (rs_root.resolve() / "crates" / "manga-core").resolve()
    target_dir = py_root / ".local" / "rust_ref_target"
    run_dir.mkdir(parents=True, exist_ok=True)
    tensor_bin = run_dir / "rust_synthetic_tensor.bin"
    rs_git_head = _git_head_sha(rs_root)
    tmp_manifest_dir: Path | None = None
    try:
        if target_core_dir != default_core_dir:
            tmp_manifest_dir = run_dir / "rust_ref_probe_manifest"
            manifest_path = _write_temp_probe_manifest(tmp_manifest_dir, rs_root, probe_dir / "src" / "main.rs")
        else:
            manifest_path = default_manifest
        cmd = [
            "cargo",
            "run",
            "--release",
            "--manifest-path",
            str(manifest_path),
            "--",
            "--models-dir",
            str(models_dir),
            "--raw-dir",
            str(raw_dir),
            "--top-dir",
            str(top_dir),
            "--out-tensor-bin",
            str(tensor_bin),
            "--rs-git-head",
            rs_git_head,
        ]
        if ctd_priors_dir is not None:
            cmd.extend(["--out-ctd-priors-dir", str(ctd_priors_dir)])
        if use_gpu:
            cmd.append("--use-gpu")
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(target_dir)
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"rust_ref_probe failed rc={proc.returncode}: {proc.stderr[-800:]}")
        return json.loads(proc.stdout), tensor_bin
    finally:
        if tmp_manifest_dir is not None and tmp_manifest_dir.exists():
            shutil.rmtree(tmp_manifest_dir, ignore_errors=True)


def _compute_py_sim_matrix(
    mgr: Any,
    model_id: str,
    raw_rgbs: list[np.ndarray],
    top_rgbs: list[np.ndarray],
    preprocess_fn: Any,
    cls_fn: Any,
    norm_fn: Any,
) -> np.ndarray:
    raw_t = preprocess_fn(raw_rgbs, size=224)
    top_t = preprocess_fn(top_rgbs, size=224)
    raw_out = next(iter(mgr.run_batch(model_id, raw_t).values()))
    top_out = next(iter(mgr.run_batch(model_id, top_t).values()))
    if model_id == "dinov2_vits14.onnx":
        raw_out = cls_fn(raw_out)
        top_out = cls_fn(top_out)
    raw_emb = norm_fn(raw_out)
    top_emb = norm_fn(top_out)
    return raw_emb @ top_emb.T


def _compare_sim_matrices(py_sim: np.ndarray, rs_matrix: list[list[float | None]]) -> tuple[float, bool]:
    rs_arr = np.array([[0.0 if v is None else float(v) for v in row] for row in rs_matrix], dtype=np.float32)
    max_diff = float(np.max(np.abs(py_sim - rs_arr))) if py_sim.size else 0.0
    py_top1 = np.argmax(py_sim, axis=1).tolist() if py_sim.size else []
    rs_top1 = np.argmax(rs_arr, axis=1).tolist() if rs_arr.size else []
    return round(max_diff, 6), py_top1 == rs_top1


def _count_threshold_and_review_crossings(
    py_sim: np.ndarray,
    rs_matrix: list[list[float | None]],
    threshold: float,
    review_gap: float = 0.05,
) -> tuple[int, int]:
    rs_arr = np.array([[0.0 if v is None else float(v) for v in row] for row in rs_matrix], dtype=np.float32)
    if py_sim.size == 0 or rs_arr.size == 0 or py_sim.shape != rs_arr.shape:
        return 0, 0
    th_cross = 0
    gap_cross = 0
    n_cols = py_sim.shape[1]
    for i in range(py_sim.shape[0]):
        py_sorted = np.sort(py_sim[i])[::-1]
        rs_sorted = np.sort(rs_arr[i])[::-1]
        if (float(py_sorted[0]) >= threshold) != (float(rs_sorted[0]) >= threshold):
            th_cross += 1
        if n_cols >= 2:
            py_gap = float(py_sorted[0] - py_sorted[1])
            rs_gap = float(rs_sorted[0] - rs_sorted[1])
            if (py_gap < review_gap) != (rs_gap < review_gap):
                gap_cross += 1
    return th_cross, gap_cross


def compare_python_vs_rust_matcher(
    models_dir: Path,
    raw_rgbs: list[np.ndarray],
    top_rgbs: list[np.ndarray],
    rust_probe: dict[str, Any],
    tensor_bin_path: Path,
) -> dict[str, Any]:
    """Compare Python preprocessing tensor and DINOv2/ResNet50 similarity matrices against Rust probe."""
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from manga_remake.inference.onnx_service import OnnxSessionManager
    from manga_remake.inference.preprocess import (
        extract_dinov2_cls_embedding,
        l2_normalize_embeddings,
        preprocess_imagenet_letterbox_rgb,
    )

    synth = _build_synthetic_matcher_rgb()
    py_tensor = preprocess_imagenet_letterbox_rgb(synth, size=224)
    rs_tensor = np.fromfile(tensor_bin_path, dtype="<f4").reshape(1, 3, 224, 224)
    tensor_diff = np.abs(py_tensor - rs_tensor)
    rs_pad = np.asarray(rust_probe["synthetic_preprocess"]["pad_top_left_rgb"], dtype=np.float32)
    pad_exact = bool(np.allclose(py_tensor[0, :, 0, 0], rs_pad, atol=1e-5))

    mgr = OnnxSessionManager(models_dir=models_dir, requested_device="auto", allow_cpu_fallback=True)
    try:
        py_dino = _compute_py_sim_matrix(
            mgr, "dinov2_vits14.onnx", raw_rgbs, top_rgbs,
            preprocess_imagenet_letterbox_rgb, extract_dinov2_cls_embedding, l2_normalize_embeddings,
        )
        py_r50 = _compute_py_sim_matrix(
            mgr, "matcher_resnet50.onnx", raw_rgbs, top_rgbs,
            preprocess_imagenet_letterbox_rgb, extract_dinov2_cls_embedding, l2_normalize_embeddings,
        )
        dino_cached = mgr.get_session("dinov2_vits14.onnx")
        matcher_providers = list(dino_cached.active_providers)
        matcher_device = str(dino_cached.actual_device)
    finally:
        mgr.release_all()

    rs_dino_mat = rust_probe["suite1_dinov2"]["sim_matrix"]
    rs_r50_mat = rust_probe["suite2_resnet50"]["sim_matrix"]
    dino_diff, dino_top1 = _compare_sim_matrices(py_dino, rs_dino_mat)
    r50_diff, r50_top1 = _compare_sim_matrices(py_r50, rs_r50_mat)
    dino_th_cross, dino_gap_cross = _count_threshold_and_review_crossings(py_dino, rs_dino_mat, threshold=0.70)
    r50_th_cross, r50_gap_cross = _count_threshold_and_review_crossings(py_r50, rs_r50_mat, threshold=0.75)
    tensor_max = round(float(np.max(tensor_diff)), 6)
    tensor_mae = round(float(np.mean(tensor_diff)), 6)
    matcher_passed = bool(
        pad_exact
        and dino_top1
        and r50_top1
        and tensor_mae <= 0.01
        and dino_diff <= 0.02
        and r50_diff <= 0.02
        and dino_th_cross == 0
        and r50_th_cross == 0
        and dino_gap_cross == 0
        and r50_gap_cross == 0
    )
    return {
        "passed": matcher_passed,
        "matcher_device": matcher_device,
        "matcher_providers": matcher_providers,
        "tensor_max_abs_diff": tensor_max,
        "tensor_mae": tensor_mae,
        "pad_exact_match": pad_exact,
        "dinov2_sim_max_abs_diff": dino_diff,
        "dinov2_top1_exact_match": dino_top1,
        "dinov2_threshold_crossings": dino_th_cross,
        "dinov2_review_gap_crossings": dino_gap_cross,
        "resnet50_sim_max_abs_diff": r50_diff,
        "resnet50_top1_exact_match": r50_top1,
        "resnet50_threshold_crossings": r50_th_cross,
        "resnet50_review_gap_crossings": r50_gap_cross,
    }


def _strip_internal_masks(worker_res: dict[str, Any]) -> dict[str, Any]:
    clean_frames = [{k: v for k, v in fr.items() if k != "_mask_arr"} for fr in worker_res["frames"]]
    return {**worker_res, "frames": clean_frames}


def _build_page_rows(
    anon_map: list[dict[str, str]],
    base_rgbs: list[np.ndarray],
    top_rgbs: list[np.ndarray],
    worker_res: dict[str, Any],
    mode_name: str,
    pairing_source: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, meta in enumerate(anon_map):
        fr = worker_res["frames"][idx] if idx < len(worker_res["frames"]) else {}
        lg = worker_res["page_logs"][idx] if idx < len(worker_res["page_logs"]) else {}
        rows.append({
            "anon_id": meta["anon_id"],
            "base_shape": list(base_rgbs[idx].shape),
            "top_shape": list(top_rgbs[idx].shape),
            "pairing_source": pairing_source,
            "mode": mode_name,
            "route": lg.get("mode"),
            "gpu_flag": fr.get("gpu_flag"),
            "raw_objs": fr.get("raw_objs"),
            "top_objs": fr.get("top_objs"),
            "in_bounds_pct": lg.get("in_bounds_pct"),
            "mask_nonzero_px": fr.get("mask_nonzero_px"),
            "text_nonzero_px": fr.get("text_nonzero_px"),
            "mask_sha16": fr.get("mask_sha16"),
            "blended_sha16": fr.get("blended_sha16"),
            "log_metrics": lg,
            "error_code": None if worker_res["passed"] else (worker_res["parse_error"] or f"exit_{worker_res['exit_code']}"),
        })
    return rows


def _run_cold_warm_calibration(
    rs_root: Path,
    models_dir: Path,
    interpreter: str,
    base0: np.ndarray,
    top0: np.ndarray,
    prior0: np.ndarray,
    top_prior0: np.ndarray,
) -> dict[str, Any]:
    opts_text = struct.pack("<BBBBBBBB", 0, 1, 0, 0, 0, 1, 0, 0)
    opts_plain = struct.pack("<BBBBBBBB", 0, 1, 0, 0, 0, 1, 1, 0)
    req_text = _pack_khl_request(base0, top0, prior0, opts_text, top_prior=top_prior0)
    req_plain = _pack_khl_request(base0, top0, prior0, opts_plain, top_prior=top_prior0)
    cold = _run_khl_worker_once(rs_root, models_dir, interpreter, [req_text], [base0], return_masks=True)
    warm = _run_khl_worker_once(
        rs_root, models_dir, interpreter, [req_text, req_text, req_plain], [base0, base0, base0], return_masks=True
    )
    ok = cold["passed"] and warm["passed"]
    diffs: list[int] = []
    if ok:
        m_cold = cold["frames"][0]["_mask_arr"]
        m_w1 = warm["frames"][0]["_mask_arr"]
        m_w2 = warm["frames"][1]["_mask_arr"]
        diffs = [
            compare_masks(m_cold, m_w1)["diff_pixels"],
            compare_masks(m_cold, m_w2)["diff_pixels"],
            compare_masks(m_w1, m_w2)["diff_pixels"],
        ]
    eval_res = evaluate_calibration_diffs(diffs, error_budget_px=0)
    warm_ms = [lg.get("total_ms") for lg in warm["page_logs"][:2]]
    return {
        "passed": bool(ok and eval_res["passed"]),
        "cold_ms": cold["elapsed_ms"],
        "warm_ms_list": warm_ms,
        "text_only_mask_diff_min_px": eval_res["min_px"],
        "text_only_mask_diff_max_px": eval_res["max_px"],
        "algorithm_replay_error_budget_px": 0,
        "cold_run": _strip_internal_masks(cold),
        "warm_run": _strip_internal_masks(warm),
    }


def classify_sample_identities(
    raw_files: list[Path],
    source_root_id: str = "default_raw",
    verified_fingerprints: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Classify sample files strictly by (source_root_id, sha256) or exact stem; reject substrings."""
    fp_map = verified_fingerprints or {}
    file_entries: list[dict[str, Any]] = []
    for idx, path in enumerate(raw_files):
        sha256 = _sha256_file_hex(path)
        anon_id = f"real_{idx + 1:02d}"
        stem = path.stem
        fp_tid = fp_map.get((source_root_id, sha256))
        if fp_tid is not None:
            status = "verified_by_fingerprint"
            matched_id = fp_tid
        elif stem in TARGET_PAGE_IDS:
            status = "exact_stem_unverified_fingerprint"
            matched_id = stem
        elif any(tid in stem for tid in TARGET_PAGE_IDS):
            status = "ambiguous_filename_unverified"
            matched_id = None
        else:
            status = "unmapped"
            matched_id = None
        file_entries.append({
            "anon_id": anon_id,
            "sha256_prefix": sha256[:12],
            "status": status,
            "target_id": matched_id,
        })

    by_target: dict[str, str] = {}
    for tid in TARGET_PAGE_IDS:
        if any(e["target_id"] == tid and e["status"] == "verified_by_fingerprint" for e in file_entries):
            by_target[tid] = "verified_by_fingerprint"
        elif any(e["target_id"] == tid and e["status"] == "exact_stem_unverified_fingerprint" for e in file_entries):
            by_target[tid] = "exact_stem_unverified_fingerprint"
        else:
            by_target[tid] = "missing"

    return {
        "target_ids": list(TARGET_PAGE_IDS),
        "available_ids": [t for t, s in by_target.items() if s != "missing"],
        "verified_ids": [t for t, s in by_target.items() if s == "verified_by_fingerprint"],
        "exact_stem_unverified_ids": [t for t, s in by_target.items() if s == "exact_stem_unverified_fingerprint"],
        "missing_ids": [t for t, s in by_target.items() if s == "missing"],
        "target_status": by_target,
        "files": file_entries,
        "blind_test_status": "no_independent_blind_test",
    }


def _run_suite_worker(
    rs_root: Path,
    models_dir: Path,
    interpreter: str,
    decisions: list[dict[str, Any]],
    base_rgbs: list[np.ndarray],
    top_rgbs: list[np.ndarray],
    base_priors: list[np.ndarray],
    top_priors: list[np.ndarray],
    opts_bytes: bytes,
) -> tuple[list[dict[str, str]], list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    matched = [d for d in decisions if d.get("matched_idx") is not None]
    s_anon = [{"anon_id": f"real_{d['raw_idx'] + 1:02d}"} for d in matched]
    s_bases = [base_rgbs[d["raw_idx"]] for d in matched]
    s_tops = [top_rgbs[d["matched_idx"]] for d in matched]
    reqs = [
        _pack_khl_request(
            base_rgbs[d["raw_idx"]],
            top_rgbs[d["matched_idx"]],
            base_priors[d["raw_idx"]],
            opts_bytes,
            top_prior=top_priors[d["matched_idx"]],
        )
        for d in matched
    ]
    worker_res = _run_khl_worker_once(rs_root, models_dir, interpreter, reqs, s_bases)
    return s_anon, s_bases, s_tops, worker_res


def _attach_coarse_align(rows: list[dict[str, Any]], aligns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_raw = {f"real_{a['raw_idx'] + 1:02d}": a for a in aligns}
    for row in rows:
        if row["anon_id"] in by_raw:
            row["rust_coarse_align"] = by_raw[row["anon_id"]]
    return rows


def _load_and_verify_rust_ctd_priors(
    ctd_priors_dir: Path,
    ctd_meta: dict[str, Any],
) -> dict[str, list[np.ndarray]]:
    loaded: dict[str, list[np.ndarray]] = {}
    for key, suite, side in (
        ("suite1_raw", "suite1", "raw"),
        ("suite1_top", "suite1", "top"),
        ("suite2_raw", "suite2", "raw"),
        ("suite2_top", "suite2", "top"),
    ):
        entries = ctd_meta.get(key, [])
        arrs: list[np.ndarray] = []
        for entry in entries:
            anon_id = entry["anon_id"]
            h, w = int(entry["hw"][0]), int(entry["hw"][1])
            bin_path = ctd_priors_dir / f"{suite}_{side}_{anon_id}.bin"
            raw_bytes = bin_path.read_bytes()
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != entry["sha256_u8"]:
                raise ValueError(f"rust_ctd_sha_mismatch:{key}:{anon_id}")
            if len(raw_bytes) != h * w:
                raise ValueError(f"rust_ctd_size_mismatch:{key}:{anon_id}")
            arrs.append(np.frombuffer(raw_bytes, dtype=np.uint8).reshape(h, w).copy())
        loaded[key] = arrs
    return loaded


def _ctd_iou_128(a: np.ndarray, b: np.ndarray) -> float:
    ma = a >= 128
    mb = b >= 128
    union = int(np.count_nonzero(ma | mb))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(ma & mb)) / float(union)


def _compare_python_vs_rust_ctd(
    ctd_sess: Any,
    ctd_providers: list[str],
    base_rgbs: list[np.ndarray],
    top_rgbs: list[np.ndarray],
    rust_priors: dict[str, list[np.ndarray]],
    anon_map: list[dict[str, str]],
) -> dict[str, Any]:
    ctd_device = "cuda" if any("CUDA" in p for p in ctd_providers) else "cpu"
    per_page: list[dict[str, Any]] = []
    maes: list[float] = []
    ious: list[float] = []
    max_abs_all = 0
    for idx, meta in enumerate(anon_map):
        page_rec: dict[str, Any] = {"anon_id": meta["anon_id"]}
        cache: dict[tuple[str, bool], np.ndarray] = {}
        for key, side, img, tiled in (
            ("suite1_raw", "raw", base_rgbs[idx], True),
            ("suite1_top", "top", top_rgbs[idx], True),
            ("suite2_raw", "raw", base_rgbs[idx], False),
            ("suite2_top", "top", top_rgbs[idx], False),
        ):
            h, w = img.shape[:2]
            cache_key = (side, True if max(h, w) > 1024 else tiled)
            if cache_key not in cache:
                cache[cache_key] = _ctd_predict_prob_rust_exact(
                    ctd_sess, img, tiled_inference=tiled, tile_size=1024, tile_overlap=192
                )
            py_map = cache[cache_key]
            rs_map = rust_priors[key][idx]
            diff = np.abs(py_map.astype(np.int16) - rs_map.astype(np.int16))
            mae = float(np.mean(diff))
            max_abs = int(np.max(diff)) if diff.size else 0
            iou = _ctd_iou_128(py_map, rs_map)
            maes.append(mae)
            ious.append(iou)
            max_abs_all = max(max_abs_all, max_abs)
            page_rec[key] = {
                "mae_u8": round(mae, 6),
                "max_abs_diff_u8": max_abs,
                "iou_128": round(iou, 6),
            }
        per_page.append(page_rec)
    max_mae = round(max(maes), 6) if maes else 0.0
    mean_mae = round(float(np.mean(maes)), 6) if maes else 0.0
    min_iou = round(min(ious), 6) if ious else 1.0
    passed = bool(max_mae <= 2.0 and min_iou >= 0.95)
    return {
        "ctd_device": ctd_device,
        "ctd_providers": ctd_providers,
        "max_mae_u8": max_mae,
        "mean_mae_u8": mean_mae,
        "min_iou_128": min_iou,
        "max_abs_diff_u8": max_abs_all,
        "per_page": per_page,
        "passed": passed,
    }


def run_real_dual_mode_capture(
    rs_root: Path,
    models_dir: Path,
    raw_dir: Path,
    top_dir: Path,
    private_out_dir: Path,
    py_exe: str | None = None,
    max_pages: int = 9,
) -> dict[str, Any]:
    """In-memory dual-mode capture backed by real Rust reference probe; no real images written."""
    raw_files = _scan_dir_images(raw_dir)[:max_pages]
    top_files = _scan_dir_images(top_dir)[:max_pages]
    if not raw_files or not top_files or not models_dir.is_dir():
        return {"available": False, "reason": "missing_dirs_or_images"}
    pair_count = min(len(raw_files), len(top_files))
    private_out_dir.mkdir(parents=True, exist_ok=True)
    anon_map = [
        {"anon_id": f"real_{i + 1:02d}", "raw_sha12": _sha256_prefix(raw_files[i]), "top_sha12": _sha256_prefix(top_files[i])}
        for i in range(pair_count)
    ]
    private_manifest = {
        "entries": [
            {**anon_map[i], "raw_name": raw_files[i].name, "top_name": top_files[i].name}
            for i in range(pair_count)
        ]
    }
    (private_out_dir / "private_manifest.json").write_text(
        json.dumps(private_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    interpreter = py_exe or sys.executable
    base_rgbs = [_read_rgb_in_memory(raw_files[i]) for i in range(pair_count)]
    top_rgbs = [_read_rgb_in_memory(top_files[i]) for i in range(pair_count)]
    ctd_priors_dir = private_out_dir / "ctd_priors_tmp"
    tensor_bin: Path | None = None
    try:
        rust_probe, tensor_bin = run_rust_reference_probe(
            rs_root, models_dir, raw_dir, top_dir, private_out_dir, ctd_priors_dir=ctd_priors_dir
        )
        rust_pages = rust_probe.get("pages", [])
        raw_by_sha = {_sha256_file_hex(p): p for p in raw_files}
        top_by_sha = {_sha256_file_hex(p): p for p in top_files}
        if len(rust_pages) == pair_count and all(
            rp["raw_sha256"] in raw_by_sha and rp["top_sha256"] in top_by_sha for rp in rust_pages
        ):
            raw_files = [raw_by_sha[rp["raw_sha256"]] for rp in rust_pages]
            top_files = [top_by_sha[rp["top_sha256"]] for rp in rust_pages]
            base_rgbs = [_read_rgb_in_memory(p) for p in raw_files]
            top_rgbs = [_read_rgb_in_memory(p) for p in top_files]
            anon_map = [
                {"anon_id": rp["anon_id"], "raw_sha12": rp["raw_sha256"][:12], "top_sha12": rp["top_sha256"][:12]}
                for rp in rust_pages
            ]
            private_manifest = {
                "entries": [
                    {**anon_map[i], "raw_name": raw_files[i].name, "top_name": top_files[i].name}
                    for i in range(pair_count)
                ]
            }
            (private_out_dir / "private_manifest.json").write_text(
                json.dumps(private_manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        rust_ctd_priors = _load_and_verify_rust_ctd_priors(ctd_priors_dir, rust_probe["ctd_priors"])
        py_vs_rs = compare_python_vs_rust_matcher(models_dir, base_rgbs, top_rgbs, rust_probe, tensor_bin)
    finally:
        if ctd_priors_dir.exists():
            shutil.rmtree(ctd_priors_dir, ignore_errors=True)
        if tensor_bin is not None and tensor_bin.exists():
            tensor_bin.unlink(missing_ok=True)

    ort = importlib.import_module("onnxruntime")
    avail_eps = list(ort.get_available_providers())
    ctd_eps = [ep for ep in ("CUDAExecutionProvider", "CPUExecutionProvider") if ep in avail_eps] or avail_eps
    ctd_sess = ort.InferenceSession(str(models_dir / "ctd.onnx"), providers=ctd_eps)
    try:
        py_vs_rs_ctd = _compare_python_vs_rust_ctd(
            ctd_sess, list(ctd_sess.get_providers()), base_rgbs, top_rgbs, rust_ctd_priors, anon_map
        )
    finally:
        del ctd_sess
        import gc
        gc.collect()
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            sys.modules["torch"].cuda.empty_cache()

    rs_s1_raw = rust_ctd_priors["suite1_raw"]
    rs_s1_top = rust_ctd_priors["suite1_top"]
    rs_s2_raw = rust_ctd_priors["suite2_raw"]
    rs_s2_top = rust_ctd_priors["suite2_top"]

    opts_text = struct.pack("<BBBBBBBB", 0, 1, 0, 0, 0, 1, 0, 0)
    opts_plain = struct.pack("<BBBBBBBB", 0, 1, 0, 0, 0, 1, 1, 0)

    s1t_anon, s1t_bases, s1t_tops, run_suite1_text = _run_suite_worker(
        rs_root, models_dir, interpreter, rust_probe["suite1_dinov2"]["decisions"],
        base_rgbs, top_rgbs, rs_s1_raw, rs_s1_top, opts_text,
    )
    s1p_anon, s1p_bases, s1p_tops, run_suite1_plain = _run_suite_worker(
        rs_root, models_dir, interpreter, rust_probe["suite1_dinov2"]["decisions"],
        base_rgbs, top_rgbs, rs_s1_raw, rs_s1_top, opts_plain,
    )
    s2t_anon, s2t_bases, s2t_tops, run_suite2_text = _run_suite_worker(
        rs_root, models_dir, interpreter, rust_probe["suite2_resnet50"]["decisions"],
        base_rgbs, top_rgbs, rs_s2_raw, rs_s2_top, opts_text,
    )
    s2p_anon, s2p_bases, s2p_tops, run_suite2_plain = _run_suite_worker(
        rs_root, models_dir, interpreter, rust_probe["suite2_resnet50"]["decisions"],
        base_rgbs, top_rgbs, rs_s2_raw, rs_s2_top, opts_plain,
    )
    calib = _run_cold_warm_calibration(
        rs_root, models_dir, interpreter, base_rgbs[0], top_rgbs[0], rs_s2_raw[0], rs_s2_top[0]
    )
    s1t_rows = _attach_coarse_align(
        _build_page_rows(s1t_anon, s1t_bases, s1t_tops, run_suite1_text, "TextOnly", "rust_dinov2_0.70_ctd_s1_xfeat"),
        rust_probe["coarse_align_suite1_xfeat"],
    )
    s1p_rows = _attach_coarse_align(
        _build_page_rows(s1p_anon, s1p_bases, s1p_tops, run_suite1_plain, "PlainBubble", "rust_dinov2_0.70_ctd_s1_xfeat"),
        rust_probe["coarse_align_suite1_xfeat"],
    )
    s2t_rows = _attach_coarse_align(
        _build_page_rows(s2t_anon, s2t_bases, s2t_tops, run_suite2_text, "TextOnly", "rust_resnet50_0.75_ctd_s2_direct"),
        rust_probe["coarse_align_suite2_direct"],
    )
    s2p_rows = _attach_coarse_align(
        _build_page_rows(s2p_anon, s2p_bases, s2p_tops, run_suite2_plain, "PlainBubble", "rust_resnet50_0.75_ctd_s2_direct"),
        rust_probe["coarse_align_suite2_direct"],
    )
    all_passed = bool(
        run_suite1_text["passed"]
        and run_suite1_plain["passed"]
        and run_suite2_text["passed"]
        and run_suite2_plain["passed"]
        and calib["passed"]
        and py_vs_rs["passed"]
        and py_vs_rs_ctd["passed"]
    )
    return {
        "available": True,
        "passed": all_passed,
        "pair_count": pair_count,
        "anon_pages": anon_map,
        "target_availability": classify_sample_identities(raw_files),
        "rust_reference": rust_probe,
        "python_vs_rust_matcher": py_vs_rs,
        "python_vs_rust_ctd": py_vs_rs_ctd,
        "suite1_text_rows": s1t_rows,
        "suite1_plain_rows": s1p_rows,
        "suite2_text_rows": s2t_rows,
        "suite2_plain_rows": s2p_rows,
        "cold_warm_calibration": calib,
    }


def _run_legacy_cmd(label: str, cmd: list[str], cwd: Path, timeout_sec: int = 180) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "label": label,
        "exit_code": proc.returncode,
        "passed": proc.returncode == 0,
        "elapsed_ms": elapsed_ms,
    }


def run_legacy_reference_checks(rs_root: Path, py_exe: str, run_dir: Path) -> dict[str, Any]:
    """Run read-only legacy verification commands and record exit codes and timings."""
    checks = [
        ("py_compile", [py_exe, "-m", "py_compile", "scripts/koharu_layout.py", "scripts/layout/mask.py", "scripts/test_koharu_layout_policy.py"]),
        ("policy_unittest", [py_exe, "-m", "unittest", "scripts/test_koharu_layout_policy.py", "-v"]),
        ("check_deps", [py_exe, "-I", "-u", "scripts/koharu_layout.py", "--check-deps"]),
        ("verify_onnx", [py_exe, "scripts/verify_onnx.py"]),
        ("cargo_clippy", ["cargo", "clippy", "--workspace", "--all-targets", "--locked", "--", "-D", "warnings"]),
        ("cargo_test", ["cargo", "test", "--workspace", "--locked"]),
    ]
    results = [_run_legacy_cmd(label, cmd, rs_root) for label, cmd in checks]
    (run_dir / "legacy_checks.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"passed": all(r["passed"] for r in results), "results": results}
