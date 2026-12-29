"""Read-only adapter for legacy scripts/layout/mask.py and KHL1 worker capture."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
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


def _scan_dir_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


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
    timeout_sec: int = 300,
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


def _ctd_predict_prob(session: Any, img_rgb: np.ndarray) -> np.ndarray:
    """ComicTextDetector ONNX preprocessing matching Rust segment.rs."""
    h, w = img_rgb.shape[:2]
    side = 1024
    scale = side / float(max(w, h))
    rw = max(1, min(side, int(round(w * scale))))
    rh = max(1, min(side, int(round(h * scale))))
    resized = img_rgb if (rw == w and rh == h) else cv2.resize(img_rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
    buf = np.zeros((1, 3, side, side), dtype=np.float32)
    buf[0, :, :rh, :rw] = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    inp_name = session.get_inputs()[0].name
    seg = session.run(["seg"], {inp_name: buf})[0]
    prob = np.clip(seg[0, 0, :rh, :rw], 0.0, 1.0)
    mask = np.rint(prob * 255.0).astype(np.uint8)
    if rw == w and rh == h:
        return mask
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)


def _extract_embedding(session: Any, img_rgb: np.ndarray) -> np.ndarray:
    resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    norm = (resized - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(norm, (2, 0, 1))[None, ...]
    inp_name = session.get_inputs()[0].name
    vec = np.asarray(session.run(None, {inp_name: tensor})[0], dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(vec))
    return vec / denom if denom > 1e-12 else vec


def _compute_anon_pairing(
    models_dir: Path,
    model_name: str,
    threshold: float,
    raw_rgbs: list[np.ndarray],
    top_rgbs: list[np.ndarray],
) -> dict[str, Any]:
    ort = importlib.import_module("onnxruntime")
    providers = list(ort.get_available_providers())
    sess = ort.InferenceSession(str(models_dir / model_name), providers=providers)
    raw_emb = np.stack([_extract_embedding(sess, img) for img in raw_rgbs], axis=0)
    top_emb = np.stack([_extract_embedding(sess, img) for img in top_rgbs], axis=0)
    sim = raw_emb @ top_emb.T
    used_top: set[int] = set()
    pairs: list[dict[str, Any]] = []
    for ri in range(len(raw_rgbs)):
        best_ti = max((ti for ti in range(len(top_rgbs)) if ti not in used_top), key=lambda t: float(sim[ri, t]))
        score = float(sim[ri, best_ti])
        used_top.add(best_ti)
        pairs.append({"raw_idx": ri, "top_idx": best_ti, "score": round(score, 4), "accepted": score >= threshold})
    return {
        "model": model_name,
        "threshold": threshold,
        "providers": list(sess.get_providers()),
        "pairs": pairs,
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
    warm_ms = [lg.get("total_ms") for lg in warm["page_logs"][:2]]
    return {
        "passed": ok,
        "cold_ms": cold["elapsed_ms"],
        "warm_ms_list": warm_ms,
        "text_only_mask_diff_min_px": min(diffs) if diffs else None,
        "text_only_mask_diff_max_px": max(diffs) if diffs else None,
        "algorithm_replay_error_budget_px": 0,
        "cold_run": _strip_internal_masks(cold),
        "warm_run": _strip_internal_masks(warm),
    }


def _check_target_availability(raw_files: list[Path]) -> dict[str, Any]:
    present_ids: list[str] = []
    missing_ids: list[str] = []
    stems = [p.stem for p in raw_files]
    for tid in TARGET_PAGE_IDS:
        if any(tid in stem for stem in stems):
            present_ids.append(tid)
        else:
            missing_ids.append(tid)
    return {
        "target_ids": list(TARGET_PAGE_IDS),
        "available_ids": present_ids,
        "missing_ids": missing_ids,
        "blind_test_status": "no_independent_blind_test",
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
    """In-memory dual-mode capture on local manga pairs; no real images are written to disk."""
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
    ort = importlib.import_module("onnxruntime")
    ctd_sess = ort.InferenceSession(str(models_dir / "ctd.onnx"), providers=list(ort.get_available_providers()))
    base_priors = [_ctd_predict_prob(ctd_sess, b) for b in base_rgbs]
    top_priors = [_ctd_predict_prob(ctd_sess, t) for t in top_rgbs]
    pair_suite1 = _compute_anon_pairing(models_dir, "dinov2_vits14.onnx", 0.70, base_rgbs, top_rgbs)
    pair_suite2 = _compute_anon_pairing(models_dir, "matcher_resnet50.onnx", 0.75, base_rgbs, top_rgbs)
    opts_text = struct.pack("<BBBBBBBB", 0, 1, 0, 0, 0, 1, 0, 0)
    opts_plain = struct.pack("<BBBBBBBB", 0, 1, 0, 0, 0, 1, 1, 0)
    reqs_text = [
        _pack_khl_request(base_rgbs[i], top_rgbs[i], base_priors[i], opts_text, top_prior=top_priors[i])
        for i in range(pair_count)
    ]
    reqs_plain = [
        _pack_khl_request(base_rgbs[i], top_rgbs[i], base_priors[i], opts_plain, top_prior=top_priors[i])
        for i in range(pair_count)
    ]
    run_text = _run_khl_worker_once(rs_root, models_dir, interpreter, reqs_text, base_rgbs)
    run_plain = _run_khl_worker_once(rs_root, models_dir, interpreter, reqs_plain, base_rgbs)
    calib = _run_cold_warm_calibration(
        rs_root, models_dir, interpreter, base_rgbs[0], top_rgbs[0], base_priors[0], top_priors[0]
    )
    all_passed = bool(run_text["passed"] and run_plain["passed"] and calib["passed"])
    return {
        "available": True,
        "passed": all_passed,
        "pair_count": pair_count,
        "anon_pages": anon_map,
        "target_availability": _check_target_availability(raw_files),
        "pairing_suite1_dinov2": pair_suite1,
        "pairing_suite2_resnet50": pair_suite2,
        "suite1_rows": _build_page_rows(anon_map, base_rgbs, top_rgbs, run_text, "TextOnly", "dinov2_0.70"),
        "suite2_text_rows": _build_page_rows(anon_map, base_rgbs, top_rgbs, run_text, "TextOnly", "resnet50_0.75"),
        "suite2_plain_rows": _build_page_rows(anon_map, base_rgbs, top_rgbs, run_plain, "PlainBubble", "resnet50_0.75"),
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
