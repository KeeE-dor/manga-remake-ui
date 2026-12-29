"""Exact integer soft-alpha blending, MRP1 chunk validator, stage comparator, and fault calibration."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

MRP_MAGIC = b"MRP1"
MAX_MRP_CHUNK_BYTES = 256 * 1024 * 1024
MRP_CHUNK_NAMES = ("meta", "mask", "review", "top")

ERROR_BUDGET_POLICIES: dict[str, dict[str, Any]] = {
    "same_input_algorithm_replay": {
        "max_mask_diff_px": 0,
        "max_blend_diff_px": 0,
        "exact_hashes": True,
    },
    "same_device_worker_vs_direct": {
        "max_mask_diff_px": 0,
        "max_top_diff_px": 0,
        "max_text_diff_px": 0,
        "exact_object_counts": True,
    },
    "cross_library_preprocess_and_ctd": {
        "max_tensor_mae": 0.01,
        "max_matcher_sim_diff": 0.02,
        "max_ctd_mae_u8": 2.0,
        "min_ctd_iou_128": 0.95,
    },
    "cross_device_matching_invariance": {
        "exact_top1_pairing": True,
        "max_threshold_crossings": 0,
        "max_review_gap_crossings": 0,
    },
}


def blend_soft_alpha_exact(base: np.ndarray, top: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Exact integer soft-alpha blend matching Rust core formula."""
    if base.shape != top.shape:
        raise ValueError(f"base/top shape mismatch: {base.shape} != {top.shape}")
    if mask.shape != base.shape[:2]:
        raise ValueError(f"mask shape mismatch: {mask.shape} != {base.shape[:2]}")
    m = mask.astype(np.uint16)
    if base.ndim == 3:
        m = m[..., None]
    out = (base.astype(np.uint16) * (255 - m) + top.astype(np.uint16) * m + 127) // 255
    return out.astype(np.uint8)


def encode_mrp1(meta: bytes, mask: bytes, review: bytes, top: bytes) -> bytes:
    """Encode 4 length-prefixed little-endian chunks with MRP1 magic."""
    chunks = (meta, mask, review, top)
    parts = [MRP_MAGIC]
    for name, chunk in zip(MRP_CHUNK_NAMES, chunks):
        if len(chunk) > MAX_MRP_CHUNK_BYTES:
            raise ValueError(f"mrp_chunk_too_large:{name}:{len(chunk)}")
        parts.append(struct.pack("<I", len(chunk)))
        parts.append(chunk)
    return b"".join(parts)


def decode_mrp1(data: bytes, max_chunk_bytes: int = MAX_MRP_CHUNK_BYTES) -> dict[str, bytes]:
    """Decode and strictly validate an MRP1 binary container."""
    if len(data) < 4 or data[:4] != MRP_MAGIC:
        raise ValueError("mrp_invalid_magic")
    offset = 4
    total = len(data)
    out: dict[str, bytes] = {}
    for name in MRP_CHUNK_NAMES:
        if offset + 4 > total:
            raise ValueError(f"mrp_chunk_truncated:{name}:header")
        (length,) = struct.unpack_from("<I", data, offset)
        offset += 4
        if length > max_chunk_bytes:
            raise ValueError(f"mrp_chunk_exceeds_limit:{name}:{length}")
        if offset + length > total:
            raise ValueError(f"mrp_chunk_truncated:{name}:payload")
        out[name] = data[offset:offset + length]
        offset += length
    if offset != total:
        raise ValueError(f"mrp_trailing_bytes:{total - offset}")
    return out


def compare_masks(ref: np.ndarray, cand: np.ndarray) -> dict[str, int]:
    if ref.shape != cand.shape:
        raise ValueError(f"mask shape mismatch: {ref.shape} != {cand.shape}")
    diff = ref != cand
    added = int(np.count_nonzero((cand > 0) & (ref == 0)))
    lost = int(np.count_nonzero((ref > 0) & (cand == 0)))
    return {
        "diff_pixels": int(np.count_nonzero(diff)),
        "added_pixels": added,
        "lost_pixels": lost,
    }


def _compare_pair_lists(ref_pairs: list[Any], cand_pairs: list[Any]) -> dict[str, Any]:
    if ref_pairs == cand_pairs:
        return {"ok": True, "diff_kind": None, "mismatch_count": 0}
    mismatches = sum(1 for a, b in zip(ref_pairs, cand_pairs) if a != b)
    mismatches += abs(len(ref_pairs) - len(cand_pairs))
    return {"ok": False, "diff_kind": "pair_mismatch", "mismatch_count": mismatches}


def _compare_stage_entry(
    stage: str,
    ref_val: dict[str, Any],
    cand_val: dict[str, Any],
    tol: dict[str, Any],
) -> dict[str, Any] | None:
    if "pairs" in ref_val or "pairs" in cand_val:
        res = _compare_pair_lists(ref_val.get("pairs", []), cand_val.get("pairs", []))
        if not res["ok"]:
            return {"stage": stage, "field": "pairs", **res}
    if "mask" in ref_val and "mask" in cand_val:
        m = compare_masks(ref_val["mask"], cand_val["mask"])
        max_diff = int(tol.get("max_diff_pixels", 0))
        if m["diff_pixels"] > max_diff:
            return {"stage": stage, "field": "mask", "diff_kind": "mask_pixel_diff", **m}
    for key in sorted(set(ref_val.keys()) | set(cand_val.keys())):
        if key in ("pairs", "mask"):
            continue
        if ref_val.get(key) != cand_val.get(key):
            return {
                "stage": stage,
                "field": key,
                "diff_kind": "field_mismatch",
                "ref": ref_val.get(key),
                "cand": cand_val.get(key),
            }
    return None


def compare_stage_summaries(
    ref: dict[str, dict[str, Any]],
    cand: dict[str, dict[str, Any]],
    tolerances: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare ordered stage summaries and report the first diverging stage."""
    tols = tolerances or {}
    stages = list(ref.keys())
    for extra in cand.keys():
        if extra not in ref:
            stages.append(extra)
    for stage in stages:
        diff = _compare_stage_entry(stage, ref.get(stage, {}), cand.get(stage, {}), tols.get(stage, {}))
        if diff is not None:
            return {"match": False, "first_diff": diff}
    return {"match": True, "first_diff": None}


def run_fault_injection_calibration() -> dict[str, Any]:
    """Run P0 0.6 fault-injection checks: 1px mask flip, 1 swapped pair, truncated MRP1 chunk."""
    base_mask = np.zeros((32, 32), dtype=np.uint8)
    flipped_mask = base_mask.copy()
    flipped_mask[10, 12] = 255
    mask_res = compare_stage_summaries(
        {"mask": {"mask": base_mask}},
        {"mask": {"mask": flipped_mask}},
    )
    mask_ok = (
        not mask_res["match"]
        and mask_res["first_diff"]["diff_kind"] == "mask_pixel_diff"
        and mask_res["first_diff"]["diff_pixels"] == 1
    )

    pair_res = compare_stage_summaries(
        {"pairing": {"pairs": [("raw_01", "top_01"), ("raw_02", "top_02")]}},
        {"pairing": {"pairs": [("raw_01", "top_02"), ("raw_02", "top_01")]}},
    )
    pair_ok = not pair_res["match"] and pair_res["first_diff"]["diff_kind"] == "pair_mismatch"

    blob = encode_mrp1(b"width=32\nheight=32\n", b"\x00" * 16, b"", b"\xff" * 24)
    trunc_err: str | None = None
    try:
        decode_mrp1(blob[:-5])
    except ValueError as exc:
        trunc_err = str(exc)
    mrp_ok = trunc_err is not None and trunc_err.startswith("mrp_chunk_truncated")

    checks = {
        "mask_flip_1px": {"passed": mask_ok, "detail": mask_res["first_diff"]},
        "pair_swap_1": {"passed": pair_ok, "detail": pair_res["first_diff"]},
        "mrp_chunk_truncated": {"passed": mrp_ok, "detail": trunc_err},
    }
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def _extract_model_sha_map(models_verified: dict[str, Any]) -> dict[str, str]:
    raw_models = models_verified.get("active")
    if raw_models is None:
        raw_models = models_verified.get("models")
    if isinstance(raw_models, dict):
        return {
            str(k): str(v.get("sha256", v.get("actual_sha256", "")))
            for k, v in raw_models.items()
            if isinstance(v, dict)
        }
    if isinstance(raw_models, list):
        return {
            str(item.get("name", item.get("filename", ""))): str(
                item.get("sha256", item.get("actual_sha256", ""))
            )
            for item in raw_models
            if isinstance(item, dict)
        }
    return {}


def _check_metadata_and_devices(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any] | None:
    ref_commit = baseline.get("env", {}).get("legacy_repo", {}).get("commit_ref")
    cur_commit = current.get("env", {}).get("legacy_repo", {}).get("commit_ref")
    if not ref_commit or not cur_commit or ref_commit != cur_commit:
        return {"section": "env.legacy_repo.commit_ref", "diff_kind": "commit_ref_mismatch", "ref": ref_commit, "cand": cur_commit}
    ref_rust = baseline.get("real_dual_mode", {}).get("rust_reference", {})
    cur_rust = current.get("real_dual_mode", {}).get("rust_reference", {})
    ref_head = ref_rust.get("rs_git_head")
    cur_head = cur_rust.get("rs_git_head")
    if not ref_head or not cur_head or ref_head == "unknown" or cur_head == "unknown" or ref_head != cur_head:
        return {"section": "real_dual_mode.rust_reference.rs_git_head", "diff_kind": "rs_git_head_mismatch", "ref": ref_head, "cand": cur_head}
    ref_dev = ref_rust.get("runtime_devices")
    cur_dev = cur_rust.get("runtime_devices")
    if not isinstance(ref_dev, dict) or not isinstance(cur_dev, dict) or not ref_dev or not cur_dev:
        return {"section": "real_dual_mode.rust_reference.runtime_devices", "diff_kind": "runtime_devices_missing", "ref": ref_dev, "cand": cur_dev}
    if ref_dev != cur_dev:
        return {"section": "real_dual_mode.rust_reference.runtime_devices", "diff_kind": "runtime_devices_mismatch", "ref": ref_dev, "cand": cur_dev}
    return None


def _check_sample_identities(ref_real: dict[str, Any], cur_real: dict[str, Any]) -> dict[str, Any] | None:
    ref_cnt = ref_real.get("pair_count")
    cur_cnt = cur_real.get("pair_count")
    if not isinstance(ref_cnt, int) or ref_cnt <= 0 or ref_cnt != cur_cnt:
        return {"section": "real_dual_mode.pair_count", "diff_kind": "pair_count_mismatch", "ref": ref_cnt, "cand": cur_cnt}
    ref_anon = ref_real.get("anon_pages")
    cur_anon = cur_real.get("anon_pages")
    if not ref_anon or not cur_anon or len(ref_anon) != len(cur_anon):
        return {"section": "real_dual_mode.anon_pages", "diff_kind": "anon_pages_mismatch", "ref": ref_anon, "cand": cur_anon}
    for i, (r, c) in enumerate(zip(ref_anon, cur_anon)):
        for f in ("anon_id", "raw_sha12", "top_sha12"):
            if r.get(f) != c.get(f):
                return {"section": "real_dual_mode.anon_pages", "idx": i, "diff_kind": "field_mismatch", "field": f, "ref": r.get(f), "cand": c.get(f)}
    ref_pages = ref_real.get("rust_reference", {}).get("pages")
    cur_pages = cur_real.get("rust_reference", {}).get("pages")
    if not ref_pages or not cur_pages or len(ref_pages) != len(cur_pages):
        return {"section": "real_dual_mode.rust_reference.pages", "diff_kind": "pages_mismatch", "ref": len(ref_pages or []), "cand": len(cur_pages or [])}
    for i, (r, c) in enumerate(zip(ref_pages, cur_pages)):
        for f in ("anon_id", "raw_sha256", "top_sha256", "raw_hw", "top_hw"):
            if r.get(f) != c.get(f):
                return {"section": "real_dual_mode.rust_reference.pages", "idx": i, "diff_kind": "field_mismatch", "field": f, "ref": r.get(f), "cand": c.get(f)}
    ref_ta = ref_real.get("target_availability", {})
    cur_ta = cur_real.get("target_availability", {})
    if ref_ta.get("target_status") != cur_ta.get("target_status"):
        return {"section": "real_dual_mode.target_availability", "diff_kind": "target_status_mismatch", "ref": ref_ta.get("target_status"), "cand": cur_ta.get("target_status")}
    ref_files = ref_ta.get("files")
    cur_files = cur_ta.get("files")
    if not ref_files or not cur_files or len(ref_files) != len(cur_files):
        return {"section": "real_dual_mode.target_availability", "diff_kind": "files_count_mismatch"}
    for i, (r, c) in enumerate(zip(ref_files, cur_files)):
        for f in ("anon_id", "sha256_prefix", "status", "target_id"):
            if r.get(f) != c.get(f):
                return {"section": "real_dual_mode.target_availability", "idx": i, "diff_kind": "field_mismatch", "field": f, "ref": r.get(f), "cand": c.get(f)}
    return None


def _check_synthetic_preprocess(ref_rust: dict[str, Any], cur_rust: dict[str, Any]) -> dict[str, Any] | None:
    rp = ref_rust.get("synthetic_preprocess", {})
    cp = cur_rust.get("synthetic_preprocess", {})
    if not rp.get("sha256_f32_le") or rp.get("shape") != cp.get("shape") or rp.get("sha256_f32_le") != cp.get("sha256_f32_le"):
        return {"section": "real_dual_mode.rust_reference.synthetic_preprocess", "diff_kind": "preprocess_mismatch", "ref": rp.get("sha256_f32_le"), "cand": cp.get("sha256_f32_le")}
    r_pad = rp.get("pad_top_left_rgb")
    c_pad = cp.get("pad_top_left_rgb")
    if not isinstance(r_pad, list) or not isinstance(c_pad, list) or len(r_pad) != 3 or len(c_pad) != 3:
        return {"section": "real_dual_mode.rust_reference.synthetic_preprocess", "diff_kind": "pad_rgb_missing"}
    if not all(abs(float(a) - float(b)) <= 1e-5 for a, b in zip(r_pad, c_pad)):
        return {"section": "real_dual_mode.rust_reference.synthetic_preprocess", "diff_kind": "pad_rgb_drift", "ref": r_pad, "cand": c_pad}
    return None


def _check_sim_matrix(section: str, ref_mat: Any, cur_mat: Any, sim_tol: float) -> dict[str, Any] | None:
    if not isinstance(ref_mat, list) or not isinstance(cur_mat, list) or not ref_mat or not cur_mat:
        return {"section": section, "diff_kind": "sim_matrix_empty"}
    if len(ref_mat) != len(cur_mat):
        return {"section": section, "diff_kind": "sim_matrix_shape_mismatch", "ref": len(ref_mat), "cand": len(cur_mat)}
    for r_idx, (r_row, c_row) in enumerate(zip(ref_mat, cur_mat)):
        if not isinstance(r_row, list) or not isinstance(c_row, list) or not r_row or len(r_row) != len(c_row):
            return {"section": section, "diff_kind": "sim_matrix_shape_mismatch", "row": r_idx}
        for c_idx, (rv, cv) in enumerate(zip(r_row, c_row)):
            if (rv is None) != (cv is None):
                return {"section": section, "diff_kind": "sim_matrix_none_mismatch", "pos": [r_idx, c_idx]}
            if rv is not None and abs(float(cv) - float(rv)) > sim_tol:
                return {"section": section, "diff_kind": "sim_matrix_drift", "pos": [r_idx, c_idx], "ref": rv, "cand": cv}
    return None


def _check_frozen_decisions(
    section: str,
    ref_suite: dict[str, Any],
    cur_suite: dict[str, Any],
    sim_tol: float = 1e-4,
) -> dict[str, Any] | None:
    for f in ("model_id", "threshold"):
        if ref_suite.get(f) is None or ref_suite.get(f) != cur_suite.get(f):
            return {"section": section, "diff_kind": "suite_meta_mismatch", "field": f, "ref": ref_suite.get(f), "cand": cur_suite.get(f)}
    for emb_f in ("raw_embedding_sha16s", "top_embedding_sha16s"):
        re_list, ce_list = ref_suite.get(emb_f), cur_suite.get(emb_f)
        if not isinstance(re_list, list) or not re_list or re_list != ce_list:
            return {"section": section, "diff_kind": "embedding_sha_mismatch", "field": emb_f}
    mat_diff = _check_sim_matrix(section, ref_suite.get("sim_matrix"), cur_suite.get("sim_matrix"), sim_tol)
    if mat_diff is not None:
        return mat_diff
    ref_d = ref_suite.get("decisions", [])
    cur_d = cur_suite.get("decisions", [])
    if len(ref_d) != len(cur_d):
        return {"section": section, "diff_kind": "decision_count_mismatch", "ref": len(ref_d), "cand": len(cur_d)}
    for i, (r_item, c_item) in enumerate(zip(ref_d, cur_d)):
        r_key = (r_item.get("raw_idx"), r_item.get("matched_idx"), r_item.get("status"))
        c_key = (c_item.get("raw_idx"), c_item.get("matched_idx"), c_item.get("status"))
        if r_key != c_key:
            return {"section": section, "diff_kind": "decision_mismatch", "idx": i, "ref": r_key, "cand": c_key}
        for nf in ("score", "second_best_gap"):
            rv, cv = r_item.get(nf), c_item.get(nf)
            if (rv is None) != (cv is None):
                return {"section": section, "diff_kind": "decision_none_mismatch", "idx": i, "field": nf}
            if rv is not None and abs(float(cv) - float(rv)) > sim_tol:
                return {"section": section, "diff_kind": "decision_numeric_drift", "idx": i, "field": nf, "ref": rv, "cand": cv}
    return None


def _check_coarse_align(section: str, ref_list: Any, cur_list: Any) -> dict[str, Any] | None:
    if not isinstance(ref_list, list) or not isinstance(cur_list, list) or not ref_list or len(ref_list) != len(cur_list):
        return {"section": section, "diff_kind": "coarse_align_count_mismatch"}
    for i, (r, c) in enumerate(zip(ref_list, cur_list)):
        for f in ("raw_idx", "matched_idx", "mode_used", "aligned_sha16"):
            if r.get(f) != c.get(f):
                return {"section": section, "idx": i, "diff_kind": "coarse_align_mismatch", "field": f, "ref": r.get(f), "cand": c.get(f)}
    return None


def _check_ctd_priors(ref_rust: dict[str, Any], cur_rust: dict[str, Any]) -> dict[str, Any] | None:
    rp = ref_rust.get("ctd_priors", {})
    cp = cur_rust.get("ctd_priors", {})
    for key in ("suite1_raw", "suite1_top", "suite2_raw", "suite2_top"):
        r_list, c_list = rp.get(key), cp.get(key)
        if not isinstance(r_list, list) or not isinstance(c_list, list) or not r_list or len(r_list) != len(c_list):
            return {"section": f"real_dual_mode.rust_reference.ctd_priors.{key}", "diff_kind": "ctd_priors_count_mismatch"}
        for i, (r, c) in enumerate(zip(r_list, c_list)):
            for f in ("anon_id", "hw", "sha256_u8", "nonzero_px"):
                if r.get(f) != c.get(f):
                    return {"section": f"real_dual_mode.rust_reference.ctd_priors.{key}", "idx": i, "diff_kind": "ctd_prior_mismatch", "field": f, "ref": r.get(f), "cand": c.get(f)}
    return None


def _check_python_vs_rust(
    cur_real: dict[str, Any],
    *,
    max_tensor_mae: float,
    max_matcher_sim_diff: float,
    max_ctd_mae_u8: float,
    min_ctd_iou_128: float,
) -> dict[str, Any] | None:
    m = cur_real.get("python_vs_rust_matcher", {})
    for flag in ("passed", "pad_exact_match", "dinov2_top1_exact_match", "resnet50_top1_exact_match"):
        if m.get(flag) is not True:
            return {"section": "real_dual_mode.python_vs_rust_matcher", "diff_kind": "flag_failed", "field": flag, "cand": m.get(flag)}
    if m.get("tensor_mae") is None or float(m["tensor_mae"]) > max_tensor_mae:
        return {"section": "real_dual_mode.python_vs_rust_matcher", "diff_kind": "tensor_mae_exceeded", "cand": m.get("tensor_mae")}
    for sf in ("dinov2_sim_max_abs_diff", "resnet50_sim_max_abs_diff"):
        if m.get(sf) is None or float(m[sf]) > max_matcher_sim_diff:
            return {"section": "real_dual_mode.python_vs_rust_matcher", "diff_kind": "sim_diff_exceeded", "field": sf, "cand": m.get(sf)}
    for cf in ("dinov2_threshold_crossings", "resnet50_threshold_crossings", "dinov2_review_gap_crossings", "resnet50_review_gap_crossings"):
        if m.get(cf) != 0:
            return {"section": "real_dual_mode.python_vs_rust_matcher", "diff_kind": "crossing_nonzero", "field": cf, "cand": m.get(cf)}
    c = cur_real.get("python_vs_rust_ctd", {})
    if c.get("passed") is not True:
        return {"section": "real_dual_mode.python_vs_rust_ctd", "diff_kind": "ctd_check_failed", "cand": c.get("passed")}
    if c.get("max_mae_u8") is None or float(c["max_mae_u8"]) > max_ctd_mae_u8:
        return {"section": "real_dual_mode.python_vs_rust_ctd", "diff_kind": "ctd_mae_exceeded", "cand": c.get("max_mae_u8")}
    if c.get("min_iou_128") is None or float(c["min_iou_128"]) < min_ctd_iou_128:
        return {"section": "real_dual_mode.python_vs_rust_ctd", "diff_kind": "ctd_iou_below_min", "cand": c.get("min_iou_128")}
    return None


def _check_frozen_rows(
    section: str,
    ref_rows: Any,
    cur_rows: Any,
    max_mask_diff_px: int,
) -> dict[str, Any] | None:
    if not isinstance(ref_rows, list) or not isinstance(cur_rows, list) or not ref_rows or len(ref_rows) != len(cur_rows):
        return {"section": section, "diff_kind": "row_count_mismatch", "ref": len(ref_rows or []), "cand": len(cur_rows or [])}
    for i, (r_row, c_row) in enumerate(zip(ref_rows, cur_rows)):
        for field in ("anon_id", "mode", "in_bounds_pct", "base_shape", "top_shape", "pairing_source", "gpu_flag", "raw_objs", "top_objs", "route", "error_code"):
            if r_row.get(field) != c_row.get(field):
                return {"section": section, "idx": i, "anon_id": r_row.get("anon_id"), "diff_kind": "field_mismatch", "field": field, "ref": r_row.get(field), "cand": c_row.get(field)}
        if c_row.get("error_code") is not None:
            return {"section": section, "idx": i, "anon_id": r_row.get("anon_id"), "diff_kind": "row_error_code", "cand": c_row.get("error_code")}
        for px_field in ("mask_nonzero_px", "text_nonzero_px"):
            r_px, c_px = r_row.get(px_field), c_row.get(px_field)
            if r_px is None or c_px is None or int(r_px) < 0 or int(c_px) < 0 or abs(int(c_px) - int(r_px)) > max_mask_diff_px:
                return {"section": section, "idx": i, "anon_id": r_row.get("anon_id"), "diff_kind": f"{px_field}_drift", "ref": r_px, "cand": c_px}
        if max_mask_diff_px == 0:
            for hash_field in ("mask_sha16", "blended_sha16"):
                if r_row.get(hash_field) != c_row.get(hash_field):
                    return {"section": section, "idx": i, "anon_id": r_row.get("anon_id"), "diff_kind": "hash_mismatch", "field": hash_field, "ref": r_row.get(hash_field), "cand": c_row.get(hash_field)}
    return None


def _check_frozen_core_sections(
    baseline: dict[str, Any],
    current: dict[str, Any],
    max_mask_diff_px: int,
) -> dict[str, Any] | None:
    ref_shas = _extract_model_sha_map(baseline.get("models_verified", {}))
    cur_shas = _extract_model_sha_map(current.get("models_verified", {}))
    if not ref_shas or ref_shas != cur_shas:
        return {"section": "models_verified", "diff_kind": "model_sha_mismatch", "ref": ref_shas, "cand": cur_shas}

    ref_gray = baseline.get("checks", {}).get("grayscale_matrix", {})
    cur_gray = current.get("checks", {}).get("grayscale_matrix", {})
    if cur_gray.get("core_passed") != 76 or len(cur_gray.get("boundary_results") or []) != 12 or ref_gray.get("boundary_results") != cur_gray.get("boundary_results"):
        return {
            "section": "checks.grayscale_matrix",
            "diff_kind": "grayscale_matrix_drift",
            "ref_core": ref_gray.get("core_passed"),
            "cand_core": cur_gray.get("core_passed"),
        }

    ref_modes = baseline.get("checks", {}).get("synthetic_replay", {}).get("modes", {})
    cur_modes = current.get("checks", {}).get("synthetic_replay", {}).get("modes", {})
    for mode_name in ("TextOnly", "PlainBubble"):
        rm = ref_modes.get(mode_name, {})
        cm = cur_modes.get(mode_name, {})
        diff_px = cm.get("max_mask_diff_px")
        blend_diff = cm.get("max_blend_diff_px")
        if (
            rm.get("mask_nonzero_px") != cm.get("mask_nonzero_px")
            or diff_px is None
            or int(diff_px) > max_mask_diff_px
            or blend_diff is None
            or int(blend_diff) > max_mask_diff_px
        ):
            return {
                "section": "checks.synthetic_replay",
                "mode": mode_name,
                "diff_kind": "synthetic_replay_drift",
                "ref_px": rm.get("mask_nonzero_px"),
                "cand_px": cm.get("mask_nonzero_px"),
                "max_mask_diff_px": diff_px,
                "max_blend_diff_px": blend_diff,
            }
    return None


def compare_against_frozen_baseline(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    max_mask_diff_px: int = 0,
    sim_tol: float = 1e-4,
    max_matcher_sim_diff: float = 0.02,
    max_tensor_mae: float = 0.01,
    max_ctd_mae_u8: float = 2.0,
    min_ctd_iou_128: float = 0.95,
) -> dict[str, Any]:
    """Compare a current P0 full report against a frozen baseline.json and report the first diff."""
    checked = [
        "env.legacy_repo.commit_ref",
        "real_dual_mode.rust_reference.rs_git_head",
        "real_dual_mode.rust_reference.runtime_devices",
        "models_verified",
        "checks.grayscale_matrix",
        "checks.synthetic_replay",
        "real_dual_mode.cold_warm_calibration",
        "real_dual_mode.sample_identities",
        "real_dual_mode.rust_reference.synthetic_preprocess",
        "real_dual_mode.rust_reference.suite1_dinov2",
        "real_dual_mode.rust_reference.suite2_resnet50",
        "real_dual_mode.rust_reference.coarse_align",
        "real_dual_mode.rust_reference.ctd_priors",
        "real_dual_mode.python_vs_rust_matcher",
        "real_dual_mode.python_vs_rust_ctd",
        "real_dual_mode.suite1_text_rows",
        "real_dual_mode.suite1_plain_rows",
        "real_dual_mode.suite2_text_rows",
        "real_dual_mode.suite2_plain_rows",
    ]
    ref_real = baseline.get("real_dual_mode", {})
    cur_real = current.get("real_dual_mode", {})
    ref_rust = ref_real.get("rust_reference", {})
    cur_rust = cur_real.get("rust_reference", {})
    cur_cal = cur_real.get("cold_warm_calibration", {})
    cal_max = cur_cal.get("text_only_mask_diff_max_px")

    if "per_page" in ref_real.get("python_vs_rust_ctd", {}):
        diff = _check_ctd_details(cur_real)
        if diff:
            return {"passed": False, "checked_sections": checked, "first_diff": diff}
    checks_to_run = [
        _check_metadata_and_devices(baseline, current),
        _check_frozen_core_sections(baseline, current, max_mask_diff_px),
        (
            {"section": "real_dual_mode.cold_warm_calibration", "diff_kind": "calibration_failed", "passed": cur_cal.get("passed"), "text_only_mask_diff_max_px": cal_max}
            if (cur_cal.get("passed") is not True or cal_max is None or int(cal_max) > max_mask_diff_px)
            else None
        ),
        _check_sample_identities(ref_real, cur_real),
        _check_synthetic_preprocess(ref_rust, cur_rust),
        _check_frozen_decisions("real_dual_mode.rust_reference.suite1_dinov2", ref_rust.get("suite1_dinov2", {}), cur_rust.get("suite1_dinov2", {}), sim_tol),
        _check_frozen_decisions("real_dual_mode.rust_reference.suite2_resnet50", ref_rust.get("suite2_resnet50", {}), cur_rust.get("suite2_resnet50", {}), sim_tol),
        _check_coarse_align("real_dual_mode.rust_reference.coarse_align_suite1_xfeat", ref_rust.get("coarse_align_suite1_xfeat"), cur_rust.get("coarse_align_suite1_xfeat")),
        _check_coarse_align("real_dual_mode.rust_reference.coarse_align_suite2_direct", ref_rust.get("coarse_align_suite2_direct"), cur_rust.get("coarse_align_suite2_direct")),
        _check_ctd_priors(ref_rust, cur_rust),
        _check_python_vs_rust(cur_real, max_tensor_mae=max_tensor_mae, max_matcher_sim_diff=max_matcher_sim_diff, max_ctd_mae_u8=max_ctd_mae_u8, min_ctd_iou_128=min_ctd_iou_128),
    ]
    for row_key in ("suite1_text_rows", "suite1_plain_rows", "suite2_text_rows", "suite2_plain_rows"):
        checks_to_run.append(_check_frozen_rows(f"real_dual_mode.{row_key}", ref_real.get(row_key), cur_real.get(row_key), max_mask_diff_px))

    for diff in checks_to_run:
        if diff is not None:
            return {"passed": False, "checked_sections": checked, "first_diff": diff}
    return {"passed": True, "checked_sections": checked, "first_diff": None}


def _check_ctd_details(real):
    stats = real.get("python_vs_rust_ctd", {})
    rows = stats.get("per_page") or []
    failure = {"section": "python_vs_rust_ctd", "diff_kind": "incomplete_or_inconsistent_page_metrics"}
    if not rows or [r.get("anon_id") for r in rows] != [p["anon_id"] for p in real["anon_pages"]]:
        return failure
    tiles = [r.get(key) or {} for r in rows for key in ("suite1_raw", "suite1_top", "suite2_raw", "suite2_top")]
    for key, aggregate, op, limit in (("iou_128", "min_iou_128", min, 1),
                                       ("mae_u8", "max_mae_u8", max, 255),
                                       ("max_abs_diff_u8", "max_abs_diff_u8", max, 255)):
        values = [t.get(key) for t in tiles]
        if any(v is None or not 0 <= v <= limit for v in values) or op(values) != stats.get(aggregate):
            return failure
    return None
