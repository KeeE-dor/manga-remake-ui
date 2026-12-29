"""Exact integer soft-alpha blending, MRP1 chunk validator, stage comparator, and fault calibration."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

MRP_MAGIC = b"MRP1"
MAX_MRP_CHUNK_BYTES = 256 * 1024 * 1024
MRP_CHUNK_NAMES = ("meta", "mask", "review", "top")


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


def _check_frozen_decisions(
    section: str,
    ref_suite: dict[str, Any],
    cur_suite: dict[str, Any],
) -> dict[str, Any] | None:
    ref_d = ref_suite.get("decisions", [])
    cur_d = cur_suite.get("decisions", [])
    if len(ref_d) != len(cur_d):
        return {"section": section, "diff_kind": "decision_count_mismatch", "ref": len(ref_d), "cand": len(cur_d)}
    for i, (r_item, c_item) in enumerate(zip(ref_d, cur_d)):
        r_key = (r_item.get("raw_idx"), r_item.get("matched_idx"), r_item.get("status"))
        c_key = (c_item.get("raw_idx"), c_item.get("matched_idx"), c_item.get("status"))
        if r_key != c_key:
            return {"section": section, "diff_kind": "decision_mismatch", "idx": i, "ref": r_key, "cand": c_key}
    return None


def _check_frozen_rows(
    section: str,
    ref_rows: list[dict[str, Any]],
    cur_rows: list[dict[str, Any]],
    max_mask_diff_px: int,
) -> dict[str, Any] | None:
    if len(ref_rows) != len(cur_rows):
        return {"section": section, "diff_kind": "row_count_mismatch", "ref": len(ref_rows), "cand": len(cur_rows)}
    for i, (r_row, c_row) in enumerate(zip(ref_rows, cur_rows)):
        for field in ("anon_id", "raw_objs", "top_objs", "route"):
            if r_row.get(field) != c_row.get(field):
                return {
                    "section": section,
                    "idx": i,
                    "anon_id": r_row.get("anon_id"),
                    "diff_kind": "field_mismatch",
                    "field": field,
                    "ref": r_row.get(field),
                    "cand": c_row.get(field),
                }
        r_px = r_row.get("mask_nonzero_px")
        c_px = c_row.get("mask_nonzero_px")
        if r_px is None or c_px is None or abs(int(c_px) - int(r_px)) > max_mask_diff_px:
            return {
                "section": section,
                "idx": i,
                "anon_id": r_row.get("anon_id"),
                "diff_kind": "mask_nonzero_px_drift",
                "ref": r_px,
                "cand": c_px,
            }
        if max_mask_diff_px == 0:
            for hash_field in ("mask_sha16", "blended_sha16"):
                if r_row.get(hash_field) != c_row.get(hash_field):
                    return {
                        "section": section,
                        "idx": i,
                        "anon_id": r_row.get("anon_id"),
                        "diff_kind": "hash_mismatch",
                        "field": hash_field,
                        "ref": r_row.get(hash_field),
                        "cand": c_row.get(hash_field),
                    }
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
    if cur_gray.get("core_passed") != 76 or ref_gray.get("boundary_results") != cur_gray.get("boundary_results"):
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
        if rm.get("mask_nonzero_px") != cm.get("mask_nonzero_px") or diff_px is None or int(diff_px) > max_mask_diff_px:
            return {
                "section": "checks.synthetic_replay",
                "mode": mode_name,
                "diff_kind": "synthetic_replay_drift",
                "ref_px": rm.get("mask_nonzero_px"),
                "cand_px": cm.get("mask_nonzero_px"),
                "max_mask_diff_px": diff_px,
            }
    return None


def compare_against_frozen_baseline(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    max_mask_diff_px: int = 0,
) -> dict[str, Any]:
    """Compare a current P0 full report against a frozen baseline.json and report the first diff."""
    checked = [
        "models_verified",
        "checks.grayscale_matrix",
        "checks.synthetic_replay",
        "real_dual_mode.cold_warm_calibration",
        "real_dual_mode.rust_reference",
        "real_dual_mode.suite1_rows",
        "real_dual_mode.suite2_text_rows",
        "real_dual_mode.suite2_plain_rows",
    ]
    core_diff = _check_frozen_core_sections(baseline, current, max_mask_diff_px)
    if core_diff is not None:
        return {"passed": False, "checked_sections": checked, "first_diff": core_diff}

    ref_real = baseline.get("real_dual_mode", {})
    cur_real = current.get("real_dual_mode", {})
    cur_cal = cur_real.get("cold_warm_calibration", {})
    cal_max = cur_cal.get("text_only_mask_diff_max_px")
    if cur_cal.get("passed") is not True or cal_max is None or int(cal_max) > max_mask_diff_px:
        return {
            "passed": False,
            "checked_sections": checked,
            "first_diff": {
                "section": "real_dual_mode.cold_warm_calibration",
                "diff_kind": "calibration_failed",
                "passed": cur_cal.get("passed"),
                "text_only_mask_diff_max_px": cal_max,
            },
        }

    ref_rust = ref_real.get("rust_reference", {})
    cur_rust = cur_real.get("rust_reference", {})
    for suite_key in ("suite1_dinov2", "suite2_resnet50"):
        d = _check_frozen_decisions(
            f"real_dual_mode.rust_reference.{suite_key}",
            ref_rust.get(suite_key, {}),
            cur_rust.get(suite_key, {}),
        )
        if d is not None:
            return {"passed": False, "checked_sections": checked, "first_diff": d}

    for row_key in ("suite1_rows", "suite2_text_rows", "suite2_plain_rows"):
        d = _check_frozen_rows(
            f"real_dual_mode.{row_key}",
            ref_real.get(row_key, []),
            cur_real.get(row_key, []),
            max_mask_diff_px,
        )
        if d is not None:
            return {"passed": False, "checked_sections": checked, "first_diff": d}

    return {"passed": True, "checked_sections": checked, "first_diff": None}
