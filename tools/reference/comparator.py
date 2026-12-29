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
