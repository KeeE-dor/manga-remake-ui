"""P0 baseline comparator, synthetic fixture, grayscale matrix, MRP1, and verifier tests."""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.reference.comparator import (
    blend_soft_alpha_exact,
    compare_stage_summaries,
    decode_mrp1,
    encode_mrp1,
    run_fault_injection_calibration,
)
from tools.reference.khl_capture import (
    parse_khl_response_frames,
    run_grayscale_matrix_reference,
    run_synthetic_replay_determinism,
)
from tools.reference.synthetic_gen import (
    MANUAL_ALPHA_LEVELS,
    SYNTHETIC_SCENARIO_NAMES,
    build_grayscale_matrix_cases,
    build_synthetic_manifest,
    build_synthetic_scenarios,
)

RS_ROOT = PROJECT_ROOT.parent / "manga-remake-rs"


def test_eleven_synthetic_scenarios_present():
    scenarios = build_synthetic_scenarios()
    assert tuple(scenarios.keys()) == SYNTHETIC_SCENARIO_NAMES
    assert len(scenarios) == 11
    soft = scenarios["manual_soft_edge"]
    assert set(np.unique(soft.prior).tolist()) == set(MANUAL_ALPHA_LEVELS)
    conflict = scenarios["same_filename_conflict"]
    assert len(conflict.metadata["conflict_fixtures"]) == 5


def test_grayscale_matrix_counts_and_reference():
    cases = build_grayscale_matrix_cases()
    assert len(cases) == 88
    assert sum(1 for c in cases if c.group == "core") == 76
    assert sum(1 for c in cases if c.group == "boundary") == 12
    res = run_grayscale_matrix_reference(RS_ROOT)
    assert res["passed"] is True
    assert res["core_passed"] == 76
    assert res["boundary_total"] == 12


def test_synthetic_replay_determinism_dual_mode():
    res = run_synthetic_replay_determinism(RS_ROOT, repeats=3)
    assert res["passed"] is True
    assert res["modes"]["TextOnly"]["max_mask_diff_px"] == 0
    assert res["modes"]["PlainBubble"]["max_mask_diff_px"] == 0


def test_soft_alpha_exact_boundary_values():
    base = np.full((1, 6, 3), 10, dtype=np.uint8)
    top = np.full((1, 6, 3), 240, dtype=np.uint8)
    mask = np.array([[0, 1, 127, 128, 254, 255]], dtype=np.uint8)
    out = blend_soft_alpha_exact(base, top, mask)
    expected = [
        (10 * (255 - m) + 240 * m + 127) // 255
        for m in (0, 1, 127, 128, 254, 255)
    ]
    assert out[0, :, 0].tolist() == expected
    assert int(out[0, 0, 0]) == 10
    assert int(out[0, 5, 0]) == 240


def test_mrp1_roundtrip_and_rejection():
    blob = encode_mrp1(b"width=10\nheight=10\n", b"\x01\x02", b"", b"\xaa\xbb\xcc")
    parsed = decode_mrp1(blob)
    assert parsed["meta"] == b"width=10\nheight=10\n"
    assert parsed["mask"] == b"\x01\x02"
    assert parsed["review"] == b""
    assert parsed["top"] == b"\xaa\xbb\xcc"

    with pytest.raises(ValueError, match="mrp_invalid_magic"):
        decode_mrp1(b"BAD!" + blob[4:])
    with pytest.raises(ValueError, match="mrp_chunk_truncated"):
        decode_mrp1(blob[:-2])
    with pytest.raises(ValueError, match="mrp_chunk_exceeds_limit"):
        decode_mrp1(blob, max_chunk_bytes=4)
    with pytest.raises(ValueError, match="mrp_trailing_bytes"):
        decode_mrp1(blob + b"\x00")


def test_fault_injection_calibration():
    res = run_fault_injection_calibration()
    assert res["passed"] is True
    assert res["checks"]["mask_flip_1px"]["passed"] is True
    assert res["checks"]["pair_swap_1"]["passed"] is True
    assert res["checks"]["mrp_chunk_truncated"]["passed"] is True


def test_stage_comparator_identifies_first_diff():
    ref = {"pairing": {"pairs": [("a", "b")]}, "mask": {"mask": np.zeros((4, 4), dtype=np.uint8)}}
    cand = {"pairing": {"pairs": [("a", "c")]}, "mask": {"mask": np.ones((4, 4), dtype=np.uint8)}}
    res = compare_stage_summaries(ref, cand)
    assert res["match"] is False
    assert res["first_diff"]["stage"] == "pairing"
    assert res["first_diff"]["diff_kind"] == "pair_mismatch"


def test_verify_cli_exit_code_missing_rs_root():
    proc = subprocess.run(
        [sys.executable, "tools/verify.py", "--phase", "P0", "--profile", "fast", "--rs-root", "nonexistent_dir_xyz"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 2


def test_synthetic_manifest_is_deterministic_and_binary_free():
    m1 = build_synthetic_manifest()
    m2 = build_synthetic_manifest()
    assert m1 == m2
    assert m1["scenario_count"] == 11
    assert m1["grayscale_matrix"]["total_count"] == 88


def test_khl1_response_frame_parsing_and_errors():
    base = np.full((4, 4, 3), 20, dtype=np.uint8)
    top = np.full((4, 4, 3), 220, dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[1, 1] = 255
    mask[2, 2] = 128
    text = np.zeros((4, 4), dtype=np.uint8)
    text[1, 1] = 255
    header = struct.pack("<4sIII", b"KHL1", 1, 3, 2)
    frame = b"".join((header, top.tobytes(), mask.tobytes(), text.tobytes()))
    parsed = parse_khl_response_frames(frame, [base])
    assert len(parsed) == 1
    item = parsed[0]
    assert item["gpu_flag"] == 1
    assert item["raw_objs"] == 3
    assert item["top_objs"] == 2
    assert item["mask_nonzero_px"] == 2
    assert item["text_nonzero_px"] == 1
    assert len(item["blended_sha16"]) == 16

    bad_magic = struct.pack("<4sIII", b"BAD!", 1, 3, 2) + frame[16:]
    with pytest.raises(ValueError, match="khl_invalid_magic"):
        parse_khl_response_frames(bad_magic, [base])
    with pytest.raises(ValueError, match="khl_header_truncated"):
        parse_khl_response_frames(frame[:8], [base])
    with pytest.raises(ValueError, match="khl_payload_truncated"):
        parse_khl_response_frames(frame[:-5], [base])
