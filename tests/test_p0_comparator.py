"""P0 baseline comparator, synthetic fixture, grayscale matrix, MRP1, and verifier tests."""

from __future__ import annotations

from pathlib import Path
import os
import struct
import subprocess
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.reference.comparator import (
    ERROR_BUDGET_POLICIES,
    blend_soft_alpha_exact,
    compare_against_frozen_baseline,
    compare_stage_summaries,
    decode_mrp1,
    encode_mrp1,
    run_fault_injection_calibration,
)
from tools.reference.khl_capture import (
    _ctd_predict_prob_rust_exact,
    classify_sample_identities,
    evaluate_calibration_diffs,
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

RS_ROOT = Path(os.environ.get("MANGA_RS_ROOT", PROJECT_ROOT.parent / "manga-remake-rs"))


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


def test_calibration_diffs_fails_on_1px_error():
    assert evaluate_calibration_diffs([1, 0, 1], error_budget_px=0)["passed"] is False
    assert evaluate_calibration_diffs([0, 0, 0], error_budget_px=0)["passed"] is True
    assert evaluate_calibration_diffs([], error_budget_px=0)["passed"] is False


def _make_sample_frozen_report() -> dict:
    row = {
        "anon_id": "real_01",
        "gpu_flag": 1,
        "raw_objs": 3,
        "top_objs": 2,
        "route": "roma",
        "mask_nonzero_px": 100,
        "text_nonzero_px": 40,
        "mask_sha16": "0123456789abcdef",
        "blended_sha16": "fedcba9876543210",
        "error_code": None,
    }
    decision = {
        "raw_idx": 0,
        "matched_idx": 0,
        "status": "Confirmed",
        "score": 0.92,
        "second_best_gap": 0.15,
    }
    prior_entry = {"anon_id": "real_01", "hw": [16, 16], "sha256_u8": "a" * 64, "nonzero_px": 10}
    align_entry = {"raw_idx": 0, "matched_idx": 0, "mode_used": "DirectResize", "aligned_sha16": "1" * 16}
    return {
        "env": {"legacy_repo": {"commit_ref": "9329b39caad6aff336a9d1757b655ce232e84f52"}},
        "models_verified": {"models": {"ctd.onnx": {"sha256": "abc"}}},
        "checks": {
            "grayscale_matrix": {"core_passed": 76, "boundary_results": [{"idx": i} for i in range(12)]},
            "synthetic_replay": {
                "modes": {
                    "TextOnly": {"mask_nonzero_px": 42, "max_mask_diff_px": 0, "max_blend_diff_px": 0},
                    "PlainBubble": {"mask_nonzero_px": 50, "max_mask_diff_px": 0, "max_blend_diff_px": 0},
                }
            },
        },
        "real_dual_mode": {
            "pair_count": 1,
            "anon_pages": [{"anon_id": "real_01", "raw_sha12": "111111111111", "top_sha12": "222222222222"}],
            "target_availability": {
                "target_status": {"005": "exact_stem_unverified_fingerprint"},
                "files": [{"anon_id": "real_01", "sha256_prefix": "111111111111", "status": "exact_stem_unverified_fingerprint", "target_id": "005"}],
            },
            "cold_warm_calibration": {"passed": True, "text_only_mask_diff_max_px": 0},
            "rust_reference": {
                "rs_git_head": "deadbeef1234",
                "runtime_devices": {"requested_use_gpu": False, "matcher": {"provider": "cpu", "device": "cpu"}},
                "pages": [{
                    "anon_id": "real_01",
                    "raw_sha256": "1" * 64,
                    "top_sha256": "2" * 64,
                    "raw_hw": [16, 16],
                    "top_hw": [16, 16],
                }],
                "synthetic_preprocess": {
                    "shape": [1, 3, 224, 224],
                    "sha256_f32_le": "f" * 64,
                    "pad_top_left_rgb": [0.0, 0.0, 0.0],
                },
                "suite1_dinov2": {
                    "model_id": "dinov2_vits14.onnx",
                    "threshold": 0.70,
                    "raw_embedding_sha16s": ["a" * 16],
                    "top_embedding_sha16s": ["b" * 16],
                    "sim_matrix": [[0.92]],
                    "decisions": [dict(decision)],
                },
                "suite2_resnet50": {
                    "model_id": "matcher_resnet50.onnx",
                    "threshold": 0.75,
                    "raw_embedding_sha16s": ["c" * 16],
                    "top_embedding_sha16s": ["d" * 16],
                    "sim_matrix": [[0.93]],
                    "decisions": [dict(decision, score=0.93)],
                },
                "coarse_align_suite1_xfeat": [dict(align_entry)],
                "coarse_align_suite2_direct": [dict(align_entry)],
                "ctd_priors": {
                    "suite1_raw": [dict(prior_entry)],
                    "suite1_top": [dict(prior_entry)],
                    "suite2_raw": [dict(prior_entry)],
                    "suite2_top": [dict(prior_entry)],
                },
            },
            "python_vs_rust_matcher": {
                "passed": True,
                "tensor_mae": 0.002,
                "pad_exact_match": True,
                "dinov2_sim_max_abs_diff": 0.01,
                "dinov2_top1_exact_match": True,
                "dinov2_threshold_crossings": 0,
                "dinov2_review_gap_crossings": 0,
                "resnet50_sim_max_abs_diff": 0.01,
                "resnet50_top1_exact_match": True,
                "resnet50_threshold_crossings": 0,
                "resnet50_review_gap_crossings": 0,
            },
            "python_vs_rust_ctd": {"passed": True, "max_mae_u8": 0.5, "min_iou_128": 0.99},
            "suite1_text_rows": [dict(row)],
            "suite1_plain_rows": [dict(row)],
            "suite2_text_rows": [dict(row)],
            "suite2_plain_rows": [dict(row)],
        },
    }


def _mutate_case(kind: str, r: dict) -> None:
    real = r["real_dual_mode"]
    rust = real["rust_reference"]
    if kind == "mask_plus_1px":
        real["suite1_text_rows"][0]["mask_nonzero_px"] = 101
    elif kind == "mask_sha_tamper":
        real["suite2_plain_rows"][0]["mask_sha16"] = "ffffffffffffffff"
    elif kind == "dino_top1_false":
        real["python_vs_rust_matcher"]["dinov2_top1_exact_match"] = False
    elif kind == "r50_top1_false":
        real["python_vs_rust_matcher"]["resnet50_top1_exact_match"] = False
    elif kind == "pad_exact_false":
        real["python_vs_rust_matcher"]["pad_exact_match"] = False
    elif kind == "dino_sim_diff_1":
        real["python_vs_rust_matcher"]["dinov2_sim_max_abs_diff"] = 1.0
    elif kind == "dino_th_crossing_1":
        real["python_vs_rust_matcher"]["dinov2_threshold_crossings"] = 1
    elif kind == "sim_matrix_zero":
        rust["suite1_dinov2"]["sim_matrix"] = [[0]]
    elif kind == "raw_emb_sha_tamper":
        rust["suite1_dinov2"]["raw_embedding_sha16s"] = ["z" * 16]
    elif kind == "text_nonzero_neg1":
        real["suite1_text_rows"][0]["text_nonzero_px"] = -1
    elif kind == "anon_pages_tamper":
        real["anon_pages"][0]["raw_sha12"] = "000000000000"
    elif kind == "rust_pages_tamper":
        rust["pages"][0]["top_sha256"] = "9" * 64
    elif kind == "target_avail_tamper":
        real["target_availability"]["files"][0]["target_id"] = "006"
    elif kind == "coarse_align_sha":
        rust["coarse_align_suite1_xfeat"][0]["aligned_sha16"] = "0" * 16
    elif kind == "ctd_priors_sha":
        rust["ctd_priors"]["suite1_raw"][0]["sha256_u8"] = "0" * 64
    elif kind == "py_vs_rs_ctd_fail":
        real["python_vs_rust_ctd"]["passed"] = False
    elif kind == "rs_git_head_tamper":
        rust["rs_git_head"] = "cafebabe"
    elif kind == "runtime_devices_tamper":
        rust["runtime_devices"]["requested_use_gpu"] = True
    elif kind == "missing_suite1_plain":
        del real["suite1_plain_rows"]
    elif kind == "calib_1px_fail":
        real["cold_warm_calibration"]["text_only_mask_diff_max_px"] = 1
    elif kind == "model_sha_tamper":
        r["models_verified"]["models"]["ctd.onnx"]["sha256"] = "tampered"


def test_frozen_baseline_comparator_self_match_and_error_budget_policies():
    import copy

    assert set(ERROR_BUDGET_POLICIES.keys()) == {
        "same_input_algorithm_replay",
        "same_device_worker_vs_direct",
        "cross_library_preprocess_and_ctd",
        "cross_device_matching_invariance",
    }
    base = _make_sample_frozen_report()
    res = compare_against_frozen_baseline(base, copy.deepcopy(base), max_mask_diff_px=0)
    assert res["passed"] is True
    assert res["first_diff"] is None


@pytest.mark.parametrize(
    "kind",
    [
        "mask_plus_1px",
        "mask_sha_tamper",
        "dino_top1_false",
        "r50_top1_false",
        "pad_exact_false",
        "dino_sim_diff_1",
        "dino_th_crossing_1",
        "sim_matrix_zero",
        "raw_emb_sha_tamper",
        "text_nonzero_neg1",
        "anon_pages_tamper",
        "rust_pages_tamper",
        "target_avail_tamper",
        "coarse_align_sha",
        "ctd_priors_sha",
        "py_vs_rs_ctd_fail",
        "rs_git_head_tamper",
        "runtime_devices_tamper",
        "missing_suite1_plain",
        "calib_1px_fail",
        "model_sha_tamper",
    ],
)
def test_frozen_baseline_comparator_rejects_every_fault(kind: str):
    import copy

    base = _make_sample_frozen_report()
    cand = copy.deepcopy(base)
    _mutate_case(kind, cand)
    res = compare_against_frozen_baseline(base, cand, max_mask_diff_px=0)
    assert res["passed"] is False, f"expected failure for {kind}"
    assert res["first_diff"] is not None


def test_ctd_predict_prob_rust_exact_global_plus_tiled_and_small_global():
    class _DummyInp:
        name = "input"

    class _MockCtdSession:
        def __init__(self, fill_global: float, fill_tile: float) -> None:
            self.fill_global = fill_global
            self.fill_tile = fill_tile
            self.calls = 0

        def get_inputs(self):
            return [_DummyInp()]

        def run(self, _names, _feed):
            self.calls += 1
            val = self.fill_global if self.calls == 1 else self.fill_tile
            return [np.full((1, 1, 1024, 1024), val, dtype=np.float32)]

    big = np.zeros((1200, 1100, 3), dtype=np.uint8)
    sess_big = _MockCtdSession(fill_global=0.2, fill_tile=0.8)
    out_big = _ctd_predict_prob_rust_exact(sess_big, big, tiled_inference=True, tile_size=1024, tile_overlap=192)
    assert sess_big.calls == 5  # 1 global + 4 tiles (2x2)
    assert out_big.shape == (1200, 1100)
    assert int(out_big.min()) == 204  # max(51, 204)

    small = np.zeros((800, 600, 3), dtype=np.uint8)
    sess_small = _MockCtdSession(fill_global=0.5, fill_tile=0.9)
    out_small = _ctd_predict_prob_rust_exact(sess_small, small, tiled_inference=False)
    assert sess_small.calls == 1
    assert out_small.shape == (800, 600)
    assert int(out_small.max()) == 128


def test_sample_identity_rejects_ambiguous_substring_025(tmp_path: Path):
    f1 = tmp_path / "005.jpg"
    f2 = tmp_path / "006.jpg"
    f3 = tmp_path / "image_0025.jpg"
    f1.write_bytes(b"aaa")
    f2.write_bytes(b"bbb")
    f3.write_bytes(b"ccc")
    res = classify_sample_identities([f1, f2, f3], source_root_id="test_root")
    assert "005" in res["exact_stem_unverified_ids"]
    assert "006" in res["exact_stem_unverified_ids"]
    assert "025" in res["missing_ids"]
    assert "025" not in res["available_ids"]
    assert res["files"][2]["status"] == "ambiguous_filename_unverified"
    assert res["files"][2]["target_id"] is None


def test_p2_full_returns_exit_code_2_when_real_fixtures_missing(tmp_path: Path):
    raw_empty = tmp_path / "raw"
    top_empty = tmp_path / "top"
    raw_empty.mkdir()
    top_empty.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "tools/verify.py",
            "--phase", "P2",
            "--profile", "full",
            "--raw-dir", str(raw_empty),
            "--top-dir", str(top_empty),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        # Native Windows providers can mix UTF-16 stderr with Python UTF-8 logs.
    )
    assert proc.returncode == 2
