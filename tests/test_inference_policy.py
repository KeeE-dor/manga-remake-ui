"""Policy tests migrated from legacy `test_koharu_layout_policy.py` plus P2 layout evidence checks.

Legacy -> New test name mapping:
- test_resolve_device_priority -> test_layout_resolve_device_priority
- test_keep_both_vram_policy -> test_layout_keep_both_vram_and_oom_flag
- test_khl_protocol_parse_and_roundtrip -> test_layout_protocol_flags_and_options
- test_gray_paper_threshold_201_219 -> test_layout_grayscale_201_to_219_policy
- (new P2) -> test_layout_evidence_order_and_roi_equivalence
- (new P2) -> test_layout_service_singleton_caching_and_device_separation
"""

from __future__ import annotations

import io
import struct
from pathlib import Path
import os
from unittest.mock import patch

import numpy as np
import pytest

from manga_remake.domain.types import CoordinateSpace, LayoutClass
from manga_remake.inference.device import (
    emit_inference_log,
    probe_opencv_distributions,
    select_ort_providers,
)
from manga_remake.inference.layout_service import LayoutInferenceService
from manga_remake.layout import mask as mask_mod, protocol, runtime
from manga_remake.layout.geometry import _roi_to_window


def test_layout_resolve_device_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MANGA_LAYOUT_FORCE_CPU", "1")
    assert runtime._resolve_device() == "cpu"
    monkeypatch.delenv("MANGA_LAYOUT_FORCE_CPU", raising=False)
    with patch.object(runtime.torch.cuda, "is_available", return_value=True):
        assert runtime._resolve_device() == "cuda"
    with (
        patch.object(runtime.torch.cuda, "is_available", return_value=False),
        patch.object(runtime, "_mps_available", return_value=True),
    ):
        assert runtime._resolve_device() == "mps"
    with (
        patch.object(runtime.torch.cuda, "is_available", return_value=False),
        patch.object(runtime, "_mps_available", return_value=False),
    ):
        assert runtime._resolve_device() == "cpu"


def test_layout_force_cpu_overrides_explicit_cuda_and_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MANGA_LAYOUT_FORCE_CPU", "1")
    with (
        patch.object(runtime.torch.cuda, "is_available", return_value=True),
        patch.object(runtime, "_mps_available", return_value=True),
    ):
        assert runtime._resolve_device("cuda", allow_cpu_fallback=False) == "cpu"
        assert runtime._resolve_device("mps", allow_cpu_fallback=False) == "cpu"
        assert runtime._resolve_device("cuda", allow_cpu_fallback=True) == "cpu"
        assert runtime._resolve_device("mps", allow_cpu_fallback=True) == "cpu"


def test_layout_keep_both_vram_and_oom_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MANGA_LAYOUT_FORCE_CPU", raising=False)
    monkeypatch.delenv("MANGA_LAYOUT_KEEP_BOTH_ON_CUDA", raising=False)
    monkeypatch.setattr(runtime, "_KEEP_BOTH_OOM_DISABLED", False)

    with (
        patch.object(runtime.torch.cuda, "is_available", return_value=True),
        patch.object(runtime.torch.cuda, "mem_get_info", return_value=(5 * 1024**3, 8 * 1024**3)),
        patch.object(runtime.torch.cuda, "memory_reserved", return_value=0),
        patch.object(runtime.torch.cuda, "memory_allocated", return_value=0),
    ):
        assert runtime._should_keep_both_on_cuda() is True

    monkeypatch.setattr(runtime, "_KEEP_BOTH_OOM_DISABLED", True)
    with patch.object(runtime.torch.cuda, "is_available", return_value=True):
        assert runtime._should_keep_both_on_cuda() is False
    monkeypatch.setattr(runtime, "_KEEP_BOTH_OOM_DISABLED", False)


def test_layout_protocol_flags_and_options() -> None:
    raw = struct.pack("<BBBBBBBB", 3, 2, 1, 2, 1, 2, 1, 0)
    opts = protocol._parse_align_options(raw)
    assert opts == {
        "warp_mode": 3,
        "nonrigid_strength": 2,
        "resample_filter": 1,
        "tone_match": 2,
        "sharpen_level": 1,
        "mask_expand": 2,
        "mask_coverage": 1,
    }
    w, h, tw, th = 4, 3, 6, 5
    flags = protocol.FLAG_ROMA | protocol.FLAG_NATIVE_TOP | protocol.FLAG_ALIGN_OPTIONS
    frame = (
        struct.pack("<III", w, h, flags)
        + struct.pack("<II", tw, th)
        + raw
        + bytes(w * h * 3)
        + bytes(tw * th * 3)
        + bytes(w * h)
    )
    rw, rh, rflags, ropts, base, top, prior, top_prior = protocol._read_khl_request(io.BytesIO(frame))
    assert (rw, rh, rflags) == (w, h, flags)
    assert ropts == opts
    assert base.shape == (h, w, 3)
    assert top.shape == (th, tw, 3)
    assert prior.shape == (h, w)
    assert top_prior is None


def test_layout_grayscale_201_to_219_policy() -> None:
    # Core gray-paper band (201..219) must cover changed glyphs and spare blank paper.
    from tools.reference.synthetic_gen import build_grayscale_matrix_cases

    cases = [c for c in build_grayscale_matrix_cases() if c.group == "core" and 201 <= c.gray <= 219]
    assert len(cases) > 0
    for case in cases:
        out_mask, _ = mask_mod.compose(
            case.base, case.top, case.raw_objs, case.top_objs, case.prior, mask_coverage=case.mode
        )
        assert not bool(out_mask[case.blank_paper_slice].any())
        assert bool(out_mask[case.glyph_mask].all())
        assert bool(out_mask[case.top_glyph_slice].all())


def test_layout_evidence_order_and_roi_equivalence() -> None:
    h, w = 40, 50
    sub_text = np.ones((6, 8), dtype=bool)
    sub_panel = np.ones((10, 12), dtype=bool)
    groups = [
        [(sub_text, (2, 8, 4, 12))],  # TEXT = 0
        [],  # EFFECT = 1 (empty preserved)
        [],  # BUBBLE = 2 (empty preserved)
        [(sub_panel, (15, 25, 20, 32))],  # PANEL = 3
    ]

    class FakeDetector:
        device = "cpu"

        def detect(self, _rgb: np.ndarray) -> list[list[tuple[np.ndarray, tuple[int, int, int, int]]]]:
            return groups

    svc = LayoutInferenceService(detector_factory=lambda _p: FakeDetector())
    ev = svc.detect_layout(
        np.zeros((h, w, 3), dtype=np.uint8),
        target="base",
        coord_space=CoordinateSpace.BASE_ALIGNED,
        input_fingerprint="fp_test",
    )
    assert ev.input_fingerprint == "fp_test"
    assert ev.coord_space == CoordinateSpace.BASE_ALIGNED
    assert [obj.cls for obj in ev.objects] == [LayoutClass.TEXT, LayoutClass.PANEL]
    obj0 = ev.objects[0]
    assert obj0.local_mask is not None
    full_from_roi = np.zeros((h, w), dtype=bool)
    full_from_roi[obj0.roi.to_slices()] = obj0.local_mask > 0
    full_from_win = _roi_to_window(sub_text, (2, 8, 4, 12), (slice(0, h), slice(0, w)))
    assert np.array_equal(full_from_roi, full_from_win)


def test_layout_service_singleton_caching_and_device_separation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class DummyDetector:
        device = "cpu"

        def detect(self, _rgb: np.ndarray) -> list[list[object]]:
            return [[], [], [], []]

    svc = LayoutInferenceService(requested_device="cuda", detector_factory=lambda _p: DummyDetector())
    assert svc.requested_device == "cuda"
    d1 = svc.get_detector()
    d2 = svc.get_detector()
    assert d1 is d2
    assert svc.detector_load_count == 1
    assert svc.actual_device == "cpu"

    providers, expected, warnings = select_ort_providers(
        "auto", ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    assert providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert expected == "cuda"
    assert "tensorrt_skipped_unverified_runtime_dll" in warnings

    dists = probe_opencv_distributions()
    assert isinstance(dists, list)

    emit_inference_log("info", "unit_test_event", ok=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "@INFER_LOG " in captured.err


def test_layout_force_cpu_ignores_cuda_for_detector_and_roma(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.delenv("MANGA_LAYOUT_FORCE_CPU", raising=False)
    seen_roma_devs: list[str] = []

    class FakeGpuDetector:
        device = "cuda"

        def move_to(self, target: str) -> None:
            self.device = target

        def detect(self, _rgb: np.ndarray) -> list[list[object]]:
            return [[], [], [], []]

    class FakeRoma:
        def to(self, dev: str) -> FakeRoma:
            seen_roma_devs.append(str(dev))
            return self

        def match(self, _base: np.ndarray, _top: np.ndarray) -> dict[str, torch.Tensor]:
            return {
                "warp_AB": torch.zeros((4, 4, 2), dtype=torch.float32),
                "overlap_AB": torch.ones((4, 4), dtype=torch.float32),
            }

    svc = LayoutInferenceService(
        requested_device="cpu",
        detector_factory=lambda _p: FakeGpuDetector(),
        roma_loader=lambda _root: FakeRoma(),
    )
    base = np.full((16, 16, 3), 240, dtype=np.uint8)
    top = np.full((16, 16, 3), 240, dtype=np.uint8)
    prior = np.zeros((16, 16), dtype=np.uint8)

    with (
        patch.object(runtime.torch.cuda, "is_available", return_value=True),
        patch.object(runtime, "_set_roma_device"),
        patch.object(runtime, "_release_cuda"),
    ):
        res = svc.run_layout_page(base, top, prior, flags=protocol.FLAG_ROMA)
        assert res.actual_device == "cpu"
        assert res.gpu_flag == 0
        assert svc.actual_device == "cpu"
        assert seen_roma_devs and all(d == "cpu" for d in seen_roma_devs)

        warp, conf = svc.predict_roma_correspondence(base, top)
        assert warp.shape == (4, 4, 2)
        assert conf.shape == (4, 4)
        assert svc.actual_device == "cpu"
        assert all(d == "cpu" for d in seen_roma_devs)


def test_roma_lifecycle_ownership_and_service_isolation() -> None:
    import torch

    det_loads = {"n": 0}
    roma_loads = {"n": 0}

    class FakeDetector:
        device = "cpu"

        def detect(self, _rgb: np.ndarray) -> list[list[object]]:
            return [[], [], [], []]

    class FakeRoma:
        def __init__(self, tag: int) -> None:
            self.tag = tag

        def to(self, _dev: str) -> FakeRoma:
            return self

        def match(self, _base: np.ndarray, _top: np.ndarray) -> dict[str, torch.Tensor]:
            return {
                "warp_AB": torch.zeros((4, 4, 2), dtype=torch.float32),
                "overlap_AB": torch.ones((4, 4), dtype=torch.float32),
            }

    def make_det(_p: Path) -> FakeDetector:
        det_loads["n"] += 1
        return FakeDetector()

    def make_roma(_root: Path) -> FakeRoma:
        roma_loads["n"] += 1
        return FakeRoma(roma_loads["n"])

    base = np.full((16, 16, 3), 240, dtype=np.uint8)
    top = np.full((16, 16, 3), 240, dtype=np.uint8)
    prior = np.zeros((16, 16), dtype=np.uint8)

    svc1 = LayoutInferenceService(requested_device="cpu", detector_factory=make_det, roma_loader=make_roma)
    svc2 = LayoutInferenceService(requested_device="cpu", detector_factory=make_det, roma_loader=make_roma)

    with patch.object(runtime, "_set_roma_device"), patch.object(runtime, "_release_cuda"):
        svc1.run_layout_page(base, top, prior, flags=protocol.FLAG_ROMA)
        svc1.run_layout_page(base, top, prior, flags=protocol.FLAG_ROMA)
        assert svc1.detector_load_count == 1
        assert svc1.roma_load_count == 1

        roma2 = svc2.get_roma()
        assert roma2 is not svc1._roma
        svc1.release_all()
        assert svc1._roma is None
        assert svc2._roma is roma2


def test_p2_function_level_replay_covers_all_88_grayscale_cases() -> None:
    from tools.reference.p2_khl_diff import run_function_level_replay_diff

    rs_root = Path(os.environ.get("MANGA_RS_ROOT", Path(__file__).resolve().parents[2] / "manga-remake-rs"))
    report = run_function_level_replay_diff(rs_root)
    assert report["passed"] is True
    assert report["checked_cases"] == 110
    assert report["mismatch_count"] == 0
