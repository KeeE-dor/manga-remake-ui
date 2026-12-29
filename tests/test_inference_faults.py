"""Mandatory P2 fault-injection tests covering all 6 required failure scenarios (2.6)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.inference.layout_service import LayoutInferenceService
from manga_remake.inference.manifest import ModelSpec
from manga_remake.inference.onnx_service import OnnxSessionManager
from manga_remake.layout import align, runtime
from manga_remake.pipeline.stage import CancelToken


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _DummyOutput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeOrtSession:
    def __init__(self, providers: list[str], outputs: list[str], run_fn) -> None:
        self._providers = providers
        self._outputs = [_DummyOutput(n) for n in outputs]
        self._run_fn = run_fn

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_outputs(self) -> list[_DummyOutput]:
        return list(self._outputs)

    def run(self, names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        return self._run_fn(names, feed)


def _make_manifest_with_file(tmp_path: Path, name: str, data: bytes) -> dict[str, ModelSpec]:
    (tmp_path / name).write_bytes(data)
    return {name: ModelSpec(name=name, size=len(data), sha256=_sha256(data))}


def test_fault_1_single_recoverable_cuda_oom() -> None:
    calls = {"n": 0}
    moved: list[str] = []

    class FakeDetector:
        device = "cuda"

        def move_to(self, target: str) -> None:
            moved.append(target)
            self.device = target

    class FakeRoma:
        def to(self, _dev: str) -> FakeRoma:
            return self

        def match(self, _base: np.ndarray, _top: np.ndarray) -> dict[str, torch.Tensor]:
            calls["n"] += 1
            if calls["n"] == 1:
                raise torch.cuda.OutOfMemoryError("simulated single OOM")
            return {
                "warp_AB": torch.zeros((4, 4, 2), dtype=torch.float32),
                "overlap_AB": torch.ones((4, 4), dtype=torch.float32),
            }

    runtime._KEEP_BOTH_OOM_DISABLED = False
    try:
        with (
            patch.object(runtime, "load_roma", return_value=FakeRoma()),
            patch.object(runtime, "_set_roma_device"),
            patch.object(runtime, "_release_cuda"),
            patch.object(torch.cuda, "is_bf16_supported", return_value=False),
        ):
            warp, conf, keep_both = align._run_roma_match(
                np.zeros((4, 4, 3), dtype=np.uint8),
                np.zeros((4, 4, 3), dtype=np.uint8),
                Path("."),
                FakeDetector(),
                "cuda",
                True,
            )
        assert calls["n"] == 2
        assert runtime._KEEP_BOTH_OOM_DISABLED is True
        assert keep_both is False
        assert "cpu" in moved
        assert warp.shape == (4, 4, 2)
        assert conf.shape == (4, 4)
    finally:
        runtime._KEEP_BOTH_OOM_DISABLED = False


def test_fault_2_persistent_cuda_oom_raises_without_loop() -> None:
    calls = {"n": 0}

    class FakeDetector:
        device = "cuda"

        def move_to(self, target: str) -> None:
            self.device = target

    class AlwaysOomRoma:
        def to(self, _dev: str) -> AlwaysOomRoma:
            return self

        def match(self, _base: np.ndarray, _top: np.ndarray) -> dict[str, torch.Tensor]:
            calls["n"] += 1
            raise torch.cuda.OutOfMemoryError("persistent OOM")

    runtime._KEEP_BOTH_OOM_DISABLED = False
    try:
        with (
            patch.object(runtime, "load_roma", return_value=AlwaysOomRoma()),
            patch.object(runtime, "_set_roma_device"),
            patch.object(runtime, "_release_cuda"),
            patch.object(torch.cuda, "is_bf16_supported", return_value=False),
        ):
            with pytest.raises(torch.cuda.OutOfMemoryError):
                align._run_roma_match(
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    Path("."),
                    FakeDetector(),
                    "cuda",
                    True,
                )
        # Exactly 1 retry after offloading detector; no infinite loop.
        assert calls["n"] == 2
    finally:
        runtime._KEEP_BOTH_OOM_DISABLED = False


def test_fault_3_corrupted_weight_rejected_with_missing_model(tmp_path: Path) -> None:
    manifest = _make_manifest_with_file(tmp_path, "matcher_resnet50.onnx", b"valid-bytes")
    # Corrupt the file on disk while keeping expected manifest hash.
    (tmp_path / "matcher_resnet50.onnx").write_bytes(b"corrupt-byt")
    mgr = OnnxSessionManager(models_dir=tmp_path, manifest=manifest, requested_device="cpu")
    with pytest.raises(EngineError) as exc:
        mgr.get_session("matcher_resnet50.onnx")
    assert exc.value.code == ErrorCode.MISSING_MODEL
    assert mgr.total_load_count() == 0


def test_fault_4_invalid_model_output_shape_raises(tmp_path: Path) -> None:
    manifest = _make_manifest_with_file(tmp_path, "matcher_resnet50.onnx", b"valid-bytes")

    def bad_factory(_path: Path, providers: list[str]) -> _FakeOrtSession:
        return _FakeOrtSession(
            providers,
            ["embedding"],
            lambda _n, _f: [np.zeros((1, 512), dtype=np.float32)],  # wrong dim (expected 2048)
        )

    mgr = OnnxSessionManager(
        models_dir=tmp_path,
        manifest=manifest,
        requested_device="cpu",
        session_factory=bad_factory,
        available_providers=["CPUExecutionProvider"],
    )
    with pytest.raises(EngineError) as exc:
        mgr.get_session("matcher_resnet50.onnx")
    assert exc.value.code == ErrorCode.INVALID_SHAPE


def test_fault_5_unavailable_gpu_falls_back_to_cpu_with_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _make_manifest_with_file(tmp_path, "matcher_resnet50.onnx", b"valid-bytes")

    def flaky_gpu_factory(_path: Path, providers: list[str]) -> _FakeOrtSession:
        if "CUDAExecutionProvider" in providers:
            raise RuntimeError("CUDA init failed: driver mismatch")
        return _FakeOrtSession(
            ["CPUExecutionProvider"],
            ["embedding"],
            lambda _n, f: [np.zeros((f["input"].shape[0], 2048), dtype=np.float32)],
        )

    mgr = OnnxSessionManager(
        models_dir=tmp_path,
        manifest=manifest,
        requested_device="cuda",
        allow_cpu_fallback=True,
        session_factory=flaky_gpu_factory,
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    sess = mgr.get_session("matcher_resnet50.onnx")
    assert sess.requested_device == "cuda"
    assert sess.actual_device == "cpu"
    assert "gpu_init_failed_fallback_cpu" in sess.warnings
    captured = capsys.readouterr()
    assert "@INFER_LOG " in captured.err
    assert "onnx_provider_fallback_cpu" in captured.err


def test_fault_6_cancel_then_continue_next_page_without_state_leak() -> None:
    class FakeDetector:
        device = "cpu"

        def detect(self, _rgb: np.ndarray) -> list[list[object]]:
            return [[], [], [], []]

    svc = LayoutInferenceService(detector_factory=lambda _p: FakeDetector())
    base = np.full((16, 16, 3), 240, dtype=np.uint8)
    top = np.full((16, 16, 3), 240, dtype=np.uint8)
    prior_cancelled = np.full((16, 16), 255, dtype=np.uint8)
    prior_clean = np.zeros((16, 16), dtype=np.uint8)

    tok = CancelToken()
    tok.cancel()
    with pytest.raises(EngineError) as exc:
        svc.run_layout_page(base, top, prior_cancelled, cancel_token=tok)
    assert exc.value.code == ErrorCode.CANCELLED

    res_next = svc.run_layout_page(base, top, prior_clean, cancel_token=CancelToken())
    assert int(res_next.mask.sum()) == 0
    assert res_next.actual_device == "cpu"


def test_onnx_disallow_cpu_fallback_rejects_missing_or_silent_drop(tmp_path: Path) -> None:
    manifest = _make_manifest_with_file(tmp_path, "matcher_resnet50.onnx", b"valid-bytes")

    # (a) GPU provider not available at all.
    mgr_missing = OnnxSessionManager(
        models_dir=tmp_path,
        manifest=manifest,
        requested_device="cuda",
        allow_cpu_fallback=False,
        available_providers=["CPUExecutionProvider"],
        session_factory=lambda _p, _prov: _FakeOrtSession(
            ["CPUExecutionProvider"],
            ["embedding"],
            lambda _n, f: [np.zeros((f["input"].shape[0], 2048), dtype=np.float32)],
        ),
    )
    with pytest.raises(EngineError) as exc_a:
        mgr_missing.get_session("matcher_resnet50.onnx")
    assert exc_a.value.code == ErrorCode.EXTERNAL_TOOL_FAILED

    # (b) CUDA provider offered, but ORT silently returns CPUExecutionProvider.
    mgr_silent = OnnxSessionManager(
        models_dir=tmp_path,
        manifest=manifest,
        requested_device="cuda",
        allow_cpu_fallback=False,
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        session_factory=lambda _p, _prov: _FakeOrtSession(
            ["CPUExecutionProvider"],
            ["embedding"],
            lambda _n, f: [np.zeros((f["input"].shape[0], 2048), dtype=np.float32)],
        ),
    )
    with pytest.raises(EngineError) as exc_b:
        mgr_silent.get_session("matcher_resnet50.onnx")
    assert exc_b.value.code == ErrorCode.EXTERNAL_TOOL_FAILED
