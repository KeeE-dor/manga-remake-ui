"""Pure-CPU unit tests for P1 inference/layout thread-safety, OOM fallbacks, and logging hardening."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import threading
import types

import numpy as np
import pytest
import torch

from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.inference.layout_service import LayoutInferenceService
from manga_remake.inference.manifest import (
    ModelSpec,
    clear_sha256_cache,
    compute_sha256_cached,
)
from manga_remake.inference.onnx_service import OnnxSessionManager
from manga_remake.layout import align, apex_runtime, protocol, runtime


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _FakeOut:
    def __init__(self, name: str) -> None:
        self.name = name


def _write_dummy_resnet(tmp_path: Path) -> tuple[Path, dict[str, ModelSpec]]:
    payload = b"dummy-resnet50-onnx"
    model_file = tmp_path / "matcher_resnet50.onnx"
    model_file.write_bytes(payload)
    manifest = {
        "matcher_resnet50.onnx": ModelSpec(
            name="matcher_resnet50.onnx",
            size=len(payload),
            sha256=_sha256(payload),
        )
    }
    return model_file, manifest


def test_manifest_sha_cache_concurrent_access(tmp_path: Path) -> None:
    clear_sha256_cache()
    big = tmp_path / "model.bin"
    payload = b"\xab" * (70 * 1024)
    big.write_bytes(payload)
    expected = _sha256(payload)

    def _worker(idx: int) -> tuple[int, str]:
        if idx % 7 == 0:
            clear_sha256_cache()
        return compute_sha256_cached(big)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(32)))

    assert all(size == len(payload) and sha == expected for size, sha in results)


def test_onnx_manager_thread_safe_single_load(tmp_path: Path) -> None:
    _, manifest = _write_dummy_resnet(tmp_path)
    create_calls = 0
    count_lock = threading.Lock()
    barrier = threading.Barrier(6)

    class _CpuSess:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def get_outputs(self) -> list[_FakeOut]:
            return [_FakeOut("embedding")]

        def run(self, out_names, feed):
            batch = feed["input"].shape[0]
            return [np.ones((batch, 2048), dtype=np.float32)]

    def factory(_path: Path, _providers: list[str]) -> _CpuSess:
        nonlocal create_calls
        with count_lock:
            create_calls += 1
        return _CpuSess()

    mgr = OnnxSessionManager(
        tmp_path,
        manifest=manifest,
        requested_device="cpu",
        session_factory=factory,
        available_providers=["CPUExecutionProvider"],
    )

    def _get() -> object:
        barrier.wait(timeout=3.0)
        return mgr.get_session("matcher_resnet50.onnx")

    with ThreadPoolExecutor(max_workers=6) as pool:
        entries = list(pool.map(lambda _: _get(), range(6)))

    assert create_calls == 1
    assert mgr.load_count("matcher_resnet50.onnx") == 1
    assert all(entry is entries[0] for entry in entries)


def test_onnx_run_batch_cuda_runtime_error_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, manifest = _write_dummy_resnet(tmp_path)
    created_providers: list[list[str]] = []

    class _CudaFailOnBatchSession:
        def __init__(self, fail_mode: str = "runtime") -> None:
            self._calls = 0
            self._fail_mode = fail_mode

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_outputs(self) -> list[_FakeOut]:
            return [_FakeOut("embedding")]

        def run(self, out_names, feed):
            self._calls += 1
            batch = feed["input"].shape[0]
            if self._calls == 1:
                # Smoke test succeeds
                return [np.zeros((batch, 2048), dtype=np.float32)]
            if self._fail_mode == "value":
                raise ValueError("bad tensor value")
            raise RuntimeError("CUDA out of memory during inference")

    class _CpuOkSession:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def get_outputs(self) -> list[_FakeOut]:
            return [_FakeOut("embedding")]

        def run(self, out_names, feed):
            batch = feed["input"].shape[0]
            return [np.full((batch, 2048), 2.5, dtype=np.float32)]

    def factory(_path: Path, providers: list[str]):
        created_providers.append(list(providers))
        if providers == ["CPUExecutionProvider"]:
            return _CpuOkSession()
        return _CudaFailOnBatchSession()

    mgr = OnnxSessionManager(
        tmp_path,
        manifest=manifest,
        requested_device="cuda",
        allow_cpu_fallback=True,
        session_factory=factory,
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    batch = np.zeros((2, 3, 224, 224), dtype=np.float32)
    out = mgr.run_batch("matcher_resnet50.onnx", batch)
    assert np.all(out["embedding"] == 2.5)
    assert created_providers == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]

    err = capsys.readouterr().err
    infer_logs = [
        json.loads(line[len("@INFER_LOG "):])
        for line in err.splitlines()
        if line.startswith("@INFER_LOG ")
    ]
    assert any(
        entry.get("level") == "warning"
        and entry.get("event") == "onnx_runtime_fallback_cpu"
        and entry.get("model_id") == "matcher_resnet50.onnx"
        and entry.get("reason") == "RuntimeError"
        for entry in infer_logs
    )

    diag = mgr.diagnostics()
    assert diag["sessions"][0]["actual_device"] == "cpu"
    assert diag["sessions"][0]["active_providers"] == ["CPUExecutionProvider"]
    assert "gpu_runtime_fallback_cpu" in diag["warnings"]

    # Subsequent batch directly uses cached CPU session without recreating
    out2 = mgr.run_batch("matcher_resnet50.onnx", batch)
    assert np.all(out2["embedding"] == 2.5)
    assert len(created_providers) == 2

    # When allow_cpu_fallback=False, RuntimeError must propagate
    strict_mgr = OnnxSessionManager(
        tmp_path,
        manifest=manifest,
        requested_device="cuda",
        allow_cpu_fallback=False,
        session_factory=lambda _p, _prov: _CudaFailOnBatchSession("runtime"),
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        strict_mgr.run_batch("matcher_resnet50.onnx", batch)

    # ValueError validation error must NOT fall back to CPU even with allow_cpu_fallback=True
    val_providers: list[list[str]] = []

    def val_factory(_p: Path, providers: list[str]):
        val_providers.append(list(providers))
        return _CudaFailOnBatchSession("value")

    val_mgr = OnnxSessionManager(
        tmp_path,
        manifest=manifest,
        requested_device="cuda",
        allow_cpu_fallback=True,
        session_factory=val_factory,
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    with pytest.raises(ValueError, match="bad tensor value"):
        val_mgr.run_batch("matcher_resnet50.onnx", batch)
    assert len(val_providers) == 1


def test_layout_service_thread_safe_and_roma_oom_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    det_calls = 0
    roma_calls = 0
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    class _FakeDetector:
        def __init__(self) -> None:
            self.device = "cuda"
            self._on_device = "cuda"
            self.moved_to: list[str] = []

        def move_to(self, target: str) -> None:
            self.moved_to.append(target)
            self._on_device = target

    def det_factory(_weights: Path) -> _FakeDetector:
        nonlocal det_calls
        with lock:
            det_calls += 1
        return _FakeDetector()

    def roma_loader(_root: Path) -> object:
        nonlocal roma_calls
        with lock:
            roma_calls += 1
        return object()

    svc = LayoutInferenceService(
        models_dir,
        requested_device="cuda",
        allow_cpu_fallback=True,
        detector_factory=det_factory,
        roma_loader=roma_loader,
    )
    monkeypatch.setattr(svc, "_resolve_service_device", lambda _stage: "cuda")

    def _fetch(_i: int):
        barrier.wait(timeout=3.0)
        return svc.get_apex_detector(), svc.get_roma()

    with ThreadPoolExecutor(max_workers=6) as pool:
        pairs = list(pool.map(_fetch, range(6)))

    assert det_calls == 1
    assert roma_calls == 1
    assert svc.detector_load_count == 1
    assert svc.roma_load_count == 1
    assert all(p[0] is pairs[0][0] and p[1] is pairs[0][1] for p in pairs)

    # Test predict_roma_correspondence: 1st OOM offloads detector & retries CUDA;
    # 2nd OOM falls back to CPU when allow_cpu_fallback=True.
    from manga_remake.layout import align as align_mod

    invoked_devs: list[str] = []

    def fake_invoke(_model, base, top, _root, dev, **_kw):
        invoked_devs.append(dev)
        if dev != "cpu":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        h, w = base.shape[:2]
        return object(), {
            "warp_AB": torch.zeros((1, h, w, 2), dtype=torch.float32),
            "overlap_AB": torch.ones((1, h, w), dtype=torch.float32),
        }

    monkeypatch.setattr(align_mod, "_invoke_roma_on_device", fake_invoke)
    monkeypatch.setattr(runtime, "_release_cuda", lambda: None)

    base = np.zeros((16, 16, 3), dtype=np.uint8)
    top = np.zeros((16, 16, 3), dtype=np.uint8)
    warp, conf = svc.predict_roma_correspondence(base, top)

    assert warp.shape == (16, 16, 2)
    assert conf.shape == (16, 16)
    assert invoked_devs == ["cuda", "cuda", "cpu"]
    assert pairs[0][0].moved_to == ["cpu"]
    assert svc.keep_both_oom_disabled is True
    assert svc._actual_device == "cpu"

    err = capsys.readouterr().err
    assert "roma_oom_fallback_cpu" in err

    # With allow_cpu_fallback=False, OOM must raise EngineError
    strict_svc = LayoutInferenceService(
        models_dir,
        requested_device="cuda",
        allow_cpu_fallback=False,
        detector_factory=det_factory,
        roma_loader=roma_loader,
    )
    monkeypatch.setattr(strict_svc, "_resolve_service_device", lambda _stage: "cuda")
    with pytest.raises(EngineError) as exc_info:
        strict_svc.predict_roma_correspondence(base, top)
    assert exc_info.value.code == ErrorCode.EXTERNAL_TOOL_FAILED


def test_protocol_log_serializes_non_json_types_and_handles_oserror(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol._log(
        "INFO",
        "test_non_json",
        path=Path("dir/file.png"),
        score=np.float32(1.5),
        dev=torch.device("cpu"),
    )
    err = capsys.readouterr().err.strip()
    assert err.startswith("@KHL_LOG ")
    parsed = json.loads(err[len("@KHL_LOG "):])
    assert parsed["level"] == "info"
    assert parsed["event"] == "test_non_json"
    assert parsed["path"] == str(Path("dir/file.png"))
    assert parsed["score"] == "1.5"
    assert parsed["dev"] == "cpu"

    class _BrokenStderr:
        def write(self, _s: str) -> int:
            raise OSError("broken pipe")

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stderr", _BrokenStderr())
    protocol._log("warning", "broken_pipe_ok", count=1)


def test_runtime_manifest_warning_sys_path_dedup_and_load_roma_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_manifest = tmp_path / "corrupt_manifest.json"
    bad_manifest.write_text("{not-valid-json", encoding="utf-8")
    monkeypatch.setenv("MANGA_MODELS_MANIFEST", str(bad_manifest))

    size, sha = runtime._load_model_spec("roma.pt")
    assert (size, sha) == runtime._DEFAULT_MODEL_SPECS["roma.pt"]
    err = capsys.readouterr().err
    log_lines = [
        json.loads(line[len("@KHL_LOG "):])
        for line in err.splitlines()
        if line.startswith("@KHL_LOG ")
    ]
    assert any(
        entry.get("level") == "warning"
        and entry.get("event") == "model_manifest_fallback"
        and entry.get("filename") == "roma.pt"
        and entry.get("reason") == "JSONDecodeError"
        for entry in log_lines
    )

    # Test create_roma_instance sys.path deduplication & load_roma thread safety
    vision_dir = tmp_path / "vendor_vision"
    roma_src = vision_dir / "roma/src"
    roma_src.mkdir(parents=True)
    monkeypatch.setenv("MANGA_VISION_DIR", str(vision_dir))
    monkeypatch.setattr(sys, "path", list(sys.path))

    class _FakeRoMaV2:
        class Cfg:
            def __init__(self, setting: str = "base") -> None:
                self.setting = setting

        def __init__(self, _cfg, *, weights=None) -> None:
            self._p = torch.zeros(1)
            self._weights = weights

        def eval(self):
            return self

        def parameters(self):
            yield self._p

    fake_romav2_mod = types.ModuleType("romav2")
    fake_romav2_mod.RoMaV2 = _FakeRoMaV2
    fake_romav2_mod.device = torch.device("cpu")
    monkeypatch.setitem(sys.modules, "romav2", fake_romav2_mod)
    monkeypatch.setattr(runtime, "verify_file_integrity", lambda *_a, **_kw: None)
    monkeypatch.setattr(runtime, "_resolve_device", lambda *_a, **_kw: "cpu")
    monkeypatch.setattr(torch.hub, "load", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: {})

    runtime.create_roma_instance(tmp_path)
    runtime.create_roma_instance(tmp_path)
    assert sys.path.count(str(roma_src)) == 1

    # Concurrent load_roma() calls must initialize _ROMA only once
    create_count = 0
    count_lock = threading.Lock()
    barrier = threading.Barrier(6)
    fake_model = _FakeRoMaV2(None)

    def fake_create(_root):
        nonlocal create_count
        with count_lock:
            create_count += 1
        return fake_model

    monkeypatch.setattr(runtime, "_ROMA", None)
    monkeypatch.setattr(runtime, "_ROMA_DEVICE", "cpu")
    monkeypatch.setattr(runtime, "create_roma_instance", fake_create)

    def _load(_i: int):
        barrier.wait(timeout=3.0)
        return runtime.load_roma(tmp_path)

    with ThreadPoolExecutor(max_workers=6) as pool:
        loaded = list(pool.map(_load, range(6)))

    assert create_count == 1
    assert all(m is fake_model for m in loaded)


def test_align_run_roma_match_oom_fallback_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str] = []
    release_calls = 0

    def fake_invoke(_model, base, top, _root, dev, roma_loader=None, *, runtime_state=None):
        calls.append(dev)
        if dev != "cpu":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        h, w = base.shape[:2]
        return object(), {
            "warp_AB": torch.zeros((1, h, w, 2), dtype=torch.float32),
            "overlap_AB": torch.ones((1, h, w), dtype=torch.float32),
        }

    def fake_release() -> None:
        nonlocal release_calls
        release_calls += 1

    monkeypatch.setattr(align, "_invoke_roma_on_device", fake_invoke)
    monkeypatch.setattr(align, "_offload_roma_to_cpu", lambda _m, runtime_state=None: fake_release())
    monkeypatch.setattr(runtime, "_release_cuda", fake_release)

    base = np.zeros((16, 16, 3), dtype=np.uint8)
    top = np.zeros((16, 16, 3), dtype=np.uint8)
    warp, conf, keep_both_out = align._run_roma_match(
        base,
        top,
        tmp_path,
        detector=None,
        target_device="cuda",
        keep_both=False,
        allow_cpu_fallback=True,
    )
    assert warp.shape == (16, 16, 2)
    assert conf.shape == (16, 16)
    assert keep_both_out is False
    assert calls == ["cuda", "cpu"]
    assert release_calls >= 1

    err = capsys.readouterr().err
    assert "roma_oom_fallback_cpu" in err

    # With allow_cpu_fallback=False, OutOfMemoryError propagates
    calls.clear()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        align._run_roma_match(
            base,
            top,
            tmp_path,
            detector=None,
            target_device="cuda",
            keep_both=False,
            allow_cpu_fallback=False,
        )
    assert calls == ["cuda"]


def test_apex_detector_oom_fallback_in_detect_and_crop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    weights = tmp_path / "apexD1.safetensors"
    weights.write_bytes(b"stub")

    class _FakeNet:
        def __init__(self) -> None:
            self.moved: list[str] = []
            self.on_device = "cuda"

        def clear_device_cache(self) -> None:
            pass

        def to(self, target: str) -> None:
            self.moved.append(target)
            self.on_device = target

        def infer_shared(self, rgb: np.ndarray, *, need_extra: bool = True):
            if self.on_device != "cpu":
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            h, w = rgb.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            return (
                mask,
                mask,
                mask,
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )

    monkeypatch.setattr(apex_runtime, "verify_file_integrity", lambda *_a, **_kw: None)
    monkeypatch.setattr(apex_runtime, "_resolve_device", lambda dev, **_kw: dev or "cuda")
    monkeypatch.setattr(apex_runtime, "_release_cuda", lambda: None)
    monkeypatch.setattr(
        apex_runtime.KoharuLayout,
        "from_pretrained",
        staticmethod(lambda *_a, **_kw: _FakeNet()),
    )

    # 1. detect_detail fallback
    det = apex_runtime.ApexDetector(weights, device="cuda", allow_cpu_fallback=True)
    assert det.allow_cpu_fallback is True
    res = det.detect_detail(np.zeros((16, 16, 3), dtype=np.uint8))
    assert res.norm_mask.shape == (16, 16)
    assert det.device == "cpu"
    assert det._on_device == "cpu"
    assert "apex_oom_fallback_cpu" in capsys.readouterr().err

    # 2. predict_crop_detail fallback
    det_crop = apex_runtime.ApexDetector(weights, device="cuda", allow_cpu_fallback=True)
    norm, extra = det_crop.predict_crop_detail(np.zeros((12, 12, 3), dtype=np.uint8), need_extra=False)
    assert norm.shape == (12, 12) and extra.shape == (12, 12)
    assert det_crop.device == "cpu"
    assert det_crop._on_device == "cpu"
    assert "apex_oom_fallback_cpu" in capsys.readouterr().err

    # 3. allow_cpu_fallback=False propagates OOM
    det_strict = apex_runtime.ApexDetector(weights, device="cuda", allow_cpu_fallback=False)
    assert det_strict.allow_cpu_fallback is False
    with pytest.raises(torch.cuda.OutOfMemoryError):
        det_strict.detect_detail(np.zeros((16, 16, 3), dtype=np.uint8))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        det_strict.predict_crop_detail(np.zeros((12, 12, 3), dtype=np.uint8))
