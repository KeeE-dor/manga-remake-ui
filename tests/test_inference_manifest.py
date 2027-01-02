"""Tests for P2 model manifest, companion verification, downloader safety, and ONNX specs."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.inference.downloader import (
    atomic_install_file,
    build_mirror_candidates,
    check_offline_readiness,
    part_file_path,
    validate_download_url,
    validate_model_filename,
)
from manga_remake.inference.manifest import (
    ModelSpec,
    clear_sha256_cache,
    compute_sha256_cached,
    load_models_manifest,
    resolve_models_dir,
    verify_all_models,
    verify_model_file,
)
from manga_remake.inference.onnx_service import ONNX_MODEL_SPECS
from manga_remake.inference.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    extract_dinov2_cls_embedding,
    l2_normalize_embeddings,
    preprocess_imagenet_letterbox_rgb,
    preprocess_xfeat_rgb,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_package_manifest_lists_six_models() -> None:
    manifest = load_models_manifest()
    expected = {
        "apexD1.safetensors",
        "dinov2_vits14.onnx",
        "matcher_resnet50.onnx",
        "roma.pt",
        "xfeat_backbone.onnx",
        "xfeat_backbone.onnx.data",
    }
    assert set(manifest.keys()) == expected
    assert manifest["xfeat_backbone.onnx"].companions == ("xfeat_backbone.onnx.data",)


def test_resolve_models_dir_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    explicit = tmp_path / "explicit"
    env_dir = tmp_path / "env"
    monkeypatch.setenv("MANGA_MODELS_DIR", str(env_dir))
    assert resolve_models_dir(explicit) == explicit
    assert resolve_models_dir() == env_dir
    monkeypatch.delenv("MANGA_MODELS_DIR", raising=False)
    assert resolve_models_dir().name == "models"


def test_verify_model_file_and_xfeat_companion(tmp_path: Path) -> None:
    onnx_bytes = b"xfeat-graph"
    data_bytes = b"xfeat-weights-payload"
    manifest = {
        "xfeat_backbone.onnx": ModelSpec(
            name="xfeat_backbone.onnx",
            size=len(onnx_bytes),
            sha256=_sha256(onnx_bytes),
            companions=("xfeat_backbone.onnx.data",),
        ),
        "xfeat_backbone.onnx.data": ModelSpec(
            name="xfeat_backbone.onnx.data",
            size=len(data_bytes),
            sha256=_sha256(data_bytes),
        ),
    }
    (tmp_path / "xfeat_backbone.onnx").write_bytes(onnx_bytes)

    # Missing companion must fail strictly with MISSING_MODEL.
    with pytest.raises(EngineError) as exc_info:
        verify_model_file(tmp_path, "xfeat_backbone.onnx", manifest, strict=True)
    assert exc_info.value.code == ErrorCode.MISSING_MODEL

    # Corrupted companion must fail.
    (tmp_path / "xfeat_backbone.onnx.data").write_bytes(b"X" * len(data_bytes))
    res_bad = verify_model_file(tmp_path, "xfeat_backbone.onnx", manifest, strict=False)
    assert not res_bad.ok
    assert res_bad.status == "companion_error"

    # Valid companion passes.
    (tmp_path / "xfeat_backbone.onnx.data").write_bytes(data_bytes)
    res_ok = verify_model_file(tmp_path, "xfeat_backbone.onnx", manifest, strict=True)
    assert res_ok.ok
    summary = verify_all_models(tmp_path, manifest, strict=False)
    assert summary["all_ok"] is True


def test_sha256_cache_for_large_files(tmp_path: Path) -> None:
    clear_sha256_cache()
    big = tmp_path / "large.bin"
    payload = b"\x01" * (1024 * 1024 + 16)
    big.write_bytes(payload)
    s1, h1 = compute_sha256_cached(big)
    s2, h2 = compute_sha256_cached(big)
    assert s1 == s2 == len(payload)
    assert h1 == h2 == _sha256(payload)


def test_downloader_safety_mirror_order_and_atomic_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for bad_name in ("../evil.onnx", "a/b.onnx", "a\\b.onnx", "bad\0.onnx", ".hidden", ""):
        with pytest.raises(EngineError) as exc:
            validate_model_filename(bad_name)
        assert exc.value.code == ErrorCode.INVALID_CONFIG

    for bad_url in ("-o /tmp/x https://example.com/a", "ftp://example.com/a", "https://ex.com/a b", ""):
        with pytest.raises(EngineError) as exc:
            validate_download_url(bad_url)
        assert exc.value.code == ErrorCode.INVALID_CONFIG

    monkeypatch.setenv("MANGA_MODEL_BASE_URL", "https://custom.example/models")
    urls = build_mirror_candidates(
        "matcher_resnet50.onnx",
        mirror_bases=("https://mirror.example/models",),
        official_base="https://official.example/models",
    )
    assert urls == [
        "https://custom.example/models/matcher_resnet50.onnx",
        "https://mirror.example/models/matcher_resnet50.onnx",
        "https://official.example/models/matcher_resnet50.onnx",
    ]

    dest = tmp_path / "matcher_resnet50.onnx"
    dest.write_bytes(b"old-content")
    part = part_file_path(dest)
    assert part.name == "matcher_resnet50.onnx.part"
    part.write_bytes(b"new-content")
    atomic_install_file(part, dest)
    assert dest.read_bytes() == b"new-content"
    assert not part.exists()
    assert not dest.with_name("matcher_resnet50.onnx.bak").exists()

    # Rollback check when os.replace raises on second call.
    part.write_bytes(b"newer")
    orig_replace = __import__("os").replace
    calls = {"n": 0}

    def flaky_replace(src: object, dst: object) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk error")
        orig_replace(src, dst)  # type: ignore[arg-type]

    monkeypatch.setattr("os.replace", flaky_replace)
    with pytest.raises(EngineError) as exc_io:
        atomic_install_file(part, dest)
    assert exc_io.value.code == ErrorCode.IO
    assert dest.read_bytes() == b"new-content"

    readiness = check_offline_readiness(
        tmp_path,
        names=("matcher_resnet50.onnx",),
        manifest={"matcher_resnet50.onnx": ModelSpec("matcher_resnet50.onnx", len(b"new-content"), _sha256(b"new-content"))},
    )
    assert readiness["all_ok"] is True


def test_onnx_model_specs_and_preprocessing_contracts() -> None:
    assert set(ONNX_MODEL_SPECS.keys()) == {
        "matcher_resnet50.onnx",
        "dinov2_vits14.onnx",
        "xfeat_backbone.onnx",
    }
    assert ONNX_MODEL_SPECS["matcher_resnet50.onnx"].input_name == "input"
    assert ONNX_MODEL_SPECS["dinov2_vits14.onnx"].input_name == "pixel_values"
    assert ONNX_MODEL_SPECS["xfeat_backbone.onnx"].input_name == "image"

    img = np.full((60, 80, 3), 128, dtype=np.uint8)
    b_net = preprocess_imagenet_letterbox_rgb([img, img], size=224)
    assert b_net.shape == (2, 3, 224, 224) and b_net.dtype == np.float32
    b_xf = preprocess_xfeat_rgb([img])
    assert b_xf.shape == (1, 3, 60, 80) and b_xf.dtype == np.float32


def test_imagenet_letterbox_black_pad_lanczos_half_up_and_dinov2_l2() -> None:
    # Rectangular image guarantees top/bottom letterbox border rows are padded.
    img = np.full((10, 20, 3), 255, dtype=np.uint8)
    tensor = preprocess_imagenet_letterbox_rgb(img, size=224)
    expected_fill = -IMAGENET_MEAN / IMAGENET_STD
    np.testing.assert_allclose(tensor[0, :, 0, 0], expected_fill, rtol=0, atol=1e-6)
    np.testing.assert_allclose(tensor[0, :, -1, -1], expected_fill, rtol=0, atol=1e-6)
    # Center pixel is white (255 -> 1.0 normalized).
    expected_white = (1.0 - IMAGENET_MEAN) / IMAGENET_STD
    np.testing.assert_allclose(tensor[0, :, 112, 112], expected_white, rtol=0, atol=1e-5)

    # Half-up rounding check: 100x49 scaled to 224 => h*scale = 49 * 2.24 = 109.76 -> 110;
    # and 100x50 scaled to 15 => 50 * 0.15 = 7.5 (banker round -> 8, half-up -> 8),
    # 100x30 scaled to 15 => 30 * 0.15 = 4.5 (banker round -> 4, half-up -> 5!).
    img_half = np.full((30, 100, 3), 128, dtype=np.uint8)
    t_half = preprocess_imagenet_letterbox_rgb(img_half, size=15)
    # nh = floor(4.5 + 0.5) = 5, y0 = (15 - 5) // 2 = 5 => rows 5..9 are filled, row 4 is pad.
    np.testing.assert_allclose(t_half[0, :, 4, 7], expected_fill, rtol=0, atol=1e-6)
    assert not np.allclose(t_half[0, :, 5, 7], expected_fill, atol=1e-3)

    # DINOv2 CLS token extraction (384-dim) and L2 normalization.
    hidden = np.zeros((2, 257, 384), dtype=np.float32)
    hidden[0, 0, :] = 3.0
    hidden[1, 0, 0] = 4.0
    cls_emb = extract_dinov2_cls_embedding(hidden)
    assert cls_emb.shape == (2, 384)
    normed = l2_normalize_embeddings(cls_emb)
    assert normed.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(normed.astype(np.float64), axis=1), [1.0, 1.0], atol=1e-6)

    with pytest.raises(ValueError, match="zero norm"):
        l2_normalize_embeddings(np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        l2_normalize_embeddings(np.array([[1.0, np.nan]], dtype=np.float32))


# --- Consolidated from test_cpu_runtime.py ---

def test_cpu_runtime_hybrid_cores_padded_buffer_and_cache():
    from dataclasses import replace
    import struct
    from manga_remake.domain.config import ConfigV2
    from manga_remake.domain.errors import EngineError, PipelineStage
    from manga_remake.inference.cpu_policy import _performance_cores
    from manga_remake.pipeline.cache import BoundedMemoryCache
    from manga_remake.pipeline.operations import ImageSteps
    from manga_remake.pipeline.stage import StageContext, StageSpec

    def entry(core, efficiency):
        return struct.pack("<II4xHxB2xBB12x", 32, 0, 0, core, efficiency, 0)

    assert _performance_cores(entry(0, 1) * 2 + entry(1, 1) + entry(2, 0)) == 2
    assert _performance_cores(bytes(32)) == 0

    cfg = replace(ConfigV2(), resource=replace(ConfigV2().resource, use_gpu_directml=False))
    ctx = StageContext(cfg, cache=BoundedMemoryCache())
    spec = StageSpec("align.geometry", "model-v1", PipelineStage.ALIGN, (), ())
    image = np.zeros((4, 4, 3), np.uint8)
    calls = []

    def run(params=(32,), stage=spec):
        steps = ImageSteps(ctx, stage)
        res = steps.run_image("layout.base", image, params, lambda: (calls.append(1) or image[:, :, 0].copy()))
        steps.commit()
        return res

    run()[:] = 9
    assert not run().any() and len(calls) == 1
    run((64,))
    ctx.refresh = True
    run()
    assert len(calls) == 3
    ctx.cancel_token.cancel()
    with pytest.raises(EngineError):
        run()


def test_device_selection_and_normalize_edge_cases() -> None:
    from manga_remake.inference.device import normalize_requested_device, select_ort_providers

    assert normalize_requested_device(None) == "auto"
    assert normalize_requested_device(" CUDA ") == "cuda"
    assert normalize_requested_device("MPS") == "mps"
    assert normalize_requested_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="unsupported requested_device"):
        normalize_requested_device("tpu")

    assert select_ort_providers("cpu", ["CUDAExecutionProvider", "CoreMLExecutionProvider"]) == (
        ["CPUExecutionProvider"],
        "cpu",
        [],
    )
    assert select_ort_providers("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == (
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "cuda",
        [],
    )
    assert select_ort_providers("cuda", ["CPUExecutionProvider"]) == (
        ["CPUExecutionProvider"],
        "cpu",
        ["cuda_provider_unavailable_fallback_cpu"],
    )
    assert select_ort_providers("mps", ["CoreMLExecutionProvider", "CPUExecutionProvider"]) == (
        ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        "mps",
        [],
    )
    assert select_ort_providers("mps", ["CPUExecutionProvider"]) == (
        ["CPUExecutionProvider"],
        "cpu",
        ["coreml_provider_unavailable_fallback_cpu"],
    )
    assert select_ort_providers(
        "auto",
        ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"],
    ) == (
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "cuda",
        ["tensorrt_skipped_unverified_runtime_dll"],
    )
    assert select_ort_providers("auto", ["CoreMLExecutionProvider"]) == (
        ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        "mps",
        [],
    )
    assert select_ort_providers("auto", []) == (["CPUExecutionProvider"], "cpu", [])
