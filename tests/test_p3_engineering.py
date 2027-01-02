"""P3 engineering base, dead-code hygiene, downloader safety, packaging lock, and app name tests."""
from hashlib import sha256
from pathlib import Path
import sys

import pytest

from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.inference.downloader import (
    atomic_install_file,
    build_mirror_candidates,
    validate_download_url,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_window_title_and_launch_use_manga_remake_ui():
    src = (REPO_ROOT / "src" / "manga_remake" / "ui" / "window.py").read_text(encoding="utf-8")
    assert 'self.setWindowTitle("manga-remake-ui")' in src
    assert 'self.setWindowTitle("manga-remake-py")' not in src
    assert 'app.setApplicationName("manga-remake-ui")' in src
    assert 'app.setApplicationDisplayName("manga-remake-ui")' in src


def test_vendor_vision_dead_trees_removed_and_no_unittest_mock_in_runtime():
    vv = REPO_ROOT / "src" / "manga_remake" / "vendor_vision"
    for dead_rel in (
        "dino/dinov3/eval",
        "dino/dinov3/train",
        "dino/dinov3/data",
        "dino/dinov3/loss",
        "dino/hubconf.py",
        "roma/src/romav2/benchmarks",
        "roma/src/romav2/vis.py",
    ):
        assert not (vv / dead_rel).exists(), f"Dead vendor path still exists: {dead_rel}"
    assert (vv / "dino" / "LICENSE.md").is_file()
    assert (vv / "roma" / "LICENSE").is_file()

    runtime_src = (REPO_ROOT / "src" / "manga_remake" / "layout" / "runtime.py").read_text(encoding="utf-8")
    assert "unittest.mock" not in runtime_src
    assert "if True:" not in runtime_src


def test_downloader_enforces_https_clean_bases_and_preinstall_verify(monkeypatch, tmp_path):
    with pytest.raises(EngineError) as exc_http:
        validate_download_url("http://example.com/model.onnx")
    assert exc_http.value.code == ErrorCode.INVALID_CONFIG

    monkeypatch.setenv("MANGA_MODEL_BASE_URL", "https://example.com/models?token=1")
    with pytest.raises(EngineError) as exc_query:
        build_mirror_candidates("matcher_resnet50.onnx")
    assert exc_query.value.code == ErrorCode.INVALID_CONFIG

    monkeypatch.setenv("MANGA_MODEL_BASE_URL", "https://example.com/models#frag")
    with pytest.raises(EngineError) as exc_frag:
        build_mirror_candidates("matcher_resnet50.onnx")
    assert exc_frag.value.code == ErrorCode.INVALID_CONFIG

    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"good-existing")
    part = tmp_path / "model.onnx.part"
    part.write_bytes(b"corrupt")
    with pytest.raises(EngineError) as exc_sha:
        atomic_install_file(
            part,
            dest,
            expected_size=len(b"corrupt"),
            expected_sha256="0" * 64,
        )
    assert exc_sha.value.code == ErrorCode.MISSING_MODEL
    assert dest.read_bytes() == b"good-existing"

    good = b"verified-new"
    part.write_bytes(good)
    atomic_install_file(
        part,
        dest,
        expected_size=len(good),
        expected_sha256=sha256(good).hexdigest(),
    )
    assert dest.read_bytes() == good


def test_packaging_per_backend_lock_and_source_audit():
    pkg_dir = str(REPO_ROOT / "packaging")
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    import audit
    import build

    res = audit.audit_production_sources(REPO_ROOT / "src")
    assert res["passed"], res["issues"]
    assert build._resolve_lock_path("cpu", for_write=True).name == "runtime-lock.cpu.json"
    assert build._resolve_lock_path("cu130", for_write=True).name == "runtime-lock.json"
    assert build._resolve_lock_path("cpu", for_write=False).name in ("runtime-lock.cpu.json", "runtime-lock.json")
