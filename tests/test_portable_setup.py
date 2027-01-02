import hashlib
import io
from pathlib import Path

import pytest

from manga_remake.inference.downloader import build_mirror_candidates, install_models_from_url
from manga_remake.inference.manifest import ModelSpec, load_models_manifest
from manga_remake.inference.model_transfer import Cancelled, check_files, is_cached_ready, transfer
from manga_remake.inference.startup import probe_acceleration


def spec(data=b"abcdef"):
    return ModelSpec("m.onnx", len(data), hashlib.sha256(data).hexdigest())


def test_upstream_mapping_covers_all_manifest_models(monkeypatch):
    monkeypatch.delenv("MANGA_MODEL_BASE_URL", raising=False)
    manifest = load_models_manifest()
    onnx_models = {
        "matcher_resnet50.onnx",
        "dinov2_vits14.onnx",
        "xfeat_backbone.onnx",
        "xfeat_backbone.onnx.data",
    }
    for name in manifest:
        candidates = build_mirror_candidates(name)
        assert candidates, f"missing verified upstream URL for {name}"
        url = candidates[0]
        if name == "apexD1.safetensors":
            assert url.startswith("https://huggingface.co/mayocream/")
        elif name == "roma.pt":
            assert url.startswith("https://github.com/Parskatt/RoMaV2/")
        else:
            assert name in onnx_models
            assert "KeeE-dor/manga-remake-ui/releases/download/models-v1/" in url
            assert url.startswith("https://")
    assert build_mirror_candidates("unknown_custom.onnx") == []


@pytest.mark.parametrize("status", [206, 200])
def test_interruption_resume_or_restart(tmp_path, monkeypatch, status):
    dest = tmp_path / "m.onnx"
    calls = []

    def request(req, timeout):
        calls.append(req.get_header("Range"))
        if len(calls) == 1:
            resp = io.BytesIO(b"abc")
            resp.status = 200
        else:
            resp = io.BytesIO(b"def" if status == 206 else b"abcdef")
            resp.status = status
        resp.headers = {"Content-Range": "bytes 3-5/6"}
        return resp

    class Opener:
        open = staticmethod(request)

    monkeypatch.setattr("urllib.request.build_opener", lambda *_: Opener())
    transfer(dest, spec(), ["https://example.org/m.onnx"])
    assert dest.read_bytes() == b"abcdef"
    assert calls == [None, "bytes=3-"]


def test_corruption_preserves_previous_and_repair(tmp_path):
    src = tmp_path / "source"
    dest = tmp_path / "m.onnx"
    src.write_bytes(b"broken")
    dest.write_bytes(b"stable")
    with pytest.raises(OSError, match="SHA-256"):
        transfer(dest, spec(), [src])
    assert dest.read_bytes() == b"stable"
    src.write_bytes(b"abcdef")
    transfer(dest, spec(), [src])
    assert check_files(tmp_path, {dest.name: spec()})[dest.name] == "已就绪"
    dest.write_bytes(b"broken")
    assert check_files(tmp_path, {dest.name: spec()}, full=True)[dest.name] == "损坏"


def test_cancel_and_no_source(tmp_path):
    dest = tmp_path / "m.onnx"
    with pytest.raises(Cancelled):
        transfer(dest, spec(), [tmp_path / "x"], cancelled=lambda: True)
    with pytest.raises(OSError, match="本地导入"):
        transfer(dest, spec(), [])
    assert not dest.exists()


def test_force_cpu_skips_probe(monkeypatch):
    monkeypatch.setenv("MANGA_LAYOUT_FORCE_CPU", "1")
    assert "CPU" in probe_acceleration(Path("."))


def test_dialog_first_run_and_import(tmp_path, monkeypatch):
    from PyQt6.QtCore import QEventLoop, QTimer
    from PyQt6.QtWidgets import QApplication
    from manga_remake.ui import model_setup

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(model_setup, "load_models_manifest", lambda: {"m.onnx": spec()})
    monkeypatch.setattr(model_setup, "probe_acceleration", lambda _: "CPU test")
    dlg = model_setup.ModelDialog(tmp_path / "models", startup=True)

    def wait():
        loop = QEventLoop()
        dlg.job.finished.connect(loop.quit)
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
        app.processEvents()
        assert not dlg.job

    wait()
    assert dlg._missing() == ["m.onnx"]
    (tmp_path / "m.onnx").write_bytes(b"abcdef")
    dlg.start(dlg._missing(), tmp_path)
    wait()
    assert dlg.result() == 1 and dlg.cpu_reason == "CPU test"


def test_is_cached_ready_and_uppercase_sha_and_stale_cache_invalidation(tmp_path):
    payload = b"abcdef"
    upper_spec = ModelSpec("m.onnx", len(payload), hashlib.sha256(payload).hexdigest().upper())
    specs = {"m.onnx": upper_spec}
    model_file = tmp_path / "m.onnx"
    model_file.write_bytes(payload)

    assert is_cached_ready(tmp_path, specs) is False
    assert check_files(tmp_path, specs)["m.onnx"] == "已就绪"
    assert (tmp_path / ".verified-v1.json").is_file()
    assert is_cached_ready(tmp_path, specs) is True

    # Modified/corrupted file invalidates cache readiness and removes stale cache entry.
    model_file.write_bytes(b"broken")
    assert is_cached_ready(tmp_path, specs) is False
    assert check_files(tmp_path, specs)["m.onnx"] == "损坏"
    assert not (tmp_path / ".verified-v1.json").exists()

    # Missing file returns False.
    model_file.unlink()
    assert is_cached_ready(tmp_path, specs) is False


def test_status_bar_cpu_reason_persists_across_set_environment(app):
    from manga_remake.ui.status_bar import StatusBarWidget

    bar = StatusBarWidget()
    bar.set_cpu_reason("未检测到可用的 NVIDIA GPU")
    bar.set_environment(([], [], ""))
    assert bar.pace_label.text() == "CPU · 未检测到可用的 NVIDIA GPU"
    assert "未检测到可用的 NVIDIA GPU" in bar.pace_label.toolTip()

    bar.set_environment((["torch"], [], ""))
    assert "缺少依赖" in bar.pace_label.text()
    assert "CPU · 未检测到可用的 NVIDIA GPU" in bar.pace_label.text()

    bar.set_environment(([], [], ""))
    assert bar.pace_label.text() == "CPU · 未检测到可用的 NVIDIA GPU"
    bar.deleteLater()


def test_install_models_from_url_delegates_to_model_transfer(tmp_path, monkeypatch):
    from manga_remake.inference import model_transfer

    payload = b"url-model-bytes"
    specs = {"apexD1.safetensors": ModelSpec("apexD1.safetensors", len(payload), hashlib.sha256(payload).hexdigest())}
    calls = []

    def fake_transfer(dest, model_spec, sources, *, timeout=15, **_kwargs):
        calls.append((dest, model_spec.name, list(sources), timeout))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)

    monkeypatch.setattr(model_transfer, "transfer", fake_transfer)
    res = install_models_from_url(
        tmp_path,
        mirror_bases=["https://mirror.example/models"],
        manifest=specs,
        timeout=12.5,
    )
    assert res["ok"] is True
    assert res["installed"] == ["apexD1.safetensors"]
    assert len(calls) == 1
    assert calls[0][1] == "apexD1.safetensors"
    assert calls[0][2][0] == "https://mirror.example/models/apexD1.safetensors"
    assert calls[0][3] == 12.5

