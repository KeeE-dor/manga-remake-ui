"""P3 engineering base, dead-code hygiene, downloader safety, packaging lock, and app name tests."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import tomllib

import pytest

import manga_remake
from manga_remake.__main__ import main as cli_main, parser as cli_parser, run as cli_run
from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.inference.downloader import (
    atomic_install_file,
    build_mirror_candidates,
    install_models_from_dir,
    validate_download_url,
)
from manga_remake.inference.manifest import ModelSpec

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_window_title_and_launch_use_manga_remake_ui(app):
    src = (REPO_ROOT / "src" / "manga_remake" / "ui" / "window.py").read_text(encoding="utf-8")
    expected_title = f"manga-remake-ui v{manga_remake.__version__}"
    assert 'self.setWindowTitle(f"manga-remake-ui v{__version__}")' in src
    assert 'self.setWindowTitle("manga-remake-py")' not in src
    assert 'app.setApplicationName("manga-remake-ui")' in src
    assert 'app.setApplicationDisplayName(f"manga-remake-ui v{__version__}")' in src
    assert 'app.setApplicationDisplayName("manga-remake-ui")' not in src
    assert "app.setApplicationVersion(__version__)" in src

    from PyQt6.QtWidgets import QMainWindow

    prev_name = app.applicationName()
    prev_display = app.applicationDisplayName()
    prev_version = app.applicationVersion()
    win = QMainWindow()
    try:
        app.setApplicationName("manga-remake-ui")
        app.setApplicationDisplayName(expected_title)
        app.setApplicationVersion(manga_remake.__version__)
        win.setWindowTitle(expected_title)
        assert win.windowTitle() == expected_title
        assert app.applicationDisplayName() == expected_title
        assert " - manga-remake-ui" not in win.windowTitle()
        if sys.platform == "win32" and app.platformName() == "windows":
            import ctypes

            hwnd = int(win.winId())
            buf = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, len(buf))
            assert buf.value == expected_title
            assert " - manga-remake-ui" not in buf.value
    finally:
        win.close()
        win.deleteLater()
        app.setApplicationName(prev_name)
        app.setApplicationDisplayName(prev_display)
        app.setApplicationVersion(prev_version)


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
    for req in ("README.txt", "start-debug.cmd", "create-shortcut.cmd", "python/pythonw.exe"):
        assert req in audit.REQUIRED_RELEASE_FILES
    shortcut_cmd = (REPO_ROOT / "packaging" / "create-shortcut.cmd").read_text(encoding="utf-8")
    assert "MangaRemake.exe" in shortcut_cmd
    assert "python\\pythonw.exe" in shortcut_cmd
    assert "[IO.File]::Exists($exe)" in shortcut_cmd
    assert "Test-Path $exe" not in shortcut_cmd
    launcher_cs = (REPO_ROOT / "packaging" / "launcher.cs").read_text(encoding="utf-8")
    assert "WaitForExit(3000)" in launcher_cs
    assert "gui_unhandled_exception" in launcher_cs
    assert build._read_app_version() == manga_remake.__version__
    assert build._resolve_lock_path("cpu", for_write=True).name == "runtime-lock.cpu.json"
    assert build._resolve_lock_path("cu130", for_write=True).name == "runtime-lock.json"
    assert build._resolve_lock_path("cpu", for_write=False).name in ("runtime-lock.cpu.json", "runtime-lock.json")


def test_release_version_and_cli_version_and_doctor(monkeypatch, capsys, tmp_path):
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert manga_remake.__version__ == "2.0.0"
    assert pyproject["project"]["version"] == manga_remake.__version__

    monkeypatch.setattr(sys, "argv", ["manga_remake", "--version"])
    with pytest.raises(SystemExit) as exc_info:
        cli_main()
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert f"manga-remake {manga_remake.__version__}" in (captured.out + captured.err)

    args = cli_parser().parse_args(["doctor", "--models", str(tmp_path)])
    doctor_res = cli_run(args)
    assert doctor_res["version"] == manga_remake.__version__
    assert doctor_res["ok"] is False

    with pytest.raises(ValueError, match="Specify --from"):
        cli_run(cli_parser().parse_args(["install-models", "--models", str(tmp_path)]))


def test_install_models_from_dir_flat_nested_skip_and_no_clobber(tmp_path):
    p_a = b"model-alpha-payload"
    p_b = b"model-beta-payload"
    manifest = {
        "alpha.onnx": ModelSpec("alpha.onnx", len(p_a), sha256(p_a).hexdigest()),
        "beta.onnx": ModelSpec("beta.onnx", len(p_b), sha256(p_b).hexdigest()),
    }

    # Flat source dir installs both.
    src_flat = tmp_path / "src_flat"
    src_flat.mkdir()
    (src_flat / "alpha.onnx").write_bytes(p_a)
    (src_flat / "beta.onnx").write_bytes(p_b)
    dst = tmp_path / "dst_models"
    res1 = install_models_from_dir(src_flat, dst, manifest=manifest)
    assert res1["ok"] is True
    assert res1["installed"] == ["alpha.onnx", "beta.onnx"]
    assert res1["skipped"] == []
    assert res1["failed"] == []

    # Second run skips already-valid files.
    res2 = install_models_from_dir(src_flat, dst, manifest=manifest)
    assert res2["ok"] is True
    assert res2["installed"] == []
    assert res2["skipped"] == ["alpha.onnx", "beta.onnx"]

    # Nested models/ dir installs into a fresh destination.
    src_nested = tmp_path / "src_nested"
    (src_nested / "models").mkdir(parents=True)
    (src_nested / "models" / "alpha.onnx").write_bytes(p_a)
    (src_nested / "models" / "beta.onnx").write_bytes(p_b)
    dst_nested = tmp_path / "dst_nested"
    res_nested = install_models_from_dir(src_nested, dst_nested, manifest=manifest)
    assert res_nested["ok"] is True
    assert res_nested["installed"] == ["alpha.onnx", "beta.onnx"]

    # Corrupted/wrong-size source with force=True must NOT clobber existing valid file.
    bad_src = tmp_path / "bad_src"
    bad_src.mkdir()
    (bad_src / "alpha.onnx").write_bytes(b"wrong-size")
    res_bad = install_models_from_dir(bad_src, dst, manifest=manifest, force=True)
    assert res_bad["ok"] is False
    assert (dst / "alpha.onnx").read_bytes() == p_a
    statuses = {item["name"]: item["status"] for item in res_bad["failed"]}
    assert statuses["alpha.onnx"] == "install_failed"
    assert statuses["beta.onnx"] == "missing_in_source"


def test_boot_missing_models_size_and_install_models_cli_detection(tmp_path, monkeypatch):
    boot_path = REPO_ROOT / "packaging" / "boot.py"
    spec = importlib.util.spec_from_file_location("test_boot_p3", boot_path)
    assert spec is not None and spec.loader is not None
    boot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boot)

    assert boot._is_gui_command(["boot.py", "install-models", "--from", "gui"]) is False
    assert boot._is_gui_command(["boot.py", "install-models", "--url", "https://example.com"]) is False
    assert boot._is_gui_command(["boot.py", "--from", "dir", "gui"]) is True

    fake_root = tmp_path / "pkg"
    manifest_dir = fake_root / "src" / "manga_remake" / "inference"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "models_manifest.json").write_text(
        json.dumps(
            {
                "models": {
                    "a.onnx": {"size": 5, "sha256": "0" * 64},
                    "b.onnx": {"size": 6, "sha256": "1" * 64},
                    "c.onnx": {"size": 7, "sha256": "2" * 64},
                }
            }
        ),
        encoding="utf-8",
    )
    models_dir = fake_root / "models"
    models_dir.mkdir()
    (models_dir / "a.onnx").write_bytes(b"12345")
    (models_dir / "b.onnx").write_bytes(b"bad")
    # c.onnx is missing

    monkeypatch.setattr(boot, "ROOT", fake_root)
    assert boot._missing_models(models_dir) == ["b.onnx", "c.onnx"]
    missing_only, invalid_size = boot._inspect_models(models_dir)
    assert missing_only == ["c.onnx"]
    assert invalid_size == ["b.onnx"]


def test_boot_rotating_log_sink_without_console_stderr(tmp_path, monkeypatch):
    boot_path = REPO_ROOT / "packaging" / "boot.py"
    spec = importlib.util.spec_from_file_location("test_boot_p3_headless", boot_path)
    assert spec is not None and spec.loader is not None
    boot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boot)

    monkeypatch.setattr(sys, "__stderr__", None)
    log_dir = tmp_path / "logs"
    sink = boot.RotatingLogSink(log_dir, level="info")
    assert sink.encoding == "utf-8"
    assert sink.errors == "replace"
    assert sink.isatty() is False
    assert sink.writable() is True

    msg = '@INFER_LOG {"level": "info", "event": "headless_ok"}\n'
    assert sink.write(msg) == len(msg)
    assert sink.write("plain stderr line\n") == len("plain stderr line\n")
    sink.flush()
    sink.close()

    assert "headless_ok" in (log_dir / "events.jsonl").read_text(encoding="utf-8")
    assert "headless_ok" in (log_dir / "app.log").read_text(encoding="utf-8")
    with pytest.raises(AttributeError):
        _ = sink.nonexistent_attr


def test_find_7z_and_sfx_and_wrap_7z_as_sfx(tmp_path, monkeypatch):
    pkg_dir = str(REPO_ROOT / "packaging")
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    import build

    seven_zip, sfx_module = build._find_7z_and_sfx()
    assert seven_zip.is_file()
    assert seven_zip.name.lower() == "7z.exe"
    assert sfx_module is not None and sfx_module.is_file()
    assert sfx_module.name.lower() == "7z.sfx"

    mock_sfx = tmp_path / "7z.sfx"
    sfx_stub = b"MZ-MOCK-7Z-SFX-STUB"
    mock_sfx.write_bytes(sfx_stub)
    archive_7z = tmp_path / "MangaRemake-2.0.0-win-x64-cpu.7z"
    payload = b"7z\xbc\xaf\x27\x1cMOCK-ARCHIVE-PAYLOAD"
    archive_7z.write_bytes(payload)

    monkeypatch.setattr(build, "_find_7z_and_sfx", lambda: (tmp_path / "7z.exe", mock_sfx))
    out_exe = build.wrap_7z_as_sfx(archive_7z)
    assert out_exe == archive_7z.with_suffix(".exe")
    assert out_exe.is_file()
    assert out_exe.read_bytes() == sfx_stub + payload

    sha_file = out_exe.with_name(f"{out_exe.name}.sha256")
    assert sha_file.is_file()
    expected_sha = sha256(sfx_stub + payload).hexdigest()
    assert sha_file.read_text(encoding="utf-8") == f"{expected_sha}  {out_exe.name}\n"
