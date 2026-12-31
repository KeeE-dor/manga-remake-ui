"""Standalone release GUI + device matrix probe.

Executed strictly with the packaged `<pkg>/python/python.exe -I -B -X utf8`
without `$P` or `$R` on `PYTHONPATH`. Uses only approved synthetic fixtures.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
import struct
import sys
import time

import numpy as np
from PIL import Image, ImageDraw


def _parse_psd_layers(path: Path) -> int:
    data = path.read_bytes()
    if data[:4] != b"8BPS":
        raise ValueError("Invalid PSD magic")
    pos = 26
    color_len = struct.unpack(">I", data[pos:pos + 4])[0]
    pos += 4 + color_len
    res_len = struct.unpack(">I", data[pos:pos + 4])[0]
    pos += 4 + res_len
    layer_sec_len = struct.unpack(">I", data[pos:pos + 4])[0]
    if layer_sec_len <= 4:
        return 0
    layer_info_len = struct.unpack(">I", data[pos + 4:pos + 8])[0]
    if layer_info_len < 2:
        return 0
    count = struct.unpack(">h", data[pos + 8:pos + 10])[0]
    return abs(count)


def _run_device_matrix(pkg: Path, fixture: Path, out_path: Path) -> int:
    runpy.run_path(str(pkg / "boot.py"))["setup"](force_cpu=False)
    import manga_remake
    if not Path(manga_remake.__file__).resolve().is_relative_to(pkg / "src"):
        raise RuntimeError(f"Imported outside package: {manga_remake.__file__}")

    from manga_remake.application.flow import decode
    from manga_remake.application.workflow import Workspace
    from manga_remake.domain.config import ConfigV2
    from manga_remake.domain.errors import EngineError
    from manga_remake.inference.device import probe_device_capabilities
    from manga_remake.inference.onnx_service import OnnxSessionManager
    from manga_remake.pipeline import CancelToken
    import torch

    caps = probe_device_capabilities(pkg / "models")
    results: dict[str, object] = {"package_import_root": str(Path(manga_remake.__file__).resolve().parent)}

    # 1. CPU actual execution
    cpu_cfg = replace(ConfigV2(), resource=replace(ConfigV2().resource, use_gpu_directml=False))
    w_cpu = Workspace(cpu_cfg)
    try:
        pairs, _ = w_cpu.match(fixture / "base", fixture / "translation", "name")
        out_cpu = w_cpu.render_inputs(pairs[0], CancelToken(), decode(pairs[0]))
        cpu_devs = sorted({r.device for r in out_cpu.reports})
        results["windows_cpu"] = {
            "status": "verified" if cpu_devs == ["cpu"] else "failed",
            "devices": cpu_devs,
            "shape": list(out_cpu.layers.flattened.shape),
        }
    finally:
        w_cpu.close()

    # 2. CUDA actual execution + VRAM recovery
    gpu_cfg = replace(ConfigV2(), resource=replace(ConfigV2().resource, use_gpu_directml=True))
    w_gpu = Workspace(gpu_cfg)
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        pairs, _ = w_gpu.match(fixture / "base", fixture / "translation", "name")
        out_gpu = w_gpu.render_inputs(pairs[0], CancelToken(), decode(pairs[0]))
        gpu_devs = sorted({r.device for r in out_gpu.reports})
        alloc_before = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
        peak_alloc = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    finally:
        w_gpu.close()
    alloc_after = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    results["windows_cuda"] = {
        "status": "verified" if ("cuda" in gpu_devs and torch.cuda.is_available()) else "failed",
        "devices": gpu_devs,
        "gpu_name": caps["torch"].get("gpu_name"),
        "ort_active_providers": caps["onnxruntime"].get("active_providers", []),
        "vram_peak_allocated": peak_alloc,
        "vram_before_close": alloc_before,
        "vram_after_close": alloc_after,
        "vram_reclaimed": alloc_after < alloc_before if alloc_before > 0 else True,
    }

    # 3. Strict no-fallback vs fallback warning check
    strict_blocked = False
    try:
        strict_mgr = OnnxSessionManager(
            pkg / "models",
            requested_device="mps",
            allow_cpu_fallback=False,
            available_providers=["CPUExecutionProvider"],
        )
        strict_mgr.get_session("xfeat_backbone.onnx")
    except EngineError:
        strict_blocked = True
    fallback_mgr = OnnxSessionManager(
        pkg / "models",
        requested_device="mps",
        allow_cpu_fallback=True,
        available_providers=["CPUExecutionProvider"],
    )
    try:
        fb_entry = fallback_mgr.get_session("xfeat_backbone.onnx")
        fallback_warned = fb_entry.actual_device == "cpu" and bool(fb_entry.warnings)
    finally:
        fallback_mgr.release_all()
    results["fallback_policy"] = {
        "strict_rejected": strict_blocked,
        "fallback_warned": fallback_warned,
        "passed": strict_blocked and fallback_warned,
    }
    results["platforms"] = {
        "windows_cpu": results["windows_cpu"]["status"],
        "windows_cuda": results["windows_cuda"]["status"],
        "windows_directml": "unverified",
        "macos_mps": "unverified",
        "macos_coreml": "unverified",
        "linux_cuda": "unverified",
        "linux_cpu": "unverified",
    }
    results["passed"] = (
        results["windows_cpu"]["status"] == "verified"
        and results["windows_cuda"]["status"] == "verified"
        and results["windows_cuda"]["vram_reclaimed"]
        and results["fallback_policy"]["passed"]
    )
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if results["passed"] else 1


def _run_gui_e2e(pkg: Path, fixture: Path, legacy_mrp: Path, out_path: Path) -> int:
    runpy.run_path(str(pkg / "boot.py"))["setup"](force_cpu=False)
    import manga_remake
    if not Path(manga_remake.__file__).resolve().is_relative_to(pkg / "src"):
        raise RuntimeError(f"Imported outside package: {manga_remake.__file__}")

    # Load manga_remake.ui before PyQt6 so Windows PyTorch DLL initialization runs first.
    import manga_remake.ui  # noqa: F401
    from PyQt6.QtCore import QPointF, Qt, QTimer
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QMessageBox
    from manga_remake.storage.files import digest, open_project
    from manga_remake.ui.window import Window

    app = QApplication([])
    if app.platformName() in ("offscreen", "minimal"):
        raise OSError("Native Windows desktop platform unavailable")

    def wait(win, timeout=210.0):
        t0 = time.monotonic()
        while win.tasks.current:
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(win.message)
            QTest.qWait(15)
        if win.last:
            raise win.last

    def accept(label):
        def click():
            dlg = QApplication.activeModalWidget()
            if not isinstance(dlg, QMessageBox):
                QTimer.singleShot(30, click)
                return
            for btn in dlg.buttons():
                if label in btn.text():
                    btn.click()
                    return
            dlg.reject()
        QTimer.singleShot(25, click)

    settings_path = pkg / "config" / "settings.json"
    out_root = fixture / "standalone_gui_out"
    win = Window(settings_path, None)
    win.resize(1150, 800)
    win.show()
    QTest.qWait(150)
    report: dict[str, object] = {
        "platform": app.platformName(),
        "package_import_root": str(Path(manga_remake.__file__).resolve().parent),
    }
    try:
        for field, folder in zip(win.paths, (fixture / "base", fixture / "translation", out_root / "png")):
            field.setText(str(folder))
        win.strategy.activated.emit(win.strategy.currentIndex())
        wait(win)
        assert len(win.pairs.rows) == 2

        # Manual swap + lock + restore
        win.show_choices()
        QTest.qWait(60)
        win.table.selectRow(0)
        win.choose("lock")
        assert win.pairs.rows[0].decision.locked
        win.candidate.hide()

        # Preview TextOnly -> switch PlainBubble (cache hit + distinct coverage)
        win.controls.fields["mask", "mask_coverage"].setCurrentIndex(0)
        win.preview()
        wait(win)
        mask_text = win.canvas.doc.mask.copy()
        win.controls.fields["mask", "mask_coverage"].setCurrentIndex(1)
        t_sw = time.perf_counter()
        win.preview()
        wait(win)
        switch_ms = (time.perf_counter() - t_sw) * 1000.0
        mask_bubble = win.canvas.doc.mask.copy()
        assert win.canvas.doc.layers.reports[0].cache_hit and win.canvas.doc.layers.reports[1].cache_hit
        distinct = not np.array_equal(mask_text, mask_bubble)
        assert distinct, "Expected TextOnly and PlainBubble masks to differ on manga-bubble fixture"
        report["mode_switch_ms"] = round(switch_ms, 2)
        report["dual_mode_distinct"] = distinct
        report["text_mask_px"] = int(np.count_nonzero(mask_text))
        report["bubble_mask_px"] = int(np.count_nonzero(mask_bubble))

        # Brush paint + undo/redo + save MRP
        c = win.canvas
        c.fit()
        frames = []
        for i in range(40):
            t0 = time.perf_counter()
            c.value = 255 if i % 2 == 0 else 0
            p0 = c.transform().map(QPointF(120, 120)).toPoint()
            p1 = c.transform().map(QPointF(140 + (i % 20), 130)).toPoint()
            QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=p0)
            QTest.mouseMove(c, p1)
            QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=p1)
            QTest.qWait(1)
            frames.append((time.perf_counter() - t0) * 1000.0)
        c.history(False)
        c.history(True)
        edited_mask = c.doc.mask.copy()
        saved_mrp = out_root / "edited_standalone.mrp"
        win.saves.submit(c.doc, saved_mrp)
        for _ in range(300):
            win.saves.poll(win.say)
            if not win.saves.pending:
                break
            QTest.qWait(20)
        assert saved_mrp.is_file() and not win.saves.failed
        np.testing.assert_array_equal(edited_mask, open_project(saved_mrp)[1].mask)
        report["brush"] = {
            "samples": len(frames),
            "p50_ms": round(float(np.median(frames)), 2),
            "p95_ms": round(float(np.percentile(frames, 95)), 2),
        }

        # Cancel test
        win.preview()
        win.stop.click()
        wait(win)
        report["cancel_ok"] = True

        # Export PNG (batch all 2 pages) + conflict skip + retry
        win.stack.setCurrentIndex(0)
        accept("继续")
        win.export(True)
        wait(win)
        assert win.result and win.result["ok"] and win.result["summary"]["processed"] == 2
        png_path = Path(win.result["rows"][0]["targets"][0])
        mrp_path = Path(win.result["rows"][0]["targets"][1])
        np.testing.assert_array_equal(np.asarray(Image.open(png_path)), open_project(mrp_path)[1].flattened)

        # Conflict & retry without overwrite escalation
        win.table.selectRow(0)
        backup = png_path.with_suffix(".bak.png")
        png_path.rename(backup)
        png_path.write_bytes(b"external-conflict")
        stamp = digest(png_path)
        accept("跳过冲突")
        win.export(False)
        wait(win)
        assert win.result["summary"]["conflict"] == 1 and digest(png_path) == stamp
        png_path.unlink()
        accept("继续")
        win.retry()
        wait(win)
        assert win.result and win.result["ok"] and png_path.is_file()

        # Export PSD + parse layers
        exp_box = win.controls.fields["output", "exporter_id"]
        exp_box.setCurrentIndex(exp_box.findData("export.native_psd"))
        win.paths[2].setText(str(out_root / "psd"))
        accept("继续")
        win.export(False)
        wait(win)
        assert win.result and win.result["ok"]
        psd_path = Path(win.result["rows"][0]["targets"][0])
        psd_layers = _parse_psd_layers(psd_path)
        assert psd_layers >= 3, psd_layers

        # Export Layered Dir + readback
        exp_box.setCurrentIndex(exp_box.findData("export.layered_dir"))
        win.paths[2].setText(str(out_root / "layers"))
        accept("继续")
        win.export(False)
        wait(win)
        assert win.result and win.result["ok"]
        layer_dir = Path(win.result["rows"][0]["targets"][0]).parent
        for fname in ("base.png", "top.png", "mask.png", "preview.png", "manifest.json"):
            assert (layer_dir / fname).is_file(), fname

        # Open legacy Rust MRP cleanly
        win.reopen(legacy_mrp)
        wait(win)
        assert win.canvas.doc is not None and win.inspecting
        legacy_meta, legacy_layers = open_project(legacy_mrp)
        np.testing.assert_array_equal(win.canvas.doc.composite, legacy_layers.flattened)
        report["legacy_mrp_opened"] = "raw_sha256" not in legacy_meta

        # Save settings & verify restart persistence
        exp_box.setCurrentIndex(exp_box.findData("export.image"))
        win.controls.desktop["language"].setCurrentIndex(1)
        win.save()
        wait(win)
        report["exports"] = {"png": True, "psd_layers": psd_layers, "layered_dir": True}
    finally:
        win.close()

    # Restart window and confirm settings persisted inside <pkg>/config/settings.json
    win2 = Window(settings_path, None)
    try:
        win2.show()
        QTest.qWait(80)
        assert settings_path.is_file()
        assert win2.remake_view.rename_btn.text() == "Rename"
        report["restart_ok"] = True
    finally:
        win2.close()

    report["passed"] = True
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def main() -> int:
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("device-matrix", "gui-e2e"))
    cli.add_argument("--package", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, required=True)
    cli.add_argument("--legacy-mrp", type=Path, default=None)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "device-matrix":
        return _run_device_matrix(args.package.resolve(), args.fixture.resolve(), args.out.resolve())
    assert args.legacy_mrp is not None
    return _run_gui_e2e(args.package.resolve(), args.fixture.resolve(), args.legacy_mrp.resolve(), args.out.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
