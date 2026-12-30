"""P13 end-to-end verification: real-page workflow + GUI/CLI parity + native Windows DPI scaling.

Never persists real sample images beyond isolated temporary staging or logs absolute asset paths.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
from PyQt6.QtCore import QEvent, Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from manga_remake.application.workflow import match_state, save_state
from manga_remake.domain.config import ConfigV2, MaskCoverageMode, TopSharpenLevel
from manga_remake.pipeline.manager import PresetStore
from manga_remake.pipeline.plan import compile_plan
from manga_remake.storage.files import digest, open_project
from manga_remake.ui.window import Window
from tools.reference.khl_capture import _scan_dir_images
from tools.verify import _load_baseline_pair_fingerprints

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_TARGETS: tuple[str, ...] = ("005", "006")


def _wait_window(win: Window, timeout: float = 240.0) -> None:
    deadline = time.monotonic() + timeout
    while win.tasks.current:
        if time.monotonic() > deadline:
            raise TimeoutError(f"Task timed out: {win.message}")
        QTest.qWait(20)
    if win.last is not None:
        raise win.last


def _settle_saves(win: Window, timeout: float = 15.0) -> None:
    for task, _, _ in list(win.saves.pending.values()):
        task.result(timeout=timeout)
    win.saves.poll(win.say)


def _close_window(win: Window, app: QApplication) -> None:
    _settle_saves(win)
    if win.canvas.doc and win.canvas.doc.dirty:
        win.stash()
        _settle_saves(win)
    if win.tasks.current:
        win.tasks.cancel()
        deadline = time.monotonic() + 10.0
        while win.tasks.current and time.monotonic() < deadline:
            QTest.qWait(15)
    win.close()
    win.saves.pool.shutdown(wait=True)
    win.tasks.pool.shutdown(wait=True)
    win.model.pool.shutdown(wait=True)
    win.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _schedule_msgbox(
    *,
    match_texts: tuple[str, ...] = (),
    standard: QMessageBox.StandardButton | None = None,
    timeout: float = 60.0,
) -> None:
    deadline = time.monotonic() + timeout

    def choose() -> None:
        if time.monotonic() > deadline:
            return
        dlg = QApplication.activeModalWidget()
        if not isinstance(dlg, QMessageBox):
            QTimer.singleShot(25, choose)
            return
        if standard is not None:
            btn = dlg.button(standard)
            if btn is not None:
                btn.click()
                return
        for btn in dlg.buttons():
            if any(tok in btn.text() for tok in match_texts):
                btn.click()
                return
        dlg.reject()

    QTimer.singleShot(25, choose)


def _resolve_pair_files(samples_root: Path, manifest_root: Path) -> dict[str, tuple[Path, Path]]:
    private_path = manifest_root / ".local" / "p5-samples.json"
    baseline_path = manifest_root / "docs" / "migration" / "baseline.json"
    private = json.loads(private_path.read_text(encoding="utf8")) if private_path.is_file() else {}
    if private.get("raw_dir") and private.get("top_dir"):
        raw_dir, top_dir = Path(private["raw_dir"]), Path(private["top_dir"])
    elif (samples_root / "测试图集" / "底图").is_dir():
        raw_dir, top_dir = samples_root / "测试图集" / "底图", samples_root / "测试图集" / "顶图"
    else:
        raw_dir, top_dir = samples_root / "底图", samples_root / "顶图"
    if not raw_dir.is_dir() or not top_dir.is_dir():
        raise FileNotFoundError("Missing read-only sample directories for P13 check")

    frozen = _load_baseline_pair_fingerprints(baseline_path) if baseline_path.is_file() else {}
    raw_files, top_files = _scan_dir_images(raw_dir), _scan_dir_images(top_dir)
    resolved: dict[str, tuple[Path, Path]] = {}
    for key in REAL_TARGETS:
        expected = frozen.get(key) or private.get(key)
        if expected and len(expected) == 2:
            raw_p = next((p for p in raw_files if p.stem == key and digest(p) == expected[0]), None)
            top_p = next((p for p in top_files if p.stem == key and digest(p) == expected[1]), None)
            if raw_p is None:
                raw_p = next((p for p in raw_files if digest(p) == expected[0]), None)
            if top_p is None:
                top_p = next((p for p in top_files if digest(p) == expected[1]), None)
            if raw_p is None or top_p is None:
                raise FileNotFoundError(f"Missing or fingerprint-mismatched sample pair {key}")
        else:
            raw_m = [p for p in raw_files if p.stem == key]
            top_m = [p for p in top_files if p.stem == key]
            if len(raw_m) != 1 or len(top_m) != 1:
                raise FileNotFoundError(f"Missing or ambiguous sample pair {key}")
            raw_p, top_p = raw_m[0], top_m[0]
        resolved[key] = (raw_p, top_p)
    return resolved


def _stage_subset(pairs: dict[str, tuple[Path, Path]], staged_raw: Path, staged_top: Path) -> None:
    staged_raw.mkdir(parents=True, exist_ok=True)
    staged_top.mkdir(parents=True, exist_ok=True)
    for key, (raw_src, top_src) in pairs.items():
        raw_dst = staged_raw / f"{key}{raw_src.suffix}"
        top_dst = staged_top / f"{key}{top_src.suffix}"
        shutil.copy2(raw_src, raw_dst)
        shutil.copy2(top_src, top_dst)
        if digest(raw_dst) != digest(raw_src) or digest(top_dst) != digest(top_src):
            raise OSError(f"Staged copy verification failed for {key}")


def _run_cli_json(work_dir: Path, models_dir: Path, args: list[str], timeout: int = 360) -> dict[str, Any]:
    env = dict(
        os.environ,
        PYTHONPATH=str(PROJECT_ROOT / "src"),
        MANGA_MODELS_DIR=str(models_dir),
        PYTHONUTF8="1",
    )
    env.pop("MANGA_RS_ROOT", None)
    proc = subprocess.run(
        [sys.executable, "-m", "manga_remake", *args],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        encoding="utf8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode:
        raise RuntimeError(f"CLI {args[0]} failed (exit={proc.returncode}): {proc.stderr[-800:]}")
    data = json.loads(proc.stdout)
    if not data.get("ok"):
        raise RuntimeError(f"CLI {args[0]} returned ok=False: {data.get('error')}")
    return data


def _exercise_interactive_session(win: Window) -> dict[str, Any]:
    panel = win.pipeline_panel
    text_entry = win.preset_store.load_preset("builtin:text")
    bubble_entry = win.preset_store.load_preset("builtin:bubble")

    # 1. Match 005 & 006 by name and select 005.
    win.strategy.setCurrentIndex(max(0, win.strategy.findData("name")))
    win.match()
    _wait_window(win)
    names = [p.raw.display_name for p in win.pairs.rows]
    assert set(names) == set(REAL_TARGETS) and all(p.top is not None for p in win.pairs.rows)
    idx_005 = names.index("005")
    assert win._select_source_row(idx_005)

    # 2. Apply text preset and open 005 in Editor.
    win._on_pipeline_preset_selected(text_entry)
    assert win.values()[0].mask.mask_coverage == MaskCoverageMode.TEXT_ONLY
    assert win.values()[0].align.top_sharpen == TopSharpenLevel.OFF
    win.preview()
    _wait_window(win)
    assert win.canvas.doc is not None and win.canvas.doc.raw.display_name == "005"

    # 3. Switch to bubble preset, toggle sharpen ON -> OFF, and run shared-cache A/B compare.
    win.stack.setCurrentIndex(3)
    win._on_pipeline_preset_selected(bubble_entry)
    assert win.values()[0].mask.mask_coverage == MaskCoverageMode.PLAIN_BUBBLE
    assert panel.try_toggle_stage("enhance.sharpen", True)
    assert win.values()[0].align.top_sharpen != TopSharpenLevel.OFF
    assert panel.try_toggle_stage("enhance.sharpen", False)
    assert win.values()[0].align.top_sharpen == TopSharpenLevel.OFF

    base_cfg = win.values()[0]
    cfg_text = PresetStore.apply_entry(text_entry, base_cfg)
    cfg_bubble = PresetStore.apply_entry(bubble_entry, base_cfg)
    win.pipeline_ab_compare(cfg_text, cfg_bubble, "text", "bubble")
    _wait_window(win)
    comp = panel._ab_tab._comparison
    assert comp is not None
    assert comp.cache_hits_b >= 2, f"Expected shared upstream cache hits >= 2, got {comp.cache_hits_b}"
    assert comp.mask_px_a != comp.mask_px_b and comp.mask_diff_px > 0
    assert comp.first_diff_stage == "mask.coverage", f"Unexpected first diff: {comp.first_diff_stage}"

    # 4. Illegal reorder and locked required-stage disable show conflict banner without mutating config.
    cfg_before = win.values()[0]
    assert panel.try_move_stage("align.geometry", 2) is False
    assert panel.conflict_banner.isVisible() and panel.conflict_label.text()
    assert win.values()[0] == cfg_before
    panel.clear_conflict()
    assert panel.try_toggle_stage("align.geometry", False) is False
    assert panel.conflict_banner.isVisible() and panel.conflict_label.text()
    assert win.values()[0] == cfg_before
    panel.clear_conflict()

    # 5. Unsaved brush stroke protection on 005: cancel preserves stroke; keep recovery creates .mrp & returns to text.
    win.preview()
    _wait_window(win)
    doc = win.canvas.doc
    assert doc is not None and doc.raw.display_name == "005"
    stroke_val = 0 if int(doc.mask[40, 40]) >= 128 else 255
    doc.paint((40, 40), (72, 40), 10, stroke_val)
    doc.finish()
    stroke_snap = doc.mask.copy()
    assert doc.dirty

    _schedule_msgbox(standard=QMessageBox.StandardButton.Cancel)
    win._on_pipeline_preset_selected(text_entry)
    assert win.values()[0].mask.mask_coverage == MaskCoverageMode.PLAIN_BUBBLE
    assert win.canvas.doc is doc and doc.dirty
    np.testing.assert_array_equal(doc.mask, stroke_snap)

    _schedule_msgbox(match_texts=("保留恢复副本", "Keep recovery copy"))
    win._on_pipeline_preset_selected(text_entry)
    _settle_saves(win)
    assert win.values()[0].mask.mask_coverage == MaskCoverageMode.TEXT_ONLY
    assert win.saves.last_path is not None and win.saves.last_path.is_file()
    np.testing.assert_array_equal(open_project(win.saves.last_path)[1].mask, stroke_snap)

    return dict(
        mask_px_a=comp.mask_px_a,
        mask_px_b=comp.mask_px_b,
        mask_diff_px=comp.mask_diff_px,
        result_diff_px=comp.result_diff_px,
        cache_hits_a=comp.cache_hits_a,
        cache_hits_b=comp.cache_hits_b,
        first_diff_stage=comp.first_diff_stage,
        elapsed_ms_a=comp.elapsed_ms_a,
        elapsed_ms_b=comp.elapsed_ms_b,
    )


def _exercise_restart_and_gui_export(
    cfg_path: Path,
    models_dir: Path,
    staged_raw: Path,
    staged_top: Path,
    plan_path: Path,
    expected_cfg: ConfigV2,
    expected_digest: str,
    app: QApplication,
) -> str:
    w2 = Window(cfg_path, models_dir)
    try:
        w2.show()
        QTest.qWait(60)
        assert w2._active_preset_id == "user:p13_verified"
        restored_cfg = w2.values()[0]
        assert compile_plan(restored_cfg).digest == expected_digest
        assert restored_cfg.mask.mask_coverage == expected_cfg.mask.mask_coverage
        assert restored_cfg.align.top_sharpen == TopSharpenLevel.OFF
        cur_preset = w2.pipeline_panel.preset_combo.currentData()
        assert cur_preset is not None and cur_preset.preset_id == "user:p13_verified"

        w2.strategy.setCurrentIndex(max(0, w2.strategy.findData("name")))
        w2.match()
        _wait_window(w2)
        assert len(w2.pairs.rows) == 2
        save_state(plan_path, match_state(w2.pairs.rows, staged_raw, staged_top), overwrite=True)

        _schedule_msgbox(match_texts=("继续", "Continue"), timeout=120.0)
        w2.export(True)
        _wait_window(w2, timeout=360.0)
        assert w2.result and w2.result["ok"], w2.message
        exported_ok = w2.result["counts"].get("completed", 0) + w2.result["counts"].get("needs_review", 0)
        assert exported_ok == 2, w2.result["counts"]
        first_stages = w2.result["rows"][0].get("stages") or []
        return str(first_stages[0]["device"]) if first_stages else "unknown"
    finally:
        _close_window(w2, app)


def _compare_gui_cli_pngs(gui_out: Path, cli_out: Path) -> dict[str, dict[str, Any]]:
    page_diffs: dict[str, dict[str, Any]] = {}
    for key in REAL_TARGETS:
        gui_png = gui_out / "remake" / "remake_output" / f"{key}.png"
        cli_png = cli_out / "remake" / "remake_output" / f"{key}.png"
        with Image.open(gui_png) as g_img, Image.open(cli_png) as c_img:
            g_arr, c_arr = np.asarray(g_img), np.asarray(c_img)
        diff_px = int(np.count_nonzero(np.any(g_arr != c_arr, axis=2)))
        np.testing.assert_array_equal(g_arr, c_arr)
        page_diffs[key] = dict(pixel_diff=diff_px, shape=[int(g_arr.shape[0]), int(g_arr.shape[1])])
    return page_diffs


def verify_real_workflow(
    run_dir: Path,
    models_dir: Path,
    samples_root: Path,
    *,
    manifest_root: Path | None = None,
) -> dict[str, Any]:
    """Run the full P13 real-sample workflow on 005 & 006 and verify 0-pixel GUI/CLI parity."""
    start = time.monotonic()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    m_root = Path(manifest_root).resolve() if manifest_root else PROJECT_ROOT
    pairs = _resolve_pair_files(Path(samples_root), m_root)

    staged_raw, staged_top = run_dir / "raw", run_dir / "top"
    gui_out, cli_out = run_dir / "gui_out", run_dir / "cli_out"
    cfg_dir = run_dir / "config"
    cfg_path = cfg_dir / "settings.json"
    plan_path = run_dir / "match_state.json"
    app = QApplication.instance() or QApplication([])

    try:
        _stage_subset(pairs, staged_raw, staged_top)
        w = Window(cfg_path, models_dir)
        try:
            for field, path in zip(w.paths, (staged_raw, staged_top, gui_out)):
                field.setText(str(path))
            w.show()
            QTest.qWait(60)
            ab_metrics = _exercise_interactive_session(w)

            # 6a. Save named preset and persist settings before restart.
            w._on_pipeline_preset_save("p13_verified", True)
            _wait_window(w)
            saved_preset_path = w.preset_store.user_dir / "p13_verified.json"
            assert saved_preset_path.is_file() and cfg_path.is_file()
            expected_cfg = w.values()[0]
            expected_digest = compile_plan(expected_cfg).digest
        finally:
            _close_window(w, app)

        # 6b. Restart Window, verify persistence, and GUI batch-export 005 & 006.
        device = _exercise_restart_and_gui_export(
            cfg_path, models_dir, staged_raw, staged_top, plan_path, expected_cfg, expected_digest, app,
        )

        # 7. CLI validate-preset & render parity subprocesses.
        cli_settings = run_dir / "cli_clean_settings.json"
        val_data = _run_cli_json(
            run_dir, models_dir,
            ["validate-preset", "--preset", str(saved_preset_path), "--settings", str(cli_settings)],
        )
        assert val_data["digest"] == expected_digest
        cli_render = _run_cli_json(
            run_dir, models_dir,
            ["render", "--preset", str(saved_preset_path), "--plan", str(plan_path),
             "--out", str(cli_out), "--format", "png", "--models", str(models_dir),
             "--settings", str(cli_settings)],
        )
        assert cli_render["ok"]

        # 8. Assert 0-pixel diff between GUI and CLI lossless PNGs for 005 & 006.
        page_diffs = _compare_gui_cli_pngs(gui_out, cli_out)
        return dict(
            ok=True,
            exit_code=0,
            pages=page_diffs,
            ab=ab_metrics,
            illegal_reorder_rejected=True,
            locked_disable_rejected=True,
            edit_protection_cancel_ok=True,
            edit_protection_recovery_ok=True,
            restart_preset_restored="user:p13_verified",
            plan_digest=expected_digest[:12],
            cli_validate_digest=val_data["digest"][:12],
            device=device,
            elapsed_s=round(time.monotonic() - start, 3),
        )
    finally:
        for temp_dir in (staged_raw, staged_top, gui_out, cli_out, cfg_dir / "recovery"):
            shutil.rmtree(temp_dir, ignore_errors=True)
        plan_path.unlink(missing_ok=True)


def _native_baseline_dpr() -> float:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [PROJECT_ROOT / "src", PROJECT_ROOT])))
    env.pop("QT_QPA_PLATFORM", None)
    env.pop("QT_SCALE_FACTOR", None)
    code = (
        "from PyQt6.QtWidgets import QApplication; "
        "app = QApplication([]); "
        "assert app.platformName() not in ('offscreen', 'minimal'), app.platformName(); "
        "print(app.primaryScreen().devicePixelRatio())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        encoding="utf8",
        errors="replace",
        timeout=30,
    )
    if proc.returncode:
        raise RuntimeError(f"Native Qt probe failed: {proc.stderr[-600:]}")
    return float(proc.stdout.strip().splitlines()[-1])


def _run_scaling_child(run_dir: Path, models_dir: Path, scale: str) -> dict[str, Any]:
    app = QApplication([])
    if app.platformName() in ("offscreen", "minimal"):
        raise OSError("Native desktop platform unavailable")
    cfg = run_dir / f"p13_scale_{scale}_settings.json"
    w = Window(cfg, models_dir)
    w.resize(690, 540)
    w.show()
    QTest.qWait(180)
    try:
        dpr = float(w.devicePixelRatioF())
        assert abs(dpr - float(scale)) < 0.02, (dpr, scale)
        assert w.windowHandle().isExposed() and w.width() <= 690
        for idx in (0, 1, 2, 3):
            w.stack.setCurrentIndex(idx)
            QTest.qWait(70)
            assert w.stack.currentWidget().isVisible() and w.info.isVisible()

        panel = w.pipeline_panel
        assert panel.splitter.orientation() == Qt.Orientation.Vertical
        for btn in (panel.btn_save_preset, panel.btn_dry_run):
            assert btn.isVisible() and not btn.visibleRegion().isEmpty()

        bubble = w.preset_store.load_preset("builtin:bubble")
        text = w.preset_store.load_preset("builtin:text")
        w._on_pipeline_preset_selected(bubble)
        assert w.values()[0].mask.mask_coverage == MaskCoverageMode.PLAIN_BUBBLE
        w._on_pipeline_preset_selected(text)
        assert w.values()[0].mask.mask_coverage == MaskCoverageMode.TEXT_ONLY

        assert panel.try_move_stage("align.geometry", 2) is False
        assert panel.conflict_banner.isVisible() and panel.conflict_label.text()
        panel.clear_conflict()

        wide_horizontal = False
        if scale == "1" and app.primaryScreen().availableGeometry().width() >= 1150:
            w.resize(1150, 760)
            QTest.qWait(80)
            wide_horizontal = panel.splitter.orientation() == Qt.Orientation.Horizontal
            assert wide_horizontal

        record = dict(
            platform=app.platformName(),
            target_scale=float(scale),
            scale=dpr,
            tabs_verified=[0, 1, 2, 3],
            vertical_at_690=True,
            wide_horizontal=wide_horizontal,
            preset_switch_ok=True,
            illegal_reorder_banner_ok=True,
            exit_code=0,
        )
    finally:
        _close_window(w, app)

    (run_dir / f"p13_scale_{scale}_result.json").write_text(json.dumps(record), encoding="utf8")
    return record


def verify_native_scaling(run_dir: Path, models_dir: Path) -> list[dict[str, Any]]:
    """Run native Windows Qt subprocesses at 100%, 150%, and 200% scaling across all 4 tabs."""
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    baseline = _native_baseline_dpr()
    records: list[dict[str, Any]] = []
    for scale in ("1", "1.5", "2"):
        start = time.monotonic()
        env = dict(
            os.environ,
            QT_SCALE_FACTOR=str(float(scale) / baseline),
            PYTHONPATH=os.pathsep.join(map(str, [PROJECT_ROOT / "src", PROJECT_ROOT])),
        )
        env.pop("QT_QPA_PLATFORM", None)
        proc = subprocess.run(
            [
                sys.executable, "-m", "tools.reference.p13_checks",
                "--mode", "scaling",
                "--run", str(run_dir),
                "--models", str(models_dir),
                "--scale", scale,
            ],
            env=env,
            cwd=str(run_dir),
            capture_output=True,
            timeout=180,
            encoding="utf8",
            errors="replace",
        )
        if proc.returncode:
            raise RuntimeError(f"Native scaling {scale} failed (exit={proc.returncode}): {proc.stderr[-1200:]}")
        rec = json.loads((run_dir / f"p13_scale_{scale}_result.json").read_text(encoding="utf8"))
        rec["elapsed_s"] = round(time.monotonic() - start, 3)
        records.append(rec)
    return records


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="P13 Pipeline Manager verification checks")
    p.add_argument("--mode", choices=("scaling", "real", "all"), default="all")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--models", type=Path, default=None)
    p.add_argument("--rs-root", type=Path, default=Path(os.environ.get("MANGA_RS_ROOT", str(PROJECT_ROOT.parent / "manga-remake-rs"))))
    p.add_argument("--manifest-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--scale", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    models_dir = args.models or (args.rs_root / "models")
    if args.mode == "scaling" and args.scale is not None:
        _run_scaling_child(args.run, models_dir, args.scale)
        return 0

    report: dict[str, Any] = dict(mode=args.mode, ok=True, exit_code=0)
    if args.mode in ("scaling", "all"):
        report["scaling"] = verify_native_scaling(args.run, models_dir)
    if args.mode in ("real", "all"):
        report["real"] = verify_real_workflow(args.run, models_dir, args.rs_root, manifest_root=args.manifest_root)
    args.run.mkdir(parents=True, exist_ok=True)
    (args.run / "p13_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
