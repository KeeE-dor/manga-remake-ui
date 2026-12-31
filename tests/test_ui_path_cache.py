"""Unit and UI integration tests for persistent folder and file dialog path caching."""
from __future__ import annotations

import json
import os
from pathlib import Path
from time import monotonic

import pytest
from PIL import Image
from PyQt6.QtCore import QEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from manga_remake.domain.types import CropRegion, PageLayers, PageRef
from manga_remake.editor import Document
from manga_remake.storage.files import digest
from manga_remake.ui.model import PathCache, existing_dir
from manga_remake.ui.window import Window
from tools.reference.perf_ui import make_pair


def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = monotonic() + timeout
    while not predicate():
        assert monotonic() < deadline
        QTest.qWait(5)


@pytest.fixture(scope="session")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _close_window(win: Window, app: QApplication) -> None:
    for task, _, _ in list(win.saves.pending.values()):
        task.result(timeout=5)
    win.saves.poll(win.say)
    if win.tasks.current:
        win.tasks.cancel()
        _wait_for(lambda: not win.tasks.current)
    win.close()
    for pool in (win.tasks.pool, win.model.pool, win.files.pool, win.saves.pool):
        pool.shutdown(wait=True)
    win.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_existing_dir_walks_up_deleted_leaves(tmp_path: Path):
    parent = tmp_path / "Vol01"
    leaf = parent / "deleted" / "nested"
    parent.mkdir()
    assert existing_dir(str(parent)) == str(parent)
    assert existing_dir(str(leaf)) == str(parent)
    assert existing_dir("") == ""
    assert existing_dir("   ") == ""
    assert existing_dir(None) == ""

    file_target = parent / "page.png"
    file_target.write_bytes(b"png")
    assert existing_dir(str(file_target)) == str(parent)


def test_path_cache_corrupt_json_and_atomic_persistence(tmp_path: Path, capsys):
    cache_path = tmp_path / "config" / "last_paths.json"
    cache_path.parent.mkdir(parents=True)

    cache_path.write_text("{corrupt json", encoding="utf-8")
    capsys.readouterr()
    c1 = PathCache(cache_path)
    assert c1.data == {}
    assert "path_cache_corrupt" in capsys.readouterr().err

    cache_path.write_text('["not", "a", "dict"]', encoding="utf-8")
    c2 = PathCache(cache_path)
    assert c2.data == {}
    assert "path_cache_corrupt" in capsys.readouterr().err

    raw_dir = tmp_path / "Vol01" / "raw"
    raw_dir.mkdir(parents=True)
    c2.remember_folder("raw_dir", str(raw_dir))
    assert not list(cache_path.parent.glob("*.tmp"))

    mrp_dir = tmp_path / "exports"
    mrp_dir.mkdir()
    c2.remember_file("last_mrp_dir", str(mrp_dir / "001.mrp"))

    reloaded = PathCache(cache_path)
    assert reloaded.get("raw_dir") == str(raw_dir)
    assert reloaded.get("last_dir") == str(raw_dir.parent)
    assert reloaded.get("last_mrp_dir") == str(mrp_dir)

    # Empty strings are ignored and unchanged remember_folders does not rewrite.
    reloaded.remember_folder("raw_dir", "   ")
    reloaded.remember_file("last_mrp_dir", "")
    mtime_before = cache_path.stat().st_mtime_ns
    reloaded.remember_folders({"raw_dir": str(raw_dir), "candidate_dir": ""})
    assert cache_path.stat().st_mtime_ns == mtime_before


def test_path_cache_priority_chains(tmp_path: Path):
    cache_path = tmp_path / "config" / "last_paths.json"
    vol1 = tmp_path / "Vol01"
    vol2 = tmp_path / "Vol02"
    cur = vol1 / "cur_raw"
    cached = vol1 / "cached_raw"
    sib = vol2 / "trans"
    last = tmp_path / "fallback_last"
    for d in (cur, cached, sib, last):
        d.mkdir(parents=True)

    cache = PathCache(cache_path)
    cache.data = {"raw_dir": str(cached), "last_dir": str(last)}

    # 1. current -> 2. cached slot -> 3. sibling parent -> 4. last_dir -> 5. ""
    assert cache.folder_start_dir("raw_dir", str(cur), (str(sib),)) == str(cur)
    assert cache.folder_start_dir("raw_dir", "", (str(sib),)) == str(cached)
    assert cache.folder_start_dir("candidate_dir", "", (str(sib),)) == str(vol2)
    assert cache.folder_start_dir("candidate_dir", "", ("",)) == str(last)
    cache.data.clear()
    assert cache.folder_start_dir("candidate_dir") == ""

    # mrp_start_dir: last_mrp_dir -> output_root/remake/remake_projects -> output_root -> last_dir
    out_root = tmp_path / "out"
    projects_dir = out_root / "remake" / "remake_projects"
    mrp_dir = tmp_path / "custom_mrp"
    projects_dir.mkdir(parents=True)
    mrp_dir.mkdir()

    cache.data = {"last_mrp_dir": str(mrp_dir), "last_dir": str(last)}
    assert cache.mrp_start_dir(str(out_root)) == str(mrp_dir)
    cache.data.pop("last_mrp_dir")
    assert cache.mrp_start_dir(str(out_root)) == str(projects_dir)
    projects_dir.rmdir()
    assert cache.mrp_start_dir(str(out_root)) == str(out_root)
    assert cache.mrp_start_dir("") == str(last)

    # file_start_dir & dialog_file_target
    files_dir = tmp_path / "json_files"
    files_dir.mkdir()
    cache.data = {"last_file_dir": str(files_dir), "last_dir": str(last)}
    assert cache.file_start_dir(str(out_root)) == str(files_dir)
    cache.data.pop("last_file_dir")
    assert cache.file_start_dir(str(out_root)) == str(out_root)
    assert cache.file_start_dir("") == str(last)
    assert PathCache.dialog_file_target(str(files_dir), "a.json") == str(files_dir / "a.json")
    assert PathCache.dialog_file_target("", "a.json") == "a.json"


def test_window_pick_folders_restores_without_saving_settings(tmp_path: Path, app: QApplication, monkeypatch):
    cfg_path = tmp_path / "config" / "settings.json"
    vol = tmp_path / "Vol01"
    raw = vol / "raw"
    top = vol / "top"
    out = vol / "out"
    for d in (raw, top, out):
        d.mkdir(parents=True)

    win = Window(cfg_path, tmp_path)
    win.show()
    try:
        seen_starts: list[str] = []
        chosen = iter([str(raw), str(top), str(out)])

        def fake_dir(_parent, _caption, start_dir="", *_rest):
            seen_starts.append(start_dir)
            return next(chosen)

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", fake_dir)

        win.pick_folder_index(0)
        # Sibling smart fallback: after picking Vol01/raw for 选底图, 选汉化 opens at Vol01.
        win.pick_folder_index(1)
        win.pick_folder_index(2)

        assert seen_starts == ["", str(vol), str(vol)]
        assert not cfg_path.exists()
        assert (tmp_path / "config" / "last_paths.json").is_file()
    finally:
        _close_window(win, app)

    reopened = Window(cfg_path, tmp_path)
    reopened.show()
    try:
        assert not cfg_path.exists()
        assert [f.text() for f in reopened.paths] == [str(raw), str(top), str(out)]
    finally:
        _close_window(reopened, app)

    # Delete cached raw folder before restart: startup ignores dead dir, picker starts at ancestor Vol01.
    raw.rmdir()
    reopened2 = Window(cfg_path, tmp_path)
    reopened2.show()
    try:
        assert reopened2.paths[0].text() == ""
        assert reopened2.paths[1].text() == str(top)
        assert reopened2.paths[2].text() == str(out)
        captured: list[str] = []
        monkeypatch.setattr(
            QFileDialog,
            "getExistingDirectory",
            lambda _p, _c, start_dir="", *_r: captured.append(start_dir) or "",
        )
        reopened2.pick_folder_index(0)
        assert captured == [str(vol)]
    finally:
        _close_window(reopened2, app)


def test_window_drag_drop_persists_and_restores(tmp_path: Path, app: QApplication):
    cfg_path = tmp_path / "config" / "settings.json"
    dropped_dir = tmp_path / "dropped_raw"
    dropped_dir.mkdir()

    win = Window(cfg_path, tmp_path)
    win.show()
    try:
        win.sidebar.folder_cards[0].folderDropped.emit(str(dropped_dir))
        _wait_for(lambda: win.paths[0].text() == str(dropped_dir) and not win.files.pending)
        assert not cfg_path.exists()
        cached = json.loads((tmp_path / "config" / "last_paths.json").read_text(encoding="utf-8"))
        assert cached["raw_dir"] == str(dropped_dir)
    finally:
        _close_window(win, app)

    reopened = Window(cfg_path, tmp_path)
    reopened.show()
    try:
        assert reopened.paths[0].text() == str(dropped_dir)
        assert not cfg_path.exists()
    finally:
        _close_window(reopened, app)


def test_window_file_dialogs_cache_across_restarts(tmp_path: Path, app: QApplication, monkeypatch):
    cfg_path = tmp_path / "config" / "settings.json"
    out_dir = tmp_path / "out"
    mrp_dir = tmp_path / "saved_mrps"
    json_dir = tmp_path / "saved_jsons"
    preset_dir = tmp_path / "saved_presets"
    for d in (out_dir, mrp_dir, json_dir, preset_dir):
        d.mkdir(parents=True)

    # Create a tiny valid MRP via a window doc or fake reopen target.
    sample_mrp = mrp_dir / "page01.mrp"
    sample_mrp.write_bytes(b"")
    settings_json = json_dir / "copy.json"
    settings_json.write_text('{"jpeg_quality": 85}', encoding="utf-8")

    win = Window(cfg_path, tmp_path)
    win.show()
    try:
        win.paths[2].setText(str(out_dir))
        pairs = [make_pair(0)]
        win.matched((pairs, [p.top for p in pairs]))

        # 1. save_plan remembers last_file_dir
        plan_target = json_dir / "match_state.json"
        seen_plan: list[str] = []
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda _p, _c, target="", *_r: seen_plan.append(target) or (str(plan_target), ""),
        )
        win.save_plan()
        _wait_for(lambda: not win.tasks.current)
        assert seen_plan == [str(out_dir / "match_state.json")]

        # 2. import_file starts at remembered last_file_dir (json_dir)
        seen_import: list[str] = []
        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            lambda _p, _c, start="", *_r: seen_import.append(start) or (str(settings_json), ""),
        )
        win.import_file()
        _wait_for(lambda: not win.tasks.current)
        assert seen_import == [str(json_dir)]
        assert not cfg_path.exists()

        # 3. _on_pipeline_preset_export & _on_pipeline_preset_import use & update last_file_dir
        exported_preset = preset_dir / "pipeline_preset.json"
        seen_preset_exp: list[str] = []
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda _p, _c, target="", *_r: seen_preset_exp.append(target) or (str(exported_preset), ""),
        )
        win._on_pipeline_preset_export()
        _wait_for(lambda: not win.tasks.current)
        assert seen_preset_exp == [str(json_dir / "pipeline_preset.json")]

        seen_preset_imp: list[str] = []
        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            lambda _p, _c, start="", *_r: seen_preset_imp.append(start) or (str(exported_preset), ""),
        )
        win._on_pipeline_preset_import()
        _wait_for(lambda: not win.tasks.current)
        assert seen_preset_imp == [str(preset_dir)]

        # 4. _save_as_checked uses mrp_start_dir and remembers last_mrp_dir
        win.paths[2].setText(str(out_dir))
        raw_img = tmp_path / "raw_001.png"
        Image.new("RGB", (32, 32), "white").save(raw_img)
        import numpy as np

        raw_ref = PageRef(
            "raw",
            "raw_001.png",
            "raw_001",
            digest(raw_img),
            CropRegion.FULL,
            raw_img,
        )
        arr = np.full((32, 32, 3), 255, dtype=np.uint8)
        mask = np.full((32, 32), 255, dtype=np.uint8)
        doc = Document(PageLayers(arr, arr, mask, None, arr), raw_ref)
        win.canvas.attach(doc)

        save_as_target = mrp_dir / "page_save_as.mrp"
        seen_save_as: list[str] = []
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda _p, _c, target="", *_r: seen_save_as.append(target) or (str(save_as_target), ""),
        )
        assert win._save_as_checked() is True
        _wait_for(lambda: not win.saves.pending and save_as_target.is_file())
        assert seen_save_as == [str(out_dir / f"{raw_ref.display_name}.mrp")]

        # 5. open_file starts at remembered last_mrp_dir and remembers newly chosen MRP folder
        alt_mrp_dir = tmp_path / "alt_mrps"
        alt_mrp_dir.mkdir()
        alt_mrp = alt_mrp_dir / "opened.mrp"
        alt_mrp.write_bytes(save_as_target.read_bytes())

        seen_open: list[str] = []
        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            lambda _p, _c, start="", *_r: seen_open.append(start) or (str(alt_mrp), ""),
        )
        win.open_file()
        _wait_for(lambda: not win.tasks.current)
        assert seen_open == [str(mrp_dir)]
    finally:
        _close_window(win, app)

    # Reopen and verify last_mrp_dir and last_file_dir survive across restarts.
    reopened = Window(cfg_path, tmp_path)
    reopened.show()
    try:
        assert reopened.path_cache.mrp_start_dir("") == str(alt_mrp_dir)
        assert reopened.path_cache.file_start_dir("") == str(preset_dir)
    finally:
        _close_window(reopened, app)


def test_window_save_syncs_last_paths_json(tmp_path: Path, app: QApplication):
    cfg_path = tmp_path / "config" / "settings.json"
    raw = tmp_path / "BookA" / "raw"
    top = tmp_path / "BookA" / "top"
    out = tmp_path / "BookA" / "out"
    for d in (raw, top, out):
        d.mkdir(parents=True)

    win = Window(cfg_path, tmp_path)
    win.show()
    try:
        for field, folder in zip(win.paths, (raw, top, out)):
            field.setText(str(folder))
        win.save()
        _wait_for(lambda: not win.tasks.current)
        cached = json.loads((tmp_path / "config" / "last_paths.json").read_text(encoding="utf-8"))
        assert cached["raw_dir"] == str(raw)
        assert cached["candidate_dir"] == str(top)
        assert cached["output_root"] == str(out)
    finally:
        _close_window(win, app)


def test_resolve_failed_save_uses_and_updates_mrp_cache(tmp_path: Path, app: QApplication, monkeypatch):
    from types import SimpleNamespace

    cfg_path = tmp_path / "config" / "settings.json"
    prev_mrp_dir = tmp_path / "prev_mrps"
    new_mrp_dir = tmp_path / "redirect_mrps"
    for d in (prev_mrp_dir, new_mrp_dir):
        d.mkdir(parents=True)

    win = Window(cfg_path, tmp_path)
    win.show()
    try:
        win.path_cache.remember_file("last_mrp_dir", str(prev_mrp_dir / "old.mrp"))
        key = ("doc1", 1, None)
        win.saves.failed[key] = SimpleNamespace(
            raw=SimpleNamespace(display_name="p003"),
            journaled=False,
            recovery=tmp_path / "rec.mrp",
        )
        redirected: list[tuple[object, Path]] = []
        monkeypatch.setattr(win.saves, "redirect", lambda k, p: redirected.append((k, p)))
        monkeypatch.setattr(QMessageBox, "exec", lambda _self: 0)
        monkeypatch.setattr(
            QMessageBox,
            "clickedButton",
            lambda self: next(b for b in self.buttons() if "另存为" in b.text() or "Save as" in b.text()),
        )

        seen_targets: list[str] = []
        dest = new_mrp_dir / "p003_fixed.mrp"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda _p, _c, target="", *_r: seen_targets.append(target) or (str(dest), ""),
        )
        win.resolve_failed_save()
        assert seen_targets == [str(prev_mrp_dir / "p003.mrp")]
        assert redirected == [(key, dest)]
        assert win.path_cache.get("last_mrp_dir") == str(new_mrp_dir)
        assert not cfg_path.exists()
    finally:
        win.saves.failed.clear()
        _close_window(win, app)
