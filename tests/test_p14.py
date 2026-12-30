"""Regression cases for actual canvas, preset isolation and the trusted plugin boundary."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from manga_remake.__main__ import run
from manga_remake.domain.config import ConfigV2
from manga_remake.domain.errors import EngineError
from manga_remake.pipeline.manager import apply_reorder
from manga_remake.pipeline.plan import BUILTINS, apply_preset, compile_plan, export_preset, verify_extensions
from manga_remake.pipeline.plugins import bind, enable, scan
from manga_remake.storage.files import config_dict, json_bytes, project_bytes
from manga_remake.ui.window import Window
from tools.reference.p14_checks import compare, verify
from test_p13_pipeline_manager import app, window, _fake_outcome, _paint_dirty_doc, _wait, _close_window

SAMPLES = Path(__file__).resolve().parents[1] / "examples/plugins"


@pytest.fixture(autouse=True)
def registry():
    with patch.dict(BUILTINS._items):
        yield


def test_canvas_ab_uses_edited_snapshot(window):
    doc, original = _paint_dirty_doc(window)
    calls = []
    def render(pair, token, inputs):
        calls.append(pair)
        return _fake_outcome(pair)
    window.tasks.work.render_inputs = render
    panel = window.pipeline_panel
    panel.ab_combo_a.setCurrentIndex(0)
    panel._on_run_ab()
    _wait(window)
    assert len(calls) == 1
    np.testing.assert_array_equal(panel._ab_tab._outcome_a.layers.mask, original)
    np.testing.assert_array_equal(panel._ab_tab._outcome_a.layers.flattened, doc.composite)
    assert doc.dirty


def test_failure_and_config_change_clear_old_diagnostics(window):
    pid = window.pairs.rows[window.current()].raw.page_id
    window.tasks.work.render = lambda pair, token: _fake_outcome(pair, mask_val=255)
    window.pipeline_dry_run()
    _wait(window)
    assert window._page_diagnostics[pid].reason_code == "non_empty"
    def fail(*args):
        raise RuntimeError("inference failed")
    window.tasks.work.render = fail
    window.pipeline_dry_run()
    _wait(window, allow_error=True)
    assert window._page_diagnostics[pid].reason_code == "inference_failure"
    window.pipeline_panel._toggle_filter()
    assert pid not in window._page_diagnostics
    assert window.values()[0].operations[0][0] == "enhance.filter"
    assert window.pipeline_panel.try_move_stage("enhance.filter", 4)
    assert window.values()[0].stage_order == ("enhance.filter", "enhance.sharpen")
    window.pipeline_panel._toggle_filter()
    assert not window.values()[0].stage_order


def test_default_snapshot_clears_overrides_and_order():
    base = ConfigV2()
    cfg = bind(base, enable([SAMPLES/"rectangle"]))
    cfg = replace(cfg, operations=cfg.operations + (("enhance.filter", "builtin.contrast", "1"),))
    cfg = apply_reorder(cfg, "enhance.filter", 4)
    loaded = apply_preset(cfg, export_preset(base, include_params=True))
    assert not loaded.operations and not loaded.stage_order
    assert compile_plan(loaded).digest == compile_plan(base).digest
    assert apply_preset(cfg, export_preset(base)).operations == cfg.operations


def test_samples():
    assert verify(SAMPLES)["rect_pixels"] == 63


def test_scan_and_config_never_execute_code(tmp_path):
    dest = Path(shutil.copytree(SAMPLES/"stats", tmp_path/"plugin"))
    marker = tmp_path/"ran"
    (dest/"plugin.py").write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf8")
    assert scan(tmp_path)[0]["id"] == "local.stats"
    ext = enable([dest])[0]
    cfg = bind(ConfigV2(), [ext])
    compile_plan(apply_preset(ConfigV2(), export_preset(cfg, include_params=True)))
    assert not marker.exists()
    with pytest.raises(ValueError, match="Duplicate"):
        enable([dest])
    (dest/"plugin.py").write_text("raise SystemExit(2)", encoding="utf8")
    with pytest.raises(ValueError, match="changed"):
        verify_extensions(cfg)
    verify_extensions(ConfigV2())
    BUILTINS._items.pop((ext.slot, ext.name))
    updated = enable([dest])[0]
    assert ext.version != updated.version
    with pytest.raises(ValueError, match="local.stats"):
        compile_plan(cfg)
    with pytest.raises(EngineError, match="SystemExit"):
        compare(bind(ConfigV2(), [updated]))
    assert not marker.exists()


@pytest.mark.parametrize("key,bad", [("entry", "../bad.py:run"), ("api", 2), ("ports", []), ("slot", "match.scan")])
def test_invalid_plugin_manifest(tmp_path, key, bad):
    folder = Path(shutil.copytree(SAMPLES/"stats", tmp_path/"test"))
    manifest = folder/"plugin.json"
    data = json.loads(manifest.read_text())
    data[key] = bad
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        enable([folder])


def test_plugin_page_failure_is_retryable(tmp_path):
    folder = Path(shutil.copytree(SAMPLES/"rectangle", tmp_path/"test"))
    (folder/"plugin.py").write_text("""counter = 0
def run(mask, params):
    global counter
    counter += 1
    if counter == 71:
        raise RuntimeError("test")
    return mask
""")
    cfg = bind(ConfigV2(), enable([folder]))
    failed = []
    for i in range(1, 143):
        try:
            compare(cfg)
        except EngineError:
            failed.append(i)
    assert failed == [71]
    assert compare(cfg)[0].mask.sum() == 0


def test_unavailable_plugin_preserves_project(window, tmp_path, app):
    doc, _ = _paint_dirty_doc(window)
    mrp, out = tmp_path/"saved.mrp", tmp_path/"result.png"
    mrp.write_bytes(project_bytes(doc.freeze(), doc.raw, doc.top))
    cfg = bind(ConfigV2(), enable([SAMPLES/"rectangle"]))
    path = tmp_path/"missing.json"
    path.write_bytes(json_bytes(config_dict(cfg)))
    BUILTINS._items.pop(("mask.modify", "local.rectangle"))
    win = Window(path, tmp_path)
    try:
        assert win._missing_plugin
        win.reopen(mrp)
        _wait(win)
        assert win.canvas.doc is not None
        win.canvas.doc.paint((3, 3), (10, 10), 2, 255)
        win.canvas.doc.finish()
        assert win.canvas.doc.dirty
        assert run(SimpleNamespace(cmd="export-project", path=mrp, out=out))["ok"]
        np.testing.assert_array_equal(np.asarray(Image.open(out)), doc.composite)
        assert "local.rectangle" in path.read_text()
    finally:
        _close_window(win, app)
