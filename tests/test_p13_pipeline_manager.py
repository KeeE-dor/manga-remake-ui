"""Comprehensive deterministic offscreen tests for P13.1-P13.5 Pipeline Manager."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
from PyQt6.QtCore import QEvent, QPoint, QRect, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox

from manga_remake.__main__ import parser as cli_parser, run as cli_run
from manga_remake.domain.config import (
    AlgorithmId as Id,
    ConfigV2,
    MaskCoverageMode,
    MaskExpandLevel,
    TopSharpenLevel,
)
from manga_remake.domain.errors import EngineError, ErrorCode, PipelineStage
from manga_remake.domain.types import (
    AlignResult,
    CropRegion,
    PageBusinessStatus,
    PageLayers,
    PageOutcome,
    PageRef,
    PairDecision,
    StageReport,
    VersionGuard,
)
from manga_remake.engines.align import AlignmentEngine
from manga_remake.engines.mask import DetectionStage, MaskEngine
from manga_remake.pipeline import (
    BoundedMemoryCache,
    PipelineGraph,
    SerialPipelineRunner,
    StageContext,
    StageSpec,
)
from manga_remake.pipeline.manager import (
    PIPELINE_GROUPS,
    PresetStore,
    analyze_reorder,
    describe_dependencies,
    diagnose_page_outcome,
    inspect_pipeline,
    legal_reorder_positions,
    plan_recompute_cost,
)
from manga_remake.pipeline.plan import (
    BUILTINS,
    Module,
    TEMPLATE,
    _compile,
    apply_preset,
    compile_plan,
    rebind_serial_chain,
)
from manga_remake.storage.files import digest, open_project
from manga_remake.ui.window import Window
from tools.reference.cli_checks import fixture
from tools.reference.synthetic_gen import build_synthetic_scenarios


@pytest.fixture(scope="session")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _wait(win: Window, timeout: float = 8.0, *, allow_error: bool = False) -> None:
    deadline = monotonic() + timeout
    while win.tasks.current or "presets" in win.files.pending:
        assert monotonic() < deadline, win.message
        QTest.qWait(15)
    if not allow_error:
        assert not win.last, f"Unexpected task error: {win.last}"


def _settle_saves(win: Window) -> None:
    for task, _, _ in list(win.saves.pending.values()):
        task.result(timeout=5)
    win.saves.poll(win.say)


def _close_window(win: Window, app: QApplication) -> None:
    _settle_saves(win)
    if win.canvas.doc and win.canvas.doc.dirty:
        win.stash()
        _settle_saves(win)
    if win.tasks.current:
        win.tasks.cancel()
        _wait(win, allow_error=True)
    win.close()
    win.saves.pool.shutdown(wait=True)
    win.tasks.pool.shutdown(wait=True)
    win.model.pool.shutdown(wait=True)
    win.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _create_window(tmp_path: Path, app: QApplication, *, raw_top: tuple[Path, Path] | None = None) -> Window:
    if raw_top is None:
        raw, top = fixture(tmp_path)
        for folder in (raw, top):
            Image.new("RGB", (96, 128), (220, 220, 220)).save(folder / "002.png")
    else:
        raw, top = raw_top
    win = Window(tmp_path / "config" / "settings.json", tmp_path)
    for field, path in zip(win.paths, (raw, top, tmp_path / "out")):
        field.setText(str(path))
    win.show()
    win.match()
    _wait(win)
    win.table.selectRow(0)
    return win


@pytest.fixture
def window(tmp_path: Path, app: QApplication):
    win = _create_window(tmp_path, app)
    yield win
    _close_window(win, app)


def _fake_outcome(pair, *, mask_val: int = 0, elapsed_ms: float = 15.0, alg: str = "koharu_highres+hybrid"):
    base = np.asarray(Image.open(pair.raw.path))
    mask = np.full(base.shape[:2], mask_val, dtype=np.uint8)
    layers = PageLayers(base, 255 - base, mask, None, base.copy())
    reports = (
        StageReport(pair.raw.page_id, PipelineStage.ALIGN, Id.ALIGN_DIRECT_RESIZE, "direct_resize", "cuda:0", elapsed_ms,
                    details={"raw_objs": 2, "prior_used": True, "prior_px": 100, "valid_px": mask.size, "in_bounds_pct": 100.0}),
        StageReport(pair.raw.page_id, PipelineStage.SEGMENT, "mask.detect_top", "detect_top", "cuda:0", elapsed_ms / 2,
                    details={"top_objs": 2}),
        StageReport(pair.raw.page_id, PipelineStage.SEGMENT, Id.MASK_HYBRID_TEXT_BUBBLE, alg, "cpu", elapsed_ms / 3,
                    details={"mask_px": int(np.count_nonzero(mask)), "oob_px": 0, "rooms": 1, "raw_objs": 2,
                             "top_objs": 2, "prior_used": True, "prior_px": 100, "prior_in_valid_px": 100,
                             "objs_in_valid": 2, "valid_px": mask.size, "in_bounds_pct": 100.0}),
        StageReport(pair.raw.page_id, PipelineStage.BLEND, Id.BLEND_SOFT_ALPHA, Id.BLEND_SOFT_ALPHA, "cpu", 2.0),
    )
    return PageOutcome(pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard("t", 1, 0), reports, layers)


def _paint_dirty_doc(win: Window) -> tuple[object, np.ndarray]:
    win.tasks.work.render = lambda pair, _tok: _fake_outcome(pair, mask_val=0)
    win.preview()
    _wait(win)
    doc = win.canvas.doc
    assert doc is not None
    doc.paint((12, 12), (48, 12), 6, 255)
    doc.finish()
    assert doc.dirty
    return doc, doc.mask.copy()


def _mock_msgbox_choice(monkeypatch, *, match_text: str | None = None, standard: QMessageBox.StandardButton | None = None):
    def fake_exec(box: QMessageBox):
        chosen = None
        if standard is not None:
            chosen = box.button(standard)
        if chosen is None and match_text:
            chosen = next((b for b in box.buttons() if match_text in b.text()), None)
        box._test_chosen = chosen
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: getattr(box, "_test_chosen", None))


def _make_serial_nodes():
    def _stage(sid, inp, out, fn, *, group="", serial=None, ptypes=(), coord="base_aligned", optional=False):
        pass_map = ((out, inp),) if optional else ()
        spec = StageSpec(
            sid, "1", PipelineStage.ENHANCE, (inp,), (out,),
            optional=optional, has_passthrough=optional, passthrough=pass_map,
            port_types=ptypes, coord_space=coord, reorder_group=group, serial_port=serial,
        )
        return SimpleNamespace(spec=spec, run=lambda data, ctx, _fn=fn, _i=inp, _o=out: {_o: _fn(data[_i])})

    src = _stage("src.input", "base_rgb", "s0", lambda x: x.copy())
    f_add = _stage(
        "enhance.filter_add", "s0", "s1", lambda x: np.clip(x.astype(np.int16) + 10, 0, 255).astype(np.uint8),
        group="enhance.top_rgb", serial=("s0", "s1"),
        ptypes=(("s0", "rgb8.base"), ("s1", "rgb8.base")), optional=True,
    )
    f_mul = _stage(
        "enhance.filter_mul", "s1", "s2", lambda x: np.clip(x.astype(np.int16) * 2, 0, 255).astype(np.uint8),
        group="enhance.top_rgb", serial=("s1", "s2"),
        ptypes=(("s1", "rgb8.base"), ("s2", "rgb8.base")), optional=True,
    )
    sink = _stage(
        "finish.blend", "s2", "layers",
        lambda img: PageLayers(img, img, np.zeros(img.shape[:2], np.uint8), None, img),
    )
    return [src, f_add, f_mul, sink]


# ---------------------------------------------------------------------------
# P13.1: Grouped Manager & Dynamic Registry
# ---------------------------------------------------------------------------


def test_p13_1_grouped_manager_toggle_and_required_locks(window: Window):
    panel = window.pipeline_panel
    window.stack.setCurrentIndex(3)
    QTest.qWait(20)

    summaries = inspect_pipeline(window.values()[0])
    expected_groups = [g[0] for g in PIPELINE_GROUPS]
    seen_groups = list(dict.fromkeys(s.group for s in summaries))
    assert seen_groups == expected_groups

    by_slot = {s.slot: s for s in summaries}
    required_slots = ("align.geometry", "mask.coverage", "enhance.clean_oob", "blend.soft_alpha")
    for slot in required_slots:
        assert by_slot[slot].required_locked and by_slot[slot].lock_reason

    # Optional enhance.sharpen OFF -> ON -> OFF syncs ConfigV2, Controls, and cache_status.
    assert panel.try_toggle_stage("enhance.sharpen", True)
    assert window.values()[0].align.top_sharpen == TopSharpenLevel.MEDIUM
    assert window.controls.fields["align", "top_sharpen"].currentData() == int(TopSharpenLevel.MEDIUM)
    on_summary = next(s for s in inspect_pipeline(window.values()[0]) if s.slot == "enhance.sharpen")
    assert on_summary.enabled and on_summary.cache_status != "bypass"

    assert panel.try_toggle_stage("enhance.sharpen", False)
    assert window.values()[0].align.top_sharpen == TopSharpenLevel.OFF
    assert window.controls.fields["align", "top_sharpen"].currentData() == int(TopSharpenLevel.OFF)
    off_summary = next(s for s in inspect_pipeline(window.values()[0]) if s.slot == "enhance.sharpen")
    assert not off_summary.enabled and off_summary.cache_status == "bypass"

    # Required stages cannot be disabled; conflict banner appears and ConfigV2 stays unchanged.
    cfg_before = window.values()[0]
    for slot in required_slots:
        panel.clear_conflict()
        assert panel.try_toggle_stage(slot, False) is False
        assert panel.conflict_banner.isVisible()
        assert panel.conflict_label.text()
        assert window.values()[0] == cfg_before


def test_p13_1_dynamic_registry_stage_and_subop_discovery(window: Window):
    class CustomMask(MaskEngine):
        pass

    panel = window.pipeline_panel
    window.stack.setCurrentIndex(3)
    try:
        with patch.dict(BUILTINS._items):
            BUILTINS.register(Module("mask.coverage", "custom.mask_demo", lambda m, l, c: CustomMask(), "2"))
            BUILTINS.register(Module("mask.prune", "custom.prune_demo", lambda *a, **kw: None, "1"))
            window.sync_pipeline_panel()

            mask_row = panel.stage_list.row_widget("mask.coverage")
            assert mask_row is not None
            impl_items = [mask_row.impl_combo.itemData(i) for i in range(mask_row.impl_combo.count())]
            assert "custom.mask_demo" in impl_items

            mask_row.impl_combo.setCurrentIndex(mask_row.impl_combo.findData("custom.mask_demo"))
            cfg = window.values()[0]
            assert cfg.mask.coverage_impl == "custom.mask_demo" and cfg.mask.coverage_version == "2"
            graph = compile_plan(cfg).build(None, SimpleNamespace(requested_device="cpu"), cfg)
            assert isinstance(graph.stages["mask.coverage"], CustomMask)

            # Select mask.coverage so DependencyTab lists mask.prune with custom.prune_demo automatically.
            panel._on_stage_selected("mask.coverage")
            prune_combo = next(
                (c for c in panel._dep_tab._subop_combos if c.findData("custom.prune_demo") >= 0),
                None,
            )
            assert prune_combo is not None
            prune_combo.setCurrentIndex(prune_combo.findData("custom.prune_demo"))
            assert ("mask.prune", "custom.prune_demo", "1") in window.values()[0].operations
    finally:
        _compile.cache_clear()


# ---------------------------------------------------------------------------
# P13.2: Dependencies & True Serial Filter Rebinding
# ---------------------------------------------------------------------------


def test_p13_2_dependencies_and_passthrough_bypass(window: Window):
    panel = window.pipeline_panel
    window.stack.setCurrentIndex(3)

    cfg_off = replace(window.values()[0], align=replace(window.values()[0].align, top_sharpen=TopSharpenLevel.OFF))
    dep_clean = describe_dependencies(cfg_off, "enhance.clean_oob", pairs=window.pairs.rows, edited_count=1)
    sharp_src = next(s for s in dep_clean.input_sources if s.port_name == "sharp_top")
    assert sharp_src.producer == "enhance.sharpen"
    assert sharp_src.effective_bypass_source == "enhance.top:selected_top"
    assert dep_clean.affected_pages_count == 2
    assert "2" in dep_clean.affected_summary_cn and "1" in dep_clean.affected_summary_cn

    dep_sharp = describe_dependencies(cfg_off, "enhance.sharpen", pairs=window.pairs.rows)
    assert any("enhance.clean_oob" in c.consumers for c in dep_sharp.output_consumers)
    assert dep_sharp.downstream_slots == ("enhance.clean_oob", "blend.soft_alpha", "export")

    # Verify _DependencyTab renders bypass source, consumers, downstream stages, and impact.
    panel.set_state(cfg_off, pairs=window.pairs.rows, edited_count=1)
    panel._on_stage_selected("enhance.clean_oob")
    texts = " ".join(lbl.text() for lbl in panel._dep_tab.findChildren(QLabel))
    assert "enhance.top:selected_top" in texts
    assert "blend.soft_alpha" in texts
    assert "export" in texts
    assert "2" in texts

    cfg_on = replace(cfg_off, align=replace(cfg_off.align, top_sharpen=TopSharpenLevel.MEDIUM))
    dep_on = describe_dependencies(cfg_on, "enhance.clean_oob", pairs=window.pairs.rows)
    sharp_src_on = next(s for s in dep_on.input_sources if s.port_name == "sharp_top")
    assert sharp_src_on.effective_bypass_source is None


def test_p13_2_illegal_reorders_rejected_before_execution(window: Window):
    panel = window.pipeline_panel
    window.stack.setCurrentIndex(3)
    cfg_before = window.values()[0]

    # 1. Non-reorderable required stage rejected.
    assert panel.try_move_stage("align.geometry", 2) is False
    assert panel.conflict_banner.isVisible()
    assert window.values()[0] == cfg_before

    # 2. Mismatched coord_space rejected.
    spec_a = StageSpec("f.a", "1", PipelineStage.ENHANCE, ("x",), ("y",), optional=True, has_passthrough=True,
                       passthrough=(("y", "x"),), port_types=(("x", "rgb8.base"), ("y", "rgb8.base")),
                       coord_space="base_aligned", reorder_group="g", serial_port=("x", "y"))
    spec_coord = StageSpec("f.b", "1", PipelineStage.ENHANCE, ("y",), ("z",), optional=True, has_passthrough=True,
                           passthrough=(("z", "y"),), port_types=(("y", "rgb8.base"), ("z", "rgb8.base")),
                           coord_space="raw_native", reorder_group="g", serial_port=("y", "z"))
    dec_coord = analyze_reorder([spec_a, spec_coord], "f.a", 1)
    assert not dec_coord.allowed and "coord" in dec_coord.reason_en.lower()

    # 3. Mismatched port_type rejected.
    spec_pt = StageSpec("f.c", "1", PipelineStage.ENHANCE, ("y",), ("z",), optional=True, has_passthrough=True,
                        passthrough=(("z", "y"),), port_types=(("y", "mask8.base"), ("z", "mask8.base")),
                        coord_space="base_aligned", reorder_group="g", serial_port=("y", "z"))
    dec_pt = analyze_reorder([spec_a, spec_pt], "f.a", 1)
    assert not dec_pt.allowed and "port type" in dec_pt.reason_en.lower()

    # 4. Dependency violation across non-group stage rejected in both analyzer and panel.
    barrier = StageSpec("barrier", "1", PipelineStage.ENHANCE, ("y",), ("y2",), coord_space="base_aligned")
    spec_d = StageSpec("f.d", "1", PipelineStage.ENHANCE, ("y2",), ("z",), optional=True, has_passthrough=True,
                       passthrough=(("z", "y2"),), port_types=(("y2", "rgb8.base"), ("z", "rgb8.base")),
                       coord_space="base_aligned", reorder_group="g", serial_port=("y2", "z"))
    specs_dep = (spec_a, barrier, spec_d)
    dec_dep = analyze_reorder(specs_dep, "f.a", 2)
    assert not dec_dep.allowed and "dependency" in dec_dep.reason_en.lower()

    panel.set_state(cfg_before, page_specs=specs_dep)
    panel.clear_conflict()
    assert panel.try_move_stage("f.a", 2) is False
    assert panel.conflict_banner.isVisible()
    assert [s.stage_id for s in panel._active_specs] == ["f.a", "barrier", "f.d"]
    assert window.values()[0] == cfg_before


def test_p13_2_true_non_commutative_serial_filter_rebinding(window: Window):
    nodes = _make_serial_nodes()
    initial = frozenset({"base_rgb", "top_rgb"})
    order_ab = ("enhance.filter_add", "enhance.filter_mul")
    order_ba = ("enhance.filter_mul", "enhance.filter_add")

    graph_ab = PipelineGraph(rebind_serial_chain(nodes, order_ab, initial_inputs=initial), initial)
    graph_ba = PipelineGraph(rebind_serial_chain(nodes, order_ba, initial_inputs=initial), initial)
    assert [s.stage_id for s in graph_ab.ordered_specs] == [
        "src.input", "enhance.filter_add", "enhance.filter_mul", "finish.blend"
    ]
    assert [s.stage_id for s in graph_ba.ordered_specs] == [
        "src.input", "enhance.filter_mul", "enhance.filter_add", "finish.blend"
    ]

    cache = BoundedMemoryCache(max_entries=32)
    runner = SerialPipelineRunner(ConfigV2(), cache=cache)
    raw = PageRef("raw", "001.png", "001", "fp_r", CropRegion.FULL)
    top = PageRef("top", "001.png", "001", "fp_t", CropRegion.FULL)
    dec = PairDecision.auto(raw.page_id, top.page_id, 0.99)
    img = np.full((8, 8, 3), 20, dtype=np.uint8)
    inputs = {"base_rgb": img, "top_rgb": img}

    out_ab = runner.run_page(graph_ab, raw, dec, inputs, VersionGuard("ab", 1, 0), matched_ref=top)
    out_ba = runner.run_page(graph_ba, raw, dec, inputs, VersionGuard("ba", 1, 0), matched_ref=top)
    # (20 + 10) * 2 = 60 vs 20 * 2 + 10 = 50; upstream src hits cache while reordered chain recomputes.
    assert int(out_ab.layers.flattened[0, 0, 0]) == 60
    assert int(out_ba.layers.flattened[0, 0, 0]) == 50
    assert out_ba.reports[0].cache_hit is True
    assert all(not r.cache_hit for r in out_ba.reports[1:])

    # Re-running AB returns cached 60 without colliding with BA.
    out_ab_cached = runner.run_page(graph_ab, raw, dec, inputs, VersionGuard("ab2", 1, 0), matched_ref=top)
    assert int(out_ab_cached.layers.flattened[0, 0, 0]) == 60
    assert all(r.cache_hit for r in out_ab_cached.reports)

    # Legal positions cover ONLY indices 1 and 2; standalone panel allows move inside group and blocks outside.
    from manga_remake.ui.pipeline_panel import PipelinePanel

    specs = graph_ab.ordered_specs
    assert legal_reorder_positions(specs, "enhance.filter_add") == (1, 2)
    assert legal_reorder_positions(specs, "enhance.filter_mul") == (1, 2)
    assert legal_reorder_positions(specs, "src.input") == ()

    panel = PipelinePanel(window.trx, window.palette)
    panel.show()
    try:
        panel.set_state(ConfigV2(), page_specs=specs)
        emitted: list[tuple[ConfigV2, str]] = []
        panel.configChanged.connect(lambda c, r: emitted.append((c, r)))
        assert panel.try_move_stage("enhance.filter_add", 2) is True
        assert emitted and emitted[-1][0].stage_order == order_ba
        assert [s.stage_id for s in panel._active_specs] == [
            "src.input", "enhance.filter_mul", "enhance.filter_add", "finish.blend"
        ]
        for bad_idx in (0, 3):
            panel.clear_conflict()
            assert panel.try_move_stage("enhance.filter_add", bad_idx) is False
            assert panel.conflict_banner.isVisible()
            assert [s.stage_id for s in panel._active_specs] == [
                "src.input", "enhance.filter_mul", "enhance.filter_add", "finish.blend"
            ]
    finally:
        panel.close()
        panel.deleteLater()


# ---------------------------------------------------------------------------
# P13.3: Presets, Recompute Cost, Dry-Run & A/B Comparison
# ---------------------------------------------------------------------------


def test_p13_3_presets_cli_parity_and_restart_persistence(tmp_path: Path, app: QApplication, monkeypatch):
    win = _create_window(tmp_path, app)
    cfg_path = win.prefs.path
    try:
        win.stack.setCurrentIndex(3)
        panel = win.pipeline_panel
        bubble_entry = win.preset_store.load_preset("builtin:bubble")
        win._on_pipeline_preset_selected(bubble_entry)
        assert win.values()[0].mask.mask_coverage == MaskCoverageMode.PLAIN_BUBBLE

        # Duplicate preset.
        win._on_pipeline_preset_duplicate(bubble_entry, "bubble_dup")
        _wait(win)
        assert (win.preset_store.user_dir / "bubble_dup.json").is_file()
        assert win._active_preset_id == "user:bubble_dup"

        # Modify sharpen to LIGHT and save + persist settings.
        panel._on_sharpen_level_changed("light")
        assert win.values()[0].align.top_sharpen == TopSharpenLevel.LIGHT
        win._on_pipeline_preset_save("p13_custom", True)
        _wait(win)
        assert win._active_preset_id == "user:p13_custom"
        saved_cfg = win.values()[0]
        saved_digest = compile_plan(saved_cfg).digest

        # Export preset and assert CLI parity for validate-preset & show-plan.
        exported_path = tmp_path / "exported_p13.json"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(exported_path), ""))
        win._on_pipeline_preset_export()
        _wait(win)
        assert exported_path.is_file()
        empty_settings = tmp_path / "cli_empty.json"
        val_out = cli_run(cli_parser().parse_args([
            "validate-preset", "--settings", str(empty_settings), "--preset", str(exported_path),
        ]))
        plan_out = cli_run(cli_parser().parse_args([
            "show-plan", "--settings", str(empty_settings), "--preset", str(exported_path),
        ]))
        assert val_out["ok"] and plan_out["ok"]
        assert val_out["digest"] == plan_out["digest"] == saved_digest
        assert val_out["mask"]["mask_coverage"] == int(MaskCoverageMode.PLAIN_BUBBLE)
        assert val_out["alignment"]["top_sharpen"] == int(TopSharpenLevel.LIGHT)

        # Invalid JSON and illegal order presets are rejected with conflict banner & zero state mutation.
        bad_json = tmp_path / "bad_syntax.json"
        bad_json.write_text("{broken json", encoding="utf8")
        illegal_order = tmp_path / "illegal_order.json"
        illegal_order.write_text(json.dumps({
            "schema_version": 1, "template": TEMPLATE, "overrides": [],
            "order": ["align.geometry", "mask.coverage"],
        }), encoding="utf8")
        for bad_file in (bad_json, illegal_order):
            panel.clear_conflict()
            monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, _p=bad_file: (str(_p), ""))
            win._on_pipeline_preset_import()
            _wait(win, allow_error=True)
            assert panel.conflict_banner.isVisible()
            assert win.values()[0] == saved_cfg and win._active_preset_id == "user:p13_custom"

        # Reset defaults, then import valid exported preset.
        win._on_pipeline_reset_default()
        assert win.values()[0].mask.mask_coverage == MaskCoverageMode.TEXT_ONLY
        assert win._active_preset_id == "builtin:compat_default"
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(exported_path), ""))
        win._on_pipeline_preset_import()
        _wait(win)
        assert win.values()[0].mask.mask_coverage == MaskCoverageMode.PLAIN_BUBBLE
        assert win.values()[0].align.top_sharpen == TopSharpenLevel.LIGHT

        # Re-save p13_custom with persist_settings=True and verify imported() & restart persistence.
        win._on_pipeline_preset_save("p13_custom", True)
        _wait(win)
        expected_cfg = win.values()[0]
        from manga_remake.storage.files import settings as load_settings
        win._active_preset_id = None
        win.imported(load_settings(cfg_path))
        assert win._active_preset_id == "user:p13_custom"
    finally:
        _close_window(win, app)

    reopened = Window(cfg_path, tmp_path)
    try:
        reopened.show()
        _wait(reopened)
        assert reopened._active_preset_id == "user:p13_custom"
        restored = reopened.values()[0]
        assert replace(restored, unknown_fields={}, warnings=()) == replace(expected_cfg, unknown_fields={}, warnings=())
        assert compile_plan(restored).digest == compile_plan(expected_cfg).digest
        cur_preset = reopened.pipeline_panel.preset_combo.currentData()
        assert cur_preset is not None and cur_preset.preset_id == "user:p13_custom"
    finally:
        _close_window(reopened, app)


def test_p13_3_recompute_cost_predictions():
    base = ConfigV2()
    text_cfg = apply_preset(base, PresetStore().load_preset("builtin:text").data)
    bubble_cfg = apply_preset(base, PresetStore().load_preset("builtin:bubble").data)

    p_mode = plan_recompute_cost(text_cfg, bubble_cfg)
    assert {"align.geometry", "mask.detect_top"} <= set(p_mode.reused_stages)
    assert "mask.coverage" in p_mode.recompute_stages
    assert not p_mode.export_only and not p_mode.match_affected

    sharp_med = replace(text_cfg, align=replace(text_cfg.align, top_sharpen=TopSharpenLevel.MEDIUM))
    sharp_off = replace(text_cfg, align=replace(text_cfg.align, top_sharpen=TopSharpenLevel.OFF))
    p_sharp = plan_recompute_cost(sharp_med, sharp_off)
    assert {"match.pages", "align.geometry", "mask.detect_top", "mask.coverage"} <= set(p_sharp.reused_stages)
    assert "enhance.sharpen" in p_sharp.bypassed_stages
    assert {"enhance.clean_oob", "blend.soft_alpha", "export"} <= set(p_sharp.recompute_stages)

    png_fast = replace(text_cfg, output=replace(text_cfg.output, png_compress_level=1))
    p_exp = plan_recompute_cost(text_cfg, png_fast)
    assert p_exp.export_only is True
    assert p_exp.recompute_stages == ("export",)
    assert p_exp.plan_digest_before == p_exp.plan_digest_after


def test_p13_3_dry_run_updates_telemetry_without_side_effects(window: Window, capsys):
    doc, stroke_snap = _paint_dirty_doc(window)
    assert not window.prefs.path.exists()

    window.tasks.work.render = lambda pair, _tok: _fake_outcome(pair, mask_val=255, elapsed_ms=33.0)
    window.stack.setCurrentIndex(3)
    capsys.readouterr()
    window.pipeline_dry_run()
    _wait(window)

    stderr_lines = [ln for ln in capsys.readouterr().err.splitlines() if "pipeline_dry_run_complete" in ln]
    assert stderr_lines and '"page_fp":' in stderr_lines[-1] and "001.png" not in stderr_lines[-1]

    assert not window.prefs.path.exists()
    assert window.canvas.doc is doc and doc.dirty
    np.testing.assert_array_equal(doc.mask, stroke_snap)

    panel = window.pipeline_panel
    align_row = panel.stage_list.row_widget("align.geometry")
    assert align_row is not None
    assert "33.0 ms" in align_row.time_label.text()
    assert align_row.device_pill.text() == "cuda:0"
    assert panel._diag_tab.code_label.text() == "non_empty"


def test_p13_3_ab_compare_shared_cache_readonly_overlay_and_adopt(tmp_path: Path, app: QApplication, monkeypatch, capsys):
    # These two stage doubles and their call counters live in this interpreter.
    monkeypatch.setenv("MANGA_UI_WORKER_MODE", "inproc")
    sample = build_synthetic_scenarios()["text_shift"]
    raw_dir, top_dir = tmp_path / "raw", tmp_path / "top"
    raw_dir.mkdir()
    top_dir.mkdir()
    Image.fromarray(sample.base).save(raw_dir / "001.png")
    Image.fromarray(sample.top).save(top_dir / "001.png")
    win = _create_window(tmp_path, app, raw_top=(raw_dir, top_dir))
    try:
        work = win.tasks.work
        work.layout = SimpleNamespace(
            requested_device="cpu", allow_cpu_fallback=True, actual_device="cpu", release_all=lambda: None,
        )
        work.manager = SimpleNamespace(requested_device="cpu", release_all=lambda: None)
        calls = {"align": 0, "detect": 0}

        def fake_align(stage_self, inputs, ctx):
            calls["align"] += 1
            aligned = AlignResult(sample.top.copy(), sample.valid_bounds.copy(), "base_to_top_sampling",
                                  "roma_mock", warped_prior=sample.prior.copy())
            rep = StageReport(None, PipelineStage.ALIGN, ctx.config.align.algorithm_id, "roma_mock", "cpu", 5.0,
                              details={"raw_objs": sum(map(len, sample.raw_objs)), "valid_px": int(sample.valid_bounds.sum()),
                                       "in_bounds_pct": 100.0})
            return {"align_result": aligned, "raw_layout": sample.raw_objs, "ctd_backup": (sample.top, sample.prior),
                    "report": rep, "cacheable": True}

        def fake_detect(stage_self, inputs, ctx):
            calls["detect"] += 1
            rep = StageReport(None, PipelineStage.SEGMENT, "mask.detect_top", "detect_top", "cpu", 4.0,
                              details={"top_objs": sum(map(len, sample.top_objs))})
            return {"translated": sample.top_objs, "detection_failure": None, "report": rep, "cacheable": True}

        monkeypatch.setattr(AlignmentEngine, "run", fake_align)
        monkeypatch.setattr(DetectionStage, "run", fake_detect)

        base_cfg = win.values()[0]
        cfg_a = PresetStore.apply_entry(win.preset_store.load_preset("builtin:text"), base_cfg)
        cfg_b = PresetStore.apply_entry(win.preset_store.load_preset("builtin:bubble"), base_cfg)
        win.apply_pipeline_config(cfg_a, "init_text", preset_id="builtin:text")
        capsys.readouterr()

        win.pipeline_ab_compare(cfg_a, cfg_b, "text", "bubble")
        _wait(win)
        ab_logs = [ln for ln in capsys.readouterr().err.splitlines() if "pipeline_ab_complete" in ln]
        assert ab_logs and '"page_fp":' in ab_logs[-1] and "001.png" not in ab_logs[-1]

        panel = win.pipeline_panel
        comp = panel._ab_tab._comparison
        assert comp is not None
        assert calls == {"align": 1, "detect": 1}
        assert comp.cache_hits_b >= 2
        assert 0 < comp.mask_px_a < comp.mask_px_b
        assert comp.mask_diff_px > 0
        assert comp.first_diff_stage == "mask.coverage"

        # Verify overlay toggle & preview modes are strictly read-only on original layers.
        la, lb = panel._ab_tab._outcome_a.layers, panel._ab_tab._outcome_b.layers
        snaps = [(l.base.copy(), l.top.copy(), l.mask.copy(), l.flattened.copy()) for l in (la, lb)]
        for mode in ("a", "b", "side_by_side", "diff"):
            panel._ab_tab.set_preview_mode(mode)
            panel.ab_overlay_toggle.setChecked(not panel.ab_overlay_toggle.isChecked())
        for layers, (b, t, m, f) in zip((la, lb), snaps):
            np.testing.assert_array_equal(layers.base, b)
            np.testing.assert_array_equal(layers.top, t)
            np.testing.assert_array_equal(layers.mask, m)
            np.testing.assert_array_equal(layers.flattened, f)

        # Adopt B updates active ConfigV2.
        panel.btn_adopt_b.click()
        assert win.values()[0].mask.mask_coverage == MaskCoverageMode.PLAIN_BUBBLE
    finally:
        _close_window(win, app)


# ---------------------------------------------------------------------------
# P13.4: Edit Protection, Running Batch Snapshot Lock & Stale Async Isolation
# ---------------------------------------------------------------------------


def test_p13_4_unsaved_edit_protection_paths_and_non_geom(window: Window, tmp_path: Path, monkeypatch):
    doc, stroke_snap = _paint_dirty_doc(window)
    cfg_orig = window.values()[0]

    # Non-geometry/mask change (png_compress_level) does NOT prompt or discard strokes.
    monkeypatch.setattr(QMessageBox, "exec", lambda *_a: pytest.fail("Should not prompt on export-only change"))
    cfg_png = replace(cfg_orig, output=replace(cfg_orig.output, png_compress_level=2))
    assert window.apply_pipeline_config(cfg_png, "export_only") is True
    assert window.canvas.doc is doc and doc.dirty
    np.testing.assert_array_equal(doc.mask, stroke_snap)

    bubble_entry = window.preset_store.load_preset("builtin:bubble")

    # Cancel on preset switch aborts change, reverts panel, keeps exact strokes.
    _mock_msgbox_choice(monkeypatch, standard=QMessageBox.StandardButton.Cancel)
    window._on_pipeline_preset_selected(bubble_entry)
    assert window.values()[0].mask.mask_coverage == MaskCoverageMode.TEXT_ONLY
    assert window.canvas.doc is doc and doc.dirty
    np.testing.assert_array_equal(doc.mask, stroke_snap)

    # Cancel on editor preview() remake aborts without starting a preview task.
    window.preview("mask.coverage")
    assert window.tasks.current is None and window.canvas.doc is doc
    np.testing.assert_array_equal(doc.mask, stroke_snap)

    # Save MRP as with cancelled file dialog aborts change.
    _mock_msgbox_choice(monkeypatch, match_text="另存工程")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    window._on_pipeline_preset_selected(bubble_entry)
    assert window.values()[0].mask.mask_coverage == MaskCoverageMode.TEXT_ONLY
    assert window.canvas.doc is doc and doc.dirty

    # Save MRP as with valid path writes valid .mrp containing strokes and applies change.
    mrp_dest = tmp_path / "manual_saved.mrp"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(mrp_dest), ""))
    window._on_pipeline_preset_selected(bubble_entry)
    _settle_saves(window)
    assert window.values()[0].mask.mask_coverage == MaskCoverageMode.PLAIN_BUBBLE
    assert mrp_dest.is_file()
    np.testing.assert_array_equal(open_project(mrp_dest)[1].mask, stroke_snap)

    # Keep recovery copy submits recovery .mrp and applies change.
    doc2, stroke_snap2 = _paint_dirty_doc(window)
    text_entry = window.preset_store.load_preset("builtin:text")
    _mock_msgbox_choice(monkeypatch, match_text="保留恢复副本")
    window._on_pipeline_preset_selected(text_entry)
    _settle_saves(window)
    assert window.values()[0].mask.mask_coverage == MaskCoverageMode.TEXT_ONLY
    assert window.saves.last_path is not None and window.saves.last_path.is_file()
    np.testing.assert_array_equal(open_project(window.saves.last_path)[1].mask, stroke_snap2)


def test_p13_4_running_batch_snapshot_lock(window: Window):
    text_entry = window.preset_store.load_preset("builtin:text")
    bubble_entry = window.preset_store.load_preset("builtin:bubble")
    window._on_pipeline_preset_selected(text_entry)
    cfg_a = window.values()[0]

    started, release = Event(), Event()
    observed_cfgs: list[ConfigV2] = []

    def gated_render_inputs(pair, _token, _inputs):
        started.set()
        assert release.wait(5)
        observed_cfgs.append(window.tasks.work.runner.config)
        return _fake_outcome(pair, mask_val=255)

    window.tasks.work.render_inputs = gated_render_inputs
    window.decide = lambda *a: "fail"
    window.export(True)
    deadline = monotonic() + 5.0
    while not started.is_set():
        assert monotonic() < deadline, window.message
        QTest.qWait(15)
    assert window.tasks.current is not None and window.tasks.current[0] == "export"
    assert window.pipeline_panel.preset_combo.isEnabled()

    # Switch preset to Config B while export is running under locked Config A snapshot.
    window._on_pipeline_preset_selected(bubble_entry)
    assert window.values()[0].mask.mask_coverage == MaskCoverageMode.PLAIN_BUBBLE

    release.set()
    _wait(window)
    assert window.result and window.result["ok"] is True
    assert len(observed_cfgs) == 2 and all(c == cfg_a for c in observed_cfgs)
    assert window.values()[0].mask.mask_coverage == MaskCoverageMode.PLAIN_BUBBLE


def test_p13_4_stale_async_isolation_and_window_close(tmp_path: Path, app: QApplication, monkeypatch):
    win = _create_window(tmp_path, app)
    try:
        page0 = win.pairs.rows[0].raw.page_id
        page1 = win.pairs.rows[1].raw.page_id

        # 1. Slow dry_run superseded by preset switch is discarded.
        s1, r1 = Event(), Event()

        def slow_render(pair, _tok):
            s1.set()
            r1.wait(3)
            return _fake_outcome(pair, elapsed_ms=777.0, alg="stale_marker")

        win.tasks.work.render = slow_render
        win.pipeline_dry_run()
        assert s1.wait(3)
        win._on_pipeline_preset_selected(win.preset_store.load_preset("builtin:bubble"))
        r1.set()
        _wait(win, allow_error=True)
        assert page0 not in win._page_reports and page0 not in win._page_diagnostics

        # 2. Slow dry_run on page 0 superseded by rapid switch to page 1.
        s2, r2 = Event(), Event()

        def page_render(pair, _tok):
            if pair.raw.page_id == page0:
                s2.set()
                r2.wait(3)
                return _fake_outcome(pair, elapsed_ms=888.0)
            return _fake_outcome(pair, elapsed_ms=12.0)

        win.tasks.work.render = page_render
        win.table.selectRow(0)
        win.pipeline_dry_run()
        assert s2.wait(3)
        win.table.selectRow(1)
        win.pipeline_dry_run()
        r2.set()
        _wait(win)
        assert page0 not in win._page_reports
        assert page1 in win._page_reports and win._page_reports[page1][0].elapsed_ms == 12.0

        # 3. Slow ab_compare superseded by page switch discards stale comparison.
        s3, r3 = Event(), Event()

        def slow_ab(pair, _tok, _inputs):
            s3.set()
            r3.wait(3)
            return _fake_outcome(pair, mask_val=255)

        win.tasks.work.render_inputs = slow_ab
        cfg_a = win.values()[0]
        cfg_b = PresetStore.apply_entry(win.preset_store.load_preset("builtin:text"), cfg_a)
        win.pipeline_ab_compare(cfg_a, cfg_b, "A", "B")
        assert s3.wait(3)
        win.table.selectRow(0)
        r3.set()
        _wait(win, allow_error=True)
        assert win.pipeline_panel._ab_tab._comparison is None

        # 4. Closing window while async dry_run finishes triggers _closing guard cleanly.
        s4, r4 = Event(), Event()

        def closing_render(pair, _tok):
            s4.set()
            r4.wait(3)
            return _fake_outcome(pair, elapsed_ms=99.0)

        win.tasks.work.render = closing_render
        win.pipeline_dry_run()
        assert s4.wait(3)
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Yes)
        assert win.close() is True
        assert win._closing is True
        r4.set()
        win.tasks.pool.shutdown(wait=True)
        win.model.pool.shutdown(wait=True)
        win.saves.pool.shutdown(wait=True)
        win.tick()
    finally:
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


# ---------------------------------------------------------------------------
# P13.5: Empty Mask Diagnostics & Workflow Links
# ---------------------------------------------------------------------------


def test_p13_5_all_seven_diagnosis_codes_and_ui_rendering(window: Window):
    pair = window.pairs.rows[0]
    pid = pair.raw.page_id
    panel = window.pipeline_panel

    def seg_rep(actual, details, warnings=(), reason=None):
        return StageReport(pid, PipelineStage.SEGMENT, Id.MASK_HYBRID_TEXT_BUBBLE, actual, "cpu", 5.0,
                           warning_codes=warnings, fallback_reason=reason, details=details)

    # 1. non_empty
    d1 = diagnose_page_outcome(pair, [seg_rep("koharu_highres+hybrid", {"mask_px": 42})], ConfigV2())
    assert d1.reason_code == "non_empty" and not d1.is_empty_mask and not d1.needs_review

    # 2. manual_blank (needs_review=False!)
    cfg_manual = replace(ConfigV2(), mask=replace(ConfigV2().mask, manual_mode=True))
    d2 = diagnose_page_outcome(pair, [seg_rep(Id.MASK_BLANK_PROJECT, {"mask_px": 0})], cfg_manual)
    assert d2.reason_code == "manual_blank" and d2.is_empty_mask and d2.needs_review is False

    # 3. inference_failure (from error AND from ctd_fallback)
    err_out = PageOutcome(pid, PageBusinessStatus.FAILED, VersionGuard("e", 1, 0), (),
                          error=EngineError(PipelineStage.SEGMENT, ErrorCode.EXTERNAL_TOOL_FAILED, "boom"))
    d3a = diagnose_page_outcome(pair, err_out, ConfigV2())
    d3b = diagnose_page_outcome(pair, [seg_rep("ctd_fallback", {"mask_px": 0}, ("segment.koharu_fallback_ctd",), "RuntimeError")], ConfigV2())
    assert d3a.reason_code == "inference_failure" and d3a.needs_review
    assert d3b.reason_code == "inference_failure" and d3b.needs_review

    # 4. no_detections
    d4 = diagnose_page_outcome(pair, [seg_rep("koharu_highres+hybrid", {
        "mask_px": 0, "valid_px": 1000, "raw_objs": 0, "top_objs": 0, "prior_px": 0,
    })], ConfigV2())
    assert d4.reason_code == "no_detections" and d4.is_empty_mask and d4.needs_review

    # 5. outside_valid_bounds
    d5 = diagnose_page_outcome(pair, [seg_rep("koharu_highres+hybrid", {
        "mask_px": 0, "valid_px": 1000, "raw_objs": 2, "top_objs": 1, "prior_px": 30,
        "objs_in_valid": 0, "prior_in_valid_px": 0,
    })], ConfigV2())
    assert d5.reason_code == "outside_valid_bounds" and d5.needs_review

    # 6. candidates_filtered
    d6 = diagnose_page_outcome(pair, [seg_rep("koharu_highres+hybrid", {
        "mask_px": 0, "valid_px": 1000, "raw_objs": 2, "top_objs": 1, "prior_px": 30,
        "objs_in_valid": 1, "prior_in_valid_px": 15,
    })], ConfigV2())
    assert d6.reason_code == "candidates_filtered" and d6.needs_review

    # 7. undetermined -> shows "原因未确定" + exact missing_stats list in UI!
    d7 = diagnose_page_outcome(pair, [seg_rep("koharu_highres+hybrid", {
        "mask_px": 0, "valid_px": 1000, "raw_objs": 2, "top_objs": 0, "prior_px": 10,
    })], ConfigV2())
    assert d7.reason_code == "undetermined" and d7.reason_cn == "原因未确定"
    assert d7.missing_stats == ("prior_in_valid_px", "objs_in_valid")
    panel.set_diagnostics(d7, "001.png")
    assert panel.diag_reason_label.text() == "原因未确定"
    assert not panel.diag_missing_label.isHidden()
    assert "prior_in_valid_px" in panel.diag_missing_label.text()
    assert "objs_in_valid" in panel.diag_missing_label.text()


def test_p13_5_real_mask_engine_populates_empty_mask_diagnostics():
    cfg = ConfigV2()
    engine = MaskEngine()
    pair = SimpleNamespace(decision=PairDecision.auto(PageRef("raw", "1.png", "1", "a").page_id,
                                                      PageRef("top", "1.png", "1", "b").page_id, 0.9))

    def run_case(base, top, raw_objs, top_objs, prior, valid):
        aligned = AlignResult(top, valid, "base_to_top_sampling", "identity", warped_prior=prior)
        out = engine.run(
            dict(base_rgb=base, align_result=aligned, raw_layout=raw_objs, translated=top_objs, detection_failure=None),
            StageContext(cfg),
        )
        rep = out["report"]
        for key in ("objs_in_valid", "prior_in_valid_px", "valid_px", "raw_objs", "top_objs"):
            assert key in rep.details
        return rep, diagnose_page_outcome(pair, [rep], cfg)

    # 1. no_detections
    img = np.full((120, 120, 3), 240, np.uint8)
    empty = [[], [], [], []]
    rep1, diag1 = run_case(img, img.copy(), empty, empty, np.zeros((120, 120), np.uint8), np.ones((120, 120), bool))
    assert rep1.details["mask_px"] == 0 and diag1.reason_code == "no_detections"

    # 2. outside_valid_bounds
    oob_base = np.full((140, 140, 3), 240, np.uint8)
    oob_bubble = np.zeros((140, 140), bool)
    oob_bubble[20:60, 2:18] = True
    oob_glyph = np.zeros((140, 140), bool)
    oob_glyph[30:50, 4:14] = True
    oob_base[oob_glyph] = 15
    oob_prior = np.zeros((140, 140), np.uint8)
    oob_prior[30:50, 4:14] = 255
    valid = np.ones((140, 140), bool)
    valid[:, :30] = False
    rep2, diag2 = run_case(oob_base, oob_base.copy(), [[oob_glyph], [], [oob_bubble], []], empty, oob_prior, valid)
    assert rep2.details["mask_px"] == 0 and rep2.details["objs_in_valid"] == 0 and rep2.details["prior_in_valid_px"] == 0
    assert diag2.reason_code == "outside_valid_bounds"

    # 3. candidates_filtered (real unchanged scenario)
    unchanged = build_synthetic_scenarios()["unchanged"]
    rep3, diag3 = run_case(unchanged.base, unchanged.top, unchanged.raw_objs, unchanged.top_objs,
                           unchanged.prior, unchanged.valid_bounds)
    assert rep3.details["mask_px"] == 0 and rep3.details["objs_in_valid"] > 0
    assert diag3.reason_code == "candidates_filtered"


def test_p13_5_workflow_jump_buttons(window: Window):
    panel = window.pipeline_panel
    window.stack.setCurrentIndex(3)
    panel.inspector_tabs.set_current_index(2)

    panel.btn_open_pairing.click()
    assert window.stack.currentIndex() == 0
    assert window.candidate.isVisible()
    window.candidate.hide()

    window.stack.setCurrentIndex(3)
    window.tasks.work.render = lambda pair, _tok: _fake_outcome(pair, mask_val=255)
    panel.btn_open_editor.click()
    _wait(window)
    assert window.stack.currentIndex() == 1
    assert window.canvas.doc is not None


# ---------------------------------------------------------------------------
# Responsive Layout, Theme & Zoom
# ---------------------------------------------------------------------------


def test_p13_responsive_layout_themes_and_zoom(window: Window):
    panel = window.pipeline_panel
    window.stack.setCurrentIndex(3)

    window.resize(690, 540)
    QTest.qWait(40)
    assert panel.splitter.orientation() == Qt.Orientation.Vertical
    for btn in (panel.btn_save_preset, panel.btn_dry_run):
        bounds = QRect(btn.mapTo(window, QPoint()), btn.size())
        assert btn.isVisible() and window.rect().contains(bounds)
        assert btn.visibleRegion().boundingRect() == btn.rect()

    window.resize(1200, 800)
    QTest.qWait(40)
    assert panel.splitter.orientation() == Qt.Orientation.Horizontal

    for theme in ("dark", "light"):
        for zoom in (100, 150, 200):
            window.apply_theme(theme=theme, zoom=zoom)
            QTest.qWait(15)
            assert panel._palette == window.palette
            assert panel.btn_save_preset.isVisible() and panel.btn_dry_run.isVisible()
