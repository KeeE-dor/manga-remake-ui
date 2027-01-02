"""Unit and integration tests for apexD1 and legacy configuration migration."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from manga_remake.domain.config import (
    AlgorithmId as Id,
    ConfigV2,
    MaskConfig,
    load_config_dict,
)
from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.domain.types import CropRegion, PageRef, VersionGuard
from manga_remake.engines.mask import build_page_graph
from manga_remake.engines.match import MatchEngine
from manga_remake.layout.apex_mask import ApexDetection, compose_apex_result
from manga_remake.pipeline import BoundedMemoryCache, SerialPipelineRunner
from manga_remake.pipeline.cache import align_params_fingerprint, mask_params_fingerprint
from manga_remake.pipeline.plan import apply_preset, export_preset
from manga_remake.storage.files import config_dict


def _make_dual_scene() -> tuple[np.ndarray, np.ndarray]:
    """Create a white page with:
    1) unchanged dark text at [20:55, 20:55]
    2) changed dark text erased at [20:55, 110:155] (dark in base, white in top)
    3) changed dark text added at [95:130, 110:155] (white in base, dark in top)
    4) unchanged black border bar at [85:92, 100:165] (dark in BOTH)
    """
    base = np.full((180, 200, 3), 255, dtype=np.uint8)
    top = np.full((180, 200, 3), 255, dtype=np.uint8)
    # 1. Unchanged lettering (identical striped pattern so variance > 0 for NCC)
    for r in range(24, 52, 4):
        base[r:r + 2, 24:50] = 20
        top[r:r + 2, 24:50] = 20
    # 2. Erased Japanese stroke block
    base[24:50, 115:148] = 15
    # 3. Added translated stroke block
    top[98:124, 115:148] = 15
    # 4. Unchanged dark frame bar right above the added block
    base[86:92, 100:165] = 10
    top[86:92, 100:165] = 10
    return base, top


def test_apex_d1_config_preset_and_fingerprint_isolation() -> None:
    base_cfg = ConfigV2()
    assert base_cfg.mask.model_id == Id.MASK_APEX_D1
    assert "apex_zoom_recheck" not in config_dict(base_cfg)["mask"]
    blank_cfg = replace(base_cfg, mask=replace(base_cfg.mask, model_id=Id.MASK_BLANK_PROJECT))

    raw_dict = config_dict(base_cfg)
    raw_dict["mask"]["apex_zoom_recheck"] = False
    rt = load_config_dict(raw_dict)
    assert rt.mask.model_id == Id.MASK_APEX_D1
    assert "apex_zoom_recheck" not in config_dict(rt, raw_dict)["mask"]

    preset = export_preset(base_cfg, "apex-test", include_params=True)
    for row in preset["overrides"]:
        if row.get("slot") == "mask.coverage" and isinstance(row.get("params"), dict):
            assert "apex_zoom_recheck" not in row["params"]
    applied = apply_preset(ConfigV2(), preset)
    assert applied.mask.model_id == Id.MASK_APEX_D1

    # Fingerprint isolation: switching model_id invalidates align + mask
    assert align_params_fingerprint(base_cfg) != align_params_fingerprint(blank_cfg)
    assert mask_params_fingerprint(base_cfg) != mask_params_fingerprint(blank_cfg)


def test_apex_mask_filters_unchanged_recovers_extra_active_box_and_zoom() -> None:
    base, top = _make_dual_scene()
    h, w = base.shape[:2]

    # Base detects unchanged lettering + erased text (partially missing right half inside kept box)
    norm_b = np.zeros((h, w), dtype=bool)
    norm_b[22:54, 22:52] = True  # unchanged text -> must be filtered out
    norm_b[24:50, 115:130] = True  # only left half of erased text -> right half recovered by ActiveBox!

    # Top misses the added block in norm_mask, puts a small piece in extra_mask
    norm_p = np.zeros((h, w), dtype=bool)
    norm_p[22:54, 22:52] = True
    extra_p = np.zeros((h, w), dtype=bool)
    extra_p[98:124, 115:130] = True  # rescued via Low+Obj extra_mask

    raw_det = ApexDetection(
        norm_mask=norm_b,
        extra_mask=np.zeros((h, w), dtype=bool),
        kept_boxes=np.array([[20, 20, 56, 56], [110, 20, 155, 56]], dtype=np.float32),
        kept_kinds=np.array([0, 0], dtype=np.int64),
    )
    top_det = ApexDetection(
        norm_mask=norm_p,
        extra_mask=extra_p,
        kept_boxes=np.array([[20, 20, 56, 56]], dtype=np.float32),
        kept_kinds=np.array([0], dtype=np.int64),
    )

    # 5a mode (no zoom)
    cover, text, stats = compose_apex_result(base, top, raw_det, top_det, zoom_recheck=False)
    assert set(np.unique(cover)) <= {0, 255}
    assert np.array_equal(cover, text)
    # Unchanged text filtered out
    assert not cover[24:50, 24:50].any()
    # Erased text left half + ActiveBox-completed right half both covered
    assert cover[30:45, 118:128].all()
    assert cover[30:45, 134:146].all()
    assert stats["apex_box_px"] > 0
    # Added text left half recovered via extra_mask
    assert cover[102:120, 118:128].all()
    assert stats["apex_extra_px"] > 0
    # Unchanged border bar strictly untouched
    assert not cover[86:92, 100:165].any()

    # 5b mode (residual zoom recovers the right half of added text missed by norm+extra+box)
    def fake_zoom(crop_rgb: np.ndarray) -> np.ndarray:
        gray = crop_rgb[..., 0]
        return gray < 100

    cover_z, _, stats_z = compose_apex_result(
        base, top, raw_det, top_det, zoom_recheck=True, zoom_predictor=fake_zoom
    )
    assert stats_z["apex_zoom_calls"] >= 1
    assert cover_z[102:120, 134:146].all()

    # mask_expand_px respects valid_bounds
    valid = np.ones((h, w), dtype=bool)
    valid[:, :10] = False
    grown, _, _ = compose_apex_result(base, top, raw_det, top_det, valid_bounds=valid, mask_expand_px=3)
    assert np.count_nonzero(grown) > np.count_nonzero(cover)
    assert not grown[:, :10].any()


def test_pipeline_runs_apex_d1_and_switches_to_blank_project() -> None:
    base, top = _make_dual_scene()
    h, w = base.shape[:2]
    det_b = ApexDetection(
        norm_mask=np.zeros((h, w), dtype=bool),
        extra_mask=np.zeros((h, w), dtype=bool),
        kept_boxes=np.array([[110, 20, 155, 56]], dtype=np.float32),
        kept_kinds=np.array([0], dtype=np.int64),
    )
    det_b.norm_mask[24:50, 115:148] = True
    det_p = ApexDetection(
        norm_mask=np.zeros((h, w), dtype=bool),
        extra_mask=np.zeros((h, w), dtype=bool),
        kept_boxes=np.array([[110, 94, 155, 130]], dtype=np.float32),
        kept_kinds=np.array([0], dtype=np.int64),
    )
    det_p.norm_mask[98:124, 115:148] = True

    apex_det = SimpleNamespace(
        device="cpu",
        detect_detail=Mock(side_effect=[det_b, det_p, det_b]),
        predict_crop_detail=Mock(
            return_value=(np.zeros((10, 10), dtype=bool), np.zeros((10, 10), dtype=bool))
        ),
    )

    def fake_prepare_components(b, t_in, raw, opts, roma, tok, *, steps, detector=None):
        return t_in.copy(), np.ones((h, w), dtype=bool), {"mode": "identity"}, 0, "off"

    layout = SimpleNamespace(
        requested_device="cpu",
        actual_device="cpu",
        allow_cpu_fallback=True,
        get_apex_detector=Mock(return_value=apex_det),
        prepare_components=Mock(side_effect=fake_prepare_components),
    )

    graph = build_page_graph(None, layout)
    cfg_apex = ConfigV2(mask=MaskConfig(model_id=Id.MASK_APEX_D1, roma_refine=True))
    runner = SerialPipelineRunner(cfg_apex, cache=BoundedMemoryCache())
    raw_ref, top_ref = [PageRef(k, "1.jpg", "1", k, CropRegion.FULL) for k in ("raw", "top")]
    decisions, _ = runner.run_batch_match([raw_ref], [top_ref], MatchEngine(None, strategy="order"))
    out_apex = runner.run_page(
        graph, raw_ref, decisions[0], dict(base_rgb=base, top_rgb=top), VersionGuard("t", 1, 0), matched_ref=top_ref
    )

    assert out_apex.error is None and out_apex.layers is not None
    assert out_apex.layers.mask[30:45, 120:140].all()
    assert out_apex.layers.mask[102:120, 120:140].all()
    assert apex_det.detect_detail.call_count == 2
    assert any(r.actual_algorithm == "apex_d1+zoom" for r in out_apex.reports)

    # Switching to blank project skips top detection and outputs blank mask
    runner.config = ConfigV2(mask=MaskConfig(model_id=Id.MASK_BLANK_PROJECT, roma_refine=True))
    out_blank = runner.run_page(
        graph, raw_ref, decisions[0], dict(base_rgb=base, top_rgb=top), VersionGuard("t", 2, 0), matched_ref=top_ref
    )
    assert out_blank.error is None and out_blank.layers is not None
    assert not out_blank.layers.mask.any()
    assert any(r.actual_algorithm == Id.MASK_BLANK_PROJECT for r in out_blank.reports)


def test_missing_apex_weights_raises_missing_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from manga_remake.inference.layout_service import LayoutInferenceService

    monkeypatch.delenv("MANGA_APEX_D1_WEIGHTS", raising=False)
    svc = LayoutInferenceService(tmp_path, requested_device="cpu")
    with pytest.raises(EngineError) as exc:
        svc.get_apex_detector()
    assert exc.value.code == ErrorCode.MISSING_MODEL


def test_batch_signature_with_apex_d1_does_not_import_torch(tmp_path: Path) -> None:
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    code = (
        "import sys; from pathlib import Path; from types import SimpleNamespace; "
        "from manga_remake.domain.config import ConfigV2, MaskConfig, AlgorithmId; "
        "from manga_remake.application.batch import _signature; "
        "cfg = ConfigV2(mask=MaskConfig(model_id=AlgorithmId.MASK_APEX_D1)); "
        "work = SimpleNamespace(models=Path(r'" + str(tmp_path) + "'), runner=SimpleNamespace(config=cfg)); "
        "sig = _signature(work, 'render'); "
        "assert isinstance(sig, str) and len(sig) == 64; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_ui_mask_controls_apex_only_and_mode_toggle(window) -> None:
    model_box = window.controls.fields["mask", "model_id"]
    expand_spin = window.controls.fields["mask", "mask_expand_px"]
    assert ("mask", "apex_zoom_recheck") not in window.controls.fields
    assert ("mask", "mask_coverage") not in window.controls.fields
    assert model_box.findData("mask.hybrid_text_bubble") < 0

    # Default is apexD1: mask_expand_px enabled
    assert model_box.currentData() == Id.MASK_APEX_D1
    assert window.controls._field_rows[expand_spin].isEnabled()

    # Switch to blank project: mask_expand_px disabled
    idx_blank = model_box.findData(Id.MASK_BLANK_PROJECT)
    assert idx_blank >= 0
    model_box.setCurrentIndex(idx_blank)
    assert not window.controls._field_rows[expand_spin].isEnabled()

    # Switch back to apexD1
    model_box.setCurrentIndex(model_box.findData(Id.MASK_APEX_D1))
    assert window.controls._field_rows[expand_spin].isEnabled()
    cfg, _ui, _ = window.values()
    assert cfg.mask.model_id == Id.MASK_APEX_D1


def test_apex_v2_white_on_black_shifted_sfx_and_split_text_effect() -> None:
    """Verify v2 fixes: solid white-on-black recovery, shifted unchanged SFX filtering,
    and text/effect split filtering preventing changed dialogue from gluing onto touching SFX."""
    h, w = 240, 260
    base = np.full((h, w, 3), 255, dtype=np.uint8)
    top = np.full((h, w, 3), 255, dtype=np.uint8)

    # 1. Black panel with bold white Chinese text added in top (extra_mask + active-box WoB)
    base[10:90, 10:115] = 15
    top[10:90, 10:115] = 15
    top[25:55, 22:55] = 245  # rescued via extra_mask
    top[25:55, 70:100] = 245  # completed inside kept box

    # 2. Shifted (+5px dy) unchanged background SFX over dark hair
    base[110:190, 10:115] = 20
    top[110:190, 10:115] = 20
    for r in range(125, 165, 8):
        base[r:r + 3, 25:85] = 240
        top[r + 5:r + 8, 25:85] = 240

    # 3. Changed speech bubble (text_mask) physically touching an unchanged SFX below (effect_mask)
    base[20:70, 150:230] = 250
    top[20:70, 150:230] = 250
    base[30:62, 165:195] = 15  # erased Japanese text
    top[30:62, 200:222] = 15  # added Chinese text
    for r in range(72, 140, 6):
        base[r:r + 3, 160:220] = 30
        top[r:r + 3, 160:220] = 30

    text_b = np.zeros((h, w), dtype=bool)
    text_b[28:72, 160:225] = True  # changed dialogue touching y=72
    eff_b = np.zeros((h, w), dtype=bool)
    eff_b[122:168, 22:88] = True  # shifted unchanged SFX
    eff_b[70:142, 158:222] = True  # touching unchanged SFX (overlaps y=70..72 with text_b!)

    text_p = np.zeros((h, w), dtype=bool)
    text_p[28:72, 160:225] = True
    eff_p = np.zeros((h, w), dtype=bool)
    eff_p[127:173, 22:88] = True
    eff_p[70:142, 158:222] = True
    eff_p[25:55, 70:80] = True  # partial WoB detection inside kept box

    extra_p = np.zeros((h, w), dtype=bool)
    extra_p[22:58, 20:58] = True  # missed WoB word present in extra_mask

    raw_det = ApexDetection(
        norm_mask=text_b | eff_b,
        extra_mask=np.zeros((h, w), dtype=bool),
        kept_boxes=np.array([[155, 25, 228, 72], [65, 20, 105, 62]], dtype=np.float32),
        kept_kinds=np.array([0, 1], dtype=np.int64),
        text_mask=text_b,
        effect_mask=eff_b,
    )
    top_det = ApexDetection(
        norm_mask=text_p | eff_p,
        extra_mask=extra_p,
        kept_boxes=np.array([[155, 25, 228, 72], [65, 20, 105, 62]], dtype=np.float32),
        kept_kinds=np.array([0, 1], dtype=np.int64),
        text_mask=text_p,
        effect_mask=eff_p,
    )

    cover, _, stats = compose_apex_result(base, top, raw_det, top_det, zoom_recheck=False)
    # 1. Both white-on-black words recovered (extra_mask + active-box), dark background untouched
    assert cover[30:50, 26:50].all()
    assert cover[30:50, 82:96].all()
    assert not cover[70:85, 20:100].any()
    assert stats["apex_extra_px"] > 0
    assert stats["apex_box_px"] > 0
    # 2. Shifted (+5px) unchanged SFX completely dropped
    assert not cover[122:173, 22:88].any()
    # 3. Changed dialogue kept while touching unchanged SFX below is completely dropped
    assert cover[35:58, 170:190].all()
    assert not cover[80:140, 160:220].any()


def test_apex_text_policy_preserves_small_change_in_large_shared_dialogue() -> None:
    """Large dialogue block where >95% of characters are identical (e.g. shared kanji)
    must still be preserved when even a small character/punctuation (~40 px) changes."""
    h, w = 220, 220
    base = np.full((h, w, 3), 255, dtype=np.uint8)
    top = np.full((h, w, 3), 255, dtype=np.uint8)
    # 120x120 dialogue block (~14,400 px) with identical dark stripes
    for r in range(30, 150, 8):
        base[r:r + 3, 40:155] = 20
        top[r:r + 3, 40:155] = 20
    # Tiny single-character change inside the block (~100 px)
    base[134:146, 130:142] = 255
    top[134:146, 130:142] = 15

    text_m = np.zeros((h, w), dtype=bool)
    text_m[26:154, 36:158] = True
    empty = np.zeros((h, w), dtype=bool)
    det = ApexDetection(
        norm_mask=text_m,
        extra_mask=empty,
        kept_boxes=np.array([[36, 26, 158, 154]], dtype=np.float32),
        kept_kinds=np.array([0], dtype=np.int64),
        text_mask=text_m,
        effect_mask=empty,
    )
    cover, _, _ = compose_apex_result(base, top, det, det, zoom_recheck=False)
    assert cover[134:146, 130:142].all()


def test_apex_color_text_recovery_and_unchanged_color_filtering() -> None:
    """Chromatic contrast evidence handles arbitrary colored lettering (blue-on-black,
    black-on-red, yellow-on-purple) while still dropping unchanged colored SFX."""
    h, w = 240, 280
    base = np.full((h, w, 3), 15, dtype=np.uint8)
    top = np.full((h, w, 3), 15, dtype=np.uint8)

    # 1. Blue text on black background (grayscale diff ~28, invisible to gray-only logic!)
    top[25:55, 22:58] = (20, 60, 240)  # rescued via extra_mask
    top[25:55, 72:108] = (20, 60, 240)  # completed via active box

    # 2. Black text on saturated red background (luma of red ~84, not >195)
    base[20:80, 140:250] = (210, 30, 30)
    top[20:80, 140:250] = (210, 30, 30)
    top[35:62, 160:195] = (10, 10, 10)  # rescued via extra_mask

    # 3. Yellow text on purple background
    base[120:200, 140:250] = (90, 40, 140)
    top[120:200, 140:250] = (90, 40, 140)
    top[140:170, 165:205] = (245, 220, 40)  # rescued via extra_mask

    # 4. Unchanged blue SFX on black background -> must be filtered out!
    for r in range(130, 185, 10):
        base[r:r + 4, 25:100] = (20, 60, 240)
        top[r:r + 4, 25:100] = (20, 60, 240)

    eff_b = np.zeros((h, w), dtype=bool)
    eff_b[126:188, 22:104] = True  # unchanged blue SFX

    eff_p = np.zeros((h, w), dtype=bool)
    eff_p[126:188, 22:104] = True  # unchanged blue SFX
    eff_p[25:55, 72:84] = True  # partial blue-on-black inside kept box

    extra_p = np.zeros((h, w), dtype=bool)
    extra_p[22:58, 20:60] = True  # blue-on-black
    extra_p[32:65, 156:198] = True  # black-on-red
    extra_p[136:174, 162:208] = True  # yellow-on-purple

    empty = np.zeros((h, w), dtype=bool)
    raw_det = ApexDetection(
        norm_mask=eff_b,
        extra_mask=empty,
        kept_boxes=np.array([[68, 20, 112, 60]], dtype=np.float32),
        kept_kinds=np.array([1], dtype=np.int64),
        text_mask=empty,
        effect_mask=eff_b,
    )
    top_det = ApexDetection(
        norm_mask=eff_p,
        extra_mask=extra_p,
        kept_boxes=np.array([[68, 20, 112, 60]], dtype=np.float32),
        kept_kinds=np.array([1], dtype=np.int64),
        text_mask=empty,
        effect_mask=eff_p,
    )

    cover, _, _ = compose_apex_result(base, top, raw_det, top_det, zoom_recheck=False)
    # 1. Blue-on-black rescued & box-completed; black background untouched
    assert cover[30:50, 26:52].all()
    assert cover[30:50, 88:104].all()
    assert not cover[75:95, 20:100].any()
    # 2. Black-on-red rescued
    assert cover[40:58, 166:190].all()
    # 3. Yellow-on-purple rescued
    assert cover[145:165, 170:200].all()
    # 4. Unchanged blue SFX on black completely dropped
    assert not cover[126:188, 22:104].any()


def test_apex_recheck_unmatched_box_recovers_extra_and_blocks_far_background() -> None:
    """5b unmatched_box recheck (A39-like): base detects active box, top misses it completely.
    Local shared-ink crop returns the whole white-on-black word in extra_mask (norm=empty)
    plus an unrelated unchanged background mark far away inside the same crop ->
    target word is fully recovered while far unchanged mark is strictly blocked."""
    h, w = 320, 320
    base = np.full((h, w, 3), 240, dtype=np.uint8)
    top = np.full((h, w, 3), 240, dtype=np.uint8)
    # Dark panel [70:210, 70:210] containing white-on-black lettering
    base[70:210, 70:210] = 15
    top[70:210, 70:210] = 15

    # Target active box [85:165, 85:165]: erased JP white block in base, added CN white block + lower halftone part in top
    base[92:118, 92:120] = 245  # erased white JP stroke
    top[110:142, 108:142] = 245  # main white CN stroke on solid black (generates ev_light)
    # Lower stroke connected to main CN block over mid-gray (150 -> not <145 dark ink and not <80 solid black; |B-P|=95 > 80)
    base[142:160, 92:156] = 150
    top[142:160, 92:156] = 245

    # Far unchanged SFX inside the same ~108x135 zoom crop (must NOT be accepted)
    for r in range(74, 96, 6):
        base[r:r + 3, 175:205] = 240
        top[r:r + 3, 175:205] = 240

    eff_b = np.zeros((h, w), dtype=bool)
    eff_b[90:120, 90:122] = True
    empty = np.zeros((h, w), dtype=bool)

    raw_det = ApexDetection(
        norm_mask=eff_b,
        extra_mask=empty,
        kept_boxes=np.array([[85, 85, 165, 165]], dtype=np.float32),
        kept_kinds=np.array([1], dtype=np.int64),
        text_mask=empty,
        effect_mask=eff_b,
    )
    top_det = ApexDetection(
        norm_mask=empty,
        extra_mask=empty,
        kept_boxes=np.zeros((0, 4), dtype=np.float32),
        kept_kinds=np.zeros((0,), dtype=np.int64),
        text_mask=empty,
        effect_mask=empty,
    )

    def fake_crop_detail(crop_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray = crop_rgb[..., 0]
        # Model puts whole connected CN block (main + lower) + far unchanged SFX in extra_mask, norm is empty
        return np.zeros_like(gray, dtype=bool), gray > 200

    cover, _, stats = compose_apex_result(
        base,
        top,
        raw_det,
        top_det,
        valid_bounds=np.ones((h, w), dtype=bool),
        zoom_recheck=True,
        zoom_predictor=fake_crop_detail,
    )
    assert 1 <= stats["apex_zoom_calls"] <= 2
    assert stats["apex_zoom_unmatched"] == 1
    assert cover[114:136, 112:138].all()
    assert cover[144:160, 96:152].all()  # lower stroke rescued via local extra_mask!
    assert not cover[74:96, 175:205].any()  # far unchanged SFX blocked!


def test_apex_recheck_sfx_rim_extends_connected_norm_tips_only() -> None:
    """5b sfx_rim recheck (A41-like): both sides have SFX box, but full-page norm truncated
    a protruding tip into halftone/gray area. Local crop returns connected tip in norm_mask,
    plus noisy extra_mask and a disconnected norm blob -> only connected norm tip is added."""
    h, w = 320, 320
    base = np.full((h, w, 3), 145, dtype=np.uint8)
    top = np.full((h, w, 3), 145, dtype=np.uint8)

    # Central black-background SFX body [110:190, 110:170] changed between base and top
    base[110:190, 110:170] = 20
    top[110:190, 110:170] = 20
    base[120:180, 122:158] = 245  # erased JP white interior
    # Protruding tips directly adjacent to eff_b [115:185, 118:162] extending into mid-gray (145) halftone background
    base[96:116, 146:162] = 245  # top tip (20x16 = 320 px, within 12px rim of y=115)
    top[96:116, 146:162] = 145
    base[116:184, 162:174] = 245  # right tip directly touching x=162 (68x12 = 816 px, within 12px rim!)
    top[116:184, 162:174] = 145

    eff_b = np.zeros((h, w), dtype=bool)
    eff_b[115:185, 118:162] = True  # truncated main body only
    eff_p = np.zeros((h, w), dtype=bool)
    eff_p[120:180, 120:160] = True
    empty = np.zeros((h, w), dtype=bool)

    boxes = np.array([[110, 110, 172, 190]], dtype=np.float32)
    kinds = np.array([1], dtype=np.int64)
    raw_det = ApexDetection(eff_b, empty, boxes, kinds, empty, eff_b)
    top_det = ApexDetection(eff_p, empty, boxes, kinds, empty, eff_p)

    def fake_crop_detail(crop_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray = crop_rgb[..., 0]
        # High-conf norm catches main body + connected tips, PLUS a disconnected noise patch in corner
        c_norm = gray > 200
        c_norm[:12, :12] = True  # disconnected norm blob
        # Low-conf extra returns whole crop (must be ignored by sfx_rim gate!)
        c_extra = np.ones_like(c_norm, dtype=bool)
        return c_norm, c_extra

    cover, _, stats = compose_apex_result(
        base,
        top,
        raw_det,
        top_det,
        valid_bounds=np.ones((h, w), dtype=bool),
        zoom_recheck=True,
        zoom_predictor=fake_crop_detail,
    )
    assert stats["apex_zoom_calls"] >= 1
    assert stats["apex_zoom_rim"] >= 1
    # Connected protruding tips in gray background recovered!
    assert cover[98:114, 148:160].all()
    assert cover[120:180, 163:172].all()
    # Unrelated gray background (from extra_mask) and disconnected corner blob NOT added!
    assert not cover[200:260, 200:260].any()


def test_zoom_recheck_need_extra_flag_and_localized_sfx_rim_gate() -> None:
    import cv2
    from manga_remake.layout.apex_evidence import extract_change_evidence
    from manga_remake.layout.apex_filter import build_blur_pyramid
    from manga_remake.layout.apex_recheck import (
        DEFAULT_RECHECK_POLICY,
        _focus_bounds,
        _focus_mask,
        _gate_sfx_rim,
        apply_zoom_recheck,
    )

    h, w = 320, 320
    # 1. sfx_rim-only zoom group -> need_extra=False
    base = np.full((h, w, 3), 145, dtype=np.uint8)
    top = np.full((h, w, 3), 145, dtype=np.uint8)
    base[110:190, 110:170] = 20
    top[110:190, 110:170] = 20
    base[120:180, 122:158] = 245
    base[96:116, 146:162] = 245
    top[96:116, 146:162] = 145
    base[116:184, 162:174] = 245
    top[116:184, 162:174] = 145
    eff_b = np.zeros((h, w), dtype=bool)
    eff_b[115:185, 118:162] = True
    eff_p = np.zeros((h, w), dtype=bool)
    eff_p[120:180, 120:160] = True
    empty = np.zeros((h, w), dtype=bool)
    boxes = np.array([[110, 110, 172, 190]], dtype=np.float32)
    kinds = np.array([1], dtype=np.int64)
    raw_det = ApexDetection(eff_b, empty, boxes, kinds, empty, eff_b)
    top_det = ApexDetection(eff_p, empty, boxes, kinds, empty, eff_p)

    seen_flags: list[bool] = []

    def spy_predictor(crop_rgb: np.ndarray, *, need_extra: bool = True) -> tuple[np.ndarray, np.ndarray]:
        seen_flags.append(need_extra)
        gray = crop_rgb[..., 0]
        return gray > 200, np.zeros_like(gray, dtype=bool)

    _, _, stats_rim = compose_apex_result(
        base, top, raw_det, top_det,
        valid_bounds=np.ones((h, w), dtype=bool),
        zoom_recheck=True,
        zoom_predictor=spy_predictor,
    )
    assert stats_rim["apex_zoom_rim"] >= 1
    assert seen_flags and all(flag is False for flag in seen_flags)

    # 2. Mixed group (unmatched_box host + sfx_rim member inside same window) -> need_extra=True
    base_m = np.full((h, w, 3), 240, dtype=np.uint8)
    top_m = np.full((h, w, 3), 240, dtype=np.uint8)
    base_m[92:118, 92:120] = 20
    top_m[110:142, 108:142] = 20
    # Nearby sfx_rim on top side inside same ~108x135 crop
    base_m[145:175, 110:155] = 20
    top_m[145:175, 110:155] = 20
    top_m[150:170, 118:146] = 245
    top_m[138:150, 140:152] = 245
    base_m[138:150, 140:152] = 145
    u_m = np.zeros((h, w), dtype=bool)
    u_m[92:118, 92:120] = True
    u_m[148:172, 120:144] = True
    g_m = u_m.copy()
    box_pairs_m = (
        (np.array([[90, 90, 125, 122], [110, 145, 155, 175]], dtype=np.float32), np.array([1, 1], dtype=np.int64)),
        (np.array([[110, 145, 155, 175]], dtype=np.float32), np.array([1], dtype=np.int64)),
    )
    ev_m = extract_change_evidence(base_m, top_m, np.ones((h, w), dtype=bool))
    blur_m = build_blur_pyramid(ev_m.b_gray, ev_m.p_gray)
    seen_flags.clear()
    apply_zoom_recheck(base_m, top_m, ev_m, blur_m, u_m, g_m, g_m, box_pairs_m, spy_predictor)
    assert seen_flags and all(flag is True for flag in seen_flags)

    # 3. Localized _gate_sfx_rim matches full-page reference bit-for-bit across random masks & edge boxes
    rng = np.random.default_rng(7)
    for box in ((0, 0, 30, 30), (18, 22, 75, 88), (275, 280, 320, 320)):
        norm_full = rng.random((h, w)) > 0.72
        g_rand = rng.random((h, w)) > 0.85
        focus = _focus_mask((h, w), box, DEFAULT_RECHECK_POLICY.sfx_focus_pad)
        cand = norm_full & focus
        n_cc, labels_cc, _, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
        touch = np.bincount(labels_cc[cand & g_rand], minlength=n_cc) > 0
        touch[0] = False
        expected = touch[labels_cc] if n_cc > 1 else np.zeros_like(g_rand)

        bounds = _focus_bounds((h, w), box, DEFAULT_RECHECK_POLICY.sfx_focus_pad)
        y0, y1, x0, x1 = bounds
        actual = np.zeros((h, w), dtype=bool)
        actual[y0:y1, x0:x1] = _gate_sfx_rim(norm_full, g_rand, bounds)
        np.testing.assert_array_equal(actual, expected)


def test_uint8_evidence_helpers_match_int16_reference_bit_for_bit() -> None:
    import cv2
    from manga_remake.layout.apex_evidence import (
        K5,
        K9,
        color_envelope_distance,
        extract_change_evidence,
        rgb_absdiff_max,
        rgb_chroma,
    )

    rng = np.random.default_rng(42)
    a = rng.integers(0, 256, (64, 72, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (64, 72, 3), dtype=np.uint8)
    # Inject exact 0 / 255 boundary pixels
    a[0, :4] = [(0, 0, 0), (255, 255, 255), (0, 255, 0), (255, 0, 255)]
    b[0, :4] = [(255, 255, 255), (0, 0, 0), (255, 0, 255), (0, 255, 0)]

    ref_chroma = (a.max(axis=2).astype(np.int16) - a.min(axis=2).astype(np.int16)).astype(np.uint8)
    np.testing.assert_array_equal(rgb_chroma(a), ref_chroma)

    ref_absdiff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2).astype(np.uint8)
    np.testing.assert_array_equal(rgb_absdiff_max(a, b), ref_absdiff)

    for kernel in (K5, K9):
        a_i16 = a.astype(np.int16)
        hi = np.maximum(0, a_i16 - cv2.dilate(b, kernel).astype(np.int16))
        lo = np.maximum(0, cv2.erode(b, kernel).astype(np.int16) - a_i16)
        ref_env = np.maximum(hi, lo).max(axis=2).astype(np.uint8)
        np.testing.assert_array_equal(color_envelope_distance(a, b, kernel), ref_env)

    ev = extract_change_evidence(a, b, np.ones((64, 72), dtype=bool))
    d1 = ev.ev_dark
    d2 = ev.ev_dark
    assert d1 is d2
    np.testing.assert_array_equal(d1, ev.e1 | ev.e2)


def test_blur_pyramid_lazy_sm(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2
    from manga_remake.layout.apex_filter import build_blur_pyramid

    rng = np.random.default_rng(11)
    b_gray = rng.integers(0, 256, (48, 56), dtype=np.uint8)
    p_gray = rng.integers(0, 256, (48, 56), dtype=np.uint8)
    eager_b_sm = cv2.GaussianBlur(b_gray, (13, 13), 3.0)
    eager_p_sm = cv2.GaussianBlur(p_gray, (13, 13), 3.0)

    seen_kernels: list[tuple[int, int]] = []
    orig_blur = cv2.GaussianBlur

    def counting_blur(src, ksize, sigmaX, *args, **kwargs):
        seen_kernels.append(tuple(ksize))
        return orig_blur(src, ksize, sigmaX, *args, **kwargs)

    monkeypatch.setattr(cv2, "GaussianBlur", counting_blur)
    pyr = build_blur_pyramid(b_gray, p_gray)
    assert seen_kernels == [(7, 7), (7, 7)]

    np.testing.assert_array_equal(pyr.b_sm, eager_b_sm)
    np.testing.assert_array_equal(pyr.p_sm, eager_p_sm)
    assert seen_kernels == [(7, 7), (7, 7), (13, 13), (13, 13)]
    # Cached on subsequent access
    _ = pyr.b_sm, pyr.p_sm
    assert seen_kernels == [(7, 7), (7, 7), (13, 13), (13, 13)]


def test_invoke_roma_on_device_skips_redundant_to_and_copies() -> None:
    import torch
    from manga_remake.layout import align
    from manga_remake.layout.runtime import LayoutRuntimeState

    class ParamModel:
        def __init__(self, device: str) -> None:
            self._param = torch.zeros(1, device=device)
            self.to_calls: list[str] = []
            self.match_args: list[tuple[np.ndarray, np.ndarray]] = []

        def parameters(self):
            yield self._param

        def to(self, dev: str):
            self.to_calls.append(dev)
            self._param = torch.zeros(1, device=dev)
            return self

        def match(self, a, b):
            self.match_args.append((a, b))
            return {"ok": True}

    state = LayoutRuntimeState(roma_device="cpu")
    model = ParamModel("cpu")
    base = np.zeros((16, 16, 3), dtype=np.uint8)
    top = np.ones((16, 16, 3), dtype=np.uint8)

    # Already on cpu + tracked cpu -> skip .to('cpu') even when roma_loader is provided, and skip copying writable C arrays
    align._invoke_roma_on_device(
        None, base, top, Path("."), "cpu", roma_loader=lambda _r: model, runtime_state=state
    )
    assert model.to_calls == []
    passed_a, passed_b = model.match_args[-1]
    assert passed_a is base and passed_b is top

    # Device mismatch (tracked_dev='mps', param on 'cpu', target='cpu') -> calls .to('cpu')
    state.roma_device = "mps"
    align._invoke_roma_on_device(model, base, top, Path("."), "cpu", runtime_state=state)
    assert model.to_calls == ["cpu"]
    assert state.roma_device == "cpu"

    # Param device mismatch (param on 'meta', target='cpu') -> calls .to('cpu')
    model_meta = ParamModel("meta")
    align._invoke_roma_on_device(model_meta, base, top, Path("."), "cpu", runtime_state=state)
    assert model_meta.to_calls == ["cpu"]

    # Read-only or non-contiguous inputs ARE copied into writable C-contiguous arrays
    ro_base = base.copy()
    ro_base.setflags(write=False)
    nc_top = top[:, ::-1]
    align._invoke_roma_on_device(model, ro_base, nc_top, Path("."), "cpu", runtime_state=state)
    pa, pb = model.match_args[-1]
    assert pa is not ro_base and pa.flags.writeable and pa.flags.c_contiguous
    assert pb is not nc_top and pb.flags.writeable and pb.flags.c_contiguous

