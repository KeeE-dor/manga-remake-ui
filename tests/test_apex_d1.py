"""Unit and integration tests for dual-scheme mask support (legacy hybrid + single-model apexD1)."""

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
    MaskCoverageMode,
    load_config_dict,
)
from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.domain.types import CropRegion, PageRef, VersionGuard
from manga_remake.engines.align import engine as align_engine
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
    apex_5a = replace(base_cfg, mask=replace(base_cfg.mask, model_id=Id.MASK_APEX_D1, apex_zoom_recheck=False))
    apex_5b = replace(base_cfg, mask=replace(base_cfg.mask, model_id=Id.MASK_APEX_D1, apex_zoom_recheck=True))

    # Config round-trip
    rt = load_config_dict(config_dict(apex_5b))
    assert rt.mask.model_id == Id.MASK_APEX_D1
    assert rt.mask.apex_zoom_recheck is True

    # Preset round-trip
    preset = export_preset(apex_5b, "apex-test", include_params=True)
    applied = apply_preset(ConfigV2(), preset)
    assert applied.mask.model_id == Id.MASK_APEX_D1
    assert applied.mask.apex_zoom_recheck is True

    # Fingerprint isolation: switching model_id invalidates align + mask;
    # toggling apex_zoom_recheck invalidates mask ONLY (align + detections reused!).
    assert align_params_fingerprint(base_cfg) != align_params_fingerprint(apex_5a)
    assert align_params_fingerprint(apex_5a) == align_params_fingerprint(apex_5b)
    assert mask_params_fingerprint(apex_5a) != mask_params_fingerprint(apex_5b)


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


def test_pipeline_switches_cleanly_between_legacy_and_apex_d1(monkeypatch: pytest.MonkeyPatch) -> None:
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
        detect_detail=Mock(side_effect=[det_b, det_p]),
        predict_crop_mask=Mock(return_value=np.zeros((10, 10), dtype=bool)),
        predict_crop_detail=Mock(
            return_value=(np.zeros((10, 10), dtype=bool), np.zeros((10, 10), dtype=bool))
        ),
    )
    legacy_det = SimpleNamespace(
        device="cpu",
        detect=Mock(return_value=[[], [], [], []]),
    )
    ctd_mock = Mock(return_value=np.zeros((h, w), dtype=np.uint8))
    monkeypatch.setattr(align_engine, "_ctd", ctd_mock)

    def fake_prepare_components(b, t_in, raw, opts, prior, top_prior, roma, tok, *, steps, detector=None):
        return t_in.copy(), np.ones((h, w), dtype=bool), {"mode": "identity"}, 0, "off", prior

    layout = SimpleNamespace(
        requested_device="cpu",
        actual_device="cpu",
        allow_cpu_fallback=True,
        get_detector=Mock(return_value=legacy_det),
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
    assert ctd_mock.call_count == 0
    assert layout.get_detector.call_count == 0
    assert apex_det.detect_detail.call_count == 2
    assert any(r.actual_algorithm == "apex_d1" for r in out_apex.reports)

    # Switching back to legacy hybrid on the same runner uses legacy detector + CTD
    runner.config = ConfigV2(mask=MaskConfig(model_id=Id.MASK_HYBRID_TEXT_BUBBLE, roma_refine=True))
    out_legacy = runner.run_page(
        graph, raw_ref, decisions[0], dict(base_rgb=base, top_rgb=top), VersionGuard("t", 2, 0), matched_ref=top_ref
    )
    assert out_legacy.error is None
    assert ctd_mock.call_count == 2
    assert layout.get_detector.call_count >= 1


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


def test_ui_mask_controls_dual_scheme_toggle(window) -> None:
    model_box = window.controls.fields["mask", "model_id"]
    cov_box = window.controls.fields["mask", "mask_coverage"]
    zoom_toggle = window.controls.fields["mask", "apex_zoom_recheck"]

    # Default is legacy hybrid: mask_coverage enabled, apex_zoom_recheck disabled
    assert model_box.currentData() == Id.MASK_HYBRID_TEXT_BUBBLE
    assert window.controls._field_rows[cov_box].isEnabled()
    assert not window.controls._field_rows[zoom_toggle].isEnabled()

    # Switch to apexD1: mask_coverage disabled, apex_zoom_recheck enabled
    idx_apex = model_box.findData(Id.MASK_APEX_D1)
    assert idx_apex >= 0
    model_box.setCurrentIndex(idx_apex)
    assert not window.controls._field_rows[cov_box].isEnabled()
    assert window.controls._field_rows[zoom_toggle].isEnabled()

    zoom_toggle.setChecked(True)
    cfg, _ui, _ = window.values()
    assert cfg.mask.model_id == Id.MASK_APEX_D1
    assert cfg.mask.apex_zoom_recheck is True
    assert cfg.mask.mask_coverage == MaskCoverageMode.TEXT_ONLY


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
