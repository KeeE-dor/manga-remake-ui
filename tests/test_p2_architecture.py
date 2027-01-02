"""P2 architecture, dependency boundary, config/plan/plugin, and CLI/GUI alignment tests."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from manga_remake import __main__ as cli
from manga_remake.application import batch
from manga_remake.domain.config import (
    AlgorithmId as Id,
    ConfigV2,
    MatchingConfig,
    OutputConfig,
)
from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.domain.types import CropRegion, PageRef, PairDecision
from manga_remake.inference.manifest import APEX_D1_FILENAME, load_models_manifest
from manga_remake.layout import apex_mask
from manga_remake.pipeline.cache import BoundedMemoryCache
from manga_remake.pipeline.operations import ImageSteps
from manga_remake.pipeline.plan import BUILTINS, Module, compile_plan
from manga_remake.pipeline.plugins import _local
from manga_remake.pipeline.runner import SerialPipelineRunner
from manga_remake.pipeline.stage import StageSpec
from manga_remake.domain.errors import PipelineStage


def test_editor_package_has_no_ui_imports():
    editor_dir = Path(__file__).resolve().parents[1] / "src" / "manga_remake" / "editor"
    offenders = []
    for py_file in sorted(editor_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("manga_remake.ui") or (node.level >= 2 and node.module.startswith("ui")):
                    offenders.append(f"{py_file.name}:{node.lineno}:{node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("manga_remake.ui"):
                        offenders.append(f"{py_file.name}:{node.lineno}:{alias.name}")
    assert not offenders, f"editor -> ui cycle detected: {offenders}"


def test_window_has_no_private_batch_calls():
    window_path = Path(__file__).resolve().parents[1] / "src" / "manga_remake" / "ui" / "window.py"
    src = window_path.read_text(encoding="utf-8")
    for private_name in ("batch._paths", "batch._input_roots", "batch._safe", "batch._artifacts"):
        assert private_name not in src


def test_config_v2_rejects_bad_version_bool_jpeg_whitespace_and_normalized_root():
    with pytest.raises(EngineError) as exc_ver:
        ConfigV2(version="9.9")
    assert exc_ver.value.code == ErrorCode.INVALID_CONFIG

    with pytest.raises(EngineError) as exc_bool:
        ConfigV2(output=OutputConfig(jpeg_quality=True))  # type: ignore[arg-type]
    assert exc_bool.value.code == ErrorCode.INVALID_CONFIG

    with pytest.raises(EngineError) as exc_float:
        ConfigV2(output=OutputConfig(jpeg_quality=95.5))  # type: ignore[arg-type]
    assert exc_float.value.code == ErrorCode.INVALID_CONFIG

    with pytest.raises(EngineError) as exc_ws:
        ConfigV2(output=OutputConfig(output_root="   "))
    assert exc_ws.value.code == ErrorCode.INVALID_CONFIG

    with pytest.raises(EngineError) as exc_norm:
        ConfigV2(
            matching=MatchingConfig(raw_dir=r"D:\books\raw"),
            output=OutputConfig(output_root="D:/books/raw/"),
        )
    assert exc_norm.value.code == ErrorCode.INVALID_CONFIG


def test_registry_version_invalidates_compile_plan_cache_and_clone_isolates():
    cloned = BUILTINS.clone()
    cfg = ConfigV2()
    plan1 = compile_plan(cfg, registry=cloned)
    initial_version = cloned._version
    cloned.register(Module("mask.observe", "local.p2_probe", lambda v, *_: {"n": 1}, "1.0.0"))
    assert cloned._version == initial_version + 1
    assert ("mask.observe", "local.p2_probe") not in BUILTINS._items
    cfg_with_op = ConfigV2(operations=(("mask.observe", "local.p2_probe", "1.0.0"),))
    plan2 = compile_plan(cfg_with_op, registry=cloned)
    assert plan2.digest != plan1.digest


def test_plugins_local_rejects_symlink_directory(tmp_path):
    real_dir = tmp_path / "real_plugin"
    real_dir.mkdir()
    link_dir = tmp_path / "link_plugin"
    try:
        link_dir.symlink_to(real_dir, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this host")
    with pytest.raises(ValueError, match="non-symlink"):
        _local(link_dir)


def test_batch_match_cache_key_separates_raw_and_top_boundary():
    class _CountingMatchStage:
        spec = StageSpec(
            stage_id="match.pages",
            version="1",
            pipeline_stage=PipelineStage.MATCH,
            inputs=("raw_pages", "top_pages"),
            outputs=("decisions",),
        )
        cache_decisions = True

        def __init__(self):
            self.calls = 0

        def run(self, inputs, ctx):
            self.calls += 1
            raw_p = inputs["raw_pages"]
            top_p = inputs["top_pages"]
            return {"decisions": [PairDecision.manual(raw_p[0].page_id, top_p[0].page_id)]}

    p1 = PageRef("raw", "1.png", "1", "fp_a", CropRegion.FULL)
    p2 = PageRef("raw", "2.png", "2", "fp_b", CropRegion.FULL)
    p3 = PageRef("top", "3.png", "3", "fp_c", CropRegion.FULL)
    runner = SerialPipelineRunner(ConfigV2(), cache=BoundedMemoryCache())
    stage = _CountingMatchStage()
    runner.run_batch_match([p1, p2], [p3], stage)
    runner.run_batch_match([p1], [p2, p3], stage)
    assert stage.calls == 2


def test_image_steps_retains_reference_against_id_reuse():
    spec = StageSpec(
        stage_id="enhance.test",
        version="1",
        pipeline_stage=PipelineStage.ENHANCE,
        inputs=("x",),
        outputs=("y",),
        device_requirement="cpu",
    )
    cfg = ConfigV2()
    cfg = ConfigV2(resource=SimpleNamespace(**{**cfg.resource.__dict__, "use_gpu_directml": False}))
    ctx = SimpleNamespace(
        config=cfg,
        cancel_token=SimpleNamespace(check_cancelled=lambda *_: None),
        cache=BoundedMemoryCache(),
        refresh=False,
        simulated=False,
    )
    steps = ImageSteps(ctx, spec)
    arr_a = np.zeros((4, 4, 3), dtype=np.uint8)
    arr_b = np.full((4, 4, 3), 255, dtype=np.uint8)
    out_a = steps.run_image("top.sharpen", arr_a, {"k": 1}, lambda x: int(x.mean()), arr_a)
    steps.commit()
    out_b = steps.run_image("top.sharpen", arr_b, {"k": 1}, lambda x: int(x.mean()), arr_b)
    assert out_a == 0
    assert out_b == 255


def test_apex_d1_constants_match_manifest_ssot():
    spec = load_models_manifest()[APEX_D1_FILENAME]
    assert apex_mask.APEX_D1_SIZE == int(spec.size)
    assert apex_mask.APEX_D1_SHA256 == spec.sha256


def test_prepare_overwrite_jobs_resets_reused_and_full_top_mask(tmp_path):
    cfg = ConfigV2(mask=ConfigV2().mask.__class__(model_id=Id.MASK_FULL_TOP, manual_mode=False))
    job = batch.Job(
        pair=None,
        paths={"manifest.json": tmp_path / "m.json", "mask.png": tmp_path / "mask.png", "receipt": tmp_path / "r.json"},
        status="reused",
        previous={"manifest.json": "a", "mask.png": "b"},
        done={"manifest.json": "a"},
    )
    batch.prepare_overwrite_jobs([job], cfg)
    assert job.status == "ready"
    assert job.done == {}
    assert "mask.png" not in job.paths
    assert "mask.png" not in job.previous


def test_cli_parser_survives_none_portable_config_dir(monkeypatch):
    monkeypatch.setattr(cli, "portable_config_dir", lambda: None)
    parsed = cli.parser().parse_args(["doctor"])
    assert parsed.settings.name == "settings.json"


def test_match_lightbox_and_delegate_action_alpha():
    from PyQt6.QtCore import QRect
    from PyQt6.QtWidgets import QApplication, QWidget

    from manga_remake.ui.delegates import MatchRowDelegate
    from manga_remake.ui.lightbox import MatchLightbox

    app = QApplication.instance() or QApplication([])
    assert app is not None
    delegate = MatchRowDelegate()
    assert delegate.action_alpha == 1.0

    host = QWidget()
    host.resize(320, 240)
    closed = []
    try:
        box = MatchLightbox(host, QRect(10, 10, 80, 100), on_closed=lambda v: closed.append(v))
        assert not box.isHidden() and box.isVisibleTo(host)
        box.close()
        assert closed == [box]
    finally:
        host.close()
