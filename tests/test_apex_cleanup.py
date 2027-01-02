"""Regression checks for retired segmentation paths and apexD1 migration."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from manga_remake import inference
from manga_remake.__main__ import configured
from manga_remake.application.batch import _signature
from manga_remake.domain.config import AlgorithmId, ConfigV2, RETIRED_SETTINGS, load_config_dict
from manga_remake.inference.manifest import ModelSpec, verify_model_file
from manga_remake.layout.apex_mask import APEX_D1_FILENAME, resolve_apex_weights
from manga_remake.pipeline.operations import OWNERS
from manga_remake.pipeline.plan import BUILTINS, apply_preset, compile_plan, export_preset
from manga_remake.storage.files import config_dict, read_json


def test_only_live_capabilities_are_advertised():
    assert "LayoutPageResult" not in inference.__all__
    assert {k for k in OWNERS if k.startswith(("ctd.", "mask."))} == {"mask.modify", "mask.observe"}
    assert "align.prior" not in OWNERS
    builtins = [m["implementation"] for m in BUILTINS.describe() if m["slot"] == "mask.coverage"]
    assert builtins == ["builtin.apex_d1"]


@pytest.mark.parametrize("legacy", ["builtin.text_only", "builtin.plain_bubble"])
def test_legacy_aliases_use_one_plan(legacy, capsys):
    preset = read_json(Path(__file__).parents[1] / "presets/apex.json")
    expected = apply_preset(ConfigV2(), preset)
    row = preset["overrides"][0]
    row.update(implementation=legacy, params={"model_id": "mask.hybrid_text_bubble", "tile_size": 0})
    actual = apply_preset(ConfigV2(), preset)
    assert actual.mask.model_id == AlgorithmId.MASK_APEX_D1
    assert compile_plan(actual).digest == compile_plan(expected).digest
    assert export_preset(actual, "new", include_params=True) == export_preset(expected, "new", include_params=True)
    for mode in ("text", "bubble", "apex"):
        assert configured(ConfigV2(), mode, None).mask == expected.mask
    assert "legacy_mask_preset_migrated" in capsys.readouterr().err


@pytest.mark.parametrize("model_id", [AlgorithmId.MASK_BLANK_PROJECT, AlgorithmId.MASK_FULL_TOP])
def test_legacy_modes_preserve_explicit_project_modes(model_id):
    default = ConfigV2()
    cfg = replace(default, mask=replace(default.mask, model_id=model_id))
    for mode in ("text", "bubble"):
        assert configured(cfg, mode, None).mask == cfg.mask
    assert configured(cfg, "apex", None).mask == default.mask


def test_stale_fields_do_not_leak_back_into_settings():
    original = {"version": 2, "mask": {"tile_size": "bad", "mask_coverage": "PlainBubble",
                                       "other": 42, "mask_expand_px": 3},
                "resource": {"koharu_percent": 123}}
    saved = config_dict(load_config_dict(original), original)
    assert saved["mask"]["other"] == 42 and saved["mask"]["mask_expand_px"] == 3
    for key, retired in RETIRED_SETTINGS.items():
        assert retired.isdisjoint(saved[key])


def test_apex_override_is_shared_by_diagnostics_and_receipts(tmp_path, monkeypatch):
    import hashlib

    work = SimpleNamespace(models=tmp_path, runner=SimpleNamespace(config=ConfigV2()))
    override = tmp_path / "override.safetensors"
    monkeypatch.setenv("MANGA_APEX_D1_WEIGHTS", str(override))
    override.write_bytes(b"first")
    before = _signature(work, "render")
    assert resolve_apex_weights(tmp_path) == override
    spec = ModelSpec(APEX_D1_FILENAME, 5, hashlib.sha256(b"first").hexdigest())
    assert verify_model_file(tmp_path, APEX_D1_FILENAME, {APEX_D1_FILENAME: spec}).ok
    (tmp_path / APEX_D1_FILENAME).write_bytes(b"unused")
    assert _signature(work, "render") == before
    override.write_bytes(b"second")
    assert _signature(work, "render") != before


def test_default_apex_checkpoints_stay_compatible(tmp_path, monkeypatch):
    # Frozen p6.1 receipt keys from the apexD1-only baseline, independent of installed models.
    monkeypatch.setattr("manga_remake.application.batch.load_models_manifest", lambda: {})
    work = SimpleNamespace(models=tmp_path, runner=SimpleNamespace(config=ConfigV2()))
    assert _signature(work, "render") == "7e12dd42d761336bf5097fc9e62f6fbf952965f4c18af94822171940cee6ad9c"
    assert _signature(work, "copy") == "f520d998facd6a800f984e4d370fee3c2907a0533191f21bb3eff005bb6d213c"
    work.runner.config = replace(work.runner.config, mask=replace(work.runner.config.mask, mask_expand_px=2))
    assert _signature(work, "render") != "7e12dd42d761336bf5097fc9e62f6fbf952965f4c18af94822171940cee6ad9c"
