"""Regression checks for retired segmentation paths and apexD1 migration."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from manga_remake import inference
from manga_remake.__main__ import configured
from manga_remake.application.batch import _signature
from manga_remake.domain.config import ConfigV2, RETIRED_SETTINGS, load_config_dict
from manga_remake.inference.manifest import ModelSpec, verify_model_file
from manga_remake.layout.apex_mask import APEX_D1_FILENAME, resolve_apex_weights
from manga_remake.pipeline.operations import OWNERS
from manga_remake.pipeline.plan import BUILTINS, apply_preset
from manga_remake.storage.files import config_dict, read_json


def test_only_live_capabilities_are_advertised():
    assert "LayoutPageResult" not in inference.__all__
    assert {k for k in OWNERS if k.startswith(("ctd.", "mask."))} == {"mask.modify", "mask.observe"}
    assert "align.prior" not in OWNERS
    builtins = [m["implementation"] for m in BUILTINS.describe() if m["slot"] == "mask.coverage"]
    assert builtins == ["builtin.apex_d1"]


@pytest.mark.parametrize("legacy", ["builtin.text_only", "builtin.plain_bubble"])
def test_retired_mask_presets_are_rejected(legacy):
    preset = read_json(Path(__file__).parents[1] / "presets/apex.json")
    assert apply_preset(ConfigV2(), preset).mask == ConfigV2().mask
    preset["overrides"][0]["implementation"] = legacy
    with pytest.raises(ValueError):
        apply_preset(ConfigV2(), preset)


@pytest.mark.parametrize("mode", ["text", "bubble"])
def test_retired_modes_are_rejected(mode):
    with pytest.raises(ValueError):
        configured(ConfigV2(), mode, None)


@pytest.mark.parametrize("model", ["mask.hybrid_text_bubble", "mask.comic_text_detector", "mask.bubble_unet"])
def test_retired_models_are_rejected(model):
    from manga_remake.domain.errors import EngineError
    with pytest.raises(EngineError):
        load_config_dict({"version": 2, "mask": {"model_id": model}})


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
