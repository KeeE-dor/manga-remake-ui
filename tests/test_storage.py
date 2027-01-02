from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from manga_remake.__main__ import configured
from manga_remake.application import batch
from manga_remake.application.workflow import Workspace, match_state, read_plan, save_state
from manga_remake.domain.errors import EngineError
from manga_remake.domain.types import PageLayers
from manga_remake.storage import files


@pytest.fixture
def setup(tmp_path):
    raw, top = tmp_path/"原件", tmp_path/"翻訳"
    for folder, value in ((raw, 20), (top, 100)):
        folder.mkdir()
        Image.new("RGB", (21, 15), (value,)*3).save(folder/"一.png")
    work = Workspace(files.settings(tmp_path/"settings.json")[0], tmp_path)
    pairs, _ = work.match(raw, top, "name")
    base = np.full((15, 21, 3), 20, np.uint8)
    mask = np.full((15, 21), 255, np.uint8)
    layers = PageLayers(base, base*5, mask, None, base*5)
    work.render = Mock(return_value=SimpleNamespace(layers=layers, status=SimpleNamespace(value="completed"),
                                                  reports=(), warnings=()))
    return work, pairs, tmp_path/"输出"


@pytest.mark.parametrize("fmt", ["png", "jpg", "webp", "psd", "layers"])
def test_real_encoders_and_reuse(setup, fmt):
    work, pairs, root = setup
    work.runner.config = configured(work.runner.config, "text", fmt)
    jobs = batch.preflight(work, pairs, root)
    assert batch.execute(work, jobs, dry=True)["counts"] == {"ready": 1}
    assert batch.execute(work, jobs)["ok"]
    paths = jobs[0].paths
    meta, layers = files.open_project(paths["project"])
    np.testing.assert_array_equal(layers.flattened, work.render.return_value.layers.flattened)
    if fmt == "layers":
        assert files.read_json(paths["manifest.json"])["files"] == ["base.png","top.png","preview.png","mask.png"]
    else:
        with Image.open(paths.get("image", paths.get("psd"))) as img:
            img.load()
            assert img.size == (21, 15)
    assert batch.preflight(work, pairs, root)[0].status == "reused"
    work.runner.config = configured(work.runner.config, "bubble", fmt)
    assert batch.preflight(work, pairs, root)[0].status == "reused"
    work.runner.config = replace(work.runner.config, mask=replace(work.runner.config.mask, mask_expand_px=1))
    assert batch.preflight(work, pairs, root)[0].status == "conflict"
    work.render.assert_called_once()


def test_142_existing_outputs_no_inference(setup):
    work, pairs, root = setup
    pages = [replace(pairs[0], raw=replace(pairs[0].raw, display_name=str(i))) for i in range(142)]
    for j in batch.preflight(work, pages, root):
        j.paths["image"].write_bytes(b"old")
    jobs = batch.preflight(work, pages, root)
    result = batch.execute(work, jobs)
    assert not result["ok"] and result["counts"] == {"conflict":142}
    assert batch.execute(work, jobs, policy="skip")["ok"]
    assert all(j.paths["image"].read_bytes() == b"old" for j in jobs)
    work.render.assert_not_called()


@pytest.mark.parametrize("failure", [PermissionError, OSError, InterruptedError])
def test_partial_recovery(setup, failure, monkeypatch):
    work, pairs, root = setup
    jobs = batch.preflight(work, pairs, root)
    def fault(path, *args):
        if path.suffix == ".mrp":
            raise failure("disk")
        files.atomic(path, *args)
    monkeypatch.setattr(batch, "atomic", fault)
    assert not batch.execute(work, jobs)["ok"]
    image = jobs[0].paths["image"]
    stamp = image.stat().st_mtime_ns
    assert not files.read_json(jobs[0].paths["receipt"])["complete"]
    monkeypatch.setattr(batch, "atomic", files.atomic)
    jobs = batch.preflight(work, pairs, root)
    assert jobs[0].status == "resume" and batch.execute(work, jobs)["ok"]
    assert image.stat().st_mtime_ns == stamp


def test_cancel_after_png(setup, monkeypatch):
    work, pairs, root = setup
    token = batch.CancelToken()
    def cancel(path, *args):
        files.atomic(path, *args)
        if path.suffix == ".png":
            token.cancel()
    monkeypatch.setattr(batch, "atomic", cancel)
    jobs = batch.preflight(work, pairs, root)
    assert batch.execute(work, jobs, token=token)["counts"] == {"cancelled":1}
    assert batch.preflight(work, pairs, root)[0].status == "resume"


@pytest.mark.parametrize("action", ["copy", "reverse"])
def test_copy_race(setup, action):
    work, pairs, root = setup
    jobs = batch.preflight(work, pairs, root, action)
    target = jobs[0].paths["copy"]
    target.write_bytes(b"racer")
    assert not batch.execute(work, jobs, action)["ok"]
    assert target.read_bytes() == b"racer"
    version = batch.preflight(work, pairs, root, action, "version")
    assert version[0].paths["copy"].stem.endswith("_v2")
    jobs = batch.preflight(work, pairs, root, action, "overwrite")
    assert batch.execute(work, jobs, action, policy="overwrite")["ok"]
    assert target.read_bytes() == (pairs[0].raw if action == "reverse" else pairs[0].top).path.read_bytes()
    work.render.assert_not_called()


def test_invalid_paths(setup):
    work, pairs, root = setup
    with pytest.raises(ValueError):
        batch.preflight(work, pairs*2, root)
    with pytest.raises(ValueError):
        batch.preflight(work, pairs, pairs[0].raw.path.parent, "copy", "overwrite")


def test_settings_and_plan(setup):
    work, pairs, root = setup
    path = root/"settings.json"
    save_state(path, dict(version=2, matching=dict(future=7), new_value=True))
    cfg, obj = files.settings(path)
    state = files.config_dict(cfg, obj)
    assert state["new_value"] and state["matching"]["future"] == 7
    assert state["version"] == 2
    raw, top = pairs[0].raw.path.parent, pairs[0].top.path.parent
    for directory in (raw,top):
        (directory/"子").mkdir()
        (directory/"子"/"一.png").write_bytes((directory/"一.png").read_bytes())
    pages, _ = work.match(raw, top, "order")
    plan = root/"remake"/"match_state.json"
    save_state(plan, match_state(pages, raw, top))
    loaded = read_plan(plan)
    assert len(loaded) == 2
    jobs = batch.preflight(work, loaded, root, "copy")
    assert len({j.paths["copy"] for j in jobs}) == 2
    assert batch.execute(work, jobs, "copy")["ok"]
    pairs[0].raw.path.write_bytes(b"changed")
    with pytest.raises(EngineError):
        read_plan(plan)


@pytest.mark.parametrize("key", ["raw_region", "matched_region"])
def test_reject_partial_page_plan(setup, key):
    _, pairs, root = setup
    state = match_state(pairs, pairs[0].raw.path.parent, pairs[0].top.path.parent)
    state["items"][0][key] = "RightHalf"
    path = root / "match_state.json"
    save_state(path, state)
    with pytest.raises(ValueError, match="非整页"):
        read_plan(path, isolate=True)


def test_reject_partial_page_project(setup):
    work, pairs, root = setup
    data = files.project_bytes(work.render.return_value.layers, pairs[0].raw)
    path = root / "old.mrp"
    files.atomic(path, data.replace(b"raw_region=full", b"raw_region=left", 1))
    with pytest.raises(ValueError, match="非整页"):
        files.open_project(path)


def test_legacy_and_corrupt(setup):
    work, pairs, root = setup
    page = pairs[0].raw
    path = root/"remake_projects"/"一.mrp"
    data = files.project_bytes(work.render.return_value.layers, page, metadata={"future":"a=b"})
    files.atomic(path, data)
    assert files.project_path(root, page) == path
    assert files.open_project(path)[0]["future"] == "a=b"
    for bad in (b"", data[:-1], data+b"x", b"MRP1"+bytes([255])*4):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            files.open_project(path)
    path.write_bytes(data)
    page.path.unlink()
    with pytest.raises(FileNotFoundError):
        files.open_project(path)
    with pytest.raises(FileNotFoundError):
        files.project_bytes(work.render.return_value.layers, page)


def test_original_hash_and_legacy_warning(setup, monkeypatch):
    from struct import pack
    work, pairs, root = setup
    page = pairs[0].raw
    path = root/"page.mrp"
    data = files.project_bytes(work.render.return_value.layers, page)
    files.atomic(path, data)
    assert files.open_project(path)[0]["raw_sha256"] == page.content_fingerprint
    Image.new("RGB", (21, 15), "white").save(page.path)
    with pytest.raises(ValueError, match="original changed"):
        files.open_project(path)
    end = 8 + int.from_bytes(data[4:8], "little")
    old = data[8:end].replace(f"raw_sha256={page.content_fingerprint}\n".encode(), b"")
    path.write_bytes(b"MRP1"+pack("<I", len(old))+old+data[end:])
    log = Mock()
    monkeypatch.setattr(files, "log", log)
    assert "raw_sha256" not in files.open_project(path)[0]
    log.assert_any_call("warning", "project_original_unverified", reason="legacy_no_fingerprint")


@pytest.mark.parametrize("side", ["raw", "top"])
def test_unselected_sources_are_protected(setup, side):
    work, pairs, root = setup
    directory = getattr(pairs[0], side).path.parent
    spare = directory/"unused.png"
    spare.write_bytes(b"original")
    for target in (directory, directory/"nested"):
        with pytest.raises(ValueError):
            batch.preflight(work, pairs, target, "copy", "overwrite")
    assert spare.read_bytes() == b"original" and not (directory/"nested").exists()


@pytest.mark.parametrize("target", ["raw", "top", "image", "receipt", "project"])
def test_reuse_rechecks_files_at_execution(setup, target):
    work, pairs, root = setup
    jobs = batch.preflight(work, pairs, root)
    assert batch.execute(work, jobs)["ok"]
    jobs = batch.preflight(work, pairs, root)
    assert jobs[0].status == "reused"
    if target in ("raw", "top"):
        getattr(pairs[0], target).path.write_bytes(b"changed")
        assert batch.preflight(work, pairs, root)[0].status == "failed"
    elif target == "image":
        jobs[0].paths[target].unlink()
    else:
        jobs[0].paths[target].write_bytes(b"modified")
    result = batch.execute(work, jobs, policy="skip")
    assert not result["ok"] and result["counts"] == {"failed":1}
    work.render.assert_called_once()


def test_cli_142_pages_isolates_stale_input(tmp_path):
    from manga_remake.__main__ import parser, run
    raw, top = tmp_path/"base", tmp_path/"top"
    for folder in (raw, top):
        folder.mkdir()
        for n in range(1, 143):
            Image.new("RGB", (3, 3), (n,)*3).save(folder/f"{n:03}.png")
    work = Workspace(files.settings(tmp_path/"empty.json")[0], tmp_path)
    pairs, _ = work.match(raw, top, "name")
    plan = tmp_path/"plan.json"
    save_state(plan, match_state(pairs, raw, top))
    (top/"071.png").unlink()
    dest = tmp_path/"out"
    args = parser().parse_args(["render", "--plan", str(plan), "--action", "copy", "--out", str(dest),
                                "--settings", str(tmp_path/"empty.json"), "--models", str(tmp_path)])
    result = run(args)
    assert not result["ok"] and result["counts"] == {"completed":141, "failed":1}
    assert result["rows"][70]["code"] == "input_changed" and not (dest/"071.png").exists()
    assert (dest/"142.png").read_bytes() == (top/"142.png").read_bytes()


def test_versioned_full_top_skips_existing_edited_mask(setup):
    from manga_remake.domain.config import AlgorithmId

    work, pairs, root = setup
    cfg = configured(work.runner.config, "text", "layers")
    work.runner.config = replace(cfg, mask=replace(cfg.mask, model_id=AlgorithmId.MASK_FULL_TOP,
                                                 manual_mode=False))
    pair = pairs[0]
    edits = {pair.raw.page_id: replace(work.render.return_value.layers, edit_version=1)}
    first, = batch.preflight(work, pairs, root, edits=edits)
    mask = first.paths["mask.png"]
    mask.write_bytes(b"keep")
    job, = batch.preflight(work, pairs, root, policy="version", edits=edits)
    assert job.status == "ready" and job.paths["mask.png"] != mask
    assert batch.execute(work, [job])["ok"]
    assert mask.read_bytes() == b"keep"


@pytest.mark.parametrize("damage", ["missing", "changed", "none"])
def test_full_top_preflight_checks_autosaved_layer_mask(setup, damage):
    from manga_remake.domain.config import AlgorithmId

    work, pairs, root = setup
    cfg = configured(work.runner.config, "text", "layers")
    work.runner.config = replace(cfg, mask=replace(cfg.mask, model_id=AlgorithmId.MASK_FULL_TOP,
                                                 manual_mode=False))
    base, = batch.preflight(work, pairs, root)
    edits = {pairs[0].raw.page_id: replace(work.render.return_value.layers, edit_version=1)}
    job, = batch.preflight(work, pairs, root, edits=edits)
    job.editor_base_key = base.key
    assert batch.execute(work, [job])["ok"]
    mask = job.paths["mask.png"]
    if damage == "missing":
        mask.unlink()
    elif damage == "changed":
        mask.write_bytes(b"changed")
    check, = batch.preflight(work, pairs, root)
    assert check.status == ("reused" if damage == "none" else "conflict")
    if damage == "none":
        mask.write_bytes(b"changed after preflight")
        with pytest.raises(FileExistsError):
            batch.verify_reused(check)


def test_manual_export_preserves_edits_on_next_batch(setup):
    work, pairs, root = setup
    edits = {pairs[0].raw.page_id: replace(work.render.return_value.layers, edit_version=1)}
    job, = batch.preflight(work, pairs, root, edits=edits)
    assert batch.execute(work, [job])["ok"]
    again, = batch.preflight(work, pairs, root)
    assert again.status == "reused"
    assert batch.execute(work, [again])["ok"]
    work.render.assert_not_called()


@pytest.mark.parametrize("invalid", [{"version": "unsupported"}, {"complete": "false"}])
def test_invalid_receipt_header_cannot_authorize_reuse(setup, invalid):
    work, pairs, root = setup
    job, = batch.preflight(work, pairs, root)
    assert batch.execute(work, [job])["ok"]
    receipt = job.paths["receipt"]
    receipt.write_bytes(files.json_bytes({**files.read_json(receipt), **invalid}))
    check, = batch.preflight(work, pairs, root)
    assert check.status == "conflict"
