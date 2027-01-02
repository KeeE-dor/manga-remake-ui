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
    work.runner.config = configured(work.runner.config, "apex", fmt)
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
    work.runner.config = configured(work.runner.config, None, fmt)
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
    cfg = configured(work.runner.config, "apex", "layers")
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
    cfg = configured(work.runner.config, "apex", "layers")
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


@pytest.mark.parametrize("bad_level", [-1, 10, True])
def test_config_rejects_invalid_png_compress_level(bad_level):
    from manga_remake.domain.config import ConfigV2, OutputConfig, load_config_dict

    with pytest.raises(EngineError):
        ConfigV2(output=OutputConfig(png_compress_level=bad_level))
    with pytest.raises(EngineError):
        load_config_dict({"version": 2, "output": {"png_compress_level": bad_level}})


def test_signature_scopes_models_to_active_render_config(tmp_path):
    from manga_remake.domain.config import AlgorithmId, ConfigV2

    for name in (
        "apexD1.safetensors",
        "roma.pt",
        "xfeat_backbone.onnx",
        "xfeat_backbone.onnx.data",
        "dinov2_vits14.onnx",
        "matcher_resnet50.onnx",
    ):
        (tmp_path / name).write_bytes(b"v1-" + name.encode())

    work = SimpleNamespace(models=tmp_path, runner=SimpleNamespace(config=ConfigV2()))
    base_sig = batch._signature(work, "render")
    # Matcher models are never part of the render signature.
    (tmp_path / "dinov2_vits14.onnx").write_bytes(b"changed")
    (tmp_path / "matcher_resnet50.onnx").write_bytes(b"changed")
    assert batch._signature(work, "render") == base_sig
    assert batch._render_model_names(work.runner.config) == ("apexD1.safetensors", "roma.pt")

    # MASK_FULL_TOP with DIRECT_RESIZE hashes zero models.
    full_top_cfg = replace(
        ConfigV2(),
        mask=replace(ConfigV2().mask, model_id=AlgorithmId.MASK_FULL_TOP),
    )
    assert batch._render_model_names(full_top_cfg) == ()
    work.runner.config = full_top_cfg
    full_sig = batch._signature(work, "render")
    (tmp_path / "apexD1.safetensors").write_bytes(b"changed-apex")
    assert batch._signature(work, "render") == full_sig

    # ALIGN_XFEAT_HOMOGRAPHY includes xfeat + companion.
    xfeat_cfg = replace(
        ConfigV2(),
        align=replace(ConfigV2().align, algorithm_id=AlgorithmId.ALIGN_XFEAT_HOMOGRAPHY),
    )
    assert batch._render_model_names(xfeat_cfg) == (
        "apexD1.safetensors",
        "roma.pt",
        "xfeat_backbone.onnx",
        "xfeat_backbone.onnx.data",
    )


def test_export_edge_cases_and_preencoded_mrp_reuse(setup, monkeypatch):
    import json
    from manga_remake import export
    from manga_remake.domain.config import AlgorithmId, OutputConfig

    work, pairs, root = setup
    layers = work.render.return_value.layers

    # PSD > 30000 limit
    oversized = np.zeros((30001, 1, 3), np.uint8)
    with pytest.raises(ValueError, match="PSD dimensions exceed"):
        export.psd(PageLayers(oversized, oversized, None, None, oversized))

    # Unsupported format
    with pytest.raises(ValueError, match="Unsupported output"):
        export.encode(layers.base, "bmp", OutputConfig())

    # layered with mask=None
    no_mask_layers = PageLayers(layers.base, layers.top, None, None, layers.flattened)
    parts = dict(export.layered(no_mask_layers, OutputConfig(exporter_id=AlgorithmId.EXPORT_LAYERED_DIR)))
    assert list(parts) == ["base.png", "top.png", "preview.png", "manifest.json"]
    assert json.loads(parts["manifest.json"])["files"] == ["base.png", "top.png", "preview.png"]

    # layered(compress=1) + project_bytes preencoded reuse yields identical decoded MRP layers
    work.runner.config = replace(
        configured(work.runner.config, "apex", "layers"),
        output=replace(configured(work.runner.config, "apex", "layers").output, png_compress_level=1),
    )
    job, = batch.preflight(work, pairs, root)
    encode_calls = []
    real_image_bytes = files.image_bytes

    def spy_image_bytes(array, fmt="PNG", **kwargs):
        encode_calls.append(kwargs.get("compress_level"))
        return real_image_bytes(array, fmt, **kwargs)

    monkeypatch.setattr(files, "image_bytes", spy_image_bytes)
    monkeypatch.setattr(export, "image_bytes", spy_image_bytes)
    artifacts = dict(batch._artifacts(job, layers, work.runner.config, "render"))
    # 4 PNGs from layered (base, top, preview, mask) + 0 redundant encodes in project_bytes
    assert len(encode_calls) == 4
    mrp_path = root / "reused.mrp"
    files.atomic(mrp_path, artifacts["project"])
    _, decoded = files.open_project(mrp_path)
    np.testing.assert_array_equal(decoded.base, layers.base)
    np.testing.assert_array_equal(decoded.top, layers.top)
    np.testing.assert_array_equal(decoded.mask, layers.mask)
    np.testing.assert_array_equal(decoded.flattened, layers.flattened)

    # compress_level != 1 must NOT reuse preencoded bytes in project_bytes
    encode_calls.clear()
    work.runner.config = replace(
        work.runner.config,
        output=replace(work.runner.config.output, png_compress_level=6),
    )
    dict(batch._artifacts(job, layers, work.runner.config, "render"))
    assert encode_calls.count(6) == 4 and encode_calls.count(1) == 2


def test_open_project_single_read_mismatch(setup, monkeypatch):
    work, pairs, root = setup
    page = pairs[0].raw
    mrp_path = root / "single_read.mrp"
    files.atomic(mrp_path, files.project_bytes(work.render.return_value.layers, page))
    Image.new("RGB", (21, 15), "white").save(page.path)
    monkeypatch.setattr(files, "digest", lambda *_a: pytest.fail("redundant digest() read"))
    with pytest.raises(ValueError, match="工程原图内容已改变"):
        files.open_project(mrp_path)


def test_flow_lookahead_skips_reused_excluded_and_custom_renderer(tmp_path, monkeypatch):
    from manga_remake.application import flow as flow_mod
    from manga_remake.domain.config import ConfigV2
    from manga_remake.domain.types import PageBusinessStatus, PageOutcome, VersionGuard
    from manga_remake.pipeline import CancelToken

    raw, top = tmp_path / "raw", tmp_path / "top"
    raw.mkdir()
    top.mkdir()
    for name in ("01.png", "02.png", "03.png", "04.png"):
        Image.new("RGB", (12, 12), (20, 30, 40)).save(raw / name)
        Image.new("RGB", (12, 12), (120, 130, 140)).save(top / name)

    work = Workspace(ConfigV2(), tmp_path)
    pairs, _ = work.match(raw, top, "name")
    base = np.full((12, 12, 3), 20, np.uint8)
    mask = np.full((12, 12), 255, np.uint8)
    layers = PageLayers(base, base, mask, None, base)
    work.render_inputs = lambda pair, token, inputs: PageOutcome(
        pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard("r", 1, 0), layers=layers
    )

    jobs = batch.preflight(work, pairs, tmp_path / "out")
    # 01: excluded, 02: reused, 03: custom renderer, 04: normal ready
    jobs[0].status = "excluded"
    batch.commit(jobs[1], batch._artifacts(jobs[1], layers, work.runner.config, "render"), CancelToken())
    jobs[1] = batch.preflight(work, pairs, tmp_path / "out")[1]
    assert jobs[1].status == "reused"
    jobs[2].renderer = lambda pair, token: PageOutcome(
        pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard("r", 1, 0), layers=layers
    )

    decoded_names = []
    real_decode = flow_mod.decode

    def spy_decode(pair):
        decoded_names.append(pair.raw.display_name)
        return real_decode(pair)

    monkeypatch.setattr(flow_mod, "decode", spy_decode)
    res = flow_mod.Flow().run(work, jobs, "fail", CancelToken(), lambda *_a: None)
    assert res["ok"]
    assert decoded_names == ["04"]


def test_cli_render_routes_non_dry_render_through_flow(tmp_path, monkeypatch):
    import manga_remake.__main__ as cli_main
    from manga_remake.application.flow import Flow

    raw, top = tmp_path / "raw", tmp_path / "top"
    raw.mkdir()
    top.mkdir()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(raw / "01.png")
    Image.new("RGB", (8, 8), (40, 50, 60)).save(top / "01.png")
    work = Workspace(files.settings(tmp_path / "s.json")[0], tmp_path)
    pairs, _ = work.match(raw, top, "name")
    plan = tmp_path / "plan.json"
    save_state(plan, match_state(pairs, raw, top))

    calls = []
    monkeypatch.setattr(
        Flow,
        "run",
        lambda self, w, j, policy, token, notify: calls.append(("flow", policy)) or {"ok": True, "counts": {}},
    )
    monkeypatch.setattr(
        cli_main,
        "execute",
        lambda w, j, action, dry, policy: calls.append(("execute", action, dry)) or {"ok": True, "counts": {}},
    )

    base_cmd = ["render", "--plan", str(plan), "--out", str(tmp_path / "out"),
                "--settings", str(tmp_path / "s.json"), "--models", str(tmp_path)]
    assert cli_main.run(cli_main.parser().parse_args(base_cmd))["ok"]
    assert cli_main.run(cli_main.parser().parse_args([*base_cmd, "--dry-run"]))["ok"]
    assert cli_main.run(cli_main.parser().parse_args([*base_cmd, "--action", "copy"]))["ok"]
    assert calls == [
        ("flow", "fail"),
        ("execute", "render", True),
        ("execute", "copy", False),
    ]


def _decode_packbits_row(buf: bytes, start: int, byte_count: int, width: int) -> np.ndarray:
    pos = start
    end = start + byte_count
    row = bytearray()
    while pos < end:
        hdr = buf[pos]
        pos += 1
        n = hdr if hdr < 128 else hdr - 256
        if 0 <= n <= 127:
            lit_len = n + 1
            assert pos + lit_len <= end
            row.extend(buf[pos : pos + lit_len])
            pos += lit_len
        elif -127 <= n <= -1:
            assert pos < end
            row.extend((buf[pos],) * (1 - n))
            pos += 1
        # n == -128 is a PackBits no-op
    assert pos == end
    assert len(row) == width
    return np.frombuffer(bytes(row), dtype=np.uint8)


def _decode_packbits_channel(
    buf: bytes, offset: int, row_lengths: bytes, h: int, w: int
) -> tuple[np.ndarray, int]:
    from struct import unpack_from

    counts = unpack_from(f">{h}H", row_lengths, 0)
    rows = []
    cursor = offset
    for count in counts:
        rows.append(_decode_packbits_row(buf, cursor, count, w))
        cursor += count
    return np.vstack(rows), cursor


def _parse_psd_v1(data: bytes) -> dict:
    from struct import unpack_from

    sig, version, channels, h, w, depth, color_mode = unpack_from(">4sH6xHIIHH", data, 0)
    assert sig == b"8BPS"
    assert version == 1
    assert data[6:12] == b"\x00" * 6
    assert (channels, depth, color_mode) == (3, 8, 3)

    (color_len,) = unpack_from(">I", data, 26)
    (res_len,) = unpack_from(">I", data, 30)
    assert (color_len, res_len) == (0, 0)

    (lm_len,) = unpack_from(">I", data, 34)
    lm_end = 38 + lm_len
    (layer_info_len,) = unpack_from(">I", data, 38)
    assert layer_info_len % 2 == 0
    layer_info_start = 42
    layer_info_end = layer_info_start + layer_info_len
    (layer_count,) = unpack_from(">h", data, layer_info_start)
    assert layer_count == 3

    pos = layer_info_start + 2
    records = []
    for _ in range(layer_count):
        top, left, bottom, right, num_ch = unpack_from(">4iH", data, pos)
        assert (top, left, bottom, right) == (0, 0, h, w)
        pos += 18
        ch_meta = []
        for _ in range(num_ch):
            ch_id, ch_len = unpack_from(">hI", data, pos)
            pos += 6
            ch_meta.append((ch_id, ch_len))
        assert data[pos : pos + 8] == b"8BIMnorm"
        opacity = data[pos + 8]
        pos += 12
        (extra_len,) = unpack_from(">I", data, pos)
        pos += 4
        extra_end = pos + extra_len
        (mask_len,) = unpack_from(">I", data, pos)
        pos += 4 + mask_len
        (blend_len,) = unpack_from(">I", data, pos)
        pos += 4 + blend_len
        pascal_len = data[pos]
        ascii_name = data[pos + 1 : pos + 1 + pascal_len]
        pos += (1 + pascal_len + 3) & ~3
        assert data[pos : pos + 8] == b"8BIMluni"
        (luni_len,) = unpack_from(">I", data, pos + 8)
        (u_chars,) = unpack_from(">I", data, pos + 12)
        unicode_name = data[pos + 16 : pos + 16 + u_chars * 2].decode("utf-16be")
        assert pos + 12 + luni_len == extra_end
        pos = extra_end
        records.append((ascii_name, unicode_name, opacity, ch_meta))

    assert [(a, u, op, [cid for cid, _ in meta]) for a, u, op, meta in records] == [
        (b"OriginalHD", "高清原图", 255, [0, 1, 2]),
        (b"OverlayMask", "汉化覆盖蒙版", 0, [0, 1, 2, -2]),
        (b"TranslatedOverlay", "汉化覆盖层", 255, [0, 1, 2, -2]),
    ]

    decoded_layers = {}
    for ascii_name, _, _, ch_meta in records:
        layer_channels = {}
        for ch_id, ch_len in ch_meta:
            ch_start = pos
            (comp,) = unpack_from(">H", data, pos)
            assert comp == 1
            row_lengths = data[pos + 2 : pos + 2 + 2 * h]
            plane, pos = _decode_packbits_channel(data, pos + 2 + 2 * h, row_lengths, h, w)
            assert pos - ch_start == ch_len
            layer_channels[ch_id] = plane
        decoded_layers[ascii_name] = layer_channels

    pad_len = layer_info_end - pos
    assert pad_len in (0, 1)
    assert data[pos:layer_info_end] == b"\x00" * pad_len
    (global_mask_len,) = unpack_from(">I", data, layer_info_end)
    assert global_mask_len == 0
    assert layer_info_end + 4 == lm_end

    (comp_flag,) = unpack_from(">H", data, lm_end)
    assert comp_flag == 1
    table_start = lm_end + 2
    cursor = table_start + 3 * 2 * h
    comp_channels = []
    for c in range(3):
        row_lengths = data[table_start + c * 2 * h : table_start + (c + 1) * 2 * h]
        plane, cursor = _decode_packbits_channel(data, cursor, row_lengths, h, w)
        comp_channels.append(plane)
    assert cursor == len(data)
    return {"layers": decoded_layers, "composite": np.stack(comp_channels, axis=-1)}


def _assert_psd_roundtrip(layers: PageLayers):
    import io
    from manga_remake import export
    from manga_remake.storage.files import opaque_mask

    data = export.psd(layers)
    parsed = _parse_psd_v1(data)
    expected_mask = opaque_mask(layers)

    orig = parsed["layers"][b"OriginalHD"]
    ov_mask = parsed["layers"][b"OverlayMask"]
    trans = parsed["layers"][b"TranslatedOverlay"]

    for c in range(3):
        assert np.array_equal(orig[c], layers.base[..., c])
        assert np.array_equal(ov_mask[c], expected_mask)
        assert np.array_equal(trans[c], layers.top[..., c])
    assert np.array_equal(ov_mask[-2], expected_mask)
    assert np.array_equal(trans[-2], expected_mask)
    assert np.array_equal(parsed["composite"], layers.flattened)

    with Image.open(io.BytesIO(data)) as img:
        pil_rgb = np.asarray(img.convert("RGB"))
    assert np.array_equal(pil_rgb, layers.flattened)
    return data


def test_psd_packbits_full_color_strict_roundtrip():
    rng = np.random.default_rng(42)
    h, w = 97, 131
    y, x = np.mgrid[0:h, 0:w]
    base = np.empty((h, w, 3), dtype=np.uint8)
    base[..., 0] = (x * 2 + y) % 256
    base[..., 1] = ((x // 8 + y // 8) % 2) * 200 + 20
    base[..., 2] = rng.integers(0, 256, size=(h, w), dtype=np.uint8)

    top = np.empty((h, w, 3), dtype=np.uint8)
    top[..., 0] = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    top[..., 1] = np.where((x % 13) < 6, 255, 17)
    top[..., 2] = (y * 3) % 256

    mask = np.where(y < 30, 0, np.where(y < 60, (x * 2) % 256, 255)).astype(np.uint8)
    flattened = np.clip(
        (base.astype(np.uint16) * (255 - mask[..., None]) + top.astype(np.uint16) * mask[..., None]) // 255,
        0,
        255,
    ).astype(np.uint8)
    _assert_psd_roundtrip(PageLayers(base, top, mask, None, flattened))


def test_psd_packbits_grayscale_deduplication(monkeypatch):
    from manga_remake import export

    rng = np.random.default_rng(7)
    h, w = 64, 80
    base_g = np.where((np.arange(w)[None, :] // 16) % 2 == 0, 240, 30).astype(np.uint8)
    base_g = np.broadcast_to(base_g, (h, w)).copy()
    top_g = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    mask = np.where(np.arange(h)[:, None] < 32, 0, 255).astype(np.uint8)
    mask = np.broadcast_to(mask, (h, w)).copy()
    flat_g = np.where(mask > 0, top_g, base_g)

    base = np.repeat(base_g[..., None], 3, axis=-1)
    top = np.repeat(top_g[..., None], 3, axis=-1)
    flattened = np.repeat(flat_g[..., None], 3, axis=-1)

    encode_calls = []
    real_pack = export._packbits_plane

    def spy_pack(plane):
        encode_calls.append(plane.shape)
        return real_pack(plane)

    monkeypatch.setattr(export, "_packbits_plane", spy_pack)
    _assert_psd_roundtrip(PageLayers(base, top, mask, None, flattened))
    # Only 4 unique planes (base_g, top_g, flat_g, mask) instead of 14 channels.
    assert len(encode_calls) == 4


@pytest.mark.parametrize("shape", [(1, 1), (1, 17), (17, 1)])
def test_psd_packbits_edge_dimensions_and_none_mask(shape):
    rng = np.random.default_rng(123)
    h, w = shape
    base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    top = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    flattened = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    _assert_psd_roundtrip(PageLayers(base, top, None, None, flattened))


def test_parse_tiff_strips_supports_big_endian_mm_inline_and_offset():
    from struct import pack
    from manga_remake.export import _parse_tiff_strips

    # Big-endian ("MM") single-row TIFF with inline SHORT tags (count=1, <= 4 bytes)
    mm_inline = (
        b"MM" + pack(">HI", 42, 8)
        + pack(">H", 2)
        + pack(">HHI", 273, 3, 1) + pack(">HH", 64, 0)
        + pack(">HHI", 279, 3, 1) + pack(">HH", 9, 0)
        + pack(">I", 0)
    )
    assert _parse_tiff_strips(mm_inline, 1) == ((64,), (9,))

    # Big-endian ("MM") multi-row TIFF with offset-referenced LONG arrays (count=3, > 4 bytes)
    ifd_start = 8
    array_offset = ifd_start + 2 + 2 * 12 + 4
    mm_offset = (
        b"MM" + pack(">HI", 42, ifd_start)
        + pack(">H", 2)
        + pack(">HHI", 273, 4, 3) + pack(">I", array_offset)
        + pack(">HHI", 279, 4, 3) + pack(">I", array_offset + 12)
        + pack(">I", 0)
        + pack(">3I", 100, 110, 125)
        + pack(">3I", 10, 15, 8)
    )
    assert _parse_tiff_strips(mm_offset, 3) == ((100, 110, 125), (10, 15, 8))


def test_psd_packbits_manga_page_compression_ratio():
    h, w = 1024, 768
    base = np.full((h, w, 3), 255, dtype=np.uint8)
    base[100:400, 80:300] = 0
    base[520:900, 350:680] = 16
    top = np.full((h, w, 3), 255, dtype=np.uint8)
    top[120:380, 110:270] = 0
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[100:400, 80:300] = 255
    flattened = np.where(mask[..., None] > 0, top, base)

    data = _assert_psd_roundtrip(PageLayers(base, top, mask, None, flattened))
    raw_bytes = 14 * h * w
    assert len(data) * 3 <= raw_bytes
