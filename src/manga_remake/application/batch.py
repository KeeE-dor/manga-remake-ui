"""Plan all destinations before inference, then commit each verified artifact."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .workflow import PlanFailure
from ..domain.config import AlgorithmId as Id
from ..domain.errors import EngineError, ErrorCode, FATAL_BATCH_CODES, PipelineStage
from ..pipeline.plan import BUILTINS, compile_plan
from ..inference.manifest import APEX_D1_FILENAME, compute_sha256_cached, model_path
from ..pipeline import CancelToken, NoopCache
from ..storage.files import atomic, config_dict, digest, json_bytes, log, project_bytes, read_json

VERSION = "p6.1"


@dataclass
class Job:
    pair: object
    paths: dict = field(default_factory=dict)
    status: str = "ready"
    key: str = ""
    previous: dict = field(default_factory=dict)
    done: dict = field(default_factory=dict)
    detail: str = ""
    edited: object = None
    renderer: object = None
    writer: object = None
    snapshot: object = None
    editor_base_key: str = ""


def _paths(pair, root, cfg, action, suffix):
    a, b = pair.raw, pair.top
    if action == "reverse":
        a, b = b, a
    rel = Path(a.relative_path).parent
    stem = a.display_name + suffix
    if action != "render":
        ext = b.path.suffix
        outputs = {"copy": root / rel / (stem + ext)}
    else:
        outputs = _render_paths(root / "remake", rel, stem, cfg)
    outputs["receipt"] = root / "remake" / "checkpoints" / action / rel / (stem + ".json")
    return outputs


def _render_paths(root, rel, stem, cfg):
    output = cfg.output
    if output.exporter_id == Id.EXPORT_LAYERED_DIR:
        names = ["base.png", "top.png", "preview.png", "manifest.json"]
        if cfg.mask.manual_mode or cfg.mask.model_id != Id.MASK_FULL_TOP:
            names.insert(2, "mask.png")
        outputs = {name: root / "remake_layers" / rel / stem / name for name in names}
    elif output.exporter_id == Id.EXPORT_NATIVE_PSD:
        outputs = {"psd": root / "remake_psd" / rel / (stem + ".psd")}
    else:
        ext = output.output_format.value.lower()
        outputs = {"image": root / "remake_output" / rel / f"{stem}.{ext}"}
    outputs["project"] = root / "remake_projects" / rel / (stem + ".mrp")
    return outputs


def _render_model_names(cfg) -> tuple[str, ...]:
    mk = cfg.mask
    manual = mk.manual_mode or mk.model_id == Id.MASK_BLANK_PROJECT
    full_top = mk.model_id == Id.MASK_FULL_TOP and not manual
    names: list[str] = []
    if not full_top and (not manual or mk.roma_refine):
        names.append(APEX_D1_FILENAME)
    if not full_top and mk.roma_refine:
        names.append("roma.pt")
    if cfg.align.algorithm_id != Id.ALIGN_DIRECT_RESIZE:
        names.extend(("xfeat_backbone.onnx", "xfeat_backbone.onnx.data"))
    return tuple(names)


def _signature(work, action):
    cfg = config_dict(work.runner.config)
    cfg.pop("desktop", None)
    cfg["output"].pop("conflict_policy")
    cfg["output"].pop("overwrite_existing_remake")
    models = {}
    if action == "render":
        cfg["page_plan_digest"] = compile_plan(work.runner.config).digest
        cfg["encoder_version"] = BUILTINS.resolve("export", work.runner.config.output.exporter_id).version
        for name in _render_model_names(work.runner.config):
            path = model_path(work.models, name)
            models[name] = compute_sha256_cached(path)[1] if path.is_file() else None
    return sha256(json_bytes([VERSION, action, cfg, models])).hexdigest()


def _key(pair, signature):
    inputs = [(str(p.path.resolve()), p.region.value, p.content_fingerprint) for p in (pair.raw, pair.top)]
    return sha256(json_bytes([signature, inputs])).hexdigest()


def edited_key(key, layers):
    stamp = sha256(layers.mask).hexdigest() + sha256(layers.top).hexdigest()
    return sha256((key + stamp).encode()).hexdigest()


def _input_roots(pairs):
    roots = set()
    for pair in pairs:
        if isinstance(pair, PlanFailure):
            roots.update(pair.roots)
            continue
        for page in (pair.raw, pair.top):
            if page:
                roots.add(page.path.parents[len(Path(page.relative_path).parts) - 1])
    return {p.resolve() for p in roots}


def _safe(root, path, inputs):
    resolved = path.resolve()
    if (not resolved.is_relative_to(root) or path.is_symlink()
            or any(resolved.is_relative_to(p) for p in inputs)):
        raise ValueError(f"目标与输入重合或越界 {path.name}")
    if path.exists() and not path.is_file():
        raise FileExistsError(path.name)


def _inspect(job, overwrite):
    job.previous = {k: digest(p) for k, p in job.paths.items() if p.is_file()}
    if not job.previous:
        return
    record = {}
    if "receipt" in job.previous:
        try:
            record = read_json(job.paths["receipt"])
            if (record.get("version") != VERSION or not isinstance(record.get("complete"), bool)
                    or not isinstance(record.get("key"), str) or not record["key"]):
                record = {}
                log("warning", "invalid_checkpoint", reason="invalid_header")
        except ValueError:
            log("warning", "invalid_checkpoint", reason="invalid_json")
    extra_mask = None
    matches = record.get("key") == job.key
    if job.edited is None and record.get("complete") and record.get("editor_base_key") == job.key:
        # Preserve manual edits on a subsequent batch with unchanged inputs/settings.
        matches = all(k in job.previous for k in job.paths)
        # An edited full-top export has an extra mask absent from the unedited plan.
        files = record.get("files")
        if ("manifest.json" in job.paths and "mask.png" not in job.paths
                and isinstance(files, dict) and "mask.png" in files):
            mask = job.paths["manifest.json"].with_name("mask.png")
            matches = (matches and not mask.is_symlink() and mask.is_file()
                       and digest(mask) == files["mask.png"])
            extra_mask = mask
    expected = record.get("files", {}) if matches else {}
    present = {k: v for k, v in job.previous.items() if k != "receipt"}
    if matches and record.get("complete") is False and isinstance(record.get("baseline"), dict):
        baseline = record["baseline"]
        if isinstance(expected, dict) and all(
            (k in expected and present.get(k) == expected[k])
            or ((k not in expected or k == record.get("pending")) and present.get(k) == baseline.get(k))
            for k in job.paths if k != "receipt"
        ):
            job.done = {k: v for k, v in present.items() if expected.get(k) == v}
            job.status = "resume"
            return
        # A fresh explicit overwrite authorizes the newly observed digests.
        if not overwrite:
            job.status = "conflict"
        return
    if isinstance(expected, dict) and expected and all(expected.get(k) == v for k, v in present.items()):
        complete = len(present) == len(job.paths)-1 and record.get("complete")
        if overwrite and not complete:
            # Keep previous digests for atomic writes, but regenerate partial artifacts.
            return
        if complete and extra_mask is not None:
            job.paths["mask.png"] = extra_mask
            job.previous["mask.png"] = present["mask.png"] = expected["mask.png"]
        job.done = present
        job.status = "reused" if complete else "resume"
    elif not overwrite:
        job.status = "conflict"


def _probe(directory):
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / ("." + uuid4().hex + ".probe")
    with temp.open("xb"):
        pass
    temp.unlink()


def preflight(work, pairs, root, action="render", policy="fail", token=None, edits=None):
    root = Path(root).resolve()
    if policy not in ("fail", "skip", "version", "overwrite") or action not in ("copy", "reverse", "render"):
        raise ValueError("Unknown operation or conflict policy")
    pairs = tuple(pairs)
    inputs = _input_roots(pairs)
    if any(root.is_relative_to(p) for p in inputs):
        raise ValueError("输出目录不能位于输入目录内 / Choose a separate output folder")
    used, checked, jobs = set(), set(), []
    cfg = work.runner.config
    signature = _signature(work, action)
    for pair in pairs:
        if token:
            token.check_cancelled(PipelineStage.EXPORT)
        if isinstance(pair, PlanFailure):
            jobs.append(Job(pair, status="failed", detail=str(pair.error)))
            continue
        if pair.decision.excluded or not pair.top:
            jobs.append(Job(pair, status="excluded" if pair.decision.excluded else "unpaired"))
            continue
        edited = (edits or {}).get(pair.raw.page_id)
        version = 1
        while True:
            suffix = "" if version == 1 else f"_v{version}"
            paths = _paths(pair, root, cfg, action, suffix)
            if edited is not None and "manifest.json" in paths and "mask.png" not in paths:
                paths["mask.png"] = paths["manifest.json"].with_name("mask.png")
            if policy != "version" or not any(p.exists() or p in used for p in paths.values()):
                break
            version += 1
        job = Job(pair, paths, key=_key(pair, signature), snapshot=(cfg, action), edited=edited)
        if edited is not None:
            if action == "render":
                job.editor_base_key = job.key
            job.key = edited_key(job.key, edited)
        for path in paths.values():
            _safe(root, path, inputs)
            if path in used:
                raise ValueError(f"同批重复目标 {path.name}")
            used.add(path)
            if path.parent not in checked:
                _probe(path.parent)
                checked.add(path.parent)
        _inspect(job, policy == "overwrite")
        if job.status == "reused":
            try:
                _verify_inputs(job)
            except (EngineError, OSError) as exc:
                job.status, job.detail = "failed", str(exc)
        jobs.append(job)
    log("info", "preflight_complete", counts=dict(Counter(j.status for j in jobs)))
    return jobs


def _artifacts(job, layers, cfg, action):
    a, b = job.pair.raw, job.pair.top
    if action != "render":
        source = a if action == "reverse" else b
        yield "copy", source.path.read_bytes()
        return
    encoder = BUILTINS.resolve("export", cfg.output.exporter_id)
    reuse = cfg.output.exporter_id == Id.EXPORT_LAYERED_DIR and cfg.output.png_compress_level == 1
    preencoded = {} if reuse else None
    for name, data in encoder.factory(layers, cfg.output):
        if preencoded is not None and name in ("top.png", "mask.png"):
            preencoded[name[:-4]] = data
        yield name, data
    saved = job.paths.get("image", job.paths.get("preview.png"))
    yield "project", project_bytes(layers, a, b, saved, preencoded=preencoded)


def _receipt(job, complete, pending=None, checksum=None):
    record = dict(key=job.key, files=job.done, complete=complete, version=VERSION)
    if job.editor_base_key:
        record["editor_base_key"] = job.editor_base_key
    if not complete:
        record["files"] = {**job.done, pending: checksum}
        record["pending"] = pending
        record["baseline"] = {k: v for k, v in job.previous.items() if k != "receipt" and k not in job.done}
    data = json_bytes(record)
    atomic(job.paths["receipt"], data, job.previous.get("receipt"))
    job.previous["receipt"] = sha256(data).hexdigest()


def commit(job, artifacts, token):
    written_now = set()
    for key, data in artifacts:
        token.check_cancelled(PipelineStage.EXPORT)
        checksum = sha256(data).hexdigest()
        if key in job.done:
            if job.done[key] != checksum or digest(job.paths[key]) != checksum:
                raise FileExistsError(job.paths[key].name)
            written_now.add(key)
            continue
        _receipt(job, False, key, checksum)
        try:
            atomic(job.paths[key], data, job.previous.get(key))
        except OSError:
            # An atomic replacement can succeed before its cleanup reports failure.
            path = job.paths[key]
            try:
                if not path.is_symlink() and path.is_file() and digest(path) == checksum:
                    job.done[key] = job.previous[key] = checksum
            except OSError:
                pass
            raise
        job.done[key] = checksum
        job.previous[key] = checksum
        written_now.add(key)
    token.check_cancelled(PipelineStage.EXPORT)
    if set(job.done) != set(job.paths) - {"receipt"} or any(
        not job.paths[k].is_file() if k in written_now else digest(job.paths[k]) != v
        for k, v in job.done.items()
    ):
        raise OSError("Incomplete export")
    _receipt(job, True)


def _verify_inputs(job):
    for page in (job.pair.raw, job.pair.top):
        if digest(page.path) != page.content_fingerprint:
            raise EngineError(PipelineStage.SCAN, ErrorCode.INPUT_CHANGED, page.display_name)


def verify_job(work, job, action="render"):
    if job.snapshot and job.snapshot != (work.runner.config, action):
        raise ValueError("Plan changed after preflight")
    _verify_inputs(job)


def verify_reused(job):
    for key, path in job.paths.items():
        if not path.is_file() or digest(path) != job.previous[key]:
            raise FileExistsError(f"导出文件已变动，请重新预检 {path.name}")
    return dict(status="reused")


def prepare_write_args(work, job, layers, token, action="render"):
    if len(job.done) == len(job.paths) - 1:
        return (job, (), token)
    return (job, _artifacts(job, layers, work.runner.config, action), token)


def outcome_info(outcome):
    if not outcome:
        return dict(status="completed")
    info = dict(
        status=outcome.status.value,
        warnings=outcome.warnings,
        stages=[
            dict(
                stage=r.stage.value,
                algorithm=r.actual_algorithm,
                device=r.device,
                ms=r.elapsed_ms,
                cached=r.cache_hit,
                operations=[] if r.cache_hit else r.details.get("operations", []),
                counters={k: v for k, v in r.details.items() if k.endswith("_px") or k == "rooms"},
            )
            for r in outcome.reports
        ],
    )
    align = next((r for r in outcome.reports if r.stage == PipelineStage.ALIGN), None)
    if align is not None:
        mae = align.details.get("mae_after")
        threshold = align.details.get("review_threshold")
        if isinstance(mae, (int, float)):
            info["align_mae"] = float(mae)
        if isinstance(threshold, (int, float)):
            info["review_threshold"] = float(threshold)
    return info


def fail_row(row, exc, index):
    code = exc.code if isinstance(exc, EngineError) else ErrorCode.IO
    if isinstance(exc, FileExistsError):
        code = ErrorCode.OUTPUT_CONFLICT
    stage = exc.stage.value if isinstance(exc, EngineError) else "export"
    row.update(
        status="cancelled" if code == ErrorCode.CANCELLED else "failed",
        stage=stage,
        error=str(exc),
        code=code.value,
    )
    log("error", "page_failed", stage=stage, code=code.value, index=index)


def _run(work, job, token, action, progress):
    verify_job(work, job, action)
    if job.status == "reused":
        return verify_reused(job)
    outcome = None
    if action == "render" and job.edited is None and len(job.done) < len(job.paths) - 1:
        progress("render")
        outcome = (job.renderer or work.render)(job.pair, token)
    progress("export")
    args = prepare_write_args(work, job, outcome.layers if outcome else job.edited, token, action)
    if job.writer:
        job.writer.submit(commit, *args).result()
    else:
        commit(*args)
    return outcome_info(outcome)


def _row(job):
    if isinstance(job.pair, PlanFailure):
        page = job.pair.relative_path
        return dict(page=page, name=Path(page).stem, targets=[], status="failed", stage="scan",
                    code=job.pair.error.code.value, error=job.detail)
    row = dict(page=job.pair.raw.relative_path, name=job.pair.raw.display_name, status=job.status,
               targets=[str(p) for p in job.paths.values()])
    if job.status == "failed":
        row.update(stage="scan", code=ErrorCode.INPUT_CHANGED.value, error=job.detail)
    if job.status == "conflict":
        row.update(stage="export", code=ErrorCode.OUTPUT_CONFLICT.value)
    return row


@contextmanager
def batch_stage_cache(work, render_count: int):
    if render_count <= 1 or not hasattr(work, "runner") or isinstance(work.runner.cache, NoopCache):
        yield
        return
    prev = work.runner.cache
    work.runner.cache = NoopCache()
    try:
        yield
    finally:
        work.runner.cache = prev


def prepare_overwrite_jobs(jobs, cfg) -> None:
    """Reset conflict/resume/reused jobs to ready when explicit overwrite is authorized."""
    for job in jobs:
        if job.status not in ("conflict", "resume", "reused"):
            continue
        if (
            job.edited is None
            and "manifest.json" in job.paths
            and "mask.png" in job.paths
            and not cfg.mask.manual_mode
            and cfg.mask.model_id == Id.MASK_FULL_TOP
        ):
            job.paths.pop("mask.png", None)
            job.previous.pop("mask.png", None)
        job.done.clear()
        job.status = "ready"


def _replace_artifacts(save, job):
    from ..export import encode

    if job is not None and "image" not in job.paths:
        yield from _artifacts(job, save.layers, save.cfg, "render")
        return
    data = project_bytes(save.layers, save.raw, save.top, saved=save.image_target, metadata=save.metadata)
    if save.image_target:
        ext = save.image_target.suffix.lstrip(".").lower()
        yield "image", encode(save.layers.flattened, ext, save.cfg.output)
    yield "project", data


def _write_standalone_replace(save, token):
    for name, data in _replace_artifacts(save, None):
        path = save.target if name == "project" else save.image_target
        _safe(save.root, path, ())
        token.check_cancelled(PipelineStage.EXPORT)
        atomic(path, data, previous=digest(path) if path.is_file() else None)
    return save.target


def replace_page_artifacts(save, token, *, project_key_fn=None):
    """Atomically replace an existing page MRP and exported image after verifying digests."""
    if project_key_fn is None:
        from types import SimpleNamespace

        def project_key_fn(pair, cfg, models, _existing):
            work = SimpleNamespace(runner=SimpleNamespace(config=cfg), models=models)
            return _key(pair, _signature(work, "render"))

    suffix = save.target.stem.removeprefix(save.raw.display_name)
    paths = _paths(save, save.root, save.cfg, "render", suffix)
    if save.target != paths["project"] or not save.top:
        return _write_standalone_replace(save, token)
    if save.image_target:
        paths = dict(project=save.target, image=save.image_target, receipt=paths["receipt"])
    # Full-top exports gain a mask on the first edit. Verify it on later saves.
    new_mask = None
    if "manifest.json" in paths and "mask.png" not in paths and save.layers.mask is not None:
        mask = paths["manifest.json"].with_name("mask.png")
        if mask.exists():
            paths["mask.png"] = mask
        else:
            new_mask = mask
    inputs = _input_roots([save])
    for path in paths.values():
        _safe(save.root, path, inputs)
    previous = {k: digest(p) for k, p in paths.items() if p.is_file()}
    if "receipt" not in previous and "image" not in paths:
        return _write_standalone_replace(save, token)
    if "receipt" in previous:
        record = read_json(paths["receipt"])
        if record.get("version") != VERSION or not record.get("key"):
            raise ValueError("Invalid export checkpoint")
        base = record.get("editor_base_key", record["key"])
        if save.source_layers.edit_version and "editor_base_key" not in record:
            candidate = project_key_fn(save, save.cfg, save.models, None)
            if edited_key(candidate, save.source_layers) == base:
                base = candidate
        if record.get("complete"):
            present = {k: v for k, v in previous.items() if k != "receipt"}
            if record.get("files") != present or set(present) != paths.keys() - {"receipt"}:
                raise FileExistsError("Export changed since last save")
        elif record.get("key") != edited_key(base, save.layers):
            raise FileExistsError("Incomplete export from a different revision")
    else:
        base = project_key_fn(save, save.cfg, save.models, None)
    if new_mask is not None:
        _safe(save.root, new_mask, inputs)
        paths["mask.png"] = new_mask
    job = Job(save, paths, previous=previous, editor_base_key=base,
              key=edited_key(base, save.layers))
    commit(job, _replace_artifacts(save, job), token)
    return save.target


def execute(work, jobs, action="render", dry=False, policy="fail", token=None, progress=None):
    token = token or CancelToken()
    rows = []
    render_count = (
        sum(1 for j in jobs if j.status in ("ready", "resume") and j.edited is None and len(j.done) < len(j.paths) - 1)
        if action == "render" and not dry else 0
    )
    with batch_stage_cache(work, render_count):
        for i, job in enumerate(jobs):
            row = _row(job)
            rows.append(row)
            if not dry and row.get("code") in FATAL_BATCH_CODES:
                token.cancel()
            if dry or job.status not in ("ready", "resume", "reused"):
                continue
            try:
                token.check_cancelled(PipelineStage.EXPORT)

                def notify(stage, idx=i + 1):
                    if progress:
                        progress(stage, idx, len(jobs))

                row.update(_run(work, job, token, action, notify))
            except (OSError, EngineError, ValueError) as exc:
                fail_row(row, exc, i)
                if row.get("code") in FATAL_BATCH_CODES:
                    token.cancel()
    counts = Counter(r["status"] for r in rows)
    ok = bool(rows) and not (counts["failed"] or counts["cancelled"] or counts["unpaired"])
    return dict(ok=bool(ok and (policy == "skip" or not counts["conflict"])), dry_run=dry,
                counts=dict(counts), rows=rows)
