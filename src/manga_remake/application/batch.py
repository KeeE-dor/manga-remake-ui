"""Plan all destinations before inference, then commit each verified artifact."""
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from ..domain.config import AlgorithmId as Id
from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..engines.match import load_rgb
from ..export import encode, layered, psd
from ..inference.manifest import compute_sha256_cached, load_models_manifest
from ..pipeline import CancelToken
from ..storage.files import atomic, config_dict, digest, image_bytes, json_bytes, log, project_bytes, read_json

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


def _paths(pair, root, cfg, action, suffix):
    a, b = pair.raw, pair.top
    if action == "reverse":
        a, b = b, a
    rel = Path(a.relative_path).parent
    stem = a.display_name + suffix
    if action != "render":
        ext = b.path.suffix if b.region.value == "full" else ".png"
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


def _signature(work, action):
    cfg = config_dict(work.runner.config)
    cfg.pop("desktop", None)
    cfg["output"].pop("conflict_policy")
    cfg["output"].pop("overwrite_existing_remake")
    models = {}
    if action == "render":
        for name in sorted(load_models_manifest()):
            path = work.models / name
            models[name] = compute_sha256_cached(path)[1] if path.is_file() else None
    return sha256(json_bytes([VERSION, action, cfg, models])).hexdigest()


def _key(pair, signature):
    inputs = [(str(p.path.resolve()), p.region.value, p.content_fingerprint) for p in (pair.raw, pair.top)]
    return sha256(json_bytes([signature, inputs])).hexdigest()


def _safe(root, path, inputs):
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved in inputs or path.is_symlink():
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
        except ValueError:
            log("warning", "invalid_checkpoint", reason="invalid_json")
    expected = record.get("files", {}) if record.get("key") == job.key else {}
    present = {k: v for k, v in job.previous.items() if k != "receipt"}
    if isinstance(expected, dict) and expected and all(expected.get(k) == v for k, v in present.items()):
        job.done = present
        complete = len(present) == len(job.paths)-1 and record.get("complete")
        job.status = "reused" if complete else "resume"
    elif not overwrite:
        job.status = "conflict"


def _probe(directory):
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / ("." + uuid4().hex + ".probe")
    with temp.open("xb"):
        pass
    temp.unlink()


def preflight(work, pairs, root, action="render", policy="fail", token=None):
    root = Path(root).resolve()
    if policy not in ("fail", "skip", "version", "overwrite") or action not in ("copy", "reverse", "render"):
        raise ValueError("Unknown operation or conflict policy")
    inputs = {p.path.resolve() for pair in pairs for p in (pair.raw, pair.top) if p}
    used, checked, jobs = set(), set(), []
    cfg = work.runner.config
    signature = _signature(work, action)
    for pair in pairs:
        if token:
            token.check_cancelled(PipelineStage.EXPORT)
        if pair.decision.excluded or not pair.top:
            jobs.append(Job(pair, status="excluded" if pair.decision.excluded else "unpaired"))
            continue
        paths = _paths(pair, root, cfg, action, "")
        version = 1
        while policy == "version" and any(p.exists() or p in used for p in paths.values()):
            version += 1
            paths = _paths(pair, root, cfg, action, f"_v{version}")
        job = Job(pair, paths, key=_key(pair, signature))
        for path in paths.values():
            _safe(root, path, inputs)
            if path in used:
                raise ValueError(f"同批重复目标 {path.name}")
            used.add(path)
            if path.parent not in checked:
                _probe(path.parent)
                checked.add(path.parent)
        _inspect(job, policy == "overwrite")
        jobs.append(job)
    log("info", "preflight_complete", counts=dict(Counter(j.status for j in jobs)))
    return jobs


def _artifacts(job, layers, cfg, action):
    a, b = job.pair.raw, job.pair.top
    if action != "render":
        source = a if action == "reverse" else b
        yield "copy", (source.path.read_bytes() if source.region.value == "full"
                       else image_bytes(load_rgb(source)))
        return
    if "image" in job.paths:
        yield "image", encode(layers.flattened, cfg.output.output_format.value.lower(), cfg.output)
    elif "psd" in job.paths:
        yield "psd", psd(layers)
    else:
        yield from layered(layers, cfg.output)
    saved = job.paths.get("image", job.paths.get("preview.png"))
    yield "project", project_bytes(layers, a, b, saved)


def _receipt(job, complete):
    data = json_bytes(dict(key=job.key, files=job.done, complete=complete, version=VERSION))
    atomic(job.paths["receipt"], data, job.previous.get("receipt"))
    job.previous["receipt"] = sha256(data).hexdigest()


def commit(job, artifacts, token):
    for key, data in artifacts:
        token.check_cancelled(PipelineStage.EXPORT)
        checksum = sha256(data).hexdigest()
        if key in job.done:
            if job.done[key] != checksum or digest(job.paths[key]) != checksum:
                raise FileExistsError(job.paths[key].name)
            continue
        job.done[key] = checksum
        _receipt(job, False)
        atomic(job.paths[key], data, job.previous.get(key))
    token.check_cancelled(PipelineStage.EXPORT)
    if set(job.done) != set(job.paths)-{"receipt"} or any(digest(job.paths[k]) != v for k, v in job.done.items()):
        raise OSError("Incomplete export")
    _receipt(job, True)


def _run(work, job, token, action, progress):
    for page in (job.pair.raw, job.pair.top):
        if digest(page.path) != page.content_fingerprint:
            raise EngineError(PipelineStage.SCAN, ErrorCode.INPUT_CHANGED, page.display_name)
    outcome = None
    if action == "render" and len(job.done) < len(job.paths)-1:
        progress("render")
        outcome = work.render(job.pair, token)
    progress("export")
    artifacts = _artifacts(job, outcome.layers if outcome else None, work.runner.config, action)
    commit(job, () if len(job.done) == len(job.paths)-1 else artifacts, token)
    if not outcome:
        return dict(status="completed")
    return dict(status=outcome.status.value, warnings=outcome.warnings,
                stages=[dict(stage=r.stage.value, algorithm=r.actual_algorithm, device=r.device,
                             ms=r.elapsed_ms, cached=r.cache_hit) for r in outcome.reports])


def execute(work, jobs, action="render", dry=False, policy="fail", token=None, progress=None):
    token = token or CancelToken()
    rows = []
    for i, job in enumerate(jobs):
        row = dict(page=job.pair.raw.relative_path, name=job.pair.raw.display_name, status=job.status,
                   targets=[str(p) for p in job.paths.values()])
        rows.append(row)
        if job.status == "conflict":
            row.update(stage="export", code=ErrorCode.OUTPUT_CONFLICT.value)
        if dry or job.status not in ("ready", "resume"):
            continue
        try:
            token.check_cancelled(PipelineStage.EXPORT)
            notify = lambda stage: progress(stage, i+1, len(jobs)) if progress else None
            row.update(_run(work, job, token, action, notify))
        except (OSError, EngineError, ValueError) as exc:
            code = exc.code if isinstance(exc, EngineError) else ErrorCode.IO
            if isinstance(exc, FileExistsError):
                code = ErrorCode.OUTPUT_CONFLICT
            stage = exc.stage.value if isinstance(exc, EngineError) else "export"
            row.update(status="cancelled" if code == ErrorCode.CANCELLED else "failed",
                       stage=stage, error=str(exc), code=code.value)
            log("error", "page_failed", stage=stage, code=code.value, index=i)
    counts = Counter(r["status"] for r in rows)
    ok = bool(rows) and not (counts["failed"] or counts["cancelled"] or counts["unpaired"])
    return dict(ok=bool(ok and (policy == "skip" or not counts["conflict"])), dry_run=dry,
                counts=dict(counts), rows=rows)
