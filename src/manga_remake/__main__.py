"""Portable application entry point. Desktop dependencies load only for gui."""
import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import json
from pathlib import Path
import sys

from . import __version__
from .application.batch import execute, preflight, prepare_overwrite_jobs
from .application.flow import Flow
from .application.workflow import Workspace, match_state, read_plan, save_state
from .domain.config import AlgorithmId as Id, OutputFormat
from .domain.errors import EngineError
from .inference.downloader import install_models_from_dir, install_models_from_url
from .inference.manifest import resolve_models_dir, verify_all_models
from .paths import portable_config_dir
from .pipeline import CancelToken
from .pipeline.operations import SLOTS
from .pipeline.plan import BUILTINS, apply_preset, compile_plan
from .storage.files import read_json
from types import SimpleNamespace
from .storage.files import open_project, settings

EXPORTS = {"psd": Id.EXPORT_NATIVE_PSD, "layers": Id.EXPORT_LAYERED_DIR}


def parser():
    root = argparse.ArgumentParser(prog="manga_remake")
    root.add_argument("--version", action="version", version=f"manga-remake {__version__}")
    commands = root.add_subparsers(dest="cmd", required=True)
    for name in ("plugin-scan", "plugin-preset", "export-project", "modules", "validate-preset", "show-plan", "gui", "doctor", "verify", "install-models", "match", "render", "inspect-project"):
        p = commands.add_parser(name)
        p.add_argument("--models", type=Path)
        default_cfg_dir = portable_config_dir() or (Path.cwd() / "config")
        p.add_argument("--settings", type=Path, default=default_cfg_dir / "settings.json")
        if name in ("modules", "show-plan", "validate-preset", "render", "gui", "plugin-preset"):
            p.add_argument("--trust-plugin", action="append", type=Path, default=[],
                           help="Trust a reviewed local extension directory for this process (full app permissions)")
        if name == "plugin-scan":
            p.add_argument("directory", type=Path)
        if name in ("plugin-preset", "export-project"):
            p.add_argument("--out", type=Path, required=True)
        if name == "export-project":
            p.add_argument("path", type=Path)
        if name in ("match", "render", "validate-preset", "show-plan", "plugin-preset"):
            p.add_argument("--preset", type=Path, required=name == "validate-preset")
        if name == "inspect-project":
            p.add_argument("path", type=Path)
        if name == "match":
            p.add_argument("--raw", required=True, type=Path)
            p.add_argument("--top", required=True, type=Path)
            p.add_argument("--strategy", choices=("name", "order", "model"), default="model")
            p.add_argument("--plan", type=Path, required=True)
        if name == "install-models":
            p.add_argument("--from", dest="source_dir", type=Path,
                           help="Local directory containing the 6 model files")
            p.add_argument("--url", dest="source_url", action="append", default=[],
                           help="HTTPS base URL hosting the 6 model files")
            p.add_argument("--force", action="store_true",
                           help="Reinstall even if target model already passes SHA-256")
        if name == "render":
            p.add_argument("--plan", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--mode", choices=("apex",), metavar="apex",
                           help="Use apexD1.")
            p.add_argument("--format", choices=("png", "jpg", "webp", "psd", "layers"))
            p.add_argument("--policy", choices=("fail", "skip", "overwrite", "version"), default="fail")
            p.add_argument("--action", choices=("render", "copy", "reverse"), default="render")
            p.add_argument("--dry-run", action="store_true")
    return root


def configured(cfg, mode, fmt):
    if mode:
        if mode != "apex":
            raise ValueError(f"Unknown mask mode: {mode}")
        cfg = replace(cfg, mask=replace(cfg.mask, model_id=Id.MASK_APEX_D1, manual_mode=False,
                                        coverage_impl="", coverage_version=""))
    if fmt:
        output = replace(cfg.output, exporter_id=EXPORTS.get(fmt, Id.EXPORT_IMAGE))
        if fmt not in EXPORTS:
            output = replace(output, output_format=OutputFormat(fmt.title()))
        cfg = replace(cfg, output=output)
    return cfg


def describe_plan(cfg):
    from .storage.files import config_dict
    plan = compile_plan(cfg)
    service = SimpleNamespace(requested_device="auto" if cfg.resource.use_gpu_directml else "cpu")
    graph = plan.build(service, service, cfg)
    implementations = {m.slot: m.implementation for m in plan.modules}
    selected = {row[0]: row[1:] for row in cfg.operations}
    stages = [dict(slot=s.stage_id, operations={k: selected.get(k, ("builtin", "1"))
                                                for k in SLOTS.get(s.stage_id, ())}, implementation=implementations[s.stage_id], enabled=s.enabled,
                   inputs=s.inputs, outputs=s.outputs, bypass=dict(s.passthrough) if not s.enabled else {},
                   reorder_group=s.reorder_group, coord_space=s.coord_space, lock_reason=s.lock_reason)
              for s in graph.ordered_specs]
    values = config_dict(cfg)
    result = dict(ok=True, digest=plan.digest, stages=stages, alignment=values["align"],
                  mask=values["mask"], matcher=cfg.matching.matcher_id, exporter=cfg.output.exporter_id)
    if cfg.stage_order:
        result["stage_order"] = list(cfg.stage_order)
    return result


def run(args):
    if args.cmd == "plugin-scan":
        from .pipeline.plugins import scan
        return dict(ok=True, plugins=scan(args.directory))
    if args.cmd == "export-project":
        from .storage.files import atomic, image_bytes
        _, layers = open_project(args.path)
        if args.out.suffix.lower() != ".png":
            raise ValueError("Use a new PNG file")
        atomic(args.out, image_bytes(layers.flattened))
        return dict(ok=True, source="saved_layers")
    if args.cmd == "inspect-project":
        meta, layers = open_project(args.path)
        return dict(ok=True, metadata=meta, edited=bool(layers.edit_version), review=layers.review_text is not None)
    if args.cmd in ("doctor", "verify"):
        checks = verify_all_models(args.models)
        return dict(ok=checks["all_ok"], version=__version__, python=sys.version.split()[0], models=checks)
    if args.cmd == "install-models":
        target_dir = resolve_models_dir(args.models)
        if args.source_dir is not None:
            return install_models_from_dir(args.source_dir, target_dir, force=args.force)
        if args.source_url:
            return install_models_from_url(target_dir, mirror_bases=args.source_url, force=args.force)
        raise ValueError("Specify --from <dir> or --url <https_base_url> to install models")
    if args.cmd == "modules":
        return dict(ok=True, modules=BUILTINS.describe(), operations=SLOTS)
    cfg, _ = settings(args.settings)
    if args.preset:
        cfg = apply_preset(cfg, read_json(args.preset))
    if args.cmd == "plugin-preset":
        from .pipeline.plugins import bind
        from .pipeline.plan import export_preset
        from .storage.files import atomic, json_bytes
        cfg = bind(cfg, args.extensions)
        plan = describe_plan(cfg)
        atomic(args.out, json_bytes(export_preset(cfg, args.out.stem, include_params=True)))
        return plan
    if args.cmd in ("validate-preset", "show-plan"):
        return describe_plan(cfg)
    if args.cmd == "render":
        if getattr(args, "extensions", ()) and not args.preset:
            from .pipeline.plugins import bind
            cfg = bind(cfg, args.extensions)
        cfg = configured(cfg, args.mode, args.format)
    work = Workspace(cfg, args.models)
    try:
        if args.cmd == "match":
            if args.plan.exists():
                raise FileExistsError(args.plan.name)
            pairs, _ = work.match(args.raw, args.top, args.strategy)
            plan = match_state(pairs, args.raw, args.top)
            save_state(args.plan, plan)
            return dict(ok=True, pages=len(pairs), paired=sum(p.top is not None for p in pairs))
        jobs = preflight(work, read_plan(args.plan, isolate=True), args.out, args.action, args.policy)
        if args.policy == "overwrite" and not args.dry_run:
            prepare_overwrite_jobs(jobs, cfg)
            work.runner.recompute = "*"
        if args.cmd == "render" and args.action == "render" and not args.dry_run:
            return Flow().run(work, jobs, args.policy, CancelToken(), lambda *_a: None)
        return execute(work, jobs, args.action, args.dry_run, args.policy)
    finally:
        work.close()


def main():
    args = parser().parse_args()
    try:
        from .pipeline.plugins import enable
        args.extensions = enable(getattr(args, "trust_plugin", ()), args.models)
        if args.cmd == "gui":
            from .ui.window import launch
            return launch(args.settings, args.models, extensions=args.extensions)
        with redirect_stdout(sys.stderr):
            result = run(args)
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError, EngineError) as exc:
        result = dict(ok=False, error=str(exc), code=exc.code.value if isinstance(exc, EngineError)
                      else type(exc).__name__, stage=exc.stage.value if isinstance(exc, EngineError) else args.cmd)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
