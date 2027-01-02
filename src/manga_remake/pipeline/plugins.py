"""Trusted local extensions. Reading manifests never imports plugin code."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..inference.device import emit_inference_log
from ..inference.manifest import resolve_models_dir, verify_model_file
from .plan import BUILTINS, Module

PORTS = {
    "mask.observe": ["counts", "statistics"],
    "mask.modify": ["mask8.base", "mask8.base"],
    "top.sharpen": ["rgb8.base", "rgb8.base"],
    "enhance.filter": ["rgb8.base", "rgb8.base"],
}
FIELDS = {"api", "id", "version", "slot", "ports", "entry", "params", "models", "sample"}
NAME = re.compile(r"[a-z][a-z0-9_.-]{1,79}")


def _local(path):
    path = Path(path)
    if str(path).startswith(("\\\\", "//")):
        raise ValueError("Local plugin directory required")
    if path.is_symlink() or path.is_junction():
        raise ValueError("Local non-symlink plugin directory required")
    path = path.resolve(strict=True)
    if path.drive.startswith("\\\\") or not path.is_dir():
        raise ValueError("Local plugin directory required")
    return path


def _file(folder, name):
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != folder:
        raise ValueError(f"Expected a regular local file: {name}")
    if path.stat().st_size > 1024 * 1024:
        raise ValueError(f"Plugin file too large: {name}")
    return path.read_bytes()


def inspect_manifest(folder):
    folder = _local(folder)
    data = json.loads(_file(folder, "plugin.json").decode("utf-8-sig"))
    if not isinstance(data, dict) or set(data) != FIELDS or type(data["api"]) is not int or data["api"] != 1:
        raise ValueError("Expected API 1 and complete plugin.json")
    if not isinstance(data["id"], str) or not NAME.fullmatch(data["id"]) or not data["id"].startswith("local."):
        raise ValueError("Use a stable local.* plugin ID")
    if not isinstance(data["version"], str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", data["version"]):
        raise ValueError("Expected major.minor.patch")
    slot = data["slot"]
    if not isinstance(slot, str) or slot not in PORTS or data["ports"] != PORTS[slot]:
        raise ValueError("Unsupported slot or port types")
    if data["entry"] != "plugin.py:run" or not isinstance(data["sample"], dict) or not data["sample"]:
        raise ValueError("Expected plugin.py:run and a sample")
    if not isinstance(data["models"], list) or not all(isinstance(m, str) for m in data["models"]):
        raise ValueError("Expected model IDs")
    if not isinstance(data["params"], dict) or not all(type(v) is int for v in data["params"].values()):
        raise ValueError("API 1 params must be named integers")
    return data


def scan(root):
    results = []
    for folder in sorted(_local(root).iterdir()):
        if folder.is_symlink() or folder.is_junction() or not folder.is_dir():
            continue
        try:
            results.append(inspect_manifest(folder))
        except (OSError, ValueError) as exc:
            results.append(dict(error=str(exc), folder=folder.name))
    return results


class Extension:
    def __init__(self, folder, models=None):
        self.folder = _local(folder)
        self.data = inspect_manifest(self.folder)
        self.slot = self.data["slot"]
        self.name = self.data["id"]
        self.models = models
        self.code = _file(self.folder, "plugin.py")
        self.version = self.data["version"] + "+" + self._digest(self.data, self.code)
        self.fn = None

    @staticmethod
    def _digest(data, code):
        return sha256(json.dumps(data, sort_keys=True).encode() + b"\0" + code).hexdigest()

    def verify(self):
        try:
            current = self._digest(inspect_manifest(self.folder), _file(self.folder, "plugin.py"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{self.name} unavailable, restore files or choose a compatible preset") from exc
        if current != self.version.split("+")[1]:
            raise ValueError(f"{self.name} changed. Review and re-enable the new version, then save a new preset")

    def _load(self):
        self.verify()
        models = {name: verify_model_file(resolve_models_dir(self.models), name).path
                  for name in self.data["models"]}
        env = dict(__name__=self.name, MODELS=MappingProxyType(models))
        exec(compile(self.code, str(self.folder / "plugin.py"), "exec"), env)
        if not callable(env.get("run")):
            raise ValueError("Missing run(value, params)")
        self.fn = env["run"]

    def __call__(self, value, *unused):
        stage = PipelineStage.SEGMENT if self.slot.startswith("mask.") else PipelineStage.ENHANCE
        try:
            if self.fn is None:
                self._load()
            result = self.fn(value, MappingProxyType(self.data["params"]))
            if self.slot == "mask.observe":
                if not isinstance(result, dict) or len(result) > 32 or not all(
                        isinstance(k, str) and type(v) in (int, float) for k, v in result.items()):
                    raise ValueError("Expected numeric statistics")
                json.dumps(result, allow_nan=False)
            elif not isinstance(result, np.ndarray) or result.shape != value.shape or result.dtype != np.uint8:
                raise ValueError("Expected same-size uint8 output")
            return result
        except (Exception, SystemExit) as exc:
            raise EngineError(stage, ErrorCode.OTHER, f"{self.name} ({self.slot}): {type(exc).__name__}: {exc}") from exc

    def module(self):
        from ..engines.mask.engine import SerialFilter
        fn = (lambda *_: SerialFilter(self)) if self.slot == "enhance.filter" else self
        return Module(self.slot, self.name, fn, self.version, verify=self.verify)


def enable(folders, models=None):
    """Only called from explicit process arguments. No persisted trust."""
    extensions = [Extension(folder, models) for folder in folders]
    ids = {m["implementation"] for m in BUILTINS.describe()}
    for ext in extensions:
        if ext.name in ids:
            raise ValueError(f"Duplicate plugin ID: {ext.name}")
        ids.add(ext.name)
    for ext in extensions:
        BUILTINS.register(ext.module())
        emit_inference_log("info", "plugin_enabled", implementation=ext.name, version=ext.version)
    return extensions


def bind(cfg, extensions):
    rows = {r[0]: r for r in cfg.operations}
    if len({e.slot for e in extensions}) != len(extensions):
        raise ValueError("Select one implementation per slot")
    for ext in extensions:
        rows[ext.slot] = (ext.slot, ext.name, ext.version)
    return replace(cfg, operations=tuple(sorted(rows.values())))
