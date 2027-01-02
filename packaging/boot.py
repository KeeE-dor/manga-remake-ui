"""Process-local portable bootstrapper. Launch via: python.exe -I -B -X utf8 boot.py."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parent
MAX_LOG_BYTES = 10 * 1024 * 1024
MAX_ROTATED = 4
LEVEL_ORDER = {"off": 0, "error": 1, "warn": 2, "warning": 2, "info": 3, "debug": 4, "trace": 5}
STRIP_PREFIXES = ("MANGA_", "PYTHON", "CONDA_", "QT_", "VIRTUAL_ENV", "CARGO", "RUSTUP", "HF_", "TORCH_")
PROFILE_ENV_KEYS = (
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "HOME",
    "XDG_CACHE_HOME",
    "TORCH_HOME",
    "HF_HOME",
    "MPLCONFIGDIR",
    "TEMP",
    "TMP",
)


def _extract_boot_flags(argv: list[str]) -> tuple[list[str], dict[str, str | bool]]:
    opts: dict[str, str | bool] = {"force_cpu": False, "check_launch": False, "qt_scale": "", "log_level": "info"}
    kept: list[str] = [argv[0]]
    idx = 1
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--force-cpu":
            opts["force_cpu"] = True
        elif arg == "--check-launch":
            opts["check_launch"] = True
        elif arg == "--qt-scale" and idx + 1 < len(argv):
            opts["qt_scale"] = argv[idx + 1]
            idx += 1
        elif arg == "--log-level" and idx + 1 < len(argv):
            opts["log_level"] = argv[idx + 1].lower()
            idx += 1
        else:
            kept.append(arg)
        idx += 1
    return kept, opts


def setup(*, force_cpu: bool = False, qt_scale: str = "") -> Path:
    """Enforce isolated execution and bind all state/cache roots under `ROOT`."""
    if not sys.flags.isolated or Path(sys.executable).resolve().parent != ROOT / "python":
        raise RuntimeError("Use the bundled portable launcher (start.cmd)")
    for key in list(os.environ):
        if key.startswith(STRIP_PREFIXES):
            del os.environ[key]
    state = ROOT / "config" / "profile"
    state.mkdir(exist_ok=True, parents=True)
    for key in PROFILE_ENV_KEYS:
        os.environ[key] = str(state)
    cuda_cache = state / "cuda_cache"
    cuda_cache.mkdir(exist_ok=True)
    os.environ.update(
        MANGA_MODELS_DIR=str(ROOT / "models"),
        HF_HUB_OFFLINE="1",
        NO_ALBUMENTATIONS_UPDATE="1",
        CUDA_CACHE_PATH=str(cuda_cache),
        CUDA_CACHE_DISABLE="1",
    )
    if force_cpu:
        os.environ["MANGA_LAYOUT_FORCE_CPU"] = "1"
    if qt_scale:
        os.environ["QT_SCALE_FACTOR"] = str(qt_scale)
    win = Path(os.environ.get("SystemRoot") or r"C:\Windows")
    torch_lib = ROOT / "python" / "Lib" / "site-packages" / "torch" / "lib"
    dll_dirs = [ROOT / "python"]
    if torch_lib.is_dir():
        dll_dirs.append(torch_lib)
    os.environ["PATH"] = os.pathsep.join(map(str, [*dll_dirs, win / "System32", win]))
    if hasattr(os, "add_dll_directory") and torch_lib.is_dir():
        os.add_dll_directory(str(torch_lib))
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    for folder in ("config", "logs", "models"):
        (ROOT / folder).mkdir(exist_ok=True)
    return ROOT


_ROTATE_LOCK = threading.RLock()
_VALUE_FLAGS = frozenset({
    "--models",
    "--settings",
    "--qt-scale",
    "--log-level",
    "--trust-plugin",
    "--preset",
    "--out",
    "--plan",
    "--raw",
    "--top",
    "--strategy",
    "--mode",
    "--format",
    "--policy",
    "--action",
    "--from",
    "--url",
})


def _is_gui_command(argv: list[str]) -> bool:
    if len(argv) <= 1:
        return True
    idx = 1
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--":
            return idx + 1 < len(argv) and argv[idx + 1] == "gui"
        if arg in _VALUE_FLAGS:
            idx += 2
            continue
        if arg.startswith("-"):
            idx += 1
            continue
        return arg == "gui"
    return False


def _rotate_if_needed(path: Path, incoming: int) -> None:
    with _ROTATE_LOCK:
        if not path.is_file() or path.stat().st_size + incoming <= MAX_LOG_BYTES:
            return
        oldest = path.with_name(f"{path.name}.{MAX_ROTATED}")
        oldest.unlink(missing_ok=True)
        for idx in range(MAX_ROTATED - 1, 0, -1):
            src = path.with_name(f"{path.name}.{idx}")
            if src.is_file():
                src.replace(path.with_name(f"{path.name}.{idx + 1}"))
        path.replace(path.with_name(f"{path.name}.1"))


class RotatingLogSink:
    """Line-buffered stderr tee that persists `@INFER_LOG`/`@KHL_LOG` to `logs/`."""

    encoding = "utf-8"
    errors = "replace"

    def __init__(self, log_dir: Path, level: str = "info") -> None:
        self._dir = log_dir
        self._max_level = LEVEL_ORDER.get(level, LEVEL_ORDER["info"])
        self._buf = ""
        self._lock = threading.RLock()

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def write(self, chunk: str) -> int:
        with self._lock:
            if sys.__stderr__ is not None:
                sys.__stderr__.write(chunk)
            self._buf += chunk
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                self._handle_line(line)
            return len(chunk)

    def flush(self) -> None:
        with self._lock:
            if self._buf:
                self._handle_line(self._buf)
                self._buf = ""
            if sys.__stderr__ is not None:
                sys.__stderr__.flush()

    def close(self) -> None:
        self.flush()

    def _handle_line(self, line: str) -> None:
        with self._lock:
            if not line.startswith(("@KHL_LOG ", "@INFER_LOG ")):
                return
            try:
                record = json.loads(line.split(" ", 1)[1])
            except ValueError:
                return
            rec_level = str(record.get("level", "info")).lower()
            if LEVEL_ORDER.get(rec_level, 3) > self._max_level or self._max_level == 0:
                return
            ts = record.setdefault("ts", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
            jsonl_line = json.dumps(record, ensure_ascii=False) + "\n"
            text_line = f"{ts} {rec_level.upper():<5} {record.get('event', '')}\n"
            self._dir.mkdir(parents=True, exist_ok=True)
            for filename, payload in (("events.jsonl", jsonl_line), ("app.log", text_line)):
                target = self._dir / filename
                encoded = payload.encode("utf-8")
                _rotate_if_needed(target, len(encoded))
                with target.open("ab") as out:
                    out.write(encoded)

    def __getattr__(self, key: str):
        target = sys.__stderr__
        if target is None:
            raise AttributeError(key)
        return getattr(target, key)


def _resolve_cli_models(argv: list[str]) -> Path:
    for idx, arg in enumerate(argv):
        if arg == "--models" and idx + 1 < len(argv):
            return Path(argv[idx + 1])
    return ROOT / "models"


def _inspect_models(models_dir: Path) -> tuple[list[str], list[str]]:
    manifest = ROOT / "src" / "manga_remake" / "inference" / "models_manifest.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))["models"]
    missing: list[str] = []
    invalid_size: list[str] = []
    for name, entry in sorted(entries.items()):
        target = models_dir / name
        if not target.is_file():
            missing.append(name)
        elif target.stat().st_size != int(entry["size"]):
            invalid_size.append(name)
    return missing, invalid_size


def _missing_models(models_dir: Path) -> list[str]:
    missing, invalid_size = _inspect_models(models_dir)
    return sorted(set(missing) | set(invalid_size))


def _report_missing_models(
    models_dir: Path, missing_only: list[str], invalid_size: list[str], *, check_launch: bool
) -> int:
    missing = sorted(set(missing_only) | set(invalid_size))
    hint = (
        f"缺少或损坏必需模型文件，请任选以下方式安装后重新运行 start.cmd：\n"
        f"1) 直接将模型复制到：{models_dir}\n"
        f"2) 或运行：start.cmd install-models --from <模型目录>\n"
        f"放好后重新运行 start.cmd（可用 start.cmd doctor 校验完整性）。"
    )
    payload: dict[str, object] = {
        "ok": False,
        "code": "missing_models",
        "offline": True,
        "models_dir": str(models_dir),
        "missing": missing,
        "hint": hint,
    }
    if invalid_size:
        payload["invalid_size"] = invalid_size
    sys.stderr.write("@INFER_LOG " + json.dumps({"level": "warning", "event": "missing_models_on_launch", "count": len(missing)}) + "\n")
    sys.stderr.flush()
    if check_launch:
        print(json.dumps(payload, ensure_ascii=False))
        return 2
    import ctypes

    invalid_set = set(invalid_size)
    display_lines = [f"{name} (大小异常)" if name in invalid_set else name for name in missing]
    ctypes.windll.user32.MessageBoxW(
        0,
        hint + "\n\n" + "\n".join(display_lines),
        "Manga Remake",
        48,
    )
    return 2


def _probe_runtime() -> str:
    # Import native extensions in production order and initialize the Qt platform.
    import torch
    from PIL import Image
    import cv2
    import onnxruntime as ort
    from PyQt6.QtWidgets import QApplication
    from manga_remake.ui.window import Window  # noqa: F401

    if not ort.get_available_providers() or not cv2.__version__ or not torch.__version__:
        raise RuntimeError("Incomplete inference runtime")
    Image.new("RGB", (1, 1)).load()
    app = QApplication.instance() or QApplication(["MangaRemake"])
    return app.platformName()


def _check_launch(models_dir: Path) -> int:
    try:
        platform = _probe_runtime()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        error = dict(code="runtime_load_failed", reason=type(exc).__name__, detail=str(exc))
        sys.stderr.write("@INFER_LOG " + json.dumps(dict(level="error", event="launch_failed", **error)) + "\n")
        print(json.dumps(dict(ok=False, **error), ensure_ascii=False))
        return 1
    print(json.dumps(dict(ok=True, code="ready", offline=True, models_dir=str(models_dir),
                          qt_platform=platform), ensure_ascii=False))
    return 0


def _report_unhandled_gui_error(exc: Exception) -> int:
    import traceback

    tb = traceback.format_exc()
    payload = {
        "level": "error",
        "event": "gui_unhandled_exception",
        "reason": type(exc).__name__,
        "detail": str(exc),
        "traceback": tb,
    }
    sys.stderr.write("@INFER_LOG " + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stderr.flush()
    app_log = ROOT / "logs" / "app.log"
    app_log.parent.mkdir(parents=True, exist_ok=True)
    encoded = (tb.rstrip() + "\n").encode("utf-8", errors="replace")
    _rotate_if_needed(app_log, len(encoded))
    with app_log.open("ab") as out:
        out.write(encoded)
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(
            0,
            f"Manga Remake 启动或运行发生未处理异常：{type(exc).__name__}: {exc}\n\n请查看日志文件：logs\\app.log",
            "Manga Remake",
            16,
        )
    return 1


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv if argv is None else argv)
    cleaned_argv, opts = _extract_boot_flags(raw_argv)
    setup(force_cpu=bool(opts["force_cpu"]), qt_scale=str(opts["qt_scale"]))
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    sys.stderr = RotatingLogSink(ROOT / "logs", level=str(opts["log_level"]))
    sys.argv = cleaned_argv
    if len(sys.argv) == 1:
        sys.argv.append("gui")
    if _is_gui_command(sys.argv):
        models_dir = _resolve_cli_models(sys.argv)
        missing_only, invalid_size = _inspect_models(models_dir)
        if opts["check_launch"] and (missing_only or invalid_size):
            return _report_missing_models(
                models_dir, missing_only, invalid_size, check_launch=bool(opts["check_launch"])
            )
        if opts["check_launch"]:
            return _check_launch(models_dir)
        os.environ["MANGA_PORTABLE_START"] = "1"
        if sys.platform == "win32":
            # Load PyTorch runtime DLLs on the main thread before PyQt6 initializes Qt6.
            import torch as _torch_preload  # noqa: F401
    if sys.__stderr__ is None and not opts["check_launch"]:
        try:
            from manga_remake.__main__ import main as app_main

            return int(app_main())
        except Exception as exc:
            return _report_unhandled_gui_error(exc)
    from manga_remake.__main__ import main as app_main

    return int(app_main())


if __name__ == "__main__":
    raise SystemExit(main())
