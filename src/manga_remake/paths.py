"""Always-portable path primitives bound to the executable root.

Mirrors legacy `crates/manga-core/src/paths.rs`:
config (`config/`), logs (`logs/`), and models (`models/`) always live beside the
executable (or beside the `.app` bundle on macOS) and never touch AppData or `~/.config`.
"""

from __future__ import annotations

from pathlib import Path
import sys


def is_inside_macos_app_bundle(exe_dir: Path) -> bool:
    """Return True iff `exe_dir` matches `<dir>/<Name>.app/Contents/MacOS`."""
    return (
        exe_dir.name == "MacOS"
        and exe_dir.parent.name == "Contents"
        and exe_dir.parent.parent.suffix == ".app"
    )


def app_root_dir_from_exe(exe_path: Path) -> Path:
    """Resolve the portable app root from an executable path."""
    exe_dir = exe_path.parent
    if is_inside_macos_app_bundle(exe_dir):
        return exe_dir.parents[2]
    return exe_dir


def app_root_dir() -> Path | None:
    """Resolve the portable app root from the active executable or package layout."""
    exe = sys.executable
    if not exe:
        return None
    if getattr(sys, "frozen", False):
        return app_root_dir_from_exe(Path(exe).resolve())
    return Path(__file__).resolve().parents[2]


def portable_config_dir(root: Path | None = None) -> Path | None:
    """Return `<app_root>/config` without touching AppData or `~/.config`."""
    base = root if root is not None else app_root_dir()
    return base / "config" if base is not None else None


def portable_log_dir(root: Path | None = None) -> Path:
    """Return `<app_root>/logs`, falling back to relative `logs`."""
    base = root if root is not None else app_root_dir()
    return base / "logs" if base is not None else Path("logs")


def portable_models_dir(root: Path | None = None) -> Path:
    """Return `<app_root>/models`, falling back to relative `models`."""
    base = root if root is not None else app_root_dir()
    return base / "models" if base is not None else Path("models")
