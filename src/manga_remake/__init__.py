"""Manga Remake 2.0 core package.

Core imports MUST remain free of Qt, PyTorch, ONNX Runtime, and OpenCV dependencies.
"""

from .paths import (
    app_root_dir,
    app_root_dir_from_exe,
    is_inside_macos_app_bundle,
    portable_config_dir,
    portable_log_dir,
    portable_models_dir,
)

__version__ = "2.0.0-alpha.0"

__all__ = [
    "__version__",
    "app_root_dir",
    "app_root_dir_from_exe",
    "is_inside_macos_app_bundle",
    "portable_config_dir",
    "portable_log_dir",
    "portable_models_dir",
]
