"""Qt desktop. Importing application services does not initialize Qt."""

import sys

if sys.platform == "win32":
    # Preload PyTorch DLLs on the main thread before PyQt6 loads Qt6 on Windows.
    try:
        import torch as _torch_preload  # noqa: F401
    except ImportError:
        pass

