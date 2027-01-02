"""Qt desktop. Importing application services does not initialize Qt."""

import os
import sys

# Only the in-process backend needs PyTorch's DLLs before Qt on Windows.
# The default GUI keeps the inference runtime (and its GC roots) in the child.
if sys.platform == "win32" and os.getenv("MANGA_UI_WORKER_MODE", "").strip().lower() == "inproc":
    try:
        import torch as _torch_preload  # noqa: F401
    except ImportError:
        pass

