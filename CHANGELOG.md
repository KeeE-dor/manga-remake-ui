# Changelog

All notable changes to **Manga Remake** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2027-01-02

### Added
- **Pure-Python Desktop Workbench**: Rebuilt the entire application on **PyQt6 + PyTorch + ONNX Runtime + OpenCV**, replacing the legacy 1.x Rust / GPUI / DirectML runtime.
- **Interactive Mask & Layer Editor**: Full PyQt6 canvas workbench with multi-layer inspection, brush/eraser refinement, queued sequential single-page remakes with active/queued spinner indicators, shortcut customization, undo/redo, and `.mrp` save/resume support.
- **Inference & Alignment Pipeline**:
  - Page matching via ResNet50 (`matcher_resnet50.onnx`) and DINOv2 (`dinov2_vits14.onnx`) with Hungarian assignment and candidate replacement.
  - Geometric alignment combining XFeat (`xfeat_backbone.onnx`) and RoMa V2 (`roma.pt`) dense refinement.
  - Layout & ink segmentation powered by Koharu Layout 3 `apexD1` (`apexD1.safetensors`) with noise reduction and soft alpha blending.
- **Portable No-Model Distributions (`win-x64`)**: Added reproducible `cu130` (CUDA 13.0) and `cpu` standalone Windows x64 skeleton builders (`packaging/build_runtime.ps1`, `packaging/build.py`, `packaging/audit.py`), 7-Zip GUI self-extracting `.exe` packaging (`--archive sfx` / `--wrap-sfx`), native icon launcher `MangaRemake.exe` (`packaging/launcher.cs`), desktop shortcut creator (`packaging/create-shortcut.cmd`), bundled `README.txt`, `PACKAGE_MANIFEST.json` (`version` & `git_commit`), `SHA256SUMS.txt`, and `<archive>.sha256`.
- **Graphical Model Manager & Automatic GPU Probe**:
  - Added first-run and Settings-accessible `ModelDialog` (`src/manga_remake/ui/model_setup.py`) supporting one-click resumable HTTPS downloads (`model_transfer.py`) for all 6 required models (verified upstream `apexD1.safetensors` & `roma.pt`, plus the 4 ONNX assets hosted on `KeeE-dor/manga-remake-ui` `models-v1`), custom HTTPS mirrors, local directory import, and SHA-256 verification with metadata caching (`.verified-v1.json`).
  - Added portable startup GPU acceleration probe (`src/manga_remake/inference/startup.py`) that automatically falls back to CPU on incompatible hosts and persists the fallback reason in the bottom status bar.
- **Model Installer & Integrity Tooling**:
  - Added `manga_remake --version` and `doctor`/`verify` version reporting.
  - Added `install-models` CLI (`--from <dir>`, `--url <https_base_url>`, `--force`) unified onto `model_transfer.transfer` with resumable HTTPS download, SHA-256 verification, and atomic `.part`/`.bak` staging.
  - Enhanced `packaging/boot.py` startup checks to support `--check-launch`, rotating headless logs, and clean missing-model reporting.
- **1.x `.mrp` Compatibility**: Preserved read/edit compatibility for `.mrp` project archives created in 1.x while keeping 2.0 configs and logs isolated.

### Fixed
- Handled multiple save failures and auto-save failures cleanly in the editor exit confirmation dialog.
- Finalized active brush stroke and pan states on window focus loss or missed mouse release (such as external screenshot tools) and eliminated zoomed-out mipmap tile seams during and after brushing.
- Preserved single-page remake results across page and tab switches.

### Known Limitations
- Verified platforms are **Windows x64 (NVIDIA CUDA 13.0)** and **Windows x64 (CPU)**; DirectML is no longer supported, and macOS / Linux remain unverified.
- Public releases ship **without model weights**; users must obtain and install the 6 required weights separately under their upstream licenses.
