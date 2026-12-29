# Manga Remake 2.0 Device Capability Matrix (P2)

Recorded during Phase P2 migration verification (`verify_20261229T032357Z`). Non-local platforms and execution providers are explicitly marked `unverified` until tested on real target hardware.

## Measured Development Host

- **OS**: Windows 11 (`Windows-11-10.0.26300-SP0`, AMD64)
- **Python**: `3.12.12`
- **PyTorch**: `2.13.0+cu130` (`cuda_available=True`, `mps_available=False`)
- **GPU**: `NVIDIA GeForce RTX 5070 Ti Laptop GPU` (Driver `621.47`, VRAM `12227 MiB`)
- **ONNX Runtime**: `1.28.0`
  - `get_available_providers()`: `['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']`
  - Real `InferenceSession` active providers: `['CUDAExecutionProvider', 'CPUExecutionProvider']`
  - TensorRT probe: fails to load `onnxruntime_providers_tensorrt.dll` due to missing `nvinfer_10.dll` (`TensorrtExecutionProvider silently dropped`); `device.py` skips TensorRT and logs `tensorrt_skipped_unverified_runtime_dll`.
  - **Windows CUDA 13 DLL preload observation (P2.1)**: `onnxruntime_providers_cuda.dll` depends on `cublasLt64_13.dll`. When `torch` (`2.13.0+cu130`) is imported in the same Python process first, `torch/lib` satisfies `cublasLt64_13.dll` and ORT initializes `CUDAExecutionProvider` normally; in a standalone process where `onnxruntime` loads without `torch` (or without CUDA 13 DLLs on `PATH`), ORT silently drops `CUDAExecutionProvider` to `CPUExecutionProvider` (or raises `EXTERNAL_TOOL_FAILED` when `allow_cpu_fallback=False`). P3/P9 packaging must bundle or register CUDA 13 shared libraries explicitly.

## Execution Provider & Hardware Status

| Platform / EP | Status | Notes |
| --- | --- | --- |
| Windows + PyTorch CUDA | verified | Tested on RTX 5070 Ti (`torch 2.13.0+cu130`); Koharu RF-DETR & RoMa V2 run on `cuda` |
| Windows + ORT `CUDAExecutionProvider` | verified (fallback guarded) | Validated via real `InferenceSession` init on all 4 ONNX models (`load_count == 1`) |
| Windows + ORT `TensorrtExecutionProvider` | fallback_only | Fails without `nvinfer_10.dll`; skipped/logged in `device.py`, falls back to CUDA/CPU |
| Windows + CPU (`CPUExecutionProvider` / PyTorch CPU) | verified (unit & fallback) | Verified via unit tests & GPU-unavailable fallback drills |
| Windows + ORT `DirectML` | unverified | Not installed/tested in Python ORT on this host |
| macOS + PyTorch `MPS` | unverified | Not tested on Apple Silicon hardware (simulated policy unit tests only) |
| macOS + ORT `CoreMLExecutionProvider` | unverified | Not tested on Apple Silicon hardware |
| Linux + CUDA | unverified | Not tested on Linux target |
| Linux + CPU | unverified | Not tested on Linux target |

## Local OpenCV Distribution Inventory (Read-Only)

Observed in the development Python environment (`manga-env`) via `manga_remake.inference.device.probe_opencv_distributions()`:

- `opencv-contrib-python` `4.13.0.92`
- `opencv-python` `4.13.0.92`
- `opencv-python-headless` `4.13.0.92`

Policy:
- Do **not** uninstall packages from the user's development environment.
- Portable/isolated release environments (P9) MUST pin exactly one approved OpenCV 4.x distribution to prevent `cv2` DLL/ABI shadowing.

## Logging & Fallback Rules

- All inference diagnostics emit structured JSON lines (`@INFER_LOG ...`) strictly to `sys.stderr`, never `sys.stdout`.
- `requested_device` (`auto | cuda | mps | cpu`) is tracked separately from `actual_device`.
- `MANGA_LAYOUT_FORCE_CPU=1` takes highest priority over explicit `cuda`/`mps` requests in `layout/runtime.py::_resolve_device` (verified in P2.2).
- GPU initialization or MPS runtime failure triggers a visible warning and CPU fallback only when `allow_cpu_fallback=True`; when `allow_cpu_fallback=False`, both ONNX (`OnnxSessionManager`) and PyTorch (`Detector` / RoMa) raise immediately without silent CPU fallback.
- Cross-device numerical parity budgets are tracked separately from same-device `0 px` deterministic replay (`tools/reference/comparator.py::ERROR_BUDGET_POLICIES`): e.g. CTD CPU vs CUDA produces minor floating-point mask shifts (`1–9 px` on `005`/`006`), whereas same-input/same-device KHL1 vs Direct Python remains strictly `0 px`.
- Simulated OOM fault drills (`tests/test_inference_faults.py`) are strictly separated from real GPU runs in reports; `LayoutInferenceService` isolates OOM downgrade and RoMa device state per instance via `LayoutRuntimeState`.
