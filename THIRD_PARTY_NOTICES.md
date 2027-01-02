# Third-Party Notices (Manga Remake 2.0 · Python Distribution)

This document distinguishes between original code authored in this repository and third-party source code, Python runtimes, native libraries, and model weights bundled or referenced by the standalone Python 2.0 distribution.

## Licensing Summary

- **Repository-authored source code**: MIT License (`LICENSE`).
- **Standalone Windows binary bundles (with PyQt6)**: Redistributed as a whole under **GPL-3.0** (unless a commercial PyQt6/Qt license is obtained).
- **Public releases**: Distributed **without model weights**; users obtain the 6 required weights independently under their respective upstream license terms.

## 1. Repository-Owned Code

All original Python source code, packaging scripts, Windows launchers, verification tooling, and documentation authored in **Manga Remake 2.0** (`python-modular`) are licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

- Copyright (c) 2026-2027 KeeE-dor / manga-remake-ui contributors
- Scope: `src/manga_remake/` (excluding `src/manga_remake/vendor_vision/`), `packaging/`, `tools/`, `tests/`, and `docs/`.

The MIT License does **not** cover any third-party inference code, pretrained/fine-tuned model weights, datasets, or binary runtimes listed below. Note that the legacy Rust binary (`manga-remake-ui.exe`), GPUI, and `DirectML.dll` are **retired** from the Python 2.0 runtime.

---

## 2. Third-Party Python Runtime & Core Libraries

Exact pinned versions for the Windows x64 portable packages are recorded in `packaging/runtime-lock.json` (CUDA `cu130`) and `packaging/runtime-lock.cpu.json` (CPU), and the active lock file is copied into each distribution as `runtime-lock.json`.

| Component | License | Role in Python 2.0 Distribution | Redistribution Notes |
|---|---|---|---|
| **CPython 3.12 (`python-build-standalone`)** | PSF-2.0 / MIT | Embedded standalone Windows x64 interpreter (`python/`) | Include PSF license terms; no dependency on host Python. |
| **PyQt6 / PyQt6-Qt6 / PyQt6_sip** | **GPL-3.0** (or Riverbank / Qt Commercial) | Desktop GUI workbench, editor canvas, native file dialogs | **Important copyleft notice**: redistributing bundled PyQt6 binaries is governed by GPL-3.0 unless a commercial PyQt6/Qt license is obtained. |
| **PyTorch & TorchVision** | BSD-3-Clause (plus NVIDIA CUDA Toolkit EULA for `cu130` wheels) | Koharu Layout 3 apexD1 segmentation & RoMa V2 refinement | Follow BSD-3-Clause and NVIDIA CUDA redistribution terms for GPU builds. |
| **ONNX Runtime (`onnxruntime-gpu` / `onnxruntime`)** | MIT | Local ONNX inference (DINOv2, ResNet50, XFeat) | MIT licensed; CUDA EP uses bundled PyTorch CUDA runtime DLLs on Windows. |
| **OpenCV (`opencv-python-headless` 4.x)** | Apache-2.0 | Deterministic homography/warp/morphology/canvas stroke ops | Pinned to a **single** OpenCV 4.x distribution (`opencv-python-headless`) to keep `warpAffine` boundary parity. |
| **Pillow** | MIT-CMU | Image decoding and encoding | Retain Pillow license notice. |
| **NumPy / SciPy** | BSD-3-Clause | Numerical arrays, Hungarian assignment (`linear_sum_assignment`), geometry | Retain BSD-3-Clause notices. |
| **SafeTensors / Einops / Rich** | Apache-2.0 / MIT | apexD1 weight loading, tensor operations and diagnostics | Retain upstream Apache-2.0 / MIT notices. |
| **MSVC App-Local CRT DLLs** | Microsoft Visual C++ Redistributable License | `vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`, etc. | Bundled for clean-machine execution without separate VC++ install. |

---

## 3. Third-Party Vision Code & Model Weights

The model hashes below match `src/manga_remake/inference/models_manifest.json`. **Public releases do not bundle any model weights** (`packaging/build.py` without `--models`); users obtain these files independently under upstream license terms and install them into `models/` (verified by size and SHA-256).

| Component / Model | File(s) & Approx. Size | Upstream Version / Commit | Known Upstream License | Local Notice Path | SHA-256 | Distribution & Runtime Notes |
|---|---|---|---|---|---|---|
| **Koharu Layout 3 apexD1** | `models/apexD1.safetensors` (~1.11 GiB) | `mayocream/koharu-layout-3-rc` | Adapted code: Apache-2.0 (`D-FINE-seg`, `DINOv3`/`ViTMatte` adapters) & MIT (`BiRefNet-V2`); weights subject to upstream Koharu / DINOv3 terms | `src/manga_remake/layout/apex_model.py` | `540bcacd2f185a5427b02cb59c2652b2922eb27a81e6a45f5bc992c9070e54a6` | Not bundled in public releases; user-obtained under upstream terms. |
| **RoMa V2** | `models/roma.pt` (~1,045 MiB) | `95c9968145c8906b7b59383258e9f73b02853d89` | Code: MIT; weights depend on Meta DINOv3 | `src/manga_remake/vendor_vision/roma/LICENSE` | `1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7` | Not bundled in public releases; user-obtained under MIT + Meta DINOv3 terms. |
| **DINOv3** | `src/manga_remake/vendor_vision/dino/` | `adc254450203739c8149213a7a69d8d905b4fcfa` | **Meta DINOv3 License (custom, non-OSI)** | `src/manga_remake/vendor_vision/dino/LICENSE.md` | N/A (source code) | Retain full DINOv3 License text and comply with Trade Controls / prohibited end-use restrictions. |
| **XFeat** | `models/xfeat_backbone.onnx` + `models/xfeat_backbone.onnx.data` (~2.7 MiB) | Verlab XFeat | Apache-2.0 | Upstream project | `86d7d549b380405f208933efb5202e1584d9762f3a72e06e7ed81ca1436972e0` / `d4498528d37bf7c737cce9c135f9b0340d828bab7dc808339e50553ac8c1b7d9` | Not bundled in public releases; `.onnx.data` MUST stay beside `.onnx`. |
| **ResNet50 Matcher** | `models/matcher_resnet50.onnx` (~89.6 MiB) | Exported TorchVision ResNet50 feature extractor | BSD-3-Clause (TorchVision ResNet50 model definition & upstream checkpoint) | Upstream project | `5a3b21b18feffe13ab2e939c16eae694236e9699e64046f3ea606ee017214bdb` | Not bundled in public releases; user-obtained under BSD-3-Clause terms. |
| **DINOv2 ViT-S/14** | `models/dinov2_vits14.onnx` (~84.4 MiB) | Meta DINOv2 | Apache-2.0 | Upstream project | `6266c3cd72db6953cecdcbfeab9422a9f783d96f1a4e296ba70ffbac43b54a18` | Not bundled in public releases; Apache-2.0, retain attribution and license text. |

---

## 4. Lucide icons

[Lucide](https://lucide.dev/icons/) in `ui/transport.py`: play, pause, square, chevron-up, chevron-down, maximize-2, minimize-2, lock, lock-open, link, link-off, trash, list-x, square-pen, refresh-ccw search, plus and minus.

```
ISC License

Copyright (c) 2026 Lucide Icons and Contributors

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

---

The following Lucide icons are derived from the Feather project:

airplay, alert-circle, alert-octagon, alert-triangle, aperture, arrow-down-circle, arrow-down-left, arrow-down-right, arrow-down, arrow-left-circle, arrow-left, arrow-right-circle, arrow-right, arrow-up-circle, arrow-up-left, arrow-up-right, arrow-up, at-sign, calendar, cast, check, chevron-down, chevron-left, chevron-right, chevron-up, chevrons-down, chevrons-left, chevrons-right, chevrons-up, circle, clipboard, clock, code, columns, command, compass, corner-down-left, corner-down-right, corner-left-down, corner-left-up, corner-right-down, corner-right-up, corner-up-left, corner-up-right, crosshair, database, divide-circle, divide-square, dollar-sign, download, external-link, feather, frown, hash, headphones, help-circle, info, italic, key, layout, life-buoy, link-2, link, loader, lock, log-in, log-out, maximize, meh, minimize, minimize-2, minus-circle, minus-square, minus, monitor, moon, more-horizontal, more-vertical, move, music, navigation-2, navigation, octagon, pause-circle, percent, plus-circle, plus-square, plus, power, radio, rss, search, server, share, shopping-bag, sidebar, smartphone, smile, square, table-2, tablet, target, terminal, trash-2, trash, triangle, tv, type, upload, x-circle, x-octagon, x-square, x, zoom-in, zoom-out

The MIT License (MIT) (for the icons listed above)

Copyright (c) 2013-present Cole Bemis

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 5. Pre-Distribution Checklist

- Prefer distributing the **without-models** archive (`packaging/build.py` without `--models`) for public channels; instruct users to place verified weights in `models/` (SHA-256 checked automatically on startup and before inference).
- Review **PyQt6 GPL-3.0** and **Meta DINOv3 License** obligations before publishing any binary bundle.
- Verify `SHA256SUMS.txt` and `PACKAGE_MANIFEST.json` before release publication.


### Historical model notices

Earlier releases referenced the following models. The current manifest and portable builds exclude both.

| Component / Model | File(s) & Approx. Size | Upstream Version / Commit | License | Local Notice Path | SHA-256 | Redistribution Notes |
|---|---|---|---|---|---|---|
| **Koharu Layout HighRes** | `models/koharu.safetensors` (~178 MB) | `68077eb09401a46e548190ff2786bd405113ea8b` (RF-DETR Seg 2XL fine-tune) | Apache-2.0 | `src/manga_remake/vendor_vision/koharu/LICENSE`, `NOTICE` | `03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255` | Include Apache-2.0 license and NOTICE; trained on Manga109 (dataset not bundled). |
| **Comic Text Detector (CTD)** | `models/ctd.onnx` (~90 MB) | Upstream `comic-text-detector` | GPL-3.0 (code) / verify weight origin | Upstream project | `1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f` | Strong copyleft (GPL-3.0); user-fetched recommended for public releases. |
