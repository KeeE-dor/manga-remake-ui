# AGENTS.md — manga-remake-rs

Rust + GPUI desktop app (`manga-remake-ui`) paired with a persistent Python inference worker (`scripts/koharu_layout.py`) for aligning, masking, editing, and remaking manga pages.

## Workspace & Package Boundaries

- **Actual repo root**: `manga-remake-rs/` (when opened from outer workspace `D:\manga-remake`, run all `cargo`, `git`, and Python commands inside `manga-remake-rs/`).
- `crates/manga-core` (`manga-core`): headless core — page matching (`matcher.rs`), alignment (`align/`, `registration.rs`), segmentation/blending (`segment.rs`, `blend.rs`), Python worker IPC (`layout_worker.rs`), `.mrp` storage (`project.rs`), export/PSD (`adapters/export/`, `psd_writer.rs`), ORT sessions & model downloads (`ort_session.rs`, `model_download.rs`), and dual-stream logging (`logging.rs`).
- `crates/manga-gui` (`manga-remake-ui`): GPUI desktop UI — app shell (`app.rs`), `AppState` & background event bus (`state/`), canvas & brush editor (`editor.rs`, `views/editor/`), match list & settings (`views/match_list/`, `views/settings_view.rs`), thumbnail LRU (`thumbs.rs`).
- `scripts/koharu_layout.py` + `scripts/vision/`: resident Python worker for Koharu text/bubble segmentation and RoMa dense/homography/panel-affine registration.
- `vendor/xattr`: vendored `[patch.crates-io]` override in root `Cargo.toml` fixing Linux `libc::ENOATTR` -> `ENODATA`; keep intact.
- **Unified pipeline only**: legacy "normal mode" and `bubble_unet.onnx` / `mangajanai_x2.onnx` have been removed. Active model checksums live in `scripts/models_manifest.json` (`ctd.onnx`, `dinov2_vits14.onnx`, `koharu.safetensors`, `matcher_resnet50.onnx`, `roma.pt`, `xfeat_backbone.onnx`, `xfeat_backbone.onnx.data`).

## Build, Lint & Test Commands

Run inside `manga-remake-rs/`:

- **Rust lint** (must pass cleanly):
  `cargo clippy --workspace --all-targets --locked -- -D warnings`
- **Rust unit & integration tests** (fast default suite; heavy live-Python/model GUI tests are `#[ignore]`):
  `cargo test --workspace --locked`
- **Ignored live-model GUI E2E tests** (run when modifying editor preview/remake flow):
  `cargo test -p manga-remake-ui --locked -- --ignored`
- **Single crate / test**:
  `cargo test -p manga-core --locked <test_name>`
  `cargo test -p manga-remake-ui --locked <test_name>`
- **Real-manga E2E smoke / full bench** (`crates/manga-core/tests/real_manga_e2e.rs`, reads `MANGA_E2E_RAW_DIR`, `MANGA_E2E_TOP_DIR`, `MANGA_E2E_SMOKE=1`, `MANGA_E2E_MAX_PAGES`, `MANGA_E2E_USE_GPU`):
  `cargo test --release -p manga-core --test real_manga_e2e --locked -- --ignored --nocapture`
- **Release build** (Windows produces `target/release/manga-remake-ui.exe` + `DirectML.dll`):
  `cargo build --release --locked`
- **Python verification** (use the configured manga Python env, e.g. `MANGA_LAYOUT_PYTHON` or `D:\Anaconda\envs\manga-env\python.exe` on Windows):
  - `python -m py_compile scripts/koharu_layout.py scripts/test_koharu_layout_policy.py`
  - `python -m unittest scripts/test_koharu_layout_policy.py -v`
  - `python scripts/verify_onnx.py`
  - `python scripts/koharu_layout.py --check-deps`
- **Windows CLI smoke test caveat**: release builds enable `#![windows_subsystem = "windows"]`, so running `manga-remake-ui.exe --check-models` directly in PowerShell detaches immediately; use `Start-Process ... -Wait -PassThru` to assert exit code `0`.
- **CI gap**: `.github/workflows/release.yml` builds and packages on `v*` tags (`scripts/koharu_layout.py`, `scripts/models_manifest.json`, `scripts/vision/*.py`), but does **not** run `cargo test`, `clippy`, or Python `unittest` — verify locally before pushing or tagging.

## Architecture Invariants & Gotchas

- **KHL1 binary IPC over `stdout`**: `scripts/koharu_layout.py` speaks binary `KHL1` framing over `sys.stdout` with `layout_worker.rs`. Never `print()` or write logs to `stdout` in Python; use `_log(level, event, **fields)` which writes `@KHL_LOG <json>` to `sys.stderr`.
- **Worker environment contract**: `layout_worker.rs` resolves Python via `MANGA_LAYOUT_PYTHON` (plus bundled/conda/venv fallbacks), supports `MANGA_LAYOUT_FORCE_CPU`, and passes explicit weight paths via `MANGA_KOHARU_WEIGHTS`, `MANGA_ROMA_WEIGHTS`, and `MANGA_MODELS_DIR`. Keep `scripts/models_manifest.json`, `scripts/models.sha256`, and `manga-core` download lists in sync when changing models.
- **GPU/ORT resilience**: `ort_session.rs` must fall back to CPU with a warning if DirectML/CoreML EP initialization fails rather than hard-failing. Python CUDA/MPS VRAM residency and OOM downgrade rules are verified by `scripts/test_koharu_layout_policy.py`.
- **Editor brush performance**: GPUI 0.2 `DirectXAtlas` reallocates GPU textures for `RenderImage` larger than `1024x1024`. Brush drag uses `256x256` single-pass composite `stroke_tiles` (`editor.rs` + `views/editor/canvas.rs`) and settles to full-page images on idle — do not revert to rebuilding full-page BGRA images per mouse-move event.
- **Editor job & save synchronization**: single-page editor remakes run through a background FIFO queue (`dispatch_next_editor_remake`), guarded against stale overwrites by `preview_seq` and against concurrent jobs by `has_non_preview_running_job()`. Failed `PendingSaveSnapshot` entries must never head-of-line block queued remakes, and idle editor workers release VRAM when finished.
- **Logging & hot-path red line**:
  - Dual streams (`app.log` + `events.jsonl`) live under `%LOCALAPPDATA%\MangaRemake\MangaRemakeGPUI\data\logs\` on Windows (`ProjectDirs::from("com", "MangaRemake", "MangaRemakeGPUI")`).
  - Never log inside UI frame render, `on_mouse_move`, brush capsule/tile loops, or per-pixel loops.

## Project Rules

Read and follow the companion rule files in `.agents/rules/`:
- `.agents/rules/coding-constraints.md` — search-before-write, minimal diff, function/nesting caps, no defensive bloat or unapproved dependencies, strict ROI discipline (never sacrifice algorithm accuracy for speed).
- `.agents/rules/logging-integration.md` — required `tracing` / `@KHL_LOG` instrumentation for new features, zero business coupling to `manga_core::logging` internals, no production `eprintln!`.
- `.agents/rules/git-commit-push.md` — every verified change must be committed (Conventional Commits, explicit paths) and pushed to `origin/master`.
- `.agents/rules/health-test-smoke.md` — after runtime code changes, run a real multi-page smoke test (`real_manga_e2e`, default 3 pages) on the local health-test dataset before committing/pushing.
