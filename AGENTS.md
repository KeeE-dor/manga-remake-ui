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
- **Real-manga E2E smoke / full bench** (`crates/manga-core/tests/real_manga_e2e.rs`, defaults to `测试图集/底图` & `测试图集/顶图`, overridable via `MANGA_E2E_RAW_DIR`, `MANGA_E2E_TOP_DIR`, `MANGA_E2E_SMOKE=1`, `MANGA_E2E_MAX_PAGES`, `MANGA_E2E_USE_GPU`):
  `cargo test --release -p manga-core --test real_manga_e2e --locked -- --ignored --nocapture`
- **Release build** (Windows produces `target/release/manga-remake-ui.exe` + `DirectML.dll`):
  `cargo build --release --locked`
- **Windows portable package** (`scripts/package_release.ps1`, flags `-SkipBuild`, `-SkipModels`, `-SkipPython`, `-PythonBackend cu130|cu128|cu126|cpu`, `-RebuildPython`, `-Archive none|7z|zip`):
  - `scripts/build_portable_python.ps1` builds the standalone runtime into `dist/python-cache/<backend>/` via `uv` + python-build-standalone + `scripts/portable-requirements.txt` (default backend `cu130`).
  - `package_release.ps1` bundles MSVC App-Local CRT DLLs, creates empty `config/` + `logs/` placeholders, copies `python/`, writes `SHA256SUMS.txt`, and sandbox-verifies the staged package with host `PATH`/`PYTHON*`/`CONDA_*` stripped and `APPDATA`/`LOCALAPPDATA`/`USERPROFILE` redirected to empty decoys.
- **Python verification** (use the configured manga Python env, e.g. `MANGA_LAYOUT_PYTHON` or `D:\Anaconda\envs\manga-env\python.exe` on Windows):
  - `python -m py_compile scripts/koharu_layout.py scripts/test_koharu_layout_policy.py`
  - `python -m unittest scripts/test_koharu_layout_policy.py -v`
  - `python scripts/verify_onnx.py`
  - `python scripts/koharu_layout.py --check-deps`
- **Windows CLI smoke test caveat**: release builds enable `#![windows_subsystem = "windows"]`, so running `manga-remake-ui.exe --check-models` directly in PowerShell detaches immediately; use `Start-Process ... -Wait -PassThru` to assert exit code `0`.
- **CI gap**: `.github/workflows/release.yml` builds and packages on `v*` tags (`scripts/koharu_layout.py`, `scripts/models_manifest.json`, `scripts/vision/*.py`), but does **not** run `cargo test`, `clippy`, or Python `unittest` — verify locally before pushing or tagging.

## Architecture Invariants & Gotchas

- **KHL1 binary IPC over `stdout`**: `scripts/koharu_layout.py` speaks binary `KHL1` framing over `sys.stdout` with `layout_worker.rs`. Never `print()` or write logs to `stdout` in Python; use `_log(level, event, **fields)` which writes `@KHL_LOG <json>` to `sys.stderr`.
- **Worker environment contract**: `layout_worker.rs` resolves Python via `MANGA_LAYOUT_PYTHON`, then the bundled portable runtime (`<app_root>/python/` or `venv/`, strictly locked with no host fallback when present), then dev-mode conda/venv/PATH fallbacks; it supports `MANGA_LAYOUT_FORCE_CPU`, strips host `PYTHON*`/`CONDA_*`/`VIRTUAL_ENV` for bundled Python, sets `PYTHONNOUSERSITE=1`/UTF-8, and passes explicit weight paths via `MANGA_KOHARU_WEIGHTS`, `MANGA_ROMA_WEIGHTS`, and `MANGA_MODELS_DIR`. Keep `scripts/models_manifest.json`, `scripts/models.sha256`, and `manga-core` download lists in sync when changing models.
- **GPU/ORT resilience**: `ort_session.rs` must fall back to CPU with a warning if DirectML/CoreML EP initialization fails rather than hard-failing. Python CUDA/MPS VRAM residency and OOM downgrade rules are verified by `scripts/test_koharu_layout_policy.py`.
- **Editor brush performance**: GPUI 0.2 `DirectXAtlas` reallocates GPU textures for `RenderImage` larger than `1024x1024`. Brush drag uses `256x256` single-pass composite `stroke_tiles` (`editor.rs` + `views/editor/canvas.rs`) and settles to full-page images on idle — do not revert to rebuilding full-page BGRA images per mouse-move event.
- **Editor job & save synchronization**: single-page editor remakes run through a background FIFO queue (`dispatch_next_editor_remake`), guarded against stale overwrites by `preview_seq` and against concurrent jobs by `has_non_preview_running_job()`. Failed `PendingSaveSnapshot` entries must never head-of-line block queued remakes, and idle editor workers release VRAM when finished.
- **Logging & hot-path red line**:
  - Always-portable layout: dual streams (`app.log` + `events.jsonl`) live under `<app_root>/logs/` (next to the executable, or next to the `.app` bundle on macOS), settings under `<app_root>/config/settings.json`, and models under `<app_root>/models/` (`manga_core::paths`). Never read/write `AppData` or `~/.config`; during development they resolve under `target/<profile>/`.
  - Never log inside UI frame render, `on_mouse_move`, brush capsule/tile loops, or per-pixel loops.

## Mandatory Project Rules

All agents (Antigravity, `dsh`, WorkBuddy/CodeBuddy, Codex, Cursor, etc.) MUST follow these hard rules (full Chinese text in `.agents/rules/*.md`):

1. **Coding & ROI** (`.agents/rules/coding-constraints.md`):
   - Search existing code before writing; never reinvent reusable helpers/types/constants.
   - Minimal diff only — touch only files/logic required by the task; do not opportunistically refactor unrelated code or change public signatures.
   - Keep functions <= 50 lines and nesting <= 3 (prefer early `return`).
   - No defensive bloat: never wrap `try/catch` to swallow errors, no unnecessary fallbacks or dead compatibility branches.
   - Never add new third-party dependencies without prior explanation and explicit user approval.
   - Enforce ROI discipline: do not trade algorithm accuracy/functionality for speed, and do not add 90% complexity for 10% gain.
2. **Logging Integration** (`.agents/rules/logging-integration.md`):
   - Every new feature, background job, pipeline stage, IO/download, or key state transition must emit structured `snake_case` logs via `tracing::*!` (Rust) or `_log(level, event, **fields)` writing `@KHL_LOG <json>` to `sys.stderr` (Python — never `stdout`).
   - Keep business modules decoupled from `manga_core::logging` internals; no production `eprintln!`/`println!` (CLI output excepted); never log secrets or raw pixels; zero logging in frame render, `on_mouse_move`, brush/tile loops, or per-pixel loops.
3. **Post-Change Health-Test Verification** (`.agents/rules/health-test-smoke.md`):
   - Whenever runtime code changes (`manga-core`, `manga-gui`, `scripts/koharu_layout.py`, `scripts/vision/`), run local health-test E2E after `clippy` and unit tests and **before** `git commit`/`push` (docs/rules-only edits may skip, stated explicitly):
     - General engineering/UI/IO/perf changes: `MANGA_E2E_SMOKE=1` + `cargo test --release -p manga-core --test real_manga_e2e --locked -- --ignored --nocapture` (5-page match + 2-page full render/PSD/PNG/`.mrp` + GPU).
     - Alignment/mask algorithm changes (`scripts/koharu_layout.py`, `scripts/vision/`, `align/`, `segment.rs`): set `MANGA_E2E_SMOKE=0` and run full >=3 pages.
     - Editor preview/remake state changes (`crates/manga-gui/src/state/`): also run `cargo test -p manga-remake-ui --locked -- --ignored`.
   - Default local fixture dataset: `测试图集/底图` and `测试图集/顶图` (gitignored; overridable via `MANGA_E2E_RAW_DIR`/`MANGA_E2E_TOP_DIR`). Never mutate source test folders; report mode, page count, exit code, and timings (or explicitly report if `测试图集` is absent).
4. **Git Commit & Push** (`.agents/rules/git-commit-push.md`):
   - After every verified change (unless the user explicitly asks not to commit or the task is read-only), stage only the exact modified paths (never blind `git add -A`), commit with Conventional Commits (`feat`, `fix`, `perf`, `refactor`, `docs`, `chore`), and `git push` to `origin/master`.
   - Never commit/push with failing checks or conflicts; never force-push `master`; verify remote SHA and report the commit hash.

Mandatory before work (including GPU tests and shared edits): read and follow .agents/rules/parallel-development.md. All worktrees share one local queue.
