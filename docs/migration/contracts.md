# Manga Remake 2.0 — P1 Pipeline & Domain Contracts

## 1. Coordinate Spaces & ROI Rules

| CoordinateSpace | Definition |
|---|---|
| `native_top` | Unaligned translated top image pixel grid `(H_top, W_top)` |
| `base_aligned` | Raw base image pixel grid `(H_base, W_base)`; all `AlignResult`, `MaskResult`, and `PageLayers` outputs live here |
| `model_grid` | Fixed neural model input grid (e.g., RF-DETR `1920x1920` top-left letterbox) |

- **ROI convention**: `RoiBox(y0, y1, x0, x1)` uses half-open intervals `[y0, y1) x [x0, x1)` matching NumPy slices `arr[y0:y1, x0:x1]`.
- **Conversion boundary**: Conversions from `(x, y, w, h)` happen once at ingress via `RoiBox.from_xywh()`.
- **Pixel centers**: Discrete pixel indices `(x, y)` represent centers at `(x + 0.5, y + 0.5)` when transforming across coordinate spaces.

## 2. Array Dtype & Ownership

| Tensor | Dtype & Shape | Ownership |
|---|---|---|
| RGB image (`base`, `aligned_top`, `flattened`) | `uint8[H, W, 3]` | Zero-copy read-only view (`writeable=False`) via `as_readonly_view()` |
| Valid mask (`valid_mask`) | `bool[H, W]` | Read-only view |
| Coverage / text / oob / local mask / `review_text` | `uint8[H, W]` (0–255 soft mask allowed) | Read-only view; `None` is strictly distinct from all-zero array |

## 3. Configuration, Enum & KHL1 Wire Mapping

All legacy `v1` (`RemakeConfig`) and `v2` (`ConfigV2`) JSON files parse through `load_config_dict()` / `load_config_json()`.

| Category | Rust / Legacy Serde | Alias (deprecated) | Canonical ConfigV2 ID | UI Label |
|---|---|---|---|---|
| Matcher | `ResNet50` | — | `matcher.resnet50` | ResNet50 (默认) |
| Matcher | `Dinov2` | — | `matcher.dinov2` | DINOv2 |
| Align | `DirectResize` | — | `align.direct_resize` | 直接缩放 |
| Align | `Homography` | — | `align.xfeat_homography` | XFeat 单应性 |
| Align | `Tps` | — | `align.xfeat_tps` | XFeat TPS 弹性对齐 |
| Mask | `HybridTextBubble` | `ResNetUNet`, `ComicTextDetector`, `mask.bubble_unet`, `mask.comic_text_detector` | `mask.hybrid_text_bubble` | 混合文本/气泡分割 |
| Blend | `SoftAlpha` | `Poisson`, `blend.poisson` | `blend.soft_alpha` | 柔和 Alpha 合成 |
| Export | `DirectImage` | — | `export.image` | 直接导出图片 |
| Export | `LayeredFolder` | — | `export.layered_dir` | 分层文件夹 |
| Export | `NativePsd` | `PhotoshopCompat`, `export.photoshop` | `export.native_psd` | 原生 PSD |

### KHL1 8-Byte Options (`struct.pack("<BBBBBBBB", ...)`)

| Byte | Field | Values |
|---|---|---|
| 0 | `roma_warp_mode` | `0=Auto`, `1=GlobalHomography`, `2=PanelAffine`, `3=SmoothNonRigid` |
| 1 | `roma_nonrigid_strength` | `0=Gentle`, `1=Balanced`, `2=Tight` |
| 2 | `align_resample_filter` | `0=Lanczos4`, `1=Cubic` |
| 3 | `top_tone_match` | `0=Off`, `1=Auto`, `2=Gentle`, `3=Strong` |
| 4 | `top_sharpen` | `0=Off`, `1=Light`, `2=Medium`, `3=Strong` |
| 5 | `mask_expand` | `0=Compact`, `1=Standard`, `2=Wide` |
| 6 | `mask_coverage` | `0=TextOnly`, `1=PlainBubble` |
| 7 | Reserved | `0` |

## 4. Stage Protocol & Graph Validation

`PipelineGraph` performs static validation before execution:
1. Rejects duplicate `stage_id` or duplicate output producers.
2. Rejects missing input dependencies.
3. Rejects dependency cycles via deterministic topological sort.
4. Rejects disabling any required stage, or disabling an optional stage without `has_passthrough=True`.

## 5. Cache Key Structure & Invalidation Matrix

`StageCacheKey` hashes `(stage_id, stage_version, input_fingerprints, crop_region, coord_space, model_digest, params_hash, upstream_keys, device_key)`. It **excludes `job_id`** so identical work replays across jobs.

| Change | Match | Align | Mask | Export |
|---|---|---|---|---|
| `output_format` / `jpeg_quality` / `png_compress_level` | HIT | HIT | HIT | MISS |
| `mask_coverage` | HIT | HIT | MISS | MISS |
| `roma_warp_mode` / `align_resample_filter` | HIT | MISS | MISS | MISS |
| Input `content_fingerprint` | MISS | MISS | MISS | MISS |

## 6. Business Statuses & Version Guard

Terminal `PageBusinessStatus` values: `COMPLETED`, `NEEDS_REVIEW`, `FAILED`, `CANCELLED`, `UNPAIRED`, `EXCLUDED`, `REUSED`. `BatchSummary.is_balanced()` guarantees `total == sum(all 7 counts)`. `VersionedCommitSink` rejects any commit whose `VersionGuard(job_id, page_version, edit_version)` does not match the registered active version.
