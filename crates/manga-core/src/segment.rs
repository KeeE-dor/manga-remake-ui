use crate::config::RemakeConfig;
use crate::ort_session::CoreError;
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{GrayImage, Luma, RgbImage};
use ort::session::Session;
use ort::value::TensorRef;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

fn resize_rgb(img: &RgbImage, dst_w: u32, dst_h: u32, alg: ResizeAlg) -> Result<RgbImage, CoreError> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(CoreError::InvalidInput(
            "Image dimensions must be > 0 for resize".to_string(),
        ));
    }
    let src = ImageRef::new(w, h, img.as_raw(), PixelType::U8x3)
        .map_err(|e| CoreError::InvalidInput(format!("resize src error: {e}")))?;
    let mut dst = Image::new(dst_w, dst_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(alg);
    resizer
        .resize(&src, &mut dst, &opts)
        .map_err(|e| CoreError::InvalidInput(format!("resize error: {e}")))?;
    RgbImage::from_raw(dst_w, dst_h, dst.into_vec())
        .ok_or_else(|| CoreError::InvalidInput("failed to build resized RgbImage".to_string()))
}

#[derive(Debug, Clone)]
pub struct DualTextMasks {
    pub base_text: GrayImage,
    pub top_text: GrayImage,
}

pub struct ComicTextDetectorOnnx {
    pub session: Arc<Mutex<Session>>,
    pub threshold: f32,
}

impl ComicTextDetectorOnnx {
    pub fn new(session: Arc<Mutex<Session>>) -> Self {
        Self {
            session,
            threshold: 0.5,
        }
    }
}

impl ComicTextDetectorOnnx {
    /// Runs ComicTextDetector on a single image and returns a probability map (`0..=255`).
    pub fn predict_prob_map(
        &mut self,
        img: &RgbImage,
        config: &RemakeConfig,
    ) -> Result<GrayImage, CoreError> {
        let mut session = self
            .session
            .lock()
            .map_err(|e| CoreError::Ort(format!("Failed to lock detector session: {e}")))?;
        let mut input_buf = vec![0.0f32; 3 * 1024 * 1024];
        if img.width().max(img.height()) > 1024 {
            let global = detect_text_prob_map(&mut session, img, &mut input_buf)?;
            let local = tiled_inference_prob(img, 1024, 192, |tile| {
                detect_text_prob_map(&mut session, tile, &mut input_buf)
            })?;
            Ok(union_gray_masks(&global, &local))
        } else if config.tiled_inference {
            tiled_inference_prob(img, config.tile_size, config.tile_overlap, |tile| {
                detect_text_prob_map(&mut session, tile, &mut input_buf)
            })
        } else {
            detect_text_prob_map(&mut session, img, &mut input_buf)
        }
    }

    /// Runs ComicTextDetector on both `base` and `aligned_top`, returning individual probability
    /// maps.
    pub fn predict_dual(
        &mut self,
        base: &RgbImage,
        aligned_top: &RgbImage,
        config: &RemakeConfig,
    ) -> Result<DualTextMasks, CoreError> {
        let base_text = self.predict_prob_map(base, config)?;
        let top_text = self.predict_prob_map(aligned_top, config)?;
        Ok(DualTextMasks {
            base_text,
            top_text,
        })
    }
}

pub fn union_gray_masks(a: &GrayImage, b: &GrayImage) -> GrayImage {
    let (w, h) = a.dimensions();
    if (w, h) == b.dimensions() {
        let raw: Vec<u8> = a
            .as_raw()
            .iter()
            .zip(b.as_raw())
            .map(|(&av, &bv)| av.max(bv))
            .collect();
        return GrayImage::from_raw(w, h, raw)
            .expect("union_gray_masks dimensions match raw buffer");
    }
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let av = a.get_pixel(x, y)[0];
            let bv = if x < b.width() && y < b.height() {
                b.get_pixel(x, y)[0]
            } else {
                0
            };
            out.put_pixel(x, y, Luma([av.max(bv)]));
        }
    }
    out
}

fn resize_gray_bilinear(img: &GrayImage, dst_w: u32, dst_h: u32) -> Result<GrayImage, CoreError> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(CoreError::InvalidInput(
            "Gray image dimensions must be > 0".to_string(),
        ));
    }
    let src = ImageRef::new(w, h, img.as_raw(), PixelType::U8)
        .map_err(|e| CoreError::InvalidInput(format!("gray resize src error: {e}")))?;
    let mut dst = Image::new(dst_w, dst_h, PixelType::U8);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    resizer
        .resize(&src, &mut dst, &opts)
        .map_err(|e| CoreError::InvalidInput(format!("gray resize error: {e}")))?;
    GrayImage::from_raw(dst_w, dst_h, dst.into_vec())
        .ok_or_else(|| CoreError::InvalidInput("failed to build resized GrayImage".to_string()))
}

// ComicTextDetector uses RGB /255 and its `seg` output [1,1,1024,1024], clamped to [0, 1] -> 0..=255.
fn detect_text_prob_map(
    session: &mut Session,
    img: &RgbImage,
    input_buf: &mut [f32],
) -> Result<GrayImage, CoreError> {
    let (w, h) = img.dimensions();
    let side = 1024u32;
    let scale = side as f32 / w.max(h) as f32;
    let (rw, rh) = (
        ((w as f32 * scale).round() as u32).clamp(1, side),
        ((h as f32 * scale).round() as u32).clamp(1, side),
    );
    let owned_resized;
    let src_img: &RgbImage = if rw == w && rh == h {
        img
    } else {
        owned_resized = resize_rgb(img, rw, rh, ResizeAlg::Convolution(FilterType::Bilinear))?;
        &owned_resized
    };

    if rw < side || rh < side {
        input_buf.fill(0.0);
    }
    let side_usize = side as usize;
    let plane_size = side_usize * side_usize;
    let (r_plane, rest) = input_buf.split_at_mut(plane_size);
    let (g_plane, b_plane) = rest.split_at_mut(plane_size);
    let src_raw = src_img.as_raw();
    let rw_usize = rw as usize;
    let rh_usize = rh as usize;
    const INV_255: f32 = 1.0 / 255.0;
    for y in 0..rh_usize {
        let dst_row = y * side_usize;
        let src_row = y * rw_usize * 3;
        let r_row = &mut r_plane[dst_row..dst_row + rw_usize];
        let g_row = &mut g_plane[dst_row..dst_row + rw_usize];
        let b_row = &mut b_plane[dst_row..dst_row + rw_usize];
        let src_slice = &src_raw[src_row..src_row + rw_usize * 3];
        for x in 0..rw_usize {
            let idx = x * 3;
            r_row[x] = src_slice[idx] as f32 * INV_255;
            g_row[x] = src_slice[idx + 1] as f32 * INV_255;
            b_row[x] = src_slice[idx + 2] as f32 * INV_255;
        }
    }

    let input = TensorRef::from_array_view(([1usize, 3, 1024, 1024], &*input_buf))
        .map_err(|e| CoreError::Ort(e.to_string()))?;
    let outputs = session
        .run(ort::inputs![input])
        .map_err(|e| CoreError::Ort(e.to_string()))?;
    let (shape, data) = outputs
        .get("seg")
        .ok_or_else(|| CoreError::Ort("CTD missing seg".into()))?
        .try_extract_tensor::<f32>()
        .map_err(|e| CoreError::Ort(e.to_string()))?;
    if shape.as_ref() != [1, 1, 1024, 1024] || data.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::Ort("CTD invalid segmentation output".into()));
    }
    let mask = GrayImage::from_fn(rw, rh, |px, py| {
        let p = data[(py * side + px) as usize].clamp(0.0, 1.0);
        Luma([(p * 255.0).round() as u8])
    });
    if rw == w && rh == h {
        Ok(mask)
    } else {
        resize_gray_bilinear(&mask, w, h)
    }
}

fn tiled_inference_prob<F>(
    img: &RgbImage,
    tile_size: u32,
    tile_overlap: u32,
    mut predict_tile: F,
) -> Result<GrayImage, CoreError>
where
    F: FnMut(&RgbImage) -> Result<GrayImage, CoreError>,
{
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Ok(GrayImage::new(w, h));
    }
    let tile_w = tile_size.max(64).min(w);
    let tile_h = tile_size.max(64).min(h);
    let overlap = tile_overlap.min(tile_w / 2).min(tile_h / 2);
    let stride_x = (tile_w.saturating_sub(overlap)).max(1);
    let stride_y = (tile_h.saturating_sub(overlap)).max(1);

    let mut xs = Vec::new();
    let mut x = 0u32;
    loop {
        let start = if x + tile_w >= w { w.saturating_sub(tile_w) } else { x };
        if xs.last().copied() != Some(start) {
            xs.push(start);
        }
        if start + tile_w >= w {
            break;
        }
        x += stride_x;
    }
    let mut ys = Vec::new();
    let mut y = 0u32;
    loop {
        let start = if y + tile_h >= h { h.saturating_sub(tile_h) } else { y };
        if ys.last().copied() != Some(start) {
            ys.push(start);
        }
        if start + tile_h >= h {
            break;
        }
        y += stride_y;
    }

    let total_pixels = (w * h) as usize;
    let mut accum_val = vec![0.0f32; total_pixels];
    let mut accum_weight = vec![0.0f32; total_pixels];
    let w_usize = w as usize;
    for &ty in &ys {
        for &tx in &xs {
            let cw = tile_w.min(w - tx);
            let ch = tile_h.min(h - ty);
            let tile = image::imageops::crop_imm(img, tx, ty, cw, ch).to_image();
            let pred = predict_tile(&tile)?;
            let has_left = tx > 0;
            let has_right = tx + cw < w;
            let has_top = ty > 0;
            let has_bottom = ty + ch < h;
            let wx_lut: Vec<f32> = (0..cw)
                .map(|px| {
                    if cw > 1 && overlap > 0 {
                        let left_w = if has_left {
                            ((px as f32 + 1.0) / overlap as f32).min(1.0)
                        } else {
                            1.0
                        };
                        let right_w = if has_right {
                            (((cw - 1 - px) as f32 + 1.0) / overlap as f32).min(1.0)
                        } else {
                            1.0
                        };
                        left_w.min(right_w)
                    } else {
                        1.0
                    }
                })
                .collect();
            let wy_lut: Vec<f32> = (0..ch)
                .map(|py| {
                    if ch > 1 && overlap > 0 {
                        let top_w = if has_top {
                            ((py as f32 + 1.0) / overlap as f32).min(1.0)
                        } else {
                            1.0
                        };
                        let bot_w = if has_bottom {
                            (((ch - 1 - py) as f32 + 1.0) / overlap as f32).min(1.0)
                        } else {
                            1.0
                        };
                        top_w.min(bot_w)
                    } else {
                        1.0
                    }
                })
                .collect();
            let pred_raw = pred.as_raw();
            let cw_usize = cw as usize;
            for (py, &wy) in wy_lut.iter().enumerate() {
                let pred_row = &pred_raw[py * cw_usize..(py + 1) * cw_usize];
                let dst_row_start = (ty as usize + py) * w_usize + tx as usize;
                for (px, (&wx, &p_val)) in wx_lut.iter().zip(pred_row.iter()).enumerate() {
                    let weight = (wx * wy).max(1e-3);
                    let idx = dst_row_start + px;
                    accum_val[idx] += f32::from(p_val) * weight;
                    accum_weight[idx] += weight;
                }
            }
        }
    }
    let out_raw: Vec<u8> = (0..total_pixels)
        .into_par_iter()
        .map(|i| {
            if accum_weight[i] > 0.0 {
                (accum_val[i] / accum_weight[i]).round().clamp(0.0, 255.0) as u8
            } else {
                0u8
            }
        })
        .collect();
    GrayImage::from_raw(w, h, out_raw)
        .ok_or_else(|| CoreError::InvalidInput("failed to assemble tiled prob mask".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn test_live_ctd_onnx_dual_text_detection() {
        let Some(model_path) = crate::adapters::onnx::resolve_model_path("ctd.onnx", None) else {
            return;
        };
        let session = crate::ort_session::build_session(&model_path, false)
            .expect("load local ctd.onnx on CPU");
        let mut detector = ComicTextDetectorOnnx::new(Arc::new(Mutex::new(session)));

        let mut base = RgbImage::from_pixel(256, 256, Rgb([250, 250, 250]));
        let mut top = base.clone();
        for y in 80..140 {
            for x in 60..190 {
                if (x / 10 + y / 12) % 2 == 0 {
                    base.put_pixel(x, y, Rgb([15, 15, 15]));
                } else if y > 95 && y < 125 {
                    top.put_pixel(x, y, Rgb([20, 20, 20]));
                }
            }
        }

        let cfg = RemakeConfig {
            tiled_inference: false,
            ..Default::default()
        };
        let dual = detector
            .predict_dual(&base, &top, &cfg)
            .expect("CTD dual text inference should succeed");

        assert_eq!(dual.base_text.dimensions(), (256, 256));
        assert_eq!(dual.top_text.dimensions(), (256, 256));
    }
}
