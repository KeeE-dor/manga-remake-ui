use crate::align::{apply_homography, ransac_homography, warp_perspective};
use image::{GrayImage, RgbImage};
use nalgebra::Matrix3;
use rayon::prelude::*;

// Match textured patches at quarter resolution, then refine their offsets at full resolution.
pub(crate) struct PatchRegistrationResult {
    pub image: RgbImage,
    pub mae_before: f32,
    #[cfg(test)]
    pub mae_after: f32,
    pub inliers: usize,
    pub total_patches: usize,
    pub max_delta_px: f32,
}

fn zero_mean_sad(
    coords: &[(i32, i32); 225],
    centered_l: &[i32; 225],
    r_raw: &[u8],
    rw: usize,
    u: i32,
    v: i32,
    limit: u32,
) -> u32 {
    let mut r_vals = [0i32; 225];
    let mut sum_r = 0i32;
    for i in 0..225 {
        let (px, py) = coords[i];
        let rv = i32::from(r_raw[(py + v) as usize * rw + (px + u) as usize]);
        r_vals[i] = rv;
        sum_r += rv;
    }
    let mean_r = sum_r / 225;
    let mut cost = 0u32;
    for i in 0..225 {
        cost += centered_l[i].abs_diff(r_vals[i] - mean_r);
        if cost >= limit {
            return limit;
        }
    }
    cost
}

#[allow(clippy::too_many_arguments)]
fn search_patch(
    l: &GrayImage,
    r: &GrayImage,
    x: i32,
    y: i32,
    dx: i32,
    dy: i32,
    range: i32,
    step: i32,
) -> Option<(i32, i32)> {
    let lw = l.width() as usize;
    let l_raw = l.as_raw();
    let mut coords = [(0i32, 0i32); 225];
    let mut l_vals = [0i32; 225];
    let mut dark = 0usize;
    let mut sum_l = 0i32;
    let mut idx = 0usize;
    for j in -7..=7 {
        let py = y + j * step;
        let row = py as usize * lw;
        for k in -7..=7 {
            let px = x + k * step;
            let v = l_raw[row + px as usize];
            dark += usize::from(v < 110);
            coords[idx] = (px, py);
            l_vals[idx] = i32::from(v);
            sum_l += i32::from(v);
            idx += 1;
        }
    }
    if !(14..=200).contains(&dark) {
        return None;
    }
    let mean_l = sum_l / 225;
    let mut centered_l = [0i32; 225];
    for i in 0..225 {
        centered_l[i] = l_vals[i] - mean_l;
    }
    let rw = r.width() as usize;
    let r_raw = r.as_raw();
    let mut best = (u32::MAX, 0i32, 0i32);
    for v in dy - range..=dy + range {
        for u in dx - range..=dx + range {
            let cost = zero_mean_sad(&coords, &centered_l, r_raw, rw, u, v, best.0);
            if cost < best.0 {
                best = (cost, u, v);
            }
        }
    }
    (best.0 < 225 * 35).then_some((best.1, best.2))
}

fn collect_patch_matches(
    a: &GrayImage,
    b: &GrayImage,
    sa: &GrayImage,
    sb: &GrayImage,
    radius: i32,
) -> Vec<([f64; 2], [f64; 2])> {
    (0..144)
        .into_par_iter()
        .filter_map(|i| {
            let center = |size: u32, j: i32| {
                let margin = radius + 9;
                margin + (size as i32 - 2 * margin) * j / 11
            };
            let x = center(sa.width(), i % 12);
            let y = center(sa.height(), i / 12);
            let (dx, dy) = search_patch(sa, sb, x, y, 0, 0, radius, 1)?;
            let (x, y) = (x * 4, y * 4);
            let (dx, dy) = search_patch(a, b, x, y, dx * 4, dy * 4, 4, 3)?;
            Some(([(x + dx) as f64, (y + dy) as f64], [x as f64, y as f64]))
        })
        .collect()
}

fn fill_oob_with_base(
    corrected: &mut RgbImage,
    base: &RgbImage,
    m: &Matrix3<f64>,
    max_delta: f64,
) -> Option<()> {
    let (w, h) = base.dimensions();
    let inverse = m.try_inverse()?;
    let border = max_delta.ceil() as u32 + 2;
    for y in 0..h {
        for x in 0..w {
            if x.min(w - 1 - x).min(y.min(h - 1 - y)) >= border {
                continue;
            }
            let [u, v] = apply_homography(&inverse, [x as f64, y as f64])?;
            if u < 0. || v < 0. || u > (w - 1) as f64 || v > (h - 1) as f64 {
                corrected[(x, y)] = base[(x, y)];
            }
        }
    }
    Some(())
}

fn zero_mean_l1_error(a: &GrayImage, b: &GrayImage) -> u64 {
    let a_raw = a.as_raw();
    let b_raw = b.as_raw();
    let n = a_raw.len().min(b_raw.len());
    if n == 0 {
        return 0;
    }
    let mean_a = (a_raw[..n].iter().map(|&v| u64::from(v)).sum::<u64>() / n as u64) as i32;
    let mean_b = (b_raw[..n].iter().map(|&v| u64::from(v)).sum::<u64>() / n as u64) as i32;
    a_raw[..n]
        .iter()
        .zip(&b_raw[..n])
        .map(|(&pa, &pb)| (i32::from(pa) - mean_a).abs_diff(i32::from(pb) - mean_b) as u64)
        .sum()
}

pub(crate) fn register_with_metrics(
    base: &RgbImage,
    top: &RgbImage,
) -> Option<PatchRegistrationResult> {
    let (w, h) = base.dimensions();
    if w.min(h) < 400 || top.dimensions() != (w, h) {
        return None;
    }
    let a = image::imageops::grayscale(base);
    let b = image::imageops::grayscale(top);
    let small = |im: &GrayImage| image::imageops::thumbnail(im, w / 4, h / 4);
    let (sa, sb) = (small(&a), small(&b));
    let radius = (w.min(h) / 42).clamp(5, 56) as i32;
    let patches = collect_patch_matches(&a, &b, &sa, &sb, radius);
    if patches.len() < 12 {
        return None;
    }
    let (s, d): (Vec<_>, Vec<_>) = patches.into_iter().unzip();
    let ransac_th = (w.min(h) as f64 * 0.0035).clamp(2.5, 7.5);
    let (m, inliers) = ransac_homography(&s, &d, 256, ransac_th)?;
    let total_patches = s.len();
    let inlier_count = inliers.len();
    if inlier_count < 12 || (inlier_count * 2 < total_patches && inlier_count < 16) {
        return None;
    }
    let mut quadrants = 0u8;
    for i in inliers {
        quadrants |=
            1 << ((d[i][0] > w as f64 / 2.) as usize + 2 * (d[i][1] > h as f64 / 2.) as usize);
    }
    if quadrants.count_ones() < 3 {
        return None;
    }
    let mut max_delta = 0.0f64;
    for x in [0., w as f64] {
        for y in [0., h as f64] {
            let [u, v] = apply_homography(&m, [x, y])?;
            max_delta = max_delta.max((x - u).abs()).max((y - v).abs());
        }
    }
    if max_delta < 0.6 || max_delta > radius as f64 * 5. {
        return None;
    }
    let mut corrected = warp_perspective(top, &m, w, h)?;
    // Keep original pixels outside the translated scan instead of importing white margins.
    fill_oob_with_base(&mut corrected, base, &m, max_delta)?;
    let sb_corrected = small(&image::imageops::grayscale(&corrected));
    let err_before = zero_mean_l1_error(&sa, &sb);
    let err_after = zero_mean_l1_error(&sa, &sb_corrected);
    if err_after * 100 >= err_before * 97 {
        return None;
    }
    let sample_count = (sa.width() as u64 * sa.height() as u64).max(1) as f64;
    Some(PatchRegistrationResult {
        image: corrected,
        mae_before: (err_before as f64 / sample_count) as f32,
        #[cfg(test)]
        mae_after: (err_after as f64 / sample_count) as f32,
        inliers: inlier_count,
        total_patches,
        max_delta_px: max_delta as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    #[test]
    fn restores_shifted_linework() {
        let a = RgbImage::from_fn(640, 800, |x, y| {
            Rgb(
                [if ((x / 7) * 179 + (y / 8) * 73 + (x / 7) * (y / 8)) % 13 < 5 {
                    0
                } else {
                    255
                }; 3],
            )
        });
        let b = RgbImage::from_fn(640, 800, |x, y| a[((x + 18) % 640, (y + 3) % 800)]);
        let fixed = register_with_metrics(&a, &b).unwrap().image;
        let mismatch = a
            .pixels()
            .zip(fixed.pixels())
            .filter(|(p, q)| p[0].abs_diff(q[0]) > 100)
            .count();
        assert!(mismatch < 640 * 800 / 20);
        assert!(register_with_metrics(&a, &a).is_none());
    }
    #[test]
    fn register_with_metrics_reports_improvement_and_inliers() {
        let a = RgbImage::from_fn(640, 800, |x, y| {
            Rgb(
                [if ((x / 7) * 179 + (y / 8) * 73 + (x / 7) * (y / 8)) % 13 < 5 {
                    0
                } else {
                    255
                }; 3],
            )
        });
        let b = RgbImage::from_fn(640, 800, |x, y| a[((x + 18) % 640, (y + 3) % 800)]);
        let res = register_with_metrics(&a, &b).expect("patch registration should succeed");
        assert!(res.mae_after < res.mae_before);
        assert!(res.inliers >= 12);
        assert!(res.max_delta_px > 0.0);
    }

    #[test]
    fn restores_faded_and_contrast_compressed_shifted_linework() {
        // Crisp 20% ink / 80% white manga-like base image.
        let base = RgbImage::from_fn(640, 800, |x, y| {
            let ink = ((x / 7) * 179 + (y / 8) * 73 + (x / 7) * (y / 8)) % 15 < 3;
            Rgb([if ink { 0 } else { 255 }; 3])
        });
        // Faded + lifted black point (0 -> 45) + compressed contrast (255 -> 210) + shifted (+14, +5).
        // Raw SAD here is ~45 per pixel (> 35 threshold), which previously failed every patch.
        let faded_shifted = RgbImage::from_fn(640, 800, |x, y| {
            let v = base[((x + 14) % 640, (y + 5) % 800)][0];
            let faded = (45 + (u16::from(v) * 65) / 100) as u8;
            Rgb([faded; 3])
        });

        let res = register_with_metrics(&base, &faded_shifted)
            .expect("zero-mean patch registration must align faded contrast-compressed scans");
        assert!(res.inliers >= 12);
        assert!(res.mae_after < res.mae_before);
        assert!(res.max_delta_px > 10.0);

        // Verify interior dark pixels align with base ink positions after warp.
        let mut aligned_hits = 0usize;
        let mut total_ink = 0usize;
        for y in 40..760 {
            for x in 40..600 {
                if base[(x, y)][0] < 100 {
                    total_ink += 1;
                    if res.image[(x, y)][0] < 120 {
                        aligned_hits += 1;
                    }
                }
            }
        }
        assert!(
            aligned_hits * 10 > total_ink * 9,
            "expected >90% ink alignment, got {aligned_hits}/{total_ink}"
        );
    }
}
