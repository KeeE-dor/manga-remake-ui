//! 图像融合原语模块。
//!
//! 提供无第三方依赖的逐像素精确整数 SoftAlpha 混合实现，用于在底图上按蒙版叠加重嵌图层。

use image::{GrayImage, Rgb, RgbImage};

/// 按逐通道精确整数公式执行 SoftAlpha 合成：
/// `round((base * (255 - mask) + top * mask) / 255)`，整数实现通过 `+ 127` 实现四舍五入。
///
/// 边界与尺寸不匹配回退语义：
/// - `top` 超出 `(x, y)` 边界的像素保留 `base` 原值，不截断或 panic；
/// - `mask` 为 `None` 时，`top` 在其有效范围内按完全不透明（`m = 255`）直接覆盖；
/// - `mask` 为 `Some(m)` 时，超出 `m` 边界的像素同样安全回退保留 `base` 原值；
/// - `m == 0` 直接跳过，`m == 255` 直接拷贝 `top`，避免无意义的乘除运算。
pub fn blend_soft_alpha_opt(base: &RgbImage, top: &RgbImage, mask: Option<&GrayImage>) -> RgbImage {
    let (w, h) = base.dimensions();
    let mut out = base.clone();
    for y in 0..h {
        for x in 0..w {
            if x >= top.width() || y >= top.height() {
                continue;
            }
            let m = match mask {
                Some(m) if x < m.width() && y < m.height() => u32::from(m.get_pixel(x, y)[0]),
                Some(_) => continue,
                None => 255,
            };
            if m == 0 {
                continue;
            }
            let t = top.get_pixel(x, y);
            if m == 255 {
                out.put_pixel(x, y, *t);
                continue;
            }
            let b = base.get_pixel(x, y);
            let inv = 255 - m;
            let mix = |bv: u8, tv: u8| -> u8 {
                ((u32::from(bv) * inv + u32::from(tv) * m + 127) / 255) as u8
            };
            out.put_pixel(
                x,
                y,
                Rgb([mix(b[0], t[0]), mix(b[1], t[1]), mix(b[2], t[2])]),
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn test_blend_soft_alpha_opt_some_none_and_oob() {
        let base = RgbImage::from_pixel(4, 4, Rgb([0, 100, 200]));
        let top = RgbImage::from_pixel(2, 3, Rgb([255, 200, 0]));
        let mut mask = GrayImage::from_pixel(3, 2, Luma([128]));
        mask.put_pixel(0, 0, Luma([0]));
        mask.put_pixel(1, 0, Luma([255]));
        mask.put_pixel(0, 1, Luma([128]));

        // With mask: in-bounds mixes, mask==0 keeps base, mask==255 copies top, OOB keeps base.
        let blended = blend_soft_alpha_opt(&base, &top, Some(&mask));
        assert_eq!(*blended.get_pixel(0, 0), Rgb([0, 100, 200]));
        assert_eq!(*blended.get_pixel(1, 0), Rgb([255, 200, 0]));
        assert_eq!(*blended.get_pixel(0, 1), Rgb([128, 150, 100]));
        assert_eq!(*blended.get_pixel(0, 2), Rgb([0, 100, 200]));
        assert_eq!(*blended.get_pixel(2, 0), Rgb([0, 100, 200]));

        // Without mask: top is opaque where in bounds, base elsewhere.
        let opaque = blend_soft_alpha_opt(&base, &top, None);
        assert_eq!(*opaque.get_pixel(0, 0), Rgb([255, 200, 0]));
        assert_eq!(*opaque.get_pixel(1, 2), Rgb([255, 200, 0]));
        assert_eq!(*opaque.get_pixel(2, 0), Rgb([0, 100, 200]));
        assert_eq!(*opaque.get_pixel(0, 3), Rgb([0, 100, 200]));
    }
}
