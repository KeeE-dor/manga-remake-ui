//! Frozen legacy Rust rollback verifier (test-only; never imported by Python app).
//!
//! Subcommands:
//!   p9_rollback create <raw_png> <top_png> <out_mrp>
//!   p9_rollback verify <mrp_path> <expected_mask_png> <expected_flat_png>

use image::{GrayImage, ImageReader};
use manga_core::project::{
    composite_direct_overlay, load_lightweight_project_layers, save_lightweight_project,
    ProjectMeta,
};
use manga_core::split::CropRegion;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("create") => {
            let raw_path = PathBuf::from(&args[1]);
            let top_path = PathBuf::from(&args[2]);
            let out_mrp = PathBuf::from(&args[3]);
            let raw_img = ImageReader::open(&raw_path).unwrap().decode().unwrap().to_rgb8();
            let top_img = ImageReader::open(&top_path).unwrap().decode().unwrap().to_rgb8();
            let (w, h) = raw_img.dimensions();
            let mut mask = GrayImage::new(w, h);
            for y in 40..120.min(h) {
                for x in 40..120.min(w) {
                    mask.put_pixel(x, y, image::Luma([255]));
                }
            }
            let meta = ProjectMeta {
                version: 1,
                raw_path,
                raw_region: CropRegion::Full,
                top_path: Some(top_path),
                saved_png_path: None,
                width: w,
                height: h,
                edited: false,
            };
            save_lightweight_project(&out_mrp, &meta, &top_img, &mask, None).unwrap();
            println!("{{\"ok\":true,\"action\":\"create\",\"width\":{w},\"height\":{h}}}");
        }
        Some("verify") => {
            let mrp_path = PathBuf::from(&args[1]);
            let exp_mask_path = PathBuf::from(&args[2]);
            let exp_flat_path = PathBuf::from(&args[3]);
            let page = load_lightweight_project_layers(&mrp_path).unwrap();
            let exp_mask = ImageReader::open(&exp_mask_path).unwrap().decode().unwrap().to_luma8();
            let exp_flat = ImageReader::open(&exp_flat_path).unwrap().decode().unwrap().to_rgb8();
            let mask_diff = page
                .mask
                .as_raw()
                .iter()
                .zip(exp_mask.as_raw().iter())
                .filter(|(a, b)| a != b)
                .count();
            let recomposed = composite_direct_overlay(&page.base, &page.top, &page.mask);
            let flat_diff = recomposed
                .as_raw()
                .iter()
                .zip(exp_flat.as_raw().iter())
                .filter(|(a, b)| a != b)
                .count();
            println!(
                "{{\"ok\":{},\"edited\":{},\"mask_diff_px\":{},\"flat_diff_px\":{}}}",
                mask_diff == 0 && flat_diff == 0 && page.meta.edited,
                page.meta.edited,
                mask_diff,
                flat_diff
            );
            assert_eq!(mask_diff, 0, "legacy Rust readback mask_diff_px != 0");
            assert_eq!(flat_diff, 0, "legacy Rust readback flat_diff_px != 0");
            assert!(page.meta.edited, "expected edited flag preserved");
        }
        other => panic!("unsupported subcommand: {other:?}"),
    }
}
