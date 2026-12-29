//! P6 cross-reader, test only. Input directory contains synthetic data.
use manga_core::{project::*, psd_writer::inspect_psd_bytes};
use std::{fs, path::PathBuf};

fn main() {
    let dir = PathBuf::from(std::env::args_os().nth(1).unwrap());
    let page = load_lightweight_project_layers(&dir.join("python.mrp")).unwrap();
    assert!(page.meta.edited && page.review_text.is_some());
    assert_eq!(&page.mask.as_raw()[..6], &[0, 1, 127, 128, 254, 255]);
    let psd = inspect_psd_bytes(&fs::read(dir.join("layers.psd")).unwrap()).unwrap();
    assert_eq!(psd.layers.len(), 3);
    assert_eq!(page.base, psd.layers[0].rgb_image);
    assert_eq!(page.top, psd.layers[2].rgb_image);
    let names = ["高清原图", "汉化覆盖蒙版", "汉化覆盖层"];
    for (i, layer) in psd.layers.iter().enumerate() {
        assert_eq!(layer.unicode_name.as_deref(), Some(names[i]));
        assert!(layer.visible);
        assert_eq!(layer.opacity, [255, 0, 255][i]);
        if i > 0 {
            assert_eq!(layer.channel_ids, [0, 1, 2, -2]);
            assert_eq!(layer.mask_image.as_ref(), Some(&page.mask));
        }
    }
    assert_eq!(psd.preview_image, composite_direct_overlay(&page.base, &page.top, &page.mask));
    save_lightweight_project(&dir.join("rust.mrp"), &page.meta, &page.top, &page.mask, None).unwrap();
}
