//! Same synthetic MRP as editor_bench.py. Exclude startup, logging and pixel comparisons.
use manga_core::project::{composite_direct_overlay, load_lightweight_project_layers};
use std::{env, hint::black_box, path::PathBuf, time::Instant};

fn main() {
    let dir = PathBuf::from(env::args_os().nth(1).expect("fixture directory"));
    let path = dir.join("page.mrp");
    let mut times = Vec::new();
    for i in 0..23 {
        let start = Instant::now();
        let page = load_lightweight_project_layers(&path).unwrap();
        let pixels = black_box(composite_direct_overlay(&page.base, &page.top, &page.mask));
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        if i == 0 {
            assert_eq!(page.mask.as_raw(), &std::fs::read(dir.join("mask.bin")).unwrap());
            assert_eq!(pixels.as_raw(), &std::fs::read(dir.join("flat.bin")).unwrap());
        }
        if i >= 3 {
            times.push(elapsed);
        }
    }
    times.sort_by(f64::total_cmp);
    println!("Rust MRP n=20 p50={:.3} p95={:.3} ms, mask+flat exact",
             (times[9] + times[10]) / 2.0, times[18]);
}
