//! Frozen reference benchmark probe (read-only against `$R`, never imported by app).
//!
//! Usage:
//!   p9_bench <fixture_root> <models_dir> [--cold-only] [--rounds N] [--out json_path]
//!   Environment: set MANGA_LAYOUT_FORCE_CPU=1 for CPU-only run; unset for GPU (DirectML+CUDA).

use manga_core::{
    adapters::onnx::SessionManager,
    bootstrap::probe_capabilities_with_manager,
    domain::{ConfigV2, PagePlan, PageRecord},
    matcher::match_by_name,
    ports::RunContext,
    split::{load_page_rgb, scan_pages},
};
use serde_json::json;
use std::{fs, path::PathBuf, time::Instant};

fn parse_args() -> (PathBuf, PathBuf, bool, usize, Option<PathBuf>) {
    let mut args = std::env::args().skip(1);
    let root = PathBuf::from(args.next().expect("fixture_root required"));
    let models = PathBuf::from(args.next().expect("models_dir required"));
    let mut cold_only = false;
    let mut rounds: usize = 3;
    let mut out_path: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cold-only" => cold_only = true,
            "--rounds" => {
                rounds = args.next().expect("--rounds value").parse().expect("rounds usize");
            }
            "--out" => out_path = Some(PathBuf::from(args.next().expect("--out path"))),
            other => panic!("unknown arg: {other}"),
        }
    }
    (root, models, cold_only, rounds, out_path)
}

fn main() {
    let proc_start = Instant::now();
    let (root, models, cold_only, rounds, out_path) = parse_args();
    let gpu = std::env::var_os("MANGA_LAYOUT_FORCE_CPU").is_none();
    let mgr = SessionManager::new();
    let caps = probe_capabilities_with_manager(&mgr, Some(&models), gpu, false);
    let mut cfg = ConfigV2::default();
    cfg.resource.use_gpu_directml = gpu;
    cfg.mask.koharu_layout = true;
    cfg.mask.roma_refine = true;
    cfg.mask.tiled_inference = false;
    let mut engine = caps
        .build_render_engine(&mgr, &cfg, false, Some(&models))
        .expect("build_render_engine");
    let raw = scan_pages(&root.join("base"), false, true).expect("scan base");
    let top = scan_pages(&root.join("translation"), false, true).expect("scan translation");
    let matched = match_by_name(&raw, &top).expect("match_by_name");
    let startup_s = proc_start.elapsed().as_secs_f64();

    if cold_only {
        let payload = json!({
            "cold_only": true,
            "gpu_requested": gpu,
            "startup_s": startup_s,
            "pages_scanned": matched.len(),
        });
        let text = serde_json::to_string(&payload).unwrap();
        if let Some(p) = out_path {
            fs::write(p, &text).expect("write out");
        }
        println!("{text}");
        return;
    }

    let out_dir = root.join(if gpu { "rust_gpu_out" } else { "rust_cpu_out" });
    fs::create_dir_all(&out_dir).expect("create out_dir");

    let mut pairs = Vec::new();
    for item in matched {
        let Some(b) = item.match_page.clone() else {
            continue;
        };
        let a = item.raw_page.clone();
        let plan = PagePlan {
            raw: PageRecord::from_page_ref(&a, "raw", a.relative_path.clone(), None),
            matched: Some(PageRecord::from_page_ref(&b, "top", b.relative_path.clone(), None)),
            decision: item.decision.clone(),
            no_mask: false,
        };
        pairs.push((a, b, plan));
    }
    assert!(!pairs.is_empty(), "no matched pages");

    // 1 warmup page to initialize models/kernels before timed hot rounds.
    {
        let (a, b, plan) = &pairs[0];
        let x = load_page_rgb(a).expect("warmup decode base");
        let y = load_page_rgb(b).expect("warmup decode top");
        let _ = engine
            .render_page(&x, &y, plan, &cfg, &RunContext::default())
            .expect("warmup render");
    }

    let mut samples = Vec::new();
    for round in 0..rounds {
        for (idx, (a, b, plan)) in pairs.iter().enumerate() {
            let t0 = Instant::now();
            let x = load_page_rgb(a).expect("decode base");
            let y = load_page_rgb(b).expect("decode top");
            let t1 = Instant::now();
            let layers = engine
                .render_page(&x, &y, plan, &cfg, &RunContext::default())
                .expect("render_page");
            let t2 = Instant::now();
            let dest = out_dir.join(format!("r{round}_p{idx}.png"));
            layers.flattened.save(&dest).expect("save png");
            let t3 = Instant::now();
            let stages: Vec<_> = layers
                .reports
                .iter()
                .map(|r| {
                    assert!(
                        r.fallback_reason.is_none(),
                        "unexpected fallback in Rust benchmark: stage={:?} alg={} reason={:?}",
                        r.stage,
                        r.actual_algorithm,
                        r.fallback_reason
                    );
                    json!({
                        "stage": format!("{:?}", r.stage),
                        "algorithm": r.actual_algorithm,
                        "device": r.device,
                        "elapsed_ms": r.elapsed_ms,
                        "fallback_reason": r.fallback_reason,
                    })
                })
                .collect();
            assert!(
                stages
                    .iter()
                    .any(|s| s["algorithm"].as_str().unwrap_or("").contains("koharu")),
                "Rust benchmark did not execute Koharu layout stage: {stages:?}"
            );
            samples.push(json!({
                "round": round,
                "page_index": idx,
                "decode_s": (t1 - t0).as_secs_f64(),
                "compute_s": (t2 - t1).as_secs_f64(),
                "write_s": (t3 - t2).as_secs_f64(),
                "total_s": (t3 - t0).as_secs_f64(),
                "width": layers.flattened.width(),
                "height": layers.flattened.height(),
                "stages": stages,
            }));
        }
    }

    let payload = json!({
        "gpu_requested": gpu,
        "startup_s": startup_s,
        "page_count": pairs.len(),
        "rounds": rounds,
        "samples": samples,
    });
    let text = serde_json::to_string_pretty(&payload).unwrap();
    if let Some(p) = out_path {
        fs::write(p, &text).expect("write out");
    }
    println!("{text}");
}
