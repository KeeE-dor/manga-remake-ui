use image::{Rgb, RgbImage};
use manga_core::adapters::onnx::{descriptor_for_id, sha256_hex, ManagedSession, SessionManager};
use manga_core::align::align_image;
use manga_core::config::{AlignMode, RemakeConfig};
use manga_core::segment::ComicTextDetectorOnnx;
use manga_core::domain::{ids, MatchDecision, MatchStatus, PageId};
use manga_core::matcher::{
    assign_matches, compute_similarity_matrix_with_diagnostics, preprocess_image_for_matcher,
    AssignmentOptions, AssignmentStrategy, MatchStats, ResNet50FeatureExtractor,
};
use manga_core::ports::{Embedding, FeatureExtractor, RunContext};
use manga_core::split::{load_page_rgb, scan_pages_with_options, CropRegion, PageRef, ScanOptions};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug)]
struct CliArgs {
    models_dir: PathBuf,
    raw_dir: PathBuf,
    top_dir: PathBuf,
    out_tensor_bin: Option<PathBuf>,
    out_ctd_priors_dir: Option<PathBuf>,
    rs_git_head: Option<String>,
    use_gpu: bool,
}

#[derive(Serialize)]
struct SyntheticPreprocessOut {
    shape: [usize; 4],
    sha256_f32_le: String,
    pad_top_left_rgb: [f32; 3],
    min: f32,
    max: f32,
    mean: f64,
}

#[derive(Serialize)]
struct AnonPageOut {
    anon_id: String,
    raw_sha256: String,
    top_sha256: String,
    raw_hw: [u32; 2],
    top_hw: [u32; 2],
}

#[derive(Serialize)]
struct TopCandidateOut {
    cand_idx: usize,
    score: f64,
}

#[derive(Serialize)]
struct DecisionOut {
    raw_idx: usize,
    matched_idx: Option<usize>,
    score: Option<f64>,
    second_best_gap: Option<f64>,
    status: String,
    top3: Vec<TopCandidateOut>,
    reason: Option<String>,
}

#[derive(Serialize)]
struct SuiteOut {
    model_id: String,
    threshold: f32,
    raw_embedding_sha16s: Vec<String>,
    top_embedding_sha16s: Vec<String>,
    sim_matrix: Vec<Vec<Option<f64>>>,
    diagnostics: Vec<String>,
    decisions: Vec<DecisionOut>,
    stats: MatchStats,
}

#[derive(Serialize)]
struct CoarseAlignOut {
    raw_idx: usize,
    matched_idx: usize,
    mode_used: String,
    fallback_reason: Option<String>,
    aligned_sha16: String,
    elapsed_ms: u64,
}

#[derive(Serialize)]
struct SessionDeviceOut {
    actual_device: String,
    device_warning: Option<String>,
    contract_summary: String,
}

#[derive(Serialize)]
struct RuntimeDevicesOut {
    requested_use_gpu: bool,
    matcher_dinov2: SessionDeviceOut,
    matcher_resnet50: SessionDeviceOut,
    xfeat: SessionDeviceOut,
    ctd: SessionDeviceOut,
}

#[derive(Serialize)]
struct CtdPriorEntryOut {
    anon_id: String,
    hw: [u32; 2],
    sha256_u8: String,
    nonzero_px: usize,
    mean: f64,
}

#[derive(Serialize)]
struct CtdPriorsOut {
    suite1_raw: Vec<CtdPriorEntryOut>,
    suite1_top: Vec<CtdPriorEntryOut>,
    suite2_raw: Vec<CtdPriorEntryOut>,
    suite2_top: Vec<CtdPriorEntryOut>,
}

#[derive(Serialize)]
struct ProbeReport {
    rs_git_head: String,
    runtime_devices: RuntimeDevicesOut,
    synthetic_preprocess: SyntheticPreprocessOut,
    pages: Vec<AnonPageOut>,
    suite1_dinov2: SuiteOut,
    suite2_resnet50: SuiteOut,
    coarse_align_suite1_xfeat: Vec<CoarseAlignOut>,
    coarse_align_suite2_direct: Vec<CoarseAlignOut>,
    ctd_priors: CtdPriorsOut,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let mut models_dir = None;
    let mut raw_dir = None;
    let mut top_dir = None;
    let mut out_tensor_bin = None;
    let mut out_ctd_priors_dir = None;
    let mut rs_git_head = None;
    let mut use_gpu = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--models-dir" => models_dir = Some(PathBuf::from(args.next().ok_or("missing --models-dir")?)),
            "--raw-dir" => raw_dir = Some(PathBuf::from(args.next().ok_or("missing --raw-dir")?)),
            "--top-dir" => top_dir = Some(PathBuf::from(args.next().ok_or("missing --top-dir")?)),
            "--out-tensor-bin" => out_tensor_bin = Some(PathBuf::from(args.next().ok_or("missing --out-tensor-bin")?)),
            "--out-ctd-priors-dir" => out_ctd_priors_dir = Some(PathBuf::from(args.next().ok_or("missing --out-ctd-priors-dir")?)),
            "--rs-git-head" => rs_git_head = Some(args.next().ok_or("missing --rs-git-head")?),
            "--use-gpu" => use_gpu = true,
            other => return Err(format!("unknown arg: {other}")),
        }
    }
    Ok(CliArgs {
        models_dir: models_dir.ok_or("missing --models-dir")?,
        raw_dir: raw_dir.ok_or("missing --raw-dir")?,
        top_dir: top_dir.ok_or("missing --top-dir")?,
        out_tensor_bin,
        out_ctd_priors_dir,
        rs_git_head,
        use_gpu,
    })
}

fn round6(v: f32) -> f64 {
    ((v as f64) * 1_000_000.0).round() / 1_000_000.0
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf).map_err(|e| format!("read failed: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn f32_slice_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn build_synthetic_preprocess(out_bin: Option<&Path>) -> Result<SyntheticPreprocessOut, String> {
    let (w, h) = (140u32, 100u32);
    let mut img = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let r = ((y * 3 + x) % 256) as u8;
            let g = ((y + x * 2) % 256) as u8;
            let b = ((y * 5 + x * 3) % 256) as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    let tensor = preprocess_image_for_matcher(&img, 224).map_err(|e| format!("preprocess failed: {e}"))?;
    let raw_bytes = f32_slice_le_bytes(&tensor);
    if let Some(path) = out_bin {
        std::fs::write(path, &raw_bytes).map_err(|e| format!("write tensor bin failed: {e}"))?;
    }
    let plane = 224 * 224;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for &v in &tensor {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        sum += v as f64;
    }
    Ok(SyntheticPreprocessOut {
        shape: [1, 3, 224, 224],
        sha256_f32_le: sha256_hex(&raw_bytes),
        pad_top_left_rgb: [tensor[0], tensor[plane], tensor[2 * plane]],
        min: min_v,
        max: max_v,
        mean: sum / (tensor.len() as f64),
    })
}

fn page_key_from_ref(p: &PageRef) -> (PathBuf, CropRegion) {
    (p.relative_path.clone(), p.region)
}

fn page_key_from_id(id: &PageId) -> (PathBuf, CropRegion) {
    (id.relative_path.clone(), id.region)
}

fn embedding_sha16(emb: &Embedding) -> String {
    let bytes = f32_slice_le_bytes(&emb.vector);
    sha256_hex(&bytes)[..16].to_string()
}

fn status_name(status: MatchStatus) -> String {
    format!("{status:?}")
}

fn session_device_info(managed: &std::sync::Arc<std::sync::Mutex<ManagedSession>>) -> Result<SessionDeviceOut, String> {
    let g = managed.lock().map_err(|e| format!("lock managed session failed: {e}"))?;
    Ok(SessionDeviceOut {
        actual_device: g.actual_device.as_str().to_string(),
        device_warning: g.device_warning.clone(),
        contract_summary: g.contract_summary.clone(),
    })
}

fn run_matcher_suite(
    mgr: &SessionManager,
    models_dir: &Path,
    model_id: &str,
    threshold: f32,
    use_gpu: bool,
    raw_pages: &[PageRef],
    top_pages: &[PageRef],
) -> Result<(SuiteOut, SessionDeviceOut), String> {
    let desc = descriptor_for_id(model_id).ok_or_else(|| format!("unknown descriptor: {model_id}"))?;
    let model_path = models_dir.join(&desc.filename);
    let session = mgr
        .get_or_load(&desc, &model_path, use_gpu, true)
        .map_err(|e| format!("load {model_id} failed: {e}"))?;
    let dev_info = session_device_info(&session)?;
    let mut extractor = ResNet50FeatureExtractor::new(session);
    let ctx = RunContext::default();
    let raw_embs = extractor.extract(raw_pages, &ctx).map_err(|e| format!("raw extract failed: {e}"))?;
    let top_embs = extractor.extract(top_pages, &ctx).map_err(|e| format!("top extract failed: {e}"))?;
    let (sim_matrix, diagnostics) = compute_similarity_matrix_with_diagnostics(&raw_embs, &top_embs);
    let opts = AssignmentOptions {
        strategy: AssignmentStrategy::Hungarian,
        threshold,
        ..AssignmentOptions::default()
    };
    let decisions = assign_matches(raw_pages, top_pages, &sim_matrix, &opts);
    let stats = MatchStats::from_decisions(&decisions);

    let top_index: HashMap<(PathBuf, CropRegion), usize> = top_pages
        .iter()
        .enumerate()
        .map(|(i, p)| (page_key_from_ref(p), i))
        .collect();
    let out_decisions = convert_decisions(&decisions, &top_index);
    let out_sim = sim_matrix
        .iter()
        .map(|row| row.iter().map(|v| v.map(round6)).collect())
        .collect();
    Ok((SuiteOut {
        model_id: model_id.to_string(),
        threshold,
        raw_embedding_sha16s: raw_embs.iter().map(embedding_sha16).collect(),
        top_embedding_sha16s: top_embs.iter().map(embedding_sha16).collect(),
        sim_matrix: out_sim,
        diagnostics,
        decisions: out_decisions,
        stats,
    }, dev_info))
}

fn convert_decisions(
    decisions: &[MatchDecision],
    top_index: &HashMap<(PathBuf, CropRegion), usize>,
) -> Vec<DecisionOut> {
    decisions
        .iter()
        .enumerate()
        .map(|(raw_idx, d)| {
            let matched_idx = d
                .matched_page
                .as_ref()
                .and_then(|id| top_index.get(&page_key_from_id(id)).copied());
            let top3 = d
                .candidates
                .iter()
                .take(3)
                .filter_map(|c| {
                    top_index
                        .get(&page_key_from_id(&c.page_id))
                        .copied()
                        .map(|cand_idx| TopCandidateOut {
                            cand_idx,
                            score: round6(c.score),
                        })
                })
                .collect();
            DecisionOut {
                raw_idx,
                matched_idx,
                score: d.score.map(round6),
                second_best_gap: d.second_best_gap.map(round6),
                status: status_name(d.status),
                top3,
                reason: d.reason.clone(),
            }
        })
        .collect()
}

fn build_anon_pages(
    raw_pages: &[PageRef],
    top_pages: &[PageRef],
    raw_rgbs: &[RgbImage],
    top_rgbs: &[RgbImage],
) -> Result<Vec<AnonPageOut>, String> {
    let count = raw_pages.len().min(top_pages.len());
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let (rw, rh) = raw_rgbs[i].dimensions();
        let (tw, th) = top_rgbs[i].dimensions();
        out.push(AnonPageOut {
            anon_id: format!("real_{:02}", i + 1),
            raw_sha256: sha256_file_hex(&raw_pages[i].path)?,
            top_sha256: sha256_file_hex(&top_pages[i].path)?,
            raw_hw: [rh, rw],
            top_hw: [th, tw],
        });
    }
    Ok(out)
}

fn run_coarse_align_xfeat(
    mgr: &SessionManager,
    models_dir: &Path,
    use_gpu: bool,
    decisions: &[DecisionOut],
    raw_rgbs: &[RgbImage],
    top_rgbs: &[RgbImage],
) -> Result<(Vec<CoarseAlignOut>, SessionDeviceOut), String> {
    let desc = descriptor_for_id(ids::ALIGN_XFEAT_HOMOGRAPHY).ok_or("missing xfeat descriptor")?;
    let path = models_dir.join(&desc.filename);
    let managed_arc = mgr
        .get_or_load(&desc, &path, use_gpu, false)
        .map_err(|e| format!("load xfeat failed: {e}"))?;
    let dev_info = session_device_info(&managed_arc)?;
    let ort_arc = {
        let guard = managed_arc.lock().map_err(|e| format!("lock managed xfeat failed: {e}"))?;
        std::sync::Arc::clone(&guard.session)
    };
    let mut ort_sess = ort_arc.lock().map_err(|e| format!("lock ort xfeat failed: {e}"))?;
    let mut out = Vec::new();
    for d in decisions {
        let Some(ti) = d.matched_idx else { continue };
        let t0 = Instant::now();
        let rep = align_image(&raw_rgbs[d.raw_idx], &top_rgbs[ti], Some(&mut ort_sess), AlignMode::Homography)
            .map_err(|e| format!("xfeat align failed: {e}"))?;
        out.push(CoarseAlignOut {
            raw_idx: d.raw_idx,
            matched_idx: ti,
            mode_used: format!("{:?}", rep.mode_used),
            fallback_reason: rep.warning,
            aligned_sha16: sha256_hex(rep.aligned_image.as_raw())[..16].to_string(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
        });
    }
    Ok((out, dev_info))
}

fn summarize_ctd_prior(
    anon_id: &str,
    suite: &str,
    side: &str,
    img: &image::GrayImage,
    out_dir: Option<&Path>,
) -> Result<CtdPriorEntryOut, String> {
    let (w, h) = img.dimensions();
    let raw = img.as_raw();
    if let Some(dir) = out_dir {
        let out_path = dir.join(format!("{suite}_{side}_{anon_id}.bin"));
        std::fs::write(&out_path, raw).map_err(|e| format!("write ctd prior failed: {e}"))?;
    }
    let nonzero_px = raw.iter().filter(|&&v| v > 0).count();
    let sum: u64 = raw.iter().map(|&v| v as u64).sum();
    let mean = if raw.is_empty() { 0.0 } else { (sum as f64) / (raw.len() as f64) };
    Ok(CtdPriorEntryOut {
        anon_id: anon_id.to_string(),
        hw: [h, w],
        sha256_u8: sha256_hex(raw),
        nonzero_px,
        mean: (mean * 1_000_000.0).round() / 1_000_000.0,
    })
}

fn run_ctd_priors(
    mgr: &SessionManager,
    models_dir: &Path,
    use_gpu: bool,
    raw_rgbs: &[RgbImage],
    top_rgbs: &[RgbImage],
    out_dir: Option<&Path>,
) -> Result<(CtdPriorsOut, SessionDeviceOut), String> {
    let desc = descriptor_for_id(ids::MASK_COMIC_TEXT_DETECTOR).ok_or("missing ctd descriptor")?;
    let path = models_dir.join(&desc.filename);
    let managed = mgr
        .get_or_load(&desc, &path, use_gpu, false)
        .map_err(|e| format!("load ctd failed: {e}"))?;
    let dev_info = session_device_info(&managed)?;
    let ort_arc = {
        let g = managed.lock().map_err(|e| format!("lock managed ctd failed: {e}"))?;
        std::sync::Arc::clone(&g.session)
    };
    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("create ctd priors dir failed: {e}"))?;
    }
    let mut detector = ComicTextDetectorOnnx::new(ort_arc);
    let cfg_s1 = RemakeConfig {
        tiled_inference: true,
        tile_size: 1024,
        tile_overlap: 192,
        ..RemakeConfig::default()
    };
    let cfg_s2 = RemakeConfig {
        tiled_inference: false,
        ..RemakeConfig::default()
    };
    let count = raw_rgbs.len().min(top_rgbs.len());
    let mut suite1_raw = Vec::with_capacity(count);
    let mut suite1_top = Vec::with_capacity(count);
    let mut suite2_raw = Vec::with_capacity(count);
    let mut suite2_top = Vec::with_capacity(count);
    for i in 0..count {
        let anon_id = format!("real_{:02}", i + 1);
        let r_img = &raw_rgbs[i];
        let r_p1 = detector.predict_prob_map(r_img, &cfg_s1).map_err(|e| format!("ctd raw s1 failed: {e}"))?;
        let r_p2 = if r_img.width().max(r_img.height()) > 1024 {
            r_p1.clone()
        } else {
            detector.predict_prob_map(r_img, &cfg_s2).map_err(|e| format!("ctd raw s2 failed: {e}"))?
        };
        suite1_raw.push(summarize_ctd_prior(&anon_id, "suite1", "raw", &r_p1, out_dir)?);
        suite2_raw.push(summarize_ctd_prior(&anon_id, "suite2", "raw", &r_p2, out_dir)?);

        let t_img = &top_rgbs[i];
        let t_p1 = detector.predict_prob_map(t_img, &cfg_s1).map_err(|e| format!("ctd top s1 failed: {e}"))?;
        let t_p2 = if t_img.width().max(t_img.height()) > 1024 {
            t_p1.clone()
        } else {
            detector.predict_prob_map(t_img, &cfg_s2).map_err(|e| format!("ctd top s2 failed: {e}"))?
        };
        suite1_top.push(summarize_ctd_prior(&anon_id, "suite1", "top", &t_p1, out_dir)?);
        suite2_top.push(summarize_ctd_prior(&anon_id, "suite2", "top", &t_p2, out_dir)?);
    }
    Ok((
        CtdPriorsOut { suite1_raw, suite1_top, suite2_raw, suite2_top },
        dev_info,
    ))
}

fn run_coarse_align_direct(
    decisions: &[DecisionOut],
    raw_rgbs: &[RgbImage],
    top_rgbs: &[RgbImage],
) -> Result<Vec<CoarseAlignOut>, String> {
    let mut out = Vec::new();
    for d in decisions {
        let Some(ti) = d.matched_idx else { continue };
        let t0 = Instant::now();
        let rep = align_image(&raw_rgbs[d.raw_idx], &top_rgbs[ti], None, AlignMode::DirectResize)
            .map_err(|e| format!("direct align failed: {e}"))?;
        out.push(CoarseAlignOut {
            raw_idx: d.raw_idx,
            matched_idx: ti,
            mode_used: format!("{:?}", rep.mode_used),
            fallback_reason: rep.warning,
            aligned_sha16: sha256_hex(rep.aligned_image.as_raw())[..16].to_string(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
        });
    }
    Ok(out)
}

fn run() -> Result<ProbeReport, String> {
    let args = parse_args()?;
    let synthetic_preprocess = build_synthetic_preprocess(args.out_tensor_bin.as_deref())?;
    let raw_opts = ScanOptions { source_root_id: "raw".to_string(), recursive: false, ..ScanOptions::default() };
    let top_opts = ScanOptions { source_root_id: "top".to_string(), recursive: false, ..ScanOptions::default() };
    let raw_pages = scan_pages_with_options(&args.raw_dir, &raw_opts)
        .map_err(|e| format!("scan raw failed: {e}"))?
        .pages;
    let top_pages = scan_pages_with_options(&args.top_dir, &top_opts)
        .map_err(|e| format!("scan top failed: {e}"))?
        .pages;
    let raw_rgbs: Vec<RgbImage> = raw_pages
        .iter()
        .map(|p| load_page_rgb(p).map_err(|e| format!("load raw failed: {e}")))
        .collect::<Result<_, _>>()?;
    let top_rgbs: Vec<RgbImage> = top_pages
        .iter()
        .map(|p| load_page_rgb(p).map_err(|e| format!("load top failed: {e}")))
        .collect::<Result<_, _>>()?;

    let pages = build_anon_pages(&raw_pages, &top_pages, &raw_rgbs, &top_rgbs)?;
    let mgr = SessionManager::new();
    let (suite1, dev_dino) = run_matcher_suite(&mgr, &args.models_dir, ids::MATCHER_DINOV2, 0.70, args.use_gpu, &raw_pages, &top_pages)?;
    let (suite2, dev_r50) = run_matcher_suite(&mgr, &args.models_dir, ids::MATCHER_RESNET50, 0.75, args.use_gpu, &raw_pages, &top_pages)?;
    let (align1, dev_xfeat) = run_coarse_align_xfeat(&mgr, &args.models_dir, args.use_gpu, &suite1.decisions, &raw_rgbs, &top_rgbs)?;
    let align2 = run_coarse_align_direct(&suite2.decisions, &raw_rgbs, &top_rgbs)?;
    let (ctd_priors, dev_ctd) = run_ctd_priors(&mgr, &args.models_dir, args.use_gpu, &raw_rgbs, &top_rgbs, args.out_ctd_priors_dir.as_deref())?;

    Ok(ProbeReport {
        rs_git_head: args.rs_git_head.unwrap_or_else(|| "unknown".to_string()),
        runtime_devices: RuntimeDevicesOut {
            requested_use_gpu: args.use_gpu,
            matcher_dinov2: dev_dino,
            matcher_resnet50: dev_r50,
            xfeat: dev_xfeat,
            ctd: dev_ctd,
        },
        synthetic_preprocess,
        pages,
        suite1_dinov2: suite1,
        suite2_resnet50: suite2,
        coarse_align_suite1_xfeat: align1,
        coarse_align_suite2_direct: align2,
        ctd_priors,
    })
}

fn main() {
    match run() {
        Ok(report) => match serde_json::to_string(&report) {
            Ok(json) => println!("{json}"),
            Err(e) => {
                eprintln!("json serialize error: {e}");
                std::process::exit(1);
            }
        },
        Err(e) => {
            eprintln!("rust_ref_probe error: {e}");
            std::process::exit(1);
        }
    }
}
