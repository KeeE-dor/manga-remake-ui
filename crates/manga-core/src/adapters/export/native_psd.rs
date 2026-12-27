use super::*;
use std::io::Read;

fn verify_psd_header_lightweight(
    path: &Path,
    expected_dim: (u32, u32),
    page_id: &PageId,
) -> Result<(), EngineError> {
    let mut file = fs::File::open(path).map_err(|e| {
        EngineError::new(
            PipelineStage::Export,
            ErrorCode::Io,
            format!("轻量校验打开 PSD 失败 {}: {e}", path.display()),
        )
        .with_page_id(page_id.clone())
        .with_source(e.to_string())
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| {
            EngineError::new(
                PipelineStage::Export,
                ErrorCode::Io,
                format!("读取 PSD 元数据失败 {}: {e}", path.display()),
            )
            .with_page_id(page_id.clone())
            .with_source(e.to_string())
        })?
        .len();
    if file_len <= 26 {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!("PSD 文件长度异常: {file_len} 字节"),
        )
        .with_page_id(page_id.clone()));
    }
    let mut hdr = [0u8; 26];
    file.read_exact(&mut hdr).map_err(|e| {
        EngineError::new(
            PipelineStage::Export,
            ErrorCode::Io,
            format!("读取 PSD 文件头失败 {}: {e}", path.display()),
        )
        .with_page_id(page_id.clone())
        .with_source(e.to_string())
    })?;
    if &hdr[0..4] != b"8BPS" {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            "PSD 魔数校验失败（期望 8BPS）",
        )
        .with_page_id(page_id.clone()));
    }
    let version = u16::from_be_bytes([hdr[4], hdr[5]]);
    let channels = u16::from_be_bytes([hdr[12], hdr[13]]);
    let height = u32::from_be_bytes([hdr[14], hdr[15], hdr[16], hdr[17]]);
    let width = u32::from_be_bytes([hdr[18], hdr[19], hdr[20], hdr[21]]);
    let depth = u16::from_be_bytes([hdr[22], hdr[23]]);
    let color_mode = u16::from_be_bytes([hdr[24], hdr[25]]);
    if version != 1 || channels != 3 || depth != 8 || color_mode != 3 {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!(
                "PSD 文件头参数异常: version={version}, channels={channels}, depth={depth}, color_mode={color_mode}"
            ),
        )
        .with_page_id(page_id.clone()));
    }
    if (width, height) != expected_dim {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!(
                "PSD 尺寸不匹配: 实际 {width}x{height}, 期望 {}x{}",
                expected_dim.0, expected_dim.1
            ),
        )
        .with_page_id(page_id.clone()));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn verify_psd_structure_and_pixels(
    path: &Path,
    expected_base: &RgbImage,
    expected_top: &RgbImage,
    expected_mask: Option<&GrayImage>,
    review: bool,
    page_id: &PageId,
) -> Result<(), EngineError> {
    let bytes = fs::read(path).map_err(|e| {
        EngineError::new(
            PipelineStage::Export,
            ErrorCode::Io,
            format!("读回校验 PSD 失败 {}: {e}", path.display()),
        )
        .with_page_id(page_id.clone())
        .with_source(e.to_string())
    })?;

    let info = inspect_psd_bytes(&bytes).map_err(|e| {
        EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!("PSD 结构自检失败: {e}"),
        )
        .with_page_id(page_id.clone())
    })?;

    let expected_dim = expected_base.dimensions();
    if (info.width, info.height) != expected_dim {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!(
                "PSD 尺寸不匹配: 实际 {}x{}, 期望 {}x{}",
                info.width, info.height, expected_dim.0, expected_dim.1
            ),
        )
        .with_page_id(page_id.clone()));
    }

    let expected_layers = if review { 3 } else { 2 };
    if info.layer_count != expected_layers as i16 || info.layers.len() != expected_layers {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::InvalidShape,
            format!(
                "PSD 图层数不匹配: layer_count={}, parsed={}, 期望={expected_layers}",
                info.layer_count,
                info.layers.len()
            ),
        )
        .with_page_id(page_id.clone()));
    }

    // Layer 0: OriginalHD / Background
    let bg_layer = &info.layers[0];
    if !bg_layer.visible || bg_layer.channel_ids != [0, 1, 2] || bg_layer.rgb_image != *expected_base
    {
        return Err(EngineError::new(
            PipelineStage::Export,
            ErrorCode::Other,
            "PSD 底图（Layer 0）可见性、通道或像素校验失败",
        )
        .with_page_id(page_id.clone()));
    }

    if let Some(expected_m) = expected_mask {
        let names: Vec<&str> = info
            .layers
            .iter()
            .map(|l| l.unicode_name.as_deref().unwrap_or(""))
            .collect();
        if names != ["高清原图", "汉化覆盖蒙版", "汉化覆盖层"] {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                format!("PSD 三层名称校验失败: {names:?}"),
            )
            .with_page_id(page_id.clone()));
        }

        // Layer 1: 汉化覆盖蒙版 (visible, opacity=0, grayscale RGB + -2 mask)
        let mask_layer = &info.layers[1];
        if !mask_layer.visible
            || mask_layer.opacity != 0
            || mask_layer.channel_ids != [0, 1, 2, -2]
            || !mask_layer.has_mask_data
            || mask_layer.mask_image.as_ref() != Some(expected_m)
        {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                "PSD 汉化覆盖蒙版（Layer 1）可见性、不透明度或 -2 通道校验失败",
            )
            .with_page_id(page_id.clone()));
        }

        // Layer 2: 汉化覆盖层 (visible, opacity=255, full top RGB + -2 mask)
        let top_layer = &info.layers[2];
        if !top_layer.visible
            || top_layer.opacity != 255
            || top_layer.channel_ids != [0, 1, 2, -2]
            || !top_layer.has_mask_data
            || top_layer.rgb_image != *expected_top
            || top_layer.mask_image.as_ref() != Some(expected_m)
        {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                "PSD 汉化覆盖层（Layer 2）可见性、通道、原始 RGB 或 -2 蒙版校验失败",
            )
            .with_page_id(page_id.clone()));
        }
    } else {
        let top_layer = &info.layers[1];
        if !top_layer.visible
            || top_layer.channel_ids != [0, 1, 2]
            || top_layer.rgb_image != *expected_top
        {
            return Err(EngineError::new(
                PipelineStage::Export,
                ErrorCode::Other,
                "PSD 上层（Layer 1）可见性、通道或原始 RGB 像素校验失败",
            )
            .with_page_id(page_id.clone()));
        }
    }

    Ok(())
}

/// Exporter 3: writes 3-layer PackBits RLE PSD via `psd_writer::write_review_psd` (or 2-layer
/// `write_layered_psd` when no mask is present) to a same-volume temp `.psd`, verifies the PSD
/// header, and commits according to `ConflictPolicy`.
#[derive(Debug, Default, Clone, Copy)]
pub struct NativePsdExporter;

impl NativePsdExporter {
    pub fn new() -> Self {
        Self
    }
}

impl Exporter for NativePsdExporter {
    fn id(&self) -> &str {
        ids::EXPORT_NATIVE_PSD
    }

    fn export(
        &self,
        layers: &PageLayers,
        target: &OutputPlan,
        ctx: &RunContext,
    ) -> Result<OutputManifest, EngineError> {
        ctx.check_cancelled(PipelineStage::Export)?;
        layers.validate_geometry().map_err(|mut e| {
            e.page_id = Some(target.page_id.clone());
            e
        })?;

        let stem = relative_output_stem(target);
        let desired = append_extension(&stem, "psd");
        let final_path =
            resolve_target_path(&desired, target.conflict_policy, false, &target.page_id)?;
        let parent = ensure_parent_dir(&final_path, &target.page_id)?;
        let final_name = final_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("output.psd");
        let tmp_path = make_same_volume_temp_path(&parent, &job_tag(&target.page_id), final_name);
        let mut guard = TempPathGuard::file(tmp_path.clone());

        if let Some(mask) = layers.mask.as_ref() {
            crate::psd_writer::write_review_psd(
                &tmp_path,
                &layers.base,
                &layers.top,
                mask,
                &layers.flattened,
            )
        } else {
            write_layered_psd(&tmp_path, &layers.base, &layers.top, None)
        }
        .map_err(|e| EngineError::from(e).with_page_id(target.page_id.clone()))?;

        ctx.check_cancelled(PipelineStage::Export)?;
        verify_psd_header_lightweight(&tmp_path, layers.base.dimensions(), &target.page_id)?;

        commit_temp_path(&mut guard, &final_path, target.conflict_policy, &target.page_id)?;

        Ok(OutputManifest {
            page_id: target.page_id.clone(),
            exporter_id: self.id().to_string(),
            written_files: vec![final_path],
            warnings: collect_report_warnings(layers),
        })
    }
}

