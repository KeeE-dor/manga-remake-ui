use crate::domain::ids;
use image::GrayImage;

pub(super) fn postprocess_mask_stage(
    raw_mask_opt: Option<GrayImage>,
    effective_mask_mode: &str,
) -> Option<GrayImage> {
    let mut final_mask = match effective_mask_mode {
        ids::MASK_BLANK_PROJECT => raw_mask_opt,
        ids::MASK_FULL_TOP => None,
        _ => raw_mask_opt,
    };

    if let Some(mask) = final_mask.as_mut() {
        if !matches!(
            effective_mask_mode,
            ids::MASK_BLANK_PROJECT | ids::MASK_FULL_TOP
        ) {
            for a in mask.iter_mut() {
                *a = if *a >= 128 { 255 } else { 0 };
            }
        }
    }

    final_mask
}
