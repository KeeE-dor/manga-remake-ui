use super::*;

static EDITOR_IMAGE_TMP_NONCE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn finish_buffered_image(
    mut writer: std::io::BufWriter<fs::File>,
    label: &str,
) -> Result<(), String> {
    use std::io::Write;
    writer
        .flush()
        .map_err(|e| format!("写出 {label} 失败: {e}"))?;
    let file = writer
        .into_inner()
        .map_err(|e| format!("刷新 {label} 缓冲失败: {e}"))?;
    file.sync_all()
        .map_err(|e| format!("同步 {label} 失败: {e}"))
}

fn encode_flattened_image(
    tmp: &Path,
    ext: &str,
    img: &RgbImage,
    jpeg_quality: u8,
) -> Result<(), String> {
    use image::ImageEncoder;
    if ext == "webp" {
        img.save_with_format(tmp, image::ImageFormat::WebP)
            .map_err(|e| format!("编码 WebP 失败: {e}"))?;
        let file = fs::OpenOptions::new()
            .write(true)
            .open(tmp)
            .map_err(|e| format!("打开 WebP 临时文件失败: {e}"))?;
        return file
            .sync_all()
            .map_err(|e| format!("同步 WebP 失败: {e}"));
    }
    let file = fs::File::create(tmp).map_err(|e| format!("创建成图临时文件失败: {e}"))?;
    let mut writer = std::io::BufWriter::new(file);
    if matches!(ext, "jpg" | "jpeg") {
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, jpeg_quality.clamp(1, 100))
            .encode(
                img.as_raw(),
                img.width(),
                img.height(),
                image::ExtendedColorType::Rgb8,
            )
            .map_err(|e| format!("编码 JPG 失败: {e}"))?;
        return finish_buffered_image(writer, "JPG");
    }
    image::codecs::png::PngEncoder::new_with_quality(
        &mut writer,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::Adaptive,
    )
    .write_image(
        img.as_raw(),
        img.width(),
        img.height(),
        image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| format!("编码 PNG 失败: {e}"))?;
    finish_buffered_image(writer, "PNG")
}

fn replace_image_file(tmp: &Path, dest: &Path, nonce: u64) -> Result<(), String> {
    if !dest.exists() {
        return fs::rename(tmp, dest).map_err(|e| {
            let _ = fs::remove_file(tmp);
            format!("替换成图文件失败: {e}")
        });
    }
    let name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output");
    let backup = dest.with_file_name(format!(".{name}.{}.{nonce}.bak", std::process::id()));
    if let Err(e) = fs::rename(dest, &backup) {
        let _ = fs::remove_file(tmp);
        return Err(format!("备份旧成图失败: {e}"));
    }
    if let Err(e) = fs::rename(tmp, dest) {
        let _ = fs::rename(&backup, dest);
        let _ = fs::remove_file(tmp);
        return Err(format!("替换成图文件失败: {e}"));
    }
    let _ = fs::remove_file(&backup);
    Ok(())
}

fn save_flattened_image_atomic(
    path: &Path,
    img: &RgbImage,
    jpeg_quality: u8,
) -> Result<(), String> {
    let nonce = EDITOR_IMAGE_TMP_NONCE
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("output");
    let tmp = path.with_file_name(format!(".{name}.{}.{nonce}.tmp", std::process::id()));
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if let Err(err) = encode_flattened_image(&tmp, &ext, img, jpeg_quality) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    replace_image_file(&tmp, path, nonce)
}

impl AppState {
    pub fn run_preview_job(&mut self, row_idx: usize, no_mask: bool) {
        self.run_preview_job_inner(row_idx, no_mask, false, true);
    }

    /// Row currently loaded in the editor (authoritative once a preview exists).
    pub fn editor_loaded_row(&self) -> Option<usize> {
        self.preview
            .as_ref()
            .and_then(|p| p.editor.as_ref().map(|e| e.row_idx))
    }

    /// The editor page the user is operating on. The loaded preview wins over the
    /// match-list selection so both views can never drift apart.
    pub fn editor_active_row(&self) -> Option<usize> {
        self.editor_loaded_row().or(self.selected_row)
    }

    pub fn has_unsaved_editor_edits(&self) -> bool {
        self.preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .is_some_and(|e| e.dirty)
    }

    pub fn editor_editing_locked(&self) -> bool {
        if self.preview_loading {
            return true;
        }
        self.editor_loaded_row().is_some_and(|row| {
            self.is_editor_row_remaking(row) || self.is_editor_row_queued_for_remake(row)
        })
    }

    /// Short label explaining why the current editor canvas is read-only, if it is.
    pub fn editor_lock_badge(&self) -> Option<&'static str> {
        if self.preview_loading && self.editor_loaded_row().is_some() {
            return Some("加载中 · 只读");
        }
        self.editor_loaded_row().and_then(|row| {
            if self.is_editor_row_remaking(row) {
                Some("重嵌中 · 只读")
            } else if self.is_editor_row_queued_for_remake(row) {
                Some("排队中 · 只读")
            } else {
                None
            }
        })
    }

    pub fn editor_row_is_saving(&self, row_idx: usize) -> bool {
        self.editor_saving_rows
            .get(&row_idx)
            .is_some_and(|count| *count > 0)
    }

    pub fn failed_pending_save_count(&self) -> usize {
        self.runtime
            .editor_pending_saves
            .lock()
            .map(|pending| pending.values().filter(|s| s.save_failed).count())
            .unwrap_or(0)
    }

    pub fn has_failed_save_snapshots(&self) -> bool {
        self.failed_pending_save_count() > 0
    }

    /// Returns true when quitting may proceed immediately without prompting or waiting.
    pub fn begin_quit_request(&mut self) -> bool {
        if self.quit_confirmed {
            return true;
        }
        if self.unsaved_prompt.is_some()
            || self.pending_folder_switch.is_some()
            || self.quit_intent.is_some()
        {
            return false;
        }
        let dirty = self.has_unsaved_editor_edits();
        let failed = self.has_failed_save_snapshots();
        if dirty || failed {
            self.open_unsaved_prompt(PendingUnsavedAction::Quit);
            tracing::info!(dirty, failed, "quit_blocked_unsaved");
            return false;
        }
        if self.editor_save_in_flight > 0 {
            self.quit_intent = Some(QuitIntent::SaveThenQuit);
            self.status_message = "正在等待后台保存完成，随后自动退出...".into();
            tracing::info!(in_flight = self.editor_save_in_flight, "quit_waiting_for_saves");
            return false;
        }
        self.quit_confirmed = true;
        true
    }

    /// Called from the UI poll loop; returns true once it is safe to call `cx.quit()`.
    pub fn tick_quit_intent(&mut self) -> bool {
        let Some(intent) = self.quit_intent else {
            return false;
        };
        if self.editor_save_in_flight > 0 {
            return false;
        }
        self.quit_intent = None;
        match intent {
            QuitIntent::DiscardThenQuit => {
                if let Ok(mut pending) = self.runtime.editor_pending_saves.lock() {
                    pending.clear();
                }
                self.quit_confirmed = true;
                tracing::info!("quit_confirmed_discard");
                true
            }
            QuitIntent::SaveThenQuit => {
                let dirty = self.has_unsaved_editor_edits();
                let failed = self.has_failed_save_snapshots();
                if dirty || failed {
                    if failed {
                        let msg = "存在保存失败的页面，无法完成保存并退出；请选择「放弃修改并退出」或先处理失败页面".to_string();
                        self.error_message = Some(msg.clone());
                        self.status_message = msg;
                    } else {
                        if self.error_message.is_none() {
                            self.error_message = Some("保存失败，已取消退出".into());
                        }
                        self.status_message = "保存失败，窗口保持打开，请处理后重试".into();
                    }
                    tracing::warn!(dirty, failed, "quit_aborted_save_failed");
                    false
                } else {
                    self.quit_confirmed = true;
                    tracing::info!("quit_confirmed_after_save");
                    true
                }
            }
        }
    }

    pub(crate) fn open_unsaved_prompt(&mut self, action: PendingUnsavedAction) {
        tracing::info!(action = action.log_name(), "unsaved_prompt_opened");
        self.unsaved_prompt = Some(UnsavedPrompt {
            action,
            error: None,
        });
    }

    pub fn cancel_unsaved_prompt(&mut self) {
        if let Some(prompt) = self.unsaved_prompt.take() {
            tracing::info!(action = prompt.action.log_name(), "unsaved_prompt_cancelled");
        }
    }

    fn set_unsaved_prompt_error(&mut self, err: String) {
        self.error_message = Some(err.clone());
        self.status_message = format!("保存失败：{err}");
        if let Some(prompt) = self.unsaved_prompt.as_mut() {
            prompt.error = Some(err);
        }
    }

    fn discard_current_editor_unsaved(&mut self) {
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return;
        };
        let row_idx = editor.row_idx;
        let mrp_path =
            resolve_existing_project_path(&self.config.match_to_dir, &editor.raw_page);
        if let Ok(mut pending) = self.runtime.editor_pending_saves.lock() {
            pending.remove(&mrp_path);
        }
        editor.mark_saved();
        tracing::info!(row_idx, "editor_unsaved_discarded");
    }

    /// User chose "save" in the unsaved confirmation dialog.
    pub fn resolve_unsaved_prompt_save(&mut self) {
        let Some(prompt) = self.unsaved_prompt.clone() else {
            return;
        };
        // Capture before submitting: submitting a save for the current page replaces any
        // failed snapshot keyed by the same .mrp path.
        let had_failed_snapshots = self.has_failed_save_snapshots();
        if !self.has_unsaved_editor_edits() {
            if matches!(prompt.action, PendingUnsavedAction::Quit) && had_failed_snapshots {
                let msg = "存在保存失败的页面，无法通过「保存并退出」关闭；请选择「放弃修改并退出」或先处理失败页面".to_string();
                self.set_unsaved_prompt_error(msg);
                return;
            }
            self.unsaved_prompt = None;
            return;
        }
        match self.save_current_editor_page_async() {
            Ok(_) => {
                self.unsaved_prompt = None;
                let action_name = prompt.action.log_name();
                match prompt.action {
                    PendingUnsavedAction::Quit => {
                        if had_failed_snapshots {
                            // "仅保存当前页" only submits the save; never arm auto-quit.
                            self.status_message = "正在保存当前页，完成后不会自动退出".into();
                        } else {
                            self.quit_intent = Some(QuitIntent::SaveThenQuit);
                            self.status_message = "正在保存当前编辑，完成后自动退出...".into();
                        }
                    }
                    PendingUnsavedAction::ChangeFolder { raw, folder } => {
                        self.pending_folder_switch = Some((raw, folder));
                        self.pending_folder_switch_failed_baseline =
                            self.failed_pending_save_count();
                        self.status_message = "正在保存当前编辑，完成后切换目录...".into();
                    }
                    PendingUnsavedAction::NavigateEditor { target_row } => {
                        self.navigate_editor_to(target_row);
                    }
                    PendingUnsavedAction::RemakeCurrentPage => {}
                }
                tracing::info!(action = action_name, "unsaved_prompt_saved");
            }
            Err(err) => self.set_unsaved_prompt_error(err),
        }
    }

    /// User chose "discard" in the unsaved confirmation dialog.
    pub fn resolve_unsaved_prompt_discard(&mut self) {
        let Some(prompt) = self.unsaved_prompt.take() else {
            return;
        };
        tracing::info!(action = prompt.action.log_name(), "unsaved_prompt_discarded");
        match prompt.action {
            PendingUnsavedAction::Quit => {
                self.quit_intent = Some(QuitIntent::DiscardThenQuit);
                self.status_message = "正在放弃未保存修改并退出...".into();
            }
            PendingUnsavedAction::ChangeFolder { raw, folder } => {
                self.discard_current_editor_unsaved();
                self.finish_folder_change(raw, folder);
            }
            PendingUnsavedAction::NavigateEditor { target_row } => {
                self.discard_current_editor_unsaved();
                self.navigate_editor_to(target_row);
            }
            PendingUnsavedAction::RemakeCurrentPage => {
                self.discard_current_editor_unsaved();
                self.start_remake_current_editor_page();
            }
        }
    }

    /// Completes a folder switch that is waiting for its auto-save to finish.
    pub fn tick_pending_folder_switch(&mut self) -> bool {
        let Some((raw, folder)) = self.pending_folder_switch.clone() else {
            return false;
        };
        if self.editor_save_in_flight > 0 {
            return false;
        }
        self.pending_folder_switch = None;
        let new_failures = self.failed_pending_save_count()
            > self.pending_folder_switch_failed_baseline;
        if self.has_unsaved_editor_edits() || new_failures {
            self.status_message = "保存失败，已取消切换目录".into();
            tracing::warn!(
                raw,
                folder = %folder.display(),
                new_failures,
                "folder_switch_aborted_save_failed"
            );
            return true;
        }
        tracing::info!(raw, folder = %folder.display(), "folder_switch_after_save");
        self.finish_folder_change(raw, folder);
        true
    }

    pub(crate) fn release_idle_editor_workers(&mut self) {
        self.runtime.editor_worker_tx = None;
        self.runtime.editor_worker_cfg_key = None;
        if !self.has_active_editor_remake() {
            self.runtime.editor_remake_tx = None;
            self.runtime.editor_remake_cfg_key = None;
        }
    }

    pub fn has_active_editor_remake(&self) -> bool {
        self.editor_remake_active_row.is_some() || !self.editor_remake_queue.is_empty()
    }

    pub fn editor_remake_pending_count(&self) -> usize {
        usize::from(self.editor_remake_active_row.is_some()) + self.editor_remake_queue.len()
    }

    pub fn is_editor_row_remaking(&self, row_idx: usize) -> bool {
        self.editor_remake_active_row == Some(row_idx)
    }

    pub fn is_editor_row_queued_for_remake(&self, row_idx: usize) -> bool {
        self.editor_remake_queue.contains(&row_idx)
    }

    pub fn editor_remake_button_label(&self) -> &'static str {
        if let Some(row_idx) = self.editor_active_row() {
            if self.is_editor_row_remaking(row_idx) {
                return "重嵌中...";
            }
            if self.is_editor_row_queued_for_remake(row_idx) {
                return "排队中...";
            }
        }
        "重嵌当前页"
    }

    pub(crate) fn has_non_preview_running_job(&self) -> bool {
        self.run_state.is_running && !self.preview_owns_running
    }

    fn has_in_flight_save_for(&self, mrp_path: &std::path::Path) -> bool {
        self.runtime
            .editor_pending_saves
            .lock()
            .is_ok_and(|pending| pending.get(mrp_path).is_some_and(|s| !s.save_failed))
    }

    pub fn can_remake_current_editor_page(&self) -> bool {
        if self.batch_lifecycle.is_active() || self.has_non_preview_running_job() {
            return false;
        }
        let Some(row_idx) = self.editor_active_row() else {
            return false;
        };
        if self.is_editor_row_remaking(row_idx) || self.is_editor_row_queued_for_remake(row_idx) {
            return false;
        }
        self.match_items
            .get(row_idx)
            .is_some_and(|item| item.match_page.is_some())
    }

    pub fn reset_editor_remake_queue(&mut self) {
        self.editor_remake_gen = self.editor_remake_gen.wrapping_add(1);
        self.editor_remake_active_row = None;
        self.editor_remake_queue.clear();
        self.runtime.editor_remake_tx = None;
        self.runtime.editor_remake_cfg_key = None;
    }

    pub(crate) fn clear_preview_loading_state(&mut self) {
        self.editor_target_row = None;
        if self.preview_loading {
            self.preview_loading = false;
            if self.preview_owns_running && !self.batch_lifecycle.is_active() {
                self.run_state.is_running = false;
            }
            self.preview_owns_running = false;
        }
    }

    pub(crate) fn bump_prefetch_gen(&mut self) {
        self.editor_prefetch_gen = self.editor_prefetch_gen.wrapping_add(1);
    }

    pub(crate) fn invalidate_editor_preview_all(&mut self) {
        self.match_epoch = self.match_epoch.wrapping_add(1);
        self.bump_prefetch_gen();
        self.preview_seq = self.preview_seq.wrapping_add(1);
        self.latest_preview_seq
            .store(self.preview_seq, Ordering::Relaxed);
        self.clear_preview_loading_state();
        if let Some(old) = self.preview.take() {
            self.queue_drop_preview(old);
        }
        self.preview_open = false;
        self.clear_prefetch_cache();
    }

    pub(crate) fn invalidate_editor_preview_row(&mut self, row_idx: usize) {
        self.bump_prefetch_gen();
        self.evict_editor_prefetch_row(row_idx);
        let is_current = self
            .preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .is_some_and(|e| e.row_idx == row_idx);
        if is_current {
            if let Some(old) = self.preview.take() {
                self.queue_drop_preview(old);
            }
            self.preview_open = false;
            self.preview_seq = self.preview_seq.wrapping_add(1);
            self.latest_preview_seq
                .store(self.preview_seq, Ordering::Relaxed);
            self.clear_preview_loading_state();
        }
    }

    fn has_saveable_dirty_editor(&self) -> bool {
        self.preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .is_some_and(|e| {
                e.dirty
                    && !self.is_editor_row_remaking(e.row_idx)
                    && !self.is_editor_row_queued_for_remake(e.row_idx)
            })
    }

    pub fn remake_current_editor_page(&mut self) {
        if !self.can_remake_current_editor_page() {
            return;
        }
        if self.has_unsaved_editor_edits() {
            self.open_unsaved_prompt(PendingUnsavedAction::RemakeCurrentPage);
            return;
        }
        self.start_remake_current_editor_page();
    }

    fn start_remake_current_editor_page(&mut self) {
        if !self.can_remake_current_editor_page() {
            return;
        }
        let Some(row_idx) = self.editor_active_row() else {
            return;
        };
        let Some(item) = self.match_items.get(row_idx) else {
            return;
        };
        let mrp_path = resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page);
        if self.has_in_flight_save_for(&mrp_path) {
            let msg = "正在保存这一页，请稍后再重嵌".to_string();
            self.error_message = Some(msg.clone());
            self.status_message = msg;
            return;
        }
        let no_mask = self.blank_patch();
        let blockers = unavailable_render_capability_warnings_for_mode(
            &self.config,
            &self.runtime.capabilities,
            no_mask,
        );
        if !blockers.is_empty() {
            let msg = format!("已阻止重嵌当前页：{}", blockers.join("；"));
            self.error_message = Some(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }
        self.bump_prefetch_gen();
        self.evict_editor_prefetch_row(row_idx);
        if self.editor_loaded_row() == Some(row_idx) {
            let dropped = self.editor_end_stroke();
            self.runtime.pending_drop_images.extend(dropped);
            let show_mask = self.show_mask_overlay;
            if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                if editor.has_stroke_tiles() {
                    let tile_dropped = editor.settle_stroke_tiles(show_mask);
                    self.runtime.pending_drop_images.extend(tile_dropped);
                }
            }
            // Remake replaces the page layers, so no scrollback edits may survive the lock.
            if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                editor.mark_saved();
            }
        }
        let title = self
            .match_items
            .get(row_idx)
            .map(|i| i.raw_page.display_name.clone())
            .unwrap_or_default();
        if self.editor_remake_active_row.is_none() {
            self.editor_remake_active_row = Some(row_idx);
            self.status_message = format!("正在重嵌：{title}");
            tracing::info!(
                row_idx,
                pending_count = self.editor_remake_pending_count(),
                "editor_remake_enqueued"
            );
            self.dispatch_editor_remake(row_idx);
        } else {
            self.editor_remake_queue.push_back(row_idx);
            let pending_count = self.editor_remake_pending_count();
            tracing::info!(row_idx, pending_count, "editor_remake_enqueued");
            self.status_message = format!("已加入重嵌队列：{title}（队列共 {pending_count} 页）");
        }
    }

    pub(crate) fn evict_editor_prefetch_row(&mut self, row_idx: usize) {
        let mut idx = 0;
        while idx < self.editor_prefetch_cache.len() {
            if self.editor_prefetch_cache[idx].0 == row_idx {
                if let Some((_, old)) = self.editor_prefetch_cache.remove(idx) {
                    self.queue_drop_preview(old);
                }
            } else {
                idx += 1;
            }
        }
    }

    pub(crate) fn dispatch_next_editor_remake(&mut self) {
        if self.editor_remake_active_row.is_some() || self.batch_lifecycle.is_active() {
            return;
        }
        while let Some(next_row) = self.editor_remake_queue.pop_front() {
            let Some(item) = self.match_items.get(next_row) else {
                continue;
            };
            if item.match_page.is_none() {
                continue;
            }
            let mrp_path =
                resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page);
            if self.has_in_flight_save_for(&mrp_path) {
                self.editor_remake_queue.push_front(next_row);
                return;
            }
            self.editor_remake_active_row = Some(next_row);
            self.dispatch_editor_remake(next_row);
            return;
        }
    }

    fn dispatch_editor_remake(&mut self, row_idx: usize) {
        let Some(item) = self.match_items.get(row_idx).cloned() else {
            self.editor_remake_active_row = None;
            self.dispatch_next_editor_remake();
            return;
        };
        let Some(matched) = item.match_page.clone() else {
            self.editor_remake_active_row = None;
            self.dispatch_next_editor_remake();
            return;
        };
        let no_mask = self.blank_patch();
        let preview_pages = vec![PagePlan {
            raw: PageRecord::from_page_ref(&item.raw_page, "raw", item.raw_page.path.clone(), None),
            matched: Some(PageRecord::from_page_ref(
                &matched,
                "cand",
                matched.path.clone(),
                None,
            )),
            decision: None,
            no_mask,
        }];
        let frozen_plan = match self.freeze_job_plan("editor_remake", preview_pages) {
            Ok(p) => p,
            Err(msg) => {
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                self.editor_remake_active_row = None;
                self.dispatch_next_editor_remake();
                return;
            }
        };
        let cfg_v2 = frozen_plan.config_snapshot.clone();
        let page_plan = frozen_plan.pages[0].clone();
        let cfg_key = format!("{cfg_v2:?}:{no_mask}");
        tracing::info!(
            row_idx,
            pending_count = self.editor_remake_pending_count(),
            "editor_remake_started"
        );

        if self.runtime.editor_remake_cfg_key.as_deref() != Some(cfg_key.as_str())
            || self.runtime.editor_remake_tx.is_none()
        {
            self.runtime.editor_remake_tx = None;
            let (req_tx, req_rx) = flume::unbounded::<EditorRemakeRequest>();
            let worker_tx = self.runtime.event_tx.clone();
            let worker_sm = Arc::clone(&self.runtime.session_manager);
            let pending_saves = Arc::clone(&self.runtime.editor_pending_saves);
            std::thread::Builder::new()
                .name("editor-remake-worker".into())
                .spawn(move || {
                    let mut cached_engine = None;
                    while let Ok(req) = req_rx.recv() {
                        let start = Instant::now();
                        let png_path = output_path_for_page_format(
                            &req.raw_root,
                            &req.raw_page,
                            req.cfg_v2.output.output_format,
                        );
                        let mrp_path = resolve_existing_project_path(&req.raw_root, &req.raw_page);
                        if cached_engine.is_none() {
                            let caps = if req.capabilities.all().is_empty() {
                                probe_capabilities_with_manager(
                                    &worker_sm,
                                    None,
                                    req.cfg_v2.resource.use_gpu_directml,
                                    false,
                                )
                            } else {
                                req.capabilities.clone()
                            };
                            match caps.build_render_engine(&worker_sm, &req.cfg_v2, req.no_mask, None)
                            {
                                Ok(e) => cached_engine = Some(e),
                                Err(e) => {
                                    let err_msg = format!("渲染引擎初始化失败: {e}");
                                    tracing::warn!(
                                        row_idx = req.row_idx,
                                        elapsed_ms = start.elapsed().as_millis(),
                                        error = %err_msg,
                                        "editor_remake_failed"
                                    );
                                    let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                                        gen: req.gen,
                                        row_idx: req.row_idx,
                                        png_path,
                                        data: None,
                                        result: Err(err_msg),
                                    });
                                    continue;
                                }
                            }
                        }
                        let engine = cached_engine.as_mut().unwrap();
                        let ctx = RunContext::new();
                        let layers =
                            match engine.render_page_from_plan(&req.page_plan, &req.cfg_v2, &ctx) {
                                Ok(l) => l,
                                Err(e) => {
                                    let err_msg = format!("重嵌失败: {e}");
                                    tracing::warn!(
                                        row_idx = req.row_idx,
                                        elapsed_ms = start.elapsed().as_millis(),
                                        error = %err_msg,
                                        "editor_remake_failed"
                                    );
                                    let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                                        gen: req.gen,
                                        row_idx: req.row_idx,
                                        png_path,
                                        data: None,
                                        result: Err(err_msg),
                                    });
                                    continue;
                                }
                            };
                        let (w, h) = layers.base.dimensions();
                        let mask_u8 = layers
                            .mask
                            .clone()
                            .unwrap_or_else(|| GrayImage::from_pixel(w, h, image::Luma([255])));
                        let meta = ProjectMeta {
                            version: 1,
                            raw_path: req.raw_page.path.clone(),
                            raw_region: req.raw_page.region,
                            top_path: req.top_page.as_ref().map(|p| p.path.clone()),
                            width: w,
                            height: h,
                            saved_png_path: Some(png_path.clone()),
                            edited: false,
                        };
                        let save_res = (|| -> Result<(), String> {
                            if let Some(parent) = png_path.parent() {
                                fs::create_dir_all(parent)
                                    .map_err(|e| format!("无法创建成图输出目录: {e}"))?;
                            }
                            let flattened = manga_core::project::composite_direct_overlay(
                                &layers.base,
                                &layers.top,
                                &mask_u8,
                            );
                            save_flattened_image_atomic(
                                &png_path,
                                &flattened,
                                req.cfg_v2.output.jpeg_quality,
                            )
                            .map_err(|e| format!("保存成图失败: {e}"))?;
                            save_lightweight_project(
                                &mrp_path,
                                &meta,
                                &layers.top,
                                &mask_u8,
                                layers.review_text.as_ref(),
                            )
                            .map_err(|e| format!("保存轻量化工程 (.mrp) 失败: {e}"))?;
                            Ok(())
                        })();
                        if save_res.is_ok() {
                            if let Ok(mut pending) = pending_saves.lock() {
                                if pending
                                    .get(&mrp_path)
                                    .is_some_and(|s| s.save_seq <= req.max_save_seq)
                                {
                                    pending.remove(&mrp_path);
                                }
                            }
                        }
                        if let Err(err) = save_res {
                            tracing::warn!(
                                row_idx = req.row_idx,
                                elapsed_ms = start.elapsed().as_millis(),
                                error = %err,
                                "editor_remake_failed"
                            );
                            let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                                gen: req.gen,
                                row_idx: req.row_idx,
                                png_path,
                                data: None,
                                result: Err(err),
                            });
                            continue;
                        }
                        let raw_rgba = rgb_to_rgba(&layers.base);
                        let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                            .map(crate::thumbs::rgba_to_render_image);
                        let warnings: Vec<String> = layers
                            .reports
                            .iter()
                            .flat_map(|r| r.warning_codes.iter().cloned())
                            .collect();
                        let warning = if warnings.is_empty() {
                            None
                        } else {
                            Some(warnings.join("; "))
                        };
                        let session = match EditorSession::new(
                            req.row_idx,
                            req.raw_page.clone(),
                            req.top_page.clone(),
                            layers.base,
                            layers.top,
                            Some(mask_u8),
                            layers.review_text,
                            Some(png_path.clone()),
                        ) {
                            Ok(s) => s,
                            Err(msg) => {
                                tracing::warn!(
                                    row_idx = req.row_idx,
                                    elapsed_ms = start.elapsed().as_millis(),
                                    error = %msg,
                                    "editor_remake_failed"
                                );
                                let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                                    gen: req.gen,
                                    row_idx: req.row_idx,
                                    png_path,
                                    data: None,
                                    result: Err(msg),
                                });
                                continue;
                            }
                        };
                        let elapsed_ms = start.elapsed().as_millis();
                        tracing::info!(
                            row_idx = req.row_idx,
                            elapsed_ms,
                            "editor_remake_done"
                        );
                        let data = PreviewData {
                            title: req.raw_page.display_name,
                            raw_image,
                            out_image: None,
                            mask_image: None,
                            width: w,
                            height: h,
                            warning,
                            elapsed_ms,
                            page_reports: layers.reports,
                            editor: Some(session),
                        };
                        let _ = worker_tx.send(WorkerEvent::EditorRemakePageFinished {
                            gen: req.gen,
                            row_idx: req.row_idx,
                            png_path,
                            data: Some(data),
                            result: Ok(()),
                        });
                    }
                })
                .ok();
            self.runtime.editor_remake_tx = Some(req_tx);
            self.runtime.editor_remake_cfg_key = Some(cfg_key);
        }

        if let Some(worker) = &self.runtime.editor_remake_tx {
            let _ = worker.send(EditorRemakeRequest {
                gen: self.editor_remake_gen,
                max_save_seq: self.editor_save_seq,
                row_idx,
                raw_page: item.raw_page,
                top_page: Some(matched),
                page_plan,
                cfg_v2,
                no_mask,
                raw_root: self.config.match_to_dir.clone(),
                capabilities: self.runtime.capabilities.clone(),
            });
        }
    }

    pub fn open_editor_row_if_remade(&mut self, row_idx: usize) {
        let Some(item) = self.match_items.get(row_idx).cloned() else {
            return;
        };
        let has_mrp = self.editor_saved_rows.contains(&row_idx)
            || self.editor_row_is_saving(row_idx)
            || resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page).is_file();
        if !has_mrp {
            self.selected_row = Some(row_idx);
            self.preview_seq = self.preview_seq.wrapping_add(1);
            self.latest_preview_seq
                .store(self.preview_seq, Ordering::Relaxed);
            if let Some(old) = self.preview.take() {
                self.queue_drop_preview(old);
            }
            self.clear_preview_loading_state();
            return;
        }
        self.run_preview_job_inner(row_idx, self.blank_patch(), true, true);
    }

    fn run_preview_job_inner(
        &mut self,
        row_idx: usize,
        no_mask: bool,
        allow_during_batch: bool,
        prefer_project: bool,
    ) {
        let batch_active = self.batch_lifecycle.is_active();
        let other_job_running = self.has_non_preview_running_job();
        if !allow_during_batch && other_job_running {
            return;
        }
        let Some(item) = self.match_items.get(row_idx).cloned() else {
            self.error_message = Some("请先选择一条匹配记录再试做预览".to_string());
            return;
        };
        let Some(matched) = item.match_page.clone() else {
            self.error_message = Some(format!("{} 尚未匹配上层图", item.raw_page.display_name));
            return;
        };

        let mrp_exists =
            resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page).is_file();
        if !prefer_project || !mrp_exists {
            let blockers = unavailable_render_capability_warnings_for_mode(
                &self.config,
                &self.runtime.capabilities,
                no_mask,
            );
            if !blockers.is_empty() {
                let msg = format!("已阻止试做预览：{}", blockers.join("；"));
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        }

        let preview_pages = vec![PagePlan {
            raw: PageRecord::from_page_ref(&item.raw_page, "raw", item.raw_page.path.clone(), None),
            matched: Some(PageRecord::from_page_ref(
                &matched,
                "cand",
                matched.path.clone(),
                None,
            )),
            decision: None,
            no_mask,
        }];
        let frozen_plan = match self.freeze_job_plan("preview", preview_pages) {
            Ok(p) => p,
            Err(msg) => {
                self.error_message = Some(msg.clone());
                self.status_message = format!("错误：{msg}");
                return;
            }
        };
        let cfg_v2 = frozen_plan.config_snapshot.clone();
        let page_plan = frozen_plan.pages[0].clone();

        self.error_message = None;
        self.preview_seq = self.preview_seq.wrapping_add(1);
        let seq = self.preview_seq;
        self.latest_preview_seq.store(seq, Ordering::Relaxed);
        self.preview_loading = true;
        self.editor_target_row = Some(row_idx);
        if !batch_active && !other_job_running {
            self.run_state.is_running = true;
            self.preview_owns_running = true;
            self.run_state.current_name = item.raw_page.display_name.clone();
            self.status_message = format!("正在加载：{}", item.raw_page.display_name);
        }

        let tx = self.runtime.event_tx.clone();
        let session_manager = Arc::clone(&self.runtime.session_manager);
        let capabilities = self.runtime.capabilities.clone();
        let pending_saves = Arc::clone(&self.runtime.editor_pending_saves);
        let latest_preview_seq = Arc::clone(&self.latest_preview_seq);
        let cfg_key = format!("{cfg_v2:?}:{no_mask}");

        if self.runtime.editor_worker_cfg_key.as_deref() != Some(cfg_key.as_str())
            || self.runtime.editor_worker_tx.is_none()
        {
            self.runtime.editor_worker_tx = None;
            let (req_tx, req_rx) = flume::unbounded::<EditorRenderRequest>();
            let worker_tx = tx.clone();
            let worker_sm = Arc::clone(&session_manager);
            std::thread::Builder::new()
                .name("editor-render-worker".into())
                .spawn(move || {
                    let mut cached_engine = None;
                    while let Ok(req) = req_rx.recv() {
                        if !req.is_prefetch && req.seq != latest_preview_seq.load(Ordering::Relaxed)
                        {
                            continue;
                        }
                        let start = Instant::now();
                        let mrp_path =
                            resolve_existing_project_path(&req.raw_root, &req.raw_page);
                        let pending_snap = if req.prefer_project {
                            pending_saves
                                .lock()
                                .ok()
                                .and_then(|map| map.get(&mrp_path).cloned())
                        } else {
                            None
                        };
                        if let Some(snap) = pending_snap {
                            let base = (*snap.base).clone();
                            let top = (*snap.top).clone();
                            let (w, h) = base.dimensions();
                            let raw_rgba = rgb_to_rgba(&base);
                            let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                                .map(crate::thumbs::rgba_to_render_image);
                            let mut session = match EditorSession::new(
                                req.row_idx,
                                req.raw_page.clone(),
                                req.top_page.clone(),
                                base,
                                top,
                                Some(snap.mask),
                                snap.review_text,
                                snap.meta.saved_png_path.clone(),
                            ) {
                                Ok(s) => s,
                                Err(msg) => {
                                    if !req.is_prefetch {
                                        let _ = worker_tx.send(WorkerEvent::JobError {
                                            job_id: None,
                                            preview_seq: Some(req.seq),
                                            message: msg,
                                            fatal: false,
                                        });
                                    }
                                    continue;
                                }
                            };
                            if snap.save_failed {
                                session.mark_dirty_after_save_error();
                            }
                            let data = PreviewData {
                                title: req.raw_page.display_name,
                                raw_image,
                                out_image: None,
                                mask_image: None,
                                width: w,
                                height: h,
                                warning: None,
                                elapsed_ms: start.elapsed().as_millis(),
                                page_reports: Vec::new(),
                                editor: Some(session),
                            };
                            if req.is_prefetch {
                                let _ = worker_tx.send(WorkerEvent::PreviewPrefetched {
                                    match_epoch: req.match_epoch,
                                    prefetch_gen: req.prefetch_gen,
                                    row_idx: req.row_idx,
                                    data,
                                });
                            } else {
                                tracing::info!(
                                    row_idx = req.row_idx,
                                    from_pending = true,
                                    from_prefetch = false,
                                    elapsed_ms = data.elapsed_ms,
                                    "editor_page_loaded"
                                );
                                let _ = worker_tx.send(WorkerEvent::PreviewFinished {
                                    seq: req.seq,
                                    data,
                                });
                            }
                            continue;
                        }
                        if req.prefer_project && mrp_path.is_file() {
                            if let Ok(loaded) = load_lightweight_project_layers(&mrp_path) {
                                let (w, h) = loaded.base.dimensions();
                                let raw_rgba = rgb_to_rgba(&loaded.base);
                                let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                                    .map(crate::thumbs::rgba_to_render_image);
                                let session = match EditorSession::new(
                                    req.row_idx,
                                    req.raw_page.clone(),
                                    req.top_page.clone(),
                                    loaded.base,
                                    loaded.top,
                                    Some(loaded.mask),
                                    loaded.review_text,
                                    loaded.meta.saved_png_path.clone(),
                                ) {
                                    Ok(s) => s,
                                    Err(msg) => {
                                        if !req.is_prefetch {
                                            let _ = worker_tx.send(WorkerEvent::JobError {
                                                job_id: None,
                                                preview_seq: Some(req.seq),
                                                message: msg,
                                                fatal: false,
                                            });
                                        }
                                        continue;
                                    }
                                };
                                let data = PreviewData {
                                    title: req.raw_page.display_name,
                                    raw_image,
                                    out_image: None,
                                    mask_image: None,
                                    width: w,
                                    height: h,
                                    warning: None,
                                    elapsed_ms: start.elapsed().as_millis(),
                                    page_reports: Vec::new(),
                                    editor: Some(session),
                                };
                                if req.is_prefetch {
                                    let _ = worker_tx.send(WorkerEvent::PreviewPrefetched {
                                        match_epoch: req.match_epoch,
                                        prefetch_gen: req.prefetch_gen,
                                        row_idx: req.row_idx,
                                        data,
                                    });
                                } else {
                                    tracing::info!(
                                        row_idx = req.row_idx,
                                        from_pending = false,
                                        from_prefetch = false,
                                        elapsed_ms = data.elapsed_ms,
                                        "editor_page_loaded"
                                    );
                                    let _ = worker_tx.send(WorkerEvent::PreviewFinished {
                                        seq: req.seq,
                                        data,
                                    });
                                }
                                continue;
                            }
                        }

                        if req.is_prefetch {
                            continue;
                        }

                        if cached_engine.is_none() {
                            let caps = if req.capabilities.all().is_empty() {
                                probe_capabilities_with_manager(
                                    &worker_sm,
                                    None,
                                    req.cfg_v2.resource.use_gpu_directml,
                                    false,
                                )
                            } else {
                                req.capabilities.clone()
                            };
                            match caps.build_render_engine(
                                &worker_sm,
                                &req.cfg_v2,
                                req.no_mask,
                                None,
                            ) {
                                Ok(e) => cached_engine = Some(e),
                                Err(e) => {
                                    let _ = worker_tx.send(WorkerEvent::JobError {
                                        job_id: None,
                                        preview_seq: Some(req.seq),
                                        message: format!("渲染引擎初始化失败: {e}"),
                                        fatal: false,
                                    });
                                    continue;
                                }
                            }
                        }
                        let engine = cached_engine.as_mut().unwrap();
                        let ctx = RunContext::new();
                        match engine.render_page_from_plan(&req.page_plan, &req.cfg_v2, &ctx) {
                            Ok(layers) => {
                                let (w, h) = layers.base.dimensions();
                                let raw_rgba = rgb_to_rgba(&layers.base);
                                let raw_image = image::RgbaImage::from_raw(w, h, raw_rgba)
                                    .map(crate::thumbs::rgba_to_render_image);
                                let warnings: Vec<String> = layers
                                    .reports
                                    .iter()
                                    .flat_map(|r| r.warning_codes.iter().cloned())
                                    .collect();
                                let warning = if warnings.is_empty() {
                                    None
                                } else {
                                    Some(warnings.join("; "))
                                };
                                let session = match EditorSession::new(
                                    req.row_idx,
                                    req.raw_page.clone(),
                                    req.top_page.clone(),
                                    layers.base,
                                    layers.top,
                                    layers.mask,
                                    layers.review_text,
                                    None,
                                ) {
                                    Ok(s) => s,
                                    Err(msg) => {
                                        let _ = worker_tx.send(WorkerEvent::JobError {
                                            job_id: None,
                                            preview_seq: Some(req.seq),
                                            message: msg,
                                            fatal: false,
                                        });
                                        continue;
                                    }
                                };
                                let elapsed_ms = start.elapsed().as_millis();
                                tracing::info!(
                                    row_idx = req.row_idx,
                                    from_pending = false,
                                    from_prefetch = false,
                                    elapsed_ms,
                                    "editor_page_loaded"
                                );
                                let _ = worker_tx.send(WorkerEvent::PreviewFinished {
                                    seq: req.seq,
                                    data: PreviewData {
                                        title: req.raw_page.display_name,
                                        raw_image,
                                        out_image: None,
                                        mask_image: None,
                                        width: w,
                                        height: h,
                                        warning,
                                        elapsed_ms,
                                        page_reports: layers.reports,
                                        editor: Some(session),
                                    },
                                });
                            }
                            Err(e) => {
                                let _ = worker_tx.send(WorkerEvent::JobError {
                                    job_id: None,
                                    preview_seq: Some(req.seq),
                                    message: format!("试做失败: {e}"),
                                    fatal: false,
                                });
                            }
                        }
                    }
                })
                .ok();
            self.runtime.editor_worker_tx = Some(req_tx);
            self.runtime.editor_worker_cfg_key = Some(cfg_key);
        }

        if let Some(worker) = &self.runtime.editor_worker_tx {
            let _ = worker.send(EditorRenderRequest {
                seq,
                match_epoch: self.match_epoch,
                prefetch_gen: self.editor_prefetch_gen,
                row_idx,
                raw_page: item.raw_page,
                top_page: Some(matched),
                page_plan,
                cfg_v2,
                no_mask,
                raw_root: self.config.match_to_dir.clone(),
                capabilities,
                prefer_project,
                is_prefetch: false,
            });
        }
    }

    pub fn prefetch_adjacent_editor_page(&mut self, current_row: usize) {
        let rows = self.editable_rows();
        let Some(pos) = rows.iter().position(|&r| r == current_row) else {
            return;
        };
        let Some(&next_row) = rows.get(pos + 1) else {
            return;
        };
        if self.editor_prefetch_cache.iter().any(|(r, _)| *r == next_row) {
            return;
        }
        let Some(item) = self.match_items.get(next_row).cloned() else {
            return;
        };
        let Some(matched) = item.match_page.clone() else {
            return;
        };
        let mrp_path = resolve_existing_project_path(&self.config.match_to_dir, &item.raw_page);
        if !mrp_path.is_file() {
            return;
        }
        let Some(worker) = &self.runtime.editor_worker_tx else {
            return;
        };
        let no_mask = self.blank_patch();
        let cfg_v2 = ConfigV2::from_legacy(&self.config);
        let page_plan = PagePlan {
            raw: PageRecord::from_page_ref(&item.raw_page, "raw", item.raw_page.path.clone(), None),
            matched: Some(PageRecord::from_page_ref(
                &matched,
                "cand",
                matched.path.clone(),
                None,
            )),
            decision: None,
            no_mask,
        };
        let _ = worker.send(EditorRenderRequest {
            seq: self.preview_seq,
            match_epoch: self.match_epoch,
            prefetch_gen: self.editor_prefetch_gen,
            row_idx: next_row,
            raw_page: item.raw_page,
            top_page: Some(matched),
            page_plan,
            cfg_v2,
            no_mask,
            raw_root: self.config.match_to_dir.clone(),
            capabilities: self.runtime.capabilities.clone(),
            prefer_project: true,
            is_prefetch: true,
        });
    }

    pub fn editable_rows(&self) -> Vec<usize> {
        let mut rows: Vec<usize> = self
            .match_items
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| {
                (!self.excluded(item) && item.match_page.is_some()).then_some(idx)
            })
            .collect();
        if self.editor_sort_desc {
            rows.reverse();
        }
        rows
    }

    pub fn editor_row_has_saved_project(&self, row_idx: usize) -> bool {
        self.editor_saved_rows.contains(&row_idx)
    }

    pub fn editor_adjust_brush(&mut self, delta: i32) {
        let next = (self.editor_brush_radius as i32 + delta)
            .clamp(MIN_BRUSH_RADIUS as i32, MAX_BRUSH_RADIUS as i32) as u32;
        self.editor_brush_radius = next;
    }

    pub fn editor_zoom_by_at(
        &mut self,
        factor: f32,
        anchor_rel_to_viewport_center: Option<(f32, f32)>,
    ) {
        let old_zoom = self.editor_zoom.clamp(MIN_EDITOR_ZOOM, MAX_EDITOR_ZOOM);
        let new_zoom = (old_zoom * factor).clamp(MIN_EDITOR_ZOOM, MAX_EDITOR_ZOOM);
        let ratio = new_zoom / old_zoom;
        let (ax, ay) = anchor_rel_to_viewport_center.unwrap_or((0.0, 0.0));
        self.editor_pan.0 = self.editor_pan.0 * ratio + ax * (1.0 - ratio);
        self.editor_pan.1 = self.editor_pan.1 * ratio + ay * (1.0 - ratio);
        self.editor_zoom = new_zoom;
    }

    pub fn editor_zoom_by(&mut self, factor: f32) {
        self.editor_zoom_by_at(factor, None);
    }

    pub fn editor_reset_view(&mut self) {
        self.editor_zoom = 1.0;
        self.editor_pan = (0.0, 0.0);
    }

    pub fn settle_editor_tiles_if_due(&mut self) -> bool {
        let show_mask = self.show_mask_overlay;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return false;
        };
        if !editor.is_tile_settle_due() {
            return false;
        }
        let dropped = editor.settle_stroke_tiles(show_mask);
        self.runtime.pending_drop_images.extend(dropped);
        true
    }

    pub fn editor_adjust_top_opacity(&mut self, delta: i32) {
        if !self.editor_stage_layer.is_output() {
            return;
        }
        let next = (self.editor_top_opacity as i32 + delta).clamp(0, 100) as u8;
        self.editor_set_top_opacity(next);
    }

    pub fn editor_set_top_opacity(&mut self, value: u8) {
        if !self.editor_stage_layer.is_output() {
            return;
        }
        let next = value.min(100);
        if next == self.editor_top_opacity {
            return;
        }
        self.editor_top_opacity = next;
        let show_mask = self.show_mask_overlay;
        if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
            if editor.has_stroke_tiles() {
                let dropped = editor.sync_display_style(show_mask, next);
                self.runtime.pending_drop_images.extend(dropped);
            }
        }
    }

    pub fn editor_effective_top_opacity(&self) -> f32 {
        if self.editor_stage_layer.is_output() {
            (self.editor_top_opacity.min(100) as f32) / 100.0
        } else {
            1.0
        }
    }

    pub fn editor_toggle_left_layer(&mut self) {
        self.editor_left_show_top = !self.editor_left_show_top;
        if self.editor_left_show_top {
            if let Some(ed) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                ed.ensure_top_image();
            }
        }
    }

    pub fn editor_cycle_stage_layer(&mut self) {
        self.editor_stage_layer = self.editor_stage_layer.next();
        self.opacity_slider_dragging = false;
        if !self.editor_stage_layer.is_output() {
            let dropped = self.editor_end_stroke();
            self.runtime.pending_drop_images.extend(dropped);
            let show_mask = self.show_mask_overlay;
            if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                if editor.has_stroke_tiles() {
                    let tile_dropped = editor.settle_stroke_tiles(show_mask);
                    self.runtime.pending_drop_images.extend(tile_dropped);
                }
            }
        }
        if self.editor_stage_layer == crate::editor::EditorStageLayer::Top {
            if let Some(ed) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
                ed.ensure_top_image();
            }
        }
    }

    pub fn editor_toggle_mask_overlay(&mut self) -> Vec<Arc<gpui::RenderImage>> {
        self.show_mask_overlay = !self.show_mask_overlay;
        let show_mask = self.show_mask_overlay;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return Vec::new();
        };
        if editor.has_stroke_tiles() {
            return editor.settle_stroke_tiles(show_mask);
        }
        if show_mask {
            return editor.sync_dirty_mask_tiles();
        }
        Vec::new()
    }

    pub fn editor_adjust_hardness(&mut self, delta: i32) {
        let next = (self.editor_brush_hardness as i32 + delta).clamp(0, 100);
        self.editor_brush_hardness = next as u32;
    }

    pub fn editor_begin_stroke(
        &mut self,
        mode: BrushStrokeMode,
        x: f32,
        y: f32,
    ) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        if self.editor_editing_locked() {
            return (false, Vec::new());
        }
        let radius = self.editor_brush_radius;
        let hardness = (self.editor_brush_hardness as f32) / 100.0;
        let sync_mask = self.show_mask_overlay;
        let top_opacity = self.editor_top_opacity;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return (false, Vec::new());
        };
        let mut dropped = editor.sync_display_style(sync_mask, top_opacity);
        let (changed, stroke_dropped) =
            editor.begin_stroke(mode, x, y, radius, hardness, sync_mask);
        dropped.extend(stroke_dropped);
        (changed, dropped)
    }

    pub fn editor_continue_stroke(&mut self, x: f32, y: f32) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        if self.editor_editing_locked() || !self.editor_stage_layer.is_output() {
            return (false, Vec::new());
        }
        let radius = self.editor_brush_radius;
        let hardness = (self.editor_brush_hardness as f32) / 100.0;
        let sync_mask = self.show_mask_overlay;
        let top_opacity = self.editor_top_opacity;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return (false, Vec::new());
        };
        let mut dropped = editor.sync_display_style(sync_mask, top_opacity);
        let (changed, stroke_dropped) =
            editor.continue_stroke(x, y, radius, hardness, sync_mask);
        dropped.extend(stroke_dropped);
        (changed, dropped)
    }

    pub fn editor_end_stroke(&mut self) -> Vec<Arc<gpui::RenderImage>> {
        let sync_mask = self.show_mask_overlay;
        if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
            return editor.end_stroke(sync_mask);
        }
        Vec::new()
    }

    pub fn editor_undo(&mut self) -> (bool, Vec<Arc<gpui::RenderImage>>) {
        if self.editor_editing_locked() {
            return (false, Vec::new());
        }
        let sync_mask = self.show_mask_overlay;
        let top_opacity = self.editor_top_opacity;
        let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) else {
            return (false, Vec::new());
        };
        let mut dropped = editor.sync_display_style(sync_mask, top_opacity);
        let (ok, undo_dropped) = editor.undo(sync_mask);
        dropped.extend(undo_dropped);
        if ok {
            self.status_message = "已撤销".to_string();
        }
        (ok, dropped)
    }

    pub fn save_current_editor_page_async(&mut self) -> Result<PathBuf, String> {
        let raw_root = self.config.match_to_dir.clone();
        let Some(row_idx) = self
            .preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .map(|e| e.row_idx)
        else {
            return if self.preview.is_none() {
                Err("当前没有打开编辑中的页面".to_string())
            } else {
                Err("当前预览不支持编辑保存".to_string())
            };
        };
        if self.preview_loading {
            return Err("页面正在加载，请稍后再保存".to_string());
        }
        if self.is_editor_row_remaking(row_idx) || self.is_editor_row_queued_for_remake(row_idx) {
            return Err("这一页正在重嵌或排队，完成后再保存".to_string());
        }
        let editor = self
            .preview
            .as_ref()
            .and_then(|p| p.editor.as_ref())
            .expect("editor checked above");
        let png_path = editor.saved_output_path.clone().unwrap_or_else(|| {
            output_path_for_page_format(&raw_root, &editor.raw_page, self.config.output_format)
        });
        let mrp_path = resolve_existing_project_path(&raw_root, &editor.raw_page);
        let (w, h) = editor.dimensions();
        let meta = ProjectMeta {
            version: 1,
            raw_path: editor.raw_page.path.clone(),
            raw_region: editor.raw_page.region,
            top_path: editor.top_page.as_ref().map(|p| p.path.clone()),
            width: w,
            height: h,
            saved_png_path: Some(png_path.clone()),
            edited: true,
        };
        let base = Arc::clone(&editor.base);
        let top = Arc::clone(&editor.top);
        let mask = editor.mask.clone();
        let review_text = editor.review_text.clone();

        self.editor_save_seq = self.editor_save_seq.wrapping_add(1);
        let save_seq = self.editor_save_seq;
        let match_epoch = self.match_epoch;

        if self.runtime.editor_save_tx.is_none() {
            let (save_tx, save_rx) = flume::unbounded::<EditorSaveRequest>();
            let worker_tx = self.runtime.event_tx.clone();
            let pending_saves = Arc::clone(&self.runtime.editor_pending_saves);
            std::thread::Builder::new()
                .name("editor-save-worker".into())
                .spawn(move || {
                    while let Ok(req) = save_rx.recv() {
                        let start = Instant::now();
                        let meta = req.meta;
                        let res = (|| -> Result<(), String> {
                            if let Some(parent) = req.png_path.parent() {
                                fs::create_dir_all(parent)
                                    .map_err(|e| format!("无法创建成图输出目录: {e}"))?;
                            }
                            let flattened = manga_core::project::composite_direct_overlay(
                                &req.base,
                                &req.top,
                                &req.mask,
                            );
                            save_flattened_image_atomic(
                                &req.png_path,
                                &flattened,
                                req.jpeg_quality,
                            )
                            .map_err(|e| format!("保存成图失败: {e}"))?;
                            save_lightweight_project(
                                &req.mrp_path,
                                &meta,
                                &req.top,
                                &req.mask,
                                req.review_text.as_ref(),
                            )
                            .map_err(|e| format!("保存轻量化工程 (.mrp) 失败: {e}"))?;
                            Ok(())
                        })();
                        if let Ok(mut pending) = pending_saves.lock() {
                            if let Some(entry) = pending.get_mut(&req.mrp_path) {
                                if entry.save_seq == req.save_seq {
                                    if res.is_ok() {
                                        pending.remove(&req.mrp_path);
                                    } else {
                                        entry.save_failed = true;
                                    }
                                }
                            }
                        }
                        let elapsed_ms = start.elapsed().as_millis();
                        match &res {
                            Ok(()) => tracing::info!(
                                row_idx = req.row_idx,
                                save_seq = req.save_seq,
                                elapsed_ms,
                                "editor_save_done"
                            ),
                            Err(err) => tracing::error!(
                                row_idx = req.row_idx,
                                save_seq = req.save_seq,
                                elapsed_ms,
                                error = %err,
                                "editor_save_failed"
                            ),
                        }
                        let _ = worker_tx.send(WorkerEvent::EditorPageSaved {
                            save_seq: req.save_seq,
                            match_epoch: req.match_epoch,
                            row_idx: req.row_idx,
                            png_path: req.png_path,
                            mrp_path: req.mrp_path,
                            result: res,
                        });
                    }
                })
                .map_err(|e| format!("无法启动后台导出线程: {e}"))?;
            self.runtime.editor_save_tx = Some(save_tx);
        }

        if let Ok(mut pending) = self.runtime.editor_pending_saves.lock() {
            pending.insert(
                mrp_path.clone(),
                PendingSaveSnapshot {
                    save_seq,
                    save_failed: false,
                    meta: meta.clone(),
                    base: Arc::clone(&base),
                    top: Arc::clone(&top),
                    mask: mask.clone(),
                    review_text: review_text.clone(),
                },
            );
        }

        let req = EditorSaveRequest {
            save_seq,
            match_epoch,
            row_idx,
            png_path: png_path.clone(),
            mrp_path: mrp_path.clone(),
            jpeg_quality: self.config.jpeg_quality,
            meta,
            base,
            top,
            mask,
            review_text,
        };
        let tx = self
            .runtime
            .editor_save_tx
            .as_ref()
            .ok_or_else(|| "后台导出通道未初始化".to_string())?;
        if let Err(e) = tx.send(req) {
            if let Ok(mut pending) = self.runtime.editor_pending_saves.lock() {
                if pending
                    .get(&mrp_path)
                    .is_some_and(|s| s.save_seq == save_seq)
                {
                    pending.remove(&mrp_path);
                }
            }
            return Err(format!("提交后台导出任务失败: {e}"));
        }
        self.editor_save_in_flight += 1;
        *self.editor_saving_rows.entry(row_idx).or_insert(0) += 1;
        self.editor_save_failed_rows.remove(&row_idx);
        tracing::info!(row_idx, save_seq, "editor_save_queued");
        if let Some(editor) = self.preview.as_mut().and_then(|p| p.editor.as_mut()) {
            if editor.row_idx == row_idx {
                editor.mark_saved();
                editor.last_save_seq = save_seq;
                editor.saved_output_path = Some(png_path.clone());
            }
        }
        self.bump_prefetch_gen();
        self.evict_editor_prefetch_row(row_idx);
        self.error_message = None;
        Ok(png_path)
    }

    pub fn editor_navigate_to(&mut self, target_row: usize, auto_save: bool) {
        if self.has_non_preview_running_job() && !self.batch_lifecycle.is_active() {
            return;
        }
        if self.editor_loaded_row() == Some(target_row) {
            // Clicking back on the page still shown cancels any in-flight switch to another page.
            if self.preview_loading {
                self.preview_seq = self.preview_seq.wrapping_add(1);
                self.latest_preview_seq
                    .store(self.preview_seq, Ordering::Relaxed);
                self.clear_preview_loading_state();
            }
            self.selected_row = Some(target_row);
            return;
        }
        if self.preview_loading && self.editor_target_row == Some(target_row) {
            self.selected_row = Some(target_row);
            return;
        }
        if self.has_unsaved_editor_edits() {
            if auto_save {
                if let Err(err) = self.save_current_editor_page_async() {
                    self.error_message = Some(err.clone());
                    self.status_message = format!("自动保存失败：{err}");
                    return;
                }
            } else {
                self.open_unsaved_prompt(PendingUnsavedAction::NavigateEditor { target_row });
                return;
            }
        }
        self.navigate_editor_to(target_row);
    }

    fn navigate_editor_to(&mut self, target_row: usize) {
        self.selected_row = Some(target_row);
        self.editor_stage_layer = crate::editor::EditorStageLayer::Output;
        if let Some(pos) = self
            .editor_prefetch_cache
            .iter()
            .position(|(r, _)| *r == target_row)
        {
            if let Some((_, mut data)) = self.editor_prefetch_cache.remove(pos) {
                let title = data.title.clone();
                if let Some(ed) = data.editor.as_mut() {
                    if self.editor_left_show_top {
                        ed.ensure_top_image();
                    }
                    if self.show_mask_overlay {
                        let _ = ed.sync_dirty_mask_tiles();
                    }
                }
                self.preview_seq = self.preview_seq.wrapping_add(1);
                self.latest_preview_seq
                    .store(self.preview_seq, Ordering::Relaxed);
                self.clear_preview_loading_state();
                if let Some(old) = self.preview.replace(data) {
                    self.queue_drop_preview(old);
                }
                self.preview_open = true;
                self.error_message = None;
                self.status_message = format!("已切换：{}", title);
                tracing::info!(
                    row_idx = target_row,
                    from_pending = false,
                    from_prefetch = true,
                    elapsed_ms = 0u128,
                    "editor_page_loaded"
                );
                self.prefetch_adjacent_editor_page(target_row);
                return;
            }
        }
        self.open_editor_row_if_remade(target_row);
    }

    pub fn editor_step_page(&mut self, delta: isize) -> Option<usize> {
        if delta == 0 {
            return None;
        }
        let rows = self.editable_rows();
        if rows.is_empty() {
            return None;
        }
        // Rapid stepping keeps advancing from the page currently being requested, not the
        // still-visible old canvas.
        let active_row = self.editor_target_row.or_else(|| self.editor_active_row());
        let next_pos = match active_row.and_then(|r| rows.iter().position(|&x| x == r)) {
            Some(pos) => {
                let target = pos.checked_add_signed(delta)?;
                if target >= rows.len() {
                    return None;
                }
                target
            }
            None if delta > 0 => 0,
            None => rows.len() - 1,
        };
        let target_row = rows[next_pos];
        let auto_save = self.editor_auto_save_on_switch;
        self.editor_navigate_to(target_row, auto_save);
        (self.selected_row == Some(target_row)).then_some(next_pos)
    }

    pub fn open_editor_for_row(&mut self, row_idx: usize) {
        self.active_tab = ActiveTab::Editor;
        self.drawer_open = false;
        self.selected_row = Some(row_idx);
        self.selected_candidate = None;
        self.editor_stage_layer = crate::editor::EditorStageLayer::Output;
        self.open_editor_row_if_remade(row_idx);
    }

    pub fn start_editor_queue_load_async(&mut self) {
        if !self.match_items.is_empty() || self.editor_queue_loading {
            return;
        }
        if !self.config.match_to_dir.is_dir() || !self.config.match_from_dir.is_dir() {
            return;
        }
        self.editor_queue_load_seq = self.editor_queue_load_seq.wrapping_add(1);
        self.editor_queue_loading = true;
        let load_seq = self.editor_queue_load_seq;
        let raw_dir = self.config.match_to_dir.clone();
        let top_dir = self.config.match_from_dir.clone();
        let raw_recursive = self.config.match_to_son;
        let top_recursive = self.config.match_from_son;
        let tx = self.runtime.event_tx.clone();

        if std::thread::Builder::new()
            .name("editor-queue-loader".into())
            .spawn(move || {
                let (raw_res, cand_res) = rayon::join(
                    || scan_pages(&raw_dir, raw_recursive, true),
                    || scan_pages(&top_dir, top_recursive, true),
                );
                let (Ok(raw_pages), Ok(candidate_pages)) = (raw_res, cand_res) else {
                    let _ = tx.send(WorkerEvent::EditorQueueLoaded {
                        load_seq,
                        raw_pages: Vec::new(),
                        candidate_pages: Vec::new(),
                        items: Vec::new(),
                        saved_rows: HashSet::new(),
                        excluded: HashSet::new(),
                    });
                    return;
                };
                if raw_pages.is_empty() || candidate_pages.is_empty() {
                    let _ = tx.send(WorkerEvent::EditorQueueLoaded {
                        load_seq,
                        raw_pages,
                        candidate_pages,
                        items: Vec::new(),
                        saved_rows: HashSet::new(),
                        excluded: HashSet::new(),
                    });
                    return;
                }

                let raw_keys: HashSet<(PathBuf, CropRegion)> = raw_pages
                    .iter()
                    .map(|p| (p.relative_path.clone(), p.region))
                    .collect();
                let cand_map: std::collections::HashMap<(PathBuf, CropRegion), PageRef> =
                    candidate_pages
                        .iter()
                        .map(|p| ((p.relative_path.clone(), p.region), p.clone()))
                        .collect();

                let mut restored = None;
                if let Ok(Some(saved_state)) = load_match_state(&raw_dir) {
                    let has_matching_path = saved_state.items.iter().any(|entry| {
                        let raw_ok =
                            raw_keys.contains(&(entry.raw_relative_path.clone(), entry.raw_region));
                        let cand_ok = entry
                            .matched_relative_path
                            .as_ref()
                            .zip(entry.matched_region)
                            .is_some_and(|(mp, mr)| cand_map.contains_key(&(mp.clone(), mr)));
                        raw_ok && cand_ok
                    });
                    if saved_state.candidate_dir == top_dir || has_matching_path {
                        let entry_map: std::collections::HashMap<
                            (PathBuf, CropRegion),
                            &PersistedMatchEntry,
                        > = saved_state
                            .items
                            .iter()
                            .map(|e| ((e.raw_relative_path.clone(), e.raw_region), e))
                            .collect();
                        let items: Vec<MatchItem> = raw_pages
                            .iter()
                            .map(|rp| {
                                if let Some(entry) =
                                    entry_map.get(&(rp.relative_path.clone(), rp.region))
                                {
                                    let match_page = entry
                                        .matched_relative_path
                                        .as_ref()
                                        .zip(entry.matched_region)
                                        .and_then(|(mp, mr)| {
                                            cand_map.get(&(mp.clone(), mr)).cloned()
                                        });
                                    let similarity = if entry.matched_relative_path.is_some()
                                        && match_page.is_none()
                                    {
                                        None
                                    } else {
                                        entry.similarity
                                    };
                                    let is_locked =
                                        entry.locked || entry.source == MatchSource::Manual;
                                    let decision = if is_locked {
                                        let raw_id = page_id_from_ref(rp);
                                        let cand_id = match_page.as_ref().map(page_id_from_ref);
                                        let mut d = MatchDecision::auto(
                                            raw_id,
                                            cand_id,
                                            similarity,
                                            Vec::new(),
                                            if match_page.is_some() {
                                                MatchStatus::Confirmed
                                            } else {
                                                MatchStatus::Unmatched
                                            },
                                            Some("已锁定".to_string()),
                                        );
                                        d.source = entry.source;
                                        d.locked = true;
                                        Some(d)
                                    } else {
                                        None
                                    };
                                    MatchItem {
                                        raw_page: rp.clone(),
                                        match_page,
                                        source: entry.source,
                                        similarity,
                                        decision,
                                    }
                                } else {
                                    MatchItem {
                                        raw_page: rp.clone(),
                                        match_page: None,
                                        source: MatchSource::Auto,
                                        similarity: None,
                                        decision: None,
                                    }
                                }
                            })
                            .collect();
                        let excluded_keys: HashSet<(PathBuf, CropRegion)> = saved_state
                            .excluded
                            .iter()
                            .map(|k| (k.relative_path.clone(), k.region))
                            .collect();
                        let excluded: HashSet<PageId> = raw_pages
                            .iter()
                            .filter(|rp| {
                                excluded_keys.contains(&(rp.relative_path.clone(), rp.region))
                            })
                            .map(page_id_from_ref)
                            .collect();
                        restored = Some((items, excluded));
                    }
                }

                let (items, excluded) = if let Some((items, excluded)) = restored {
                    (items, excluded)
                } else if raw_pages
                    .iter()
                    .any(|rp| resolve_existing_project_path(&raw_dir, rp).is_file())
                {
                    // Legacy folders with existing .mrp projects still fall back cleanly for Editor.
                    let by_name = match_by_name(&raw_pages, &candidate_pages).ok();
                    let use_items = match by_name {
                        Some(items) if items.iter().any(|i| i.match_page.is_some()) => Some(items),
                        _ => match_by_order(&raw_pages, &candidate_pages).ok(),
                    };
                    (use_items.unwrap_or_default(), HashSet::new())
                } else {
                    (Vec::new(), HashSet::new())
                };

                let saved_rows: HashSet<usize> = items
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, item)| {
                        resolve_existing_project_path(&raw_dir, &item.raw_page)
                            .is_file()
                            .then_some(idx)
                    })
                    .collect();
                let _ = tx.send(WorkerEvent::EditorQueueLoaded {
                    load_seq,
                    raw_pages,
                    candidate_pages,
                    items,
                    saved_rows,
                    excluded,
                });
            })
            .is_err()
        {
            self.editor_queue_loading = false;
        }
    }

    pub fn switch_tab(&mut self, tab: ActiveTab) {
        if self.active_tab == ActiveTab::Editor && tab != ActiveTab::Editor {
            if self.has_saveable_dirty_editor() {
                if let Err(err) = self.save_current_editor_page_async() {
                    self.error_message = Some(err.clone());
                    self.status_message = format!("自动保存失败：{err}");
                    return;
                }
                self.status_message = "正在保存...".to_string();
            } else if self.editor_save_in_flight > 0 {
                self.status_message = format!(
                    "还有 {} 个后台保存未完成，请先别退出",
                    self.editor_save_in_flight
                );
            }
            self.editor_stage_layer = crate::editor::EditorStageLayer::Output;
            self.release_idle_editor_workers();
        }
        if self.active_tab == ActiveTab::Settings && tab != ActiveTab::Settings {
            self.recording_shortcut = None;
            self.shortcut_feedback = None;
        }
        self.active_tab = tab;
        self.drawer_open = false;
        self.open_settings_dropdown = None;
        self.sort_menu_open = false;
        self.editor_sort_menu_open = false;
        if tab == ActiveTab::Editor {
            if self.match_items.is_empty() {
                self.start_editor_queue_load_async();
            } else {
                let need_load = self.preview.as_ref().and_then(|p| p.editor.as_ref()).is_none();
                if need_load {
                    let rows = self.editable_rows();
                    let target = self
                        .selected_row
                        .filter(|r| rows.contains(r))
                        .or_else(|| {
                            rows.iter()
                                .copied()
                                .find(|r| self.editor_saved_rows.contains(r))
                        })
                        .or_else(|| rows.first().copied());
                    if let Some(row) = target {
                        self.selected_row = Some(row);
                        self.open_editor_row_if_remade(row);
                    }
                }
            }
        }
    }

    pub fn close_editor(&mut self) {
        if self.has_saveable_dirty_editor() {
            if let Err(err) = self.save_current_editor_page_async() {
                self.error_message = Some(err.clone());
                self.status_message = format!("自动保存失败：{err}");
                return;
            }
            self.status_message = "正在保存...".to_string();
        } else if self.editor_save_in_flight > 0 {
            self.status_message = format!(
                "还有 {} 个后台保存未完成，请稍候",
                self.editor_save_in_flight
            );
        }
        self.preview_open = false;
        if let Some(old) = self.preview.take() {
            self.queue_drop_preview(old);
        }
        self.preview_seq = self.preview_seq.wrapping_add(1);
        self.latest_preview_seq
            .store(self.preview_seq, Ordering::Relaxed);
        self.clear_preview_loading_state();
        self.editor_stage_layer = crate::editor::EditorStageLayer::Output;
        self.release_idle_editor_workers();
        self.clear_prefetch_cache();
        if self.active_tab == ActiveTab::Editor {
            self.active_tab = ActiveTab::Remake;
        }
    }

}
