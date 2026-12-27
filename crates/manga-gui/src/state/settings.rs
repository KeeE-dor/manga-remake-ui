use super::*;

impl AppState {
    #[cfg(test)]
    pub(super) fn apply_loaded_settings_json(&mut self, text: &str) {
        self.apply_loaded_settings_json_inner(text, false);
    }

    pub(super) fn apply_loaded_settings_json_with_capabilities(&mut self, text: &str) {
        self.apply_loaded_settings_json_inner(text, true);
    }

    fn apply_loaded_settings_json_inner(&mut self, text: &str, use_self_capabilities: bool) {
        let value = match serde_json::from_str::<serde_json::Value>(text) {
            Ok(v) => v,
            Err(err) => {
                let msg = format!("设置文件损坏，已用默认配置：{err}");
                tracing::warn!(error = %err, "settings_json_parse_failed");
                self.config_warning = Some(msg.clone());
                self.error_message = Some(msg.clone());
                self.status_message = msg;
                return;
            }
        };
        let Some(obj) = value.as_object() else {
            let msg = "设置文件格式无效，已用默认配置".to_string();
            tracing::warn!("settings_json_root_not_object");
            self.config_warning = Some(msg.clone());
            self.error_message = Some(msg.clone());
            self.status_message = msg;
            return;
        };

        if let Some(t) = obj
            .get("theme")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
        {
            self.theme = t;
        }
        if let Some(tab) = obj
            .get("active_tab")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
        {
            self.active_tab = tab;
        }
        if let Some(v) = obj.get("drawer_open").and_then(|v| v.as_bool()) {
            self.drawer_open = v;
        }
        if let Some(v) = obj
            .get("editor_auto_save_on_switch")
            .and_then(|v| v.as_bool())
        {
            self.editor_auto_save_on_switch = v;
        }
        if let Some(level) = obj
            .get("log_level")
            .and_then(|v| serde_json::from_value::<manga_core::logging::LogLevel>(v.clone()).ok())
        {
            self.log_level = level;
            if manga_core::logging::env_log_level_override().is_none() {
                manga_core::logging::set_level(level);
            }
        }
        if let Some(shortcuts_val) = obj.get("shortcuts") {
            match serde_json::from_value::<crate::shortcuts::ShortcutBindings>(shortcuts_val.clone())
            {
                Ok(bindings) => self.shortcuts = bindings,
                Err(err) => {
                    tracing::warn!(error = %err, "shortcuts_json_parse_failed");
                    self.shortcuts = crate::shortcuts::ShortcutBindings::default();
                }
            }
        } else {
            self.shortcuts = crate::shortcuts::ShortcutBindings::default();
        }

        let cfg_raw = if let Some(cfg_val) = obj.get("config") {
            cfg_val.to_string()
        } else {
            text.to_string()
        };

        match load_config_v2_from_json(&cfg_raw) {
            Ok(report) => {
                self.config = report.config.to_legacy();
                let mut warnings = Vec::new();
                // Earlier releases shipped Homography as the default without XFeat.
                if matches!(self.config.align_mode, AlignMode::Homography) && !model_present("xfeat_backbone.onnx.data") {
                    self.config.align_mode = AlignMode::DirectResize;
                    warnings.push(
                        "旧版默认 Homography 缺少 XFeat，已改用 Resize（仅缩放，不校正透视）"
                            .to_string(),
                    );
                }
                if !report.preserved_unknown_keys.is_empty() {
                    warnings.push(report.diagnostics.join("；"));
                }
                let cap_warnings = if use_self_capabilities {
                    unavailable_capability_warnings_with_registry(
                        &self.config,
                        &self.runtime.capabilities,
                    )
                } else {
                    unavailable_capability_warnings(&self.config)
                };
                let has_cap_warnings = !cap_warnings.is_empty();
                warnings.extend(cap_warnings);
                if !warnings.is_empty() {
                    let msg = format!(
                        "已加载配置（已迁移 v{} -> v{}），注意：{}",
                        report.migrated_from_version,
                        report.config.version,
                        warnings.join("；")
                    );
                    self.config_warning = Some(msg.clone());
                    self.status_message = msg.clone();
                    if has_cap_warnings {
                        self.error_message = Some(msg);
                    }
                }
            }
            Err(err) => {
                let msg = format!("配置解析失败，已用默认配置：{err}");
                self.config_warning = Some(msg.clone());
                self.error_message = Some(msg.clone());
                self.status_message = msg;
            }
        }
    }

    #[cfg(test)]
    pub(super) fn apply_loaded_settings(&mut self, saved: PersistedSettings) {
        // Keep the user's loaded config untouched (do not silently rewrite unavailable options).
        self.config = saved.config;
        self.theme = saved.theme;
        self.active_tab = saved.active_tab;
        self.drawer_open = saved.drawer_open;
        self.editor_auto_save_on_switch = saved.editor_auto_save_on_switch;
        self.log_level = saved.log_level;
        self.shortcuts = saved.shortcuts;

        let warnings = unavailable_capability_warnings(&self.config);
        if !warnings.is_empty() {
            let msg = format!(
                "已加载旧配置，以下选项不可用，请重新选择：{}",
                warnings.join("；")
            );
            self.config_warning = Some(msg.clone());
            self.status_message = msg.clone();
            self.error_message = Some(msg);
        }
    }

    pub fn blank_patch(&self) -> bool {
        false
    }

    pub fn effective_output(&self) -> OutputMode {
        self.config.output_mode
    }

    pub fn effective_blend(&self) -> BlendMode {
        self.config.blend_mode
    }

    pub(super) fn render_config(&self) -> ConfigV2 {
        let mut cfg = self.config.clone();
        cfg.output_mode = self.effective_output();
        cfg.blend_mode = self.effective_blend();
        ConfigV2::from_legacy(&cfg)
    }

    pub(super) fn freeze_job_plan(&self, job_kind: &str, pages: Vec<PagePlan>) -> Result<JobPlan, String> {
        let cfg_v2 = self.render_config();
        if let Err(errs) = cfg_v2.validate() {
            let detail = errs
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("；");
            return Err(format!("参数有误：{detail}"));
        }
        let job_id = format!(
            "{job_kind}_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        );
        let output_root = cfg_v2.output.output_root.clone().unwrap_or_else(|| {
            match self.effective_output() {
                OutputMode::DirectImage => self
                    .config
                    .match_to_dir
                    .join(manga_core::project::REMAKE_WORKSPACE_DIR)
                    .join("remake_output"),
                OutputMode::LayeredFolder => self.config.match_to_dir.join("remake_layers"),
                OutputMode::NativePsd => self.config.match_to_dir.join("remake_psd"),
            }
        });
        let conflict_policy = if cfg_v2.output.overwrite_existing_remake {
            ConflictPolicy::Overwrite
        } else {
            ConflictPolicy::FailOnConflict
        };
        Ok(JobPlan::new(
            job_id,
            output_root,
            cfg_v2,
            BTreeMap::new(),
            pages,
            BTreeMap::new(),
            conflict_policy,
        ))
    }

    #[cfg(test)]
    pub fn settings_path() -> Option<PathBuf> {
        None
    }

    #[cfg(not(test))]
    pub fn settings_path() -> Option<PathBuf> {
        directories::ProjectDirs::from("com", "MangaRemake", "MangaRemakeGPUI")
            .map(|d| d.config_dir().join("settings.json"))
    }

    pub fn save_settings(&self) {
        let Some(path) = Self::settings_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            if let Err(err) = fs::create_dir_all(parent) {
                tracing::error!(dir = %parent.display(), error = %err, "settings_create_dir_failed");
                return;
            }
        }
        let payload = PersistedSettings {
            config: self.config.clone(),
            theme: self.theme,
            active_tab: self.active_tab,
            drawer_open: self.drawer_open,
            editor_auto_save_on_switch: self.editor_auto_save_on_switch,
            log_level: self.log_level,
            shortcuts: self.shortcuts.clone(),
        };
        match serde_json::to_string_pretty(&payload) {
            Ok(json) => {
                if let Err(err) = write_file_atomic(&path, &json) {
                    tracing::error!(path = %path.display(), error = %err, "settings_save_failed");
                }
            }
            Err(err) => {
                tracing::error!(error = %err, "settings_serialize_failed");
            }
        }
    }

    pub fn set_log_level(&mut self, level: manga_core::logging::LogLevel) {
        self.log_level = level;
        manga_core::logging::set_level(level);
        tracing::info!(level = level.as_str(), "log_level_changed");
        self.save_settings();
    }

    pub fn update_shortcut(
        &mut self,
        action: crate::shortcuts::ShortcutAction,
        combo: crate::shortcuts::KeyCombo,
    ) -> Result<(), crate::shortcuts::ShortcutSetError> {
        let label = combo.display_label();
        match self.shortcuts.set(action, Some(combo)) {
            Ok(()) => {
                self.recording_shortcut = None;
                self.shortcut_feedback =
                    Some((false, format!("「{}」已设为 {}", action.label_zh(), label)));
                tracing::info!(
                    action = action.id(),
                    key = %label,
                    "shortcut_updated"
                );
                self.save_settings();
                Ok(())
            }
            Err(crate::shortcuts::ShortcutSetError::ReservedFixed) => {
                self.shortcut_feedback =
                    Some((true, format!("{} 已固定用于翻页或关闭", label)));
                tracing::warn!(
                    action = action.id(),
                    key = %label,
                    "shortcut_reserved_fixed"
                );
                Err(crate::shortcuts::ShortcutSetError::ReservedFixed)
            }
            Err(crate::shortcuts::ShortcutSetError::Conflict(conflict)) => {
                self.shortcut_feedback = Some((
                    true,
                    format!("{} 已被「{}」占用", label, conflict.label_zh()),
                ));
                tracing::warn!(
                    action = action.id(),
                    conflict = conflict.id(),
                    key = %label,
                    "shortcut_conflict"
                );
                Err(crate::shortcuts::ShortcutSetError::Conflict(conflict))
            }
        }
    }

    pub fn reset_shortcut(&mut self, action: crate::shortcuts::ShortcutAction) {
        let unbound = self.shortcuts.reset_action(action);
        self.recording_shortcut = None;
        let def_label = action.default_combo().display_label();
        self.shortcut_feedback = Some((
            false,
            match unbound {
                Some(other) => format!(
                    "「{}」已恢复 {}（已清空「{}」）",
                    action.label_zh(),
                    def_label,
                    other.label_zh()
                ),
                None => format!("「{}」已恢复 {}", action.label_zh(), def_label),
            },
        ));
        tracing::info!(
            action = action.id(),
            unbound = unbound.map(|a| a.id()),
            "shortcuts_reset"
        );
        self.save_settings();
    }

    pub fn reset_all_shortcuts(&mut self) {
        self.shortcuts.reset_all();
        self.recording_shortcut = None;
        self.shortcut_feedback = Some((false, "已恢复默认快捷键".to_string()));
        tracing::info!(scope = "all", "shortcuts_reset");
        self.save_settings();
    }

    pub fn resolved_log_dir() -> PathBuf {
        manga_core::logging::current_log_dir().unwrap_or_else(|| {
            directories::ProjectDirs::from("com", "MangaRemake", "MangaRemakeGPUI")
                .map(|d| d.data_local_dir().join("logs"))
                .unwrap_or_else(|| std::env::temp_dir().join("manga-remake-ui-logs"))
        })
    }

    pub fn open_log_directory(&mut self) {
        manga_core::logging::flush_now();
        let dir = Self::resolved_log_dir();
        if let Err(err) = fs::create_dir_all(&dir) {
            let msg = format!("无法创建日志目录 {}：{err}", dir.display());
            tracing::error!(dir = %dir.display(), error = %err, "open_log_dir_create_failed");
            self.set_error(msg.clone());
            self.status_message = format!("错误：{msg}");
            return;
        }
        match open_dir_in_file_manager(&dir) {
            Ok(()) => {
                tracing::info!(dir = %dir.display(), "log_dir_opened");
                self.clear_error();
                self.status_message = format!("已打开日志目录：{}", dir.display());
            }
            Err(err) => {
                let msg = format!("无法打开日志目录 {}：{err}", dir.display());
                tracing::error!(dir = %dir.display(), error = %err, "open_log_dir_failed");
                self.set_error(msg.clone());
                self.status_message = format!("错误：{msg}");
            }
        }
    }
}

fn open_dir_in_file_manager(dir: &Path) -> std::io::Result<()> {
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = std::process::Command::new("explorer.exe");
        c.arg(dir);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("open");
        c.arg(dir);
        c
    };
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let mut cmd = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(dir);
        c
    };
    cmd.spawn().map(|_| ())
}

pub(super) fn write_file_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    static TEMP_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = TEMP_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "settings.json".to_string());
    let tmp = path.with_file_name(format!(".tmp_{file_name}_{ts}_{nonce}"));
    if let Err(err) = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = fs::File::create(&tmp)?;
        f.write_all(content.as_bytes())?;
        f.sync_all()
    })() {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(rename_err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(rename_err);
    }
    Ok(())
}
