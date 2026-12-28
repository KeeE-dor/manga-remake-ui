use crate::app::{handle_settings_key_down, settings_tab_index, MangaRemakeApp};
use crate::state::{AppState, SettingsSection, ThemeMode};
use crate::ui::anim::{ease_out_cubic, UiAnimations};
use crate::ui::controls::stepper_control;
use crate::views::sidebar::ThemePalette;
use gpui::{div, prelude::*, px, rgb, AnyElement, Entity, FocusHandle, KeyDownEvent, MouseButton};
use manga_core::config::{
    AlignMode, AlignResampleFilter, MaskCoverageMode, MaskExpandLevel, MatcherModel,
    NonRigidStrength, OutputFormat, OutputMode, RemakeConfig, RomaWarpMode, TopSharpenLevel,
    TopToneMatchMode,
};
use manga_core::logging::LogLevel;

const DROPDOWN_WIDTH: f32 = 168.0;
const SETTINGS_TAB_WIDTH: f32 = 88.0;
const SETTINGS_TAB_GAP: f32 = 12.0;

pub fn render_settings_view(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    settings_focus: FocusHandle,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let tabs = [
        (SettingsSection::Models, "常规"),
        (SettingsSection::AlignSegment, "直覆与对齐"),
        (SettingsSection::ExportRename, "导出与命名"),
        (SettingsSection::Shortcuts, "快捷键"),
    ];

    // Smooth near-critically damped sliding underline indicator (no wobble/jitter).
    let tab_stride = SETTINGS_TAB_WIDTH + SETTINGS_TAB_GAP;
    let ind_w = 28.0;
    let ind_left = anim.settings_tab.pos * tab_stride + (SETTINGS_TAB_WIDTH - ind_w) * 0.5;

    let sliding_underline = div()
        .absolute()
        .bottom_0()
        .left(px(ind_left))
        .w(px(ind_w))
        .h(px(2.5))
        .rounded(px(2.0))
        .bg(rgb(pal.accent));

    // Borderless flexible horizontal navigation bar with sliding underline
    let nav_bar = div()
        .relative()
        .w_full()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(SETTINGS_TAB_GAP))
        .pb(px(10.0))
        .border_b_1()
        .border_color(rgb(pal.border))
        .child(sliding_underline)
        .children(tabs.iter().map(|&(sec, label)| {
            let active = state.settings_section == sec;
            let ent = entity.clone();
            div()
                .w(px(SETTINGS_TAB_WIDTH))
                .cursor_pointer()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .py(px(2.0))
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    ent.update(cx, |this, cx| {
                        this.state.settings_section = sec;
                        if sec != SettingsSection::Shortcuts {
                            this.state.recording_shortcut = None;
                            this.state.shortcut_feedback = None;
                        }
                        this.state.open_settings_dropdown = None;
                        this.state.hovered_setting_id = None;
                        this.anim.set_settings_target(settings_tab_index(sec));
                        this.anim.notify_dropdown_state(None);
                        this.anim.clear_tooltip();
                        this.kick_anim(cx);
                        cx.notify();
                    });
                })
                .child(
                    div()
                        .text_sm()
                        .whitespace_nowrap()
                        .font_weight(if active {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(rgb(if active {
                            pal.text_main
                        } else {
                            pal.text_muted
                        }))
                        .child(label),
                )
        }));

    let ent_key = entity.clone();
    let content = match state.settings_section {
        SettingsSection::Models => {
            render_general_section(state, pal, anim, entity)
        }
        SettingsSection::AlignSegment => render_koharu_align_section(state, pal, anim, entity),
        SettingsSection::ExportRename => render_export_rename_section(state, pal, anim, entity),
        SettingsSection::Shortcuts => render_shortcuts_section(state, pal, entity),
    };

    div()
        .flex_1()
        .h_full()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .overflow_hidden()
        .track_focus(&settings_focus)
        .on_key_down(move |ev: &KeyDownEvent, _win, cx| {
            ent_key.update(cx, |this, cx| {
                handle_settings_key_down(this, ev, cx);
            });
        })
        .child(nav_bar)
        .child(
            div()
                .id("settings-scroll-body")
                .flex_1()
                .w_full()
                .overflow_y_scroll()
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .pr(px(4.0))
                        .flex()
                        .flex_col()
                        .gap(px(20.0))
                        .pb(px(96.0))
                        .child(content),
                ),
        )
        .into_any_element()
}

fn render_general_section(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let theme_label = match state.theme {
        ThemeMode::Dark => "深色",
        ThemeMode::Light => "浅色",
    };

    let appearance_group = setting_group(
        pal,
        "外观",
        vec![
            setting_select_row(
                state,
                pal,
                anim,
                "theme",
                "界面主题",
                "深色或浅色",
                theme_label,
                true,
                entity.clone(),
                vec![
                    (
                        "深色",
                        state.theme == ThemeMode::Dark,
                        Box::new(|this| {
                            this.state.theme = ThemeMode::Dark;
                        }),
                    ),
                    (
                        "浅色",
                        state.theme == ThemeMode::Light,
                        Box::new(|this| {
                            this.state.theme = ThemeMode::Light;
                        }),
                    ),
                ],
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "auto_save_on_switch",
                "切页自动保存",
                "切到其他页时自动保存当前修改",
                state.editor_auto_save_on_switch,
                false,
                entity.clone(),
                |this| {
                    this.state.editor_auto_save_on_switch =
                        !this.state.editor_auto_save_on_switch;
                },
            ),
        ],
    );

    #[cfg(target_os = "macos")]
    let gpu_desc = "优先用 CoreML / MPS 加速，关闭后改用 CPU。仅对新任务生效，切换后整批重跑";
    #[cfg(windows)]
    let gpu_desc = "优先用 DirectML / CUDA 加速，关闭后改用 CPU。仅对新任务生效，切换后整批重跑";
    #[cfg(all(not(windows), not(target_os = "macos")))]
    let gpu_desc = "优先用 CUDA 加速，关闭后改用 CPU。仅对新任务生效，切换后整批重跑";

    let device_scan_group = setting_group(
        pal,
        "设备与扫描",
        vec![
            setting_toggle_row(
                state,
                pal,
                anim,
                "use_gpu_directml",
                "使用 GPU 加速",
                gpu_desc,
                state.config.use_gpu_directml,
                true,
                entity.clone(),
                |this| {
                    this.state.config.use_gpu_directml = !this.state.config.use_gpu_directml;
                },
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "match_to_son",
                "底图包含子目录",
                "递归扫描子目录，自动跳过 remake 工程目录",
                state.config.match_to_son,
                true,
                entity.clone(),
                |this| {
                    this.state.config.match_to_son = !this.state.config.match_to_son;
                },
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "match_from_son",
                "顶图包含子目录",
                "递归扫描子目录，自动跳过 remake 工程目录",
                state.config.match_from_son,
                false,
                entity.clone(),
                |this| {
                    this.state.config.match_from_son = !this.state.config.match_from_son;
                },
            ),
        ],
    );

    let logging_group = render_logging_group(state, pal, anim, entity);

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .child(appearance_group)
        .child(device_scan_group)
        .child(logging_group)
        .into_any_element()
}

fn render_logging_group(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let log_dir_label = AppState::resolved_log_dir().display().to_string();
    let log_dir_tooltip = log_dir_label.clone();
    let open_log_ent = entity.clone();

    let level_options = [
        LogLevel::Warn,
        LogLevel::Info,
        LogLevel::Debug,
        LogLevel::Trace,
    ]
    .into_iter()
    .map(|lv| {
        (
            lv.label(),
            state.log_level == lv,
            Box::new(move |this: &mut MangaRemakeApp| {
                this.state.set_log_level(lv);
            }) as Box<dyn Fn(&mut MangaRemakeApp) + 'static>,
        )
    })
    .collect();

    setting_group(
        pal,
        "日志",
        vec![
            setting_select_row(
                state,
                pal,
                anim,
                "log_level",
                "日志级别",
                "实时生效，同时写入 app.log 与 events.jsonl",
                state.log_level.label(),
                true,
                entity.clone(),
                level_options,
            ),
            setting_row(
                state,
                pal,
                anim,
                "open_log_dir",
                "打开日志目录",
                &log_dir_tooltip,
                false,
                entity,
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .max_w(px(220.0))
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .text_xs()
                            .text_color(rgb(pal.text_muted))
                            .child(log_dir_label),
                    )
                    .child(
                        div()
                            .px(px(12.0))
                            .py(px(5.0))
                            .rounded(px(6.0))
                            .cursor_pointer()
                            .bg(rgb(pal.bg_panel))
                            .border_1()
                            .border_color(rgb(pal.border))
                            .text_xs()
                            .text_color(rgb(pal.text_main))
                            .child("打开日志目录")
                            .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                open_log_ent.update(cx, |this, cx| {
                                    this.state.open_log_directory();
                                    cx.notify();
                                });
                            }),
                    )
                    .into_any_element(),
            ),
        ],
    )
}

#[derive(Clone, Copy)]
struct AlignScenePreset {
    id: &'static str,
    label: &'static str,
    subtitle: &'static str,
    description: &'static str,
    roma_refine: bool,
    roma_warp_mode: RomaWarpMode,
    roma_nonrigid_strength: NonRigidStrength,
    align_resample_filter: AlignResampleFilter,
    top_tone_match: TopToneMatchMode,
    top_sharpen: TopSharpenLevel,
    mask_expand: MaskExpandLevel,
}

impl AlignScenePreset {
    fn matches(self, cfg: &RemakeConfig) -> bool {
        cfg.roma_refine == self.roma_refine
            && cfg.roma_warp_mode == self.roma_warp_mode
            && cfg.roma_nonrigid_strength == self.roma_nonrigid_strength
            && cfg.align_resample_filter == self.align_resample_filter
            && cfg.top_tone_match == self.top_tone_match
            && cfg.top_sharpen == self.top_sharpen
            && cfg.mask_expand == self.mask_expand
    }

    fn apply(self, cfg: &mut RemakeConfig) {
        cfg.roma_refine = self.roma_refine;
        cfg.roma_warp_mode = self.roma_warp_mode;
        cfg.roma_nonrigid_strength = self.roma_nonrigid_strength;
        cfg.align_resample_filter = self.align_resample_filter;
        cfg.top_tone_match = self.top_tone_match;
        cfg.top_sharpen = self.top_sharpen;
        cfg.mask_expand = self.mask_expand;
    }
}

const ALIGN_SCENE_PRESETS: [AlignScenePreset; 3] = [
    AlignScenePreset {
        id: "preset_auto_default",
        label: "通用自动（默认）",
        subtitle: "自动形变 · 原色直出",
        description: "RoMa 自动判定形变，Lanczos4 重采样，关闭色阶对齐与锐化，适合清晰规范的图源",
        roma_refine: true,
        roma_warp_mode: RomaWarpMode::Auto,
        roma_nonrigid_strength: NonRigidStrength::Balanced,
        align_resample_filter: AlignResampleFilter::Lanczos4,
        top_tone_match: TopToneMatchMode::Off,
        top_sharpen: TopSharpenLevel::Off,
        mask_expand: MaskExpandLevel::Standard,
    },
    AlignScenePreset {
        id: "preset_curved_scan",
        label: "实体弯曲扫图",
        subtitle: "平滑非刚性 · 自动色阶",
        description: "针对实体书脊弯曲与纸张起伏启用平滑非刚性对齐，并自动对齐黑白页色阶",
        roma_refine: true,
        roma_warp_mode: RomaWarpMode::SmoothNonRigid,
        roma_nonrigid_strength: NonRigidStrength::Balanced,
        align_resample_filter: AlignResampleFilter::Lanczos4,
        top_tone_match: TopToneMatchMode::Auto,
        top_sharpen: TopSharpenLevel::Off,
        mask_expand: MaskExpandLevel::Standard,
    },
    AlignScenePreset {
        id: "preset_lowres_faded",
        label: "低清褪色重压",
        subtitle: "强力还原 · 锐化 · 宽松蒙版",
        description: "针对低清重压、发灰褪色图源：平滑非刚性 + Cubic 插值 + 强力色阶 + 中度锐化 + 宽松蒙版",
        roma_refine: true,
        roma_warp_mode: RomaWarpMode::SmoothNonRigid,
        roma_nonrigid_strength: NonRigidStrength::Balanced,
        align_resample_filter: AlignResampleFilter::Cubic,
        top_tone_match: TopToneMatchMode::Strong,
        top_sharpen: TopSharpenLevel::Medium,
        mask_expand: MaskExpandLevel::Wide,
    },
];

const ALIGN_MODE_OPTIONS: [(AlignMode, &str); 3] = [
    (AlignMode::Homography, "XFeat 透视"),
    (AlignMode::Tps, "XFeat TPS"),
    (AlignMode::DirectResize, "Resize"),
];

const MASK_EXPAND_OPTIONS: [(MaskExpandLevel, &str); 3] = [
    (MaskExpandLevel::Compact, "紧凑"),
    (MaskExpandLevel::Standard, "标准"),
    (MaskExpandLevel::Wide, "宽松"),
];

const MASK_COVERAGE_OPTIONS: [(MaskCoverageMode, &str); 2] = [
    (MaskCoverageMode::TextOnly, "仅覆盖文字"),
    (MaskCoverageMode::PlainBubble, "纯白气泡整框"),
];

const ROMA_WARP_OPTIONS: [(RomaWarpMode, &str); 4] = [
    (RomaWarpMode::Auto, "自动"),
    (RomaWarpMode::GlobalHomography, "仅全局透视"),
    (RomaWarpMode::PanelAffine, "分镜局部对齐"),
    (RomaWarpMode::SmoothNonRigid, "平滑非刚性"),
];

const NONRIGID_STRENGTH_OPTIONS: [(NonRigidStrength, &str); 3] = [
    (NonRigidStrength::Gentle, "柔和"),
    (NonRigidStrength::Balanced, "均衡"),
    (NonRigidStrength::Tight, "强贴合"),
];

const RESAMPLE_FILTER_OPTIONS: [(AlignResampleFilter, &str); 2] = [
    (AlignResampleFilter::Lanczos4, "Lanczos4"),
    (AlignResampleFilter::Cubic, "双三次 Cubic"),
];

const TONE_MATCH_OPTIONS: [(TopToneMatchMode, &str); 4] = [
    (TopToneMatchMode::Off, "关闭"),
    (TopToneMatchMode::Auto, "自动"),
    (TopToneMatchMode::Gentle, "柔和还原"),
    (TopToneMatchMode::Strong, "强力还原"),
];

const SHARPEN_LEVEL_OPTIONS: [(TopSharpenLevel, &str); 4] = [
    (TopSharpenLevel::Off, "关闭"),
    (TopSharpenLevel::Light, "轻度"),
    (TopSharpenLevel::Medium, "中度"),
    (TopSharpenLevel::Strong, "强力"),
];

fn enum_label<T: PartialEq>(current: T, options: &[(T, &'static str)]) -> &'static str {
    options
        .iter()
        .find(|(v, _)| *v == current)
        .map(|(_, label)| *label)
        .unwrap_or("")
}

fn enum_select_options<T, F>(
    option_name: &'static str,
    current: T,
    variants: &'static [(T, &'static str)],
    setter: F,
) -> Vec<SelectOption>
where
    T: Copy + PartialEq + std::fmt::Debug + 'static,
    F: Fn(&mut MangaRemakeApp, T) + Copy + 'static,
{
    variants
        .iter()
        .map(|&(val, label)| {
            (
                label,
                current == val,
                Box::new(move |this: &mut MangaRemakeApp| {
                    setter(this, val);
                    tracing::info!(
                        option = option_name,
                        value = ?val,
                        "setting_align_option_changed"
                    );
                }) as Box<dyn Fn(&mut MangaRemakeApp) + 'static>,
            )
        })
        .collect()
}

fn render_koharu_align_section(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .child(render_align_preset_group(state, pal, anim, entity.clone()))
        .child(render_match_coarse_align_group(
            state,
            pal,
            anim,
            entity.clone(),
        ))
        .child(render_roma_align_group(state, pal, anim, entity.clone()))
        .child(render_top_enhance_group(state, pal, anim, entity))
        .into_any_element()
}

fn render_preset_pill(
    preset: AlignScenePreset,
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let active = preset.matches(&state.config);
    let tooltip_visual = if state.open_settings_dropdown.is_none() {
        anim.tooltip_visual(preset.id)
    } else {
        None
    };
    let ent_hover = entity.clone();
    let ent_click = entity;
    let hover_bg = pal.bg_hover;

    div()
        .id(preset.id)
        .relative()
        .flex_1()
        .min_w_0()
        .px(px(12.0))
        .py(px(10.0))
        .rounded(px(8.0))
        .cursor_pointer()
        .bg(rgb(if active { pal.bg_hover } else { pal.bg_panel }))
        .border_1()
        .border_color(rgb(if active { pal.accent } else { pal.border }))
        .when(!active, |el| el.hover(move |s| s.bg(rgb(hover_bg))))
        .flex()
        .flex_col()
        .gap(px(3.0))
        .on_hover(move |hovered, _, cx| {
            ent_hover.update(cx, |this, cx| {
                if *hovered {
                    if this.state.hovered_setting_id != Some(preset.id) {
                        this.state.hovered_setting_id = Some(preset.id);
                        this.anim.start_tooltip_hover(preset.id);
                        this.kick_anim(cx);
                    }
                } else if this.state.hovered_setting_id == Some(preset.id) {
                    this.state.hovered_setting_id = None;
                    this.anim.stop_tooltip_hover(preset.id);
                    cx.notify();
                }
            });
        })
        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
            ent_click.update(cx, |this, cx| {
                preset.apply(&mut this.state.config);
                this.state.open_settings_dropdown = None;
                this.anim.notify_dropdown_state(None);
                tracing::info!(preset = preset.id, "setting_align_preset_applied");
                this.save_config();
                cx.notify();
            });
        })
        .child(
            div()
                .text_xs()
                .font_weight(if active {
                    gpui::FontWeight::SEMIBOLD
                } else {
                    gpui::FontWeight::MEDIUM
                })
                .text_color(rgb(if active {
                    pal.accent_text_fg
                } else {
                    pal.text_main
                }))
                .child(preset.label),
        )
        .child(
            div()
                .text_xs()
                .text_color(rgb(pal.text_muted))
                .child(preset.subtitle),
        )
        .when_some(tooltip_visual, move |el, opacity| {
            let tip = div()
                .absolute()
                .left_0()
                .top(px(62.0))
                .w(px(280.0))
                .px(px(10.0))
                .py(px(6.0))
                .rounded(px(6.0))
                .bg(rgb(0x18181b))
                .border_1()
                .border_color(rgb(0x3f3f46))
                .shadow_md()
                .opacity(opacity)
                .text_xs()
                .text_color(rgb(0xf4f4f5))
                .child(preset.description);
            el.child(gpui::deferred(tip).with_priority(2))
        })
        .into_any_element()
}

fn render_align_preset_group(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let pills = ALIGN_SCENE_PRESETS
        .into_iter()
        .map(|preset| render_preset_pill(preset, state, pal, anim, entity.clone()));
    setting_group(
        pal,
        "场景预设",
        vec![div()
            .w_full()
            .px(px(16.0))
            .py(px(12.0))
            .flex()
            .flex_row()
            .gap(px(10.0))
            .children(pills)
            .into_any_element()],
    )
}

fn matcher_model_options(current: MatcherModel) -> Vec<SelectOption> {
    vec![
        (
            "ResNet50",
            current == MatcherModel::ResNet50,
            Box::new(|this| {
                this.state.config.matcher_model = MatcherModel::ResNet50;
                tracing::info!(
                    option = "matcher_model",
                    value = ?MatcherModel::ResNet50,
                    "setting_align_option_changed"
                );
            }),
        ),
        (
            "DINOv2",
            current == MatcherModel::Dinov2,
            Box::new(|this| {
                this.state.config.matcher_model = MatcherModel::Dinov2;
                tracing::info!(
                    option = "matcher_model",
                    value = ?MatcherModel::Dinov2,
                    "setting_align_option_changed"
                );
                if manga_core::adapters::resolve_model_path("dinov2_vits14.onnx", None).is_none() {
                    this.state
                        .start_missing_models_download(vec!["dinov2_vits14.onnx".into()]);
                }
            }),
        ),
    ]
}

fn render_match_coarse_align_group(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let cfg = &state.config;
    let matcher_label = match cfg.matcher_model {
        MatcherModel::ResNet50 => "ResNet50",
        MatcherModel::Dinov2 => "DINOv2",
    };
    let ent_dec = entity.clone();
    let ent_inc = entity.clone();

    setting_group(
        pal,
        "匹配与粗对齐",
        vec![
            setting_select_row(
                state, pal, anim, "matcher_model", "匹配模型",
                "ResNet50 较快（默认）；DINOv2 更耐裁边、水印和画质差异",
                matcher_label, true, entity.clone(), matcher_model_options(cfg.matcher_model),
            ),
            setting_select_row(
                state, pal, anim, "align_mode", "预对齐模式",
                "有白边差异或歪斜选 XFeat 透视；局部形变选 XFeat TPS；裁切一致选 Resize",
                enum_label(cfg.align_mode, &ALIGN_MODE_OPTIONS), true, entity.clone(),
                enum_select_options("align_mode", cfg.align_mode, &ALIGN_MODE_OPTIONS, |t, v| {
                    t.state.config.align_mode = v;
                }),
            ),
            setting_row(
                state, pal, anim, "align_review_mae", "对齐复核 MAE 阈值",
                "误差超过此值会标记复核，严重错位时保留底图", true, entity.clone(),
                stepper_control(
                    pal,
                    format!("{:.1}", cfg.align_review_mae_threshold),
                    move |cx| {
                        ent_dec.update(cx, |this, cx| {
                            this.state.config.align_review_mae_threshold =
                                (this.state.config.align_review_mae_threshold - 2.0).clamp(6.0, 60.0);
                            tracing::info!(
                                option = "align_review_mae_threshold",
                                value = this.state.config.align_review_mae_threshold,
                                "setting_align_option_changed"
                            );
                            this.save_config();
                            cx.notify();
                        });
                    },
                    move |cx| {
                        ent_inc.update(cx, |this, cx| {
                            this.state.config.align_review_mae_threshold =
                                (this.state.config.align_review_mae_threshold + 2.0).clamp(6.0, 60.0);
                            tracing::info!(
                                option = "align_review_mae_threshold",
                                value = this.state.config.align_review_mae_threshold,
                                "setting_align_option_changed"
                            );
                            this.save_config();
                            cx.notify();
                        });
                    },
                ),
            ),
            setting_toggle_row(
                state, pal, anim, "manual_mode", "手动模式",
                "开启这个模式程序只做对齐不做自动蒙版",
                cfg.manual_mode, true, entity.clone(),
                |this| {
                    this.state.config.manual_mode = !this.state.config.manual_mode;
                    tracing::info!(
                        manual_mode = this.state.config.manual_mode,
                        "setting_manual_mode_changed"
                    );
                },
            ),
            setting_select_row(
                state, pal, anim, "mask_coverage", "气泡蒙版策略",
                "仅覆盖文字（推荐）：只盖变化字迹与紧贴边缘，最护画不带入纸面噪点；纯白气泡整框：对 AI 识别到的正规纯白气泡整框填充，可隐藏纸色差",
                enum_label(cfg.mask_coverage, &MASK_COVERAGE_OPTIONS), true, entity.clone(),
                enum_select_options("mask_coverage", cfg.mask_coverage, &MASK_COVERAGE_OPTIONS, |t, v| {
                    t.state.config.mask_coverage = v;
                }),
            ),
            setting_select_row(
                state, pal, anim, "mask_expand", "蒙版外扩范围",
                "控制自动文本/气泡蒙版边缘外扩幅度；低清糊边建议选宽松",
                enum_label(cfg.mask_expand, &MASK_EXPAND_OPTIONS), false, entity,
                enum_select_options("mask_expand", cfg.mask_expand, &MASK_EXPAND_OPTIONS, |t, v| {
                    t.state.config.mask_expand = v;
                }),
            ),
        ],
    )
}

fn render_roma_align_group(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let cfg = &state.config;
    setting_group(
        pal,
        "RoMa 精细对齐",
        vec![
            setting_toggle_row(
                state, pal, anim, "roma_refine", "RoMa 精细对齐",
                "使用 RoMa 稠密特征对顶图做亚像素精对齐，显著改善分镜偏移与弯曲扫图",
                cfg.roma_refine, true, entity.clone(),
                |this| {
                    this.state.config.roma_refine = !this.state.config.roma_refine;
                    tracing::info!(
                        option = "roma_refine",
                        value = this.state.config.roma_refine,
                        "setting_align_option_changed"
                    );
                },
            ),
            setting_select_row(
                state, pal, anim, "roma_warp_mode", "形变策略",
                "自动按页面几何自动选择；实体弯曲扫图可选平滑非刚性；严谨透视可选仅全局透视",
                enum_label(cfg.roma_warp_mode, &ROMA_WARP_OPTIONS), true, entity.clone(),
                enum_select_options("roma_warp_mode", cfg.roma_warp_mode, &ROMA_WARP_OPTIONS, |t, v| {
                    t.state.config.roma_warp_mode = v;
                }),
            ),
            setting_select_row(
                state, pal, anim, "roma_nonrigid_strength", "非刚性贴合强度",
                "控制非刚性形变网格的局部贴合力度，强贴合更能消除重度弯曲",
                enum_label(cfg.roma_nonrigid_strength, &NONRIGID_STRENGTH_OPTIONS), true, entity.clone(),
                enum_select_options(
                    "roma_nonrigid_strength",
                    cfg.roma_nonrigid_strength,
                    &NONRIGID_STRENGTH_OPTIONS,
                    |t, v| t.state.config.roma_nonrigid_strength = v,
                ),
            ),
            setting_select_row(
                state, pal, anim, "align_resample_filter", "重采样插值",
                "Lanczos4 锐利度更高；双三次 Cubic 对低清重压图源可减少边缘振铃",
                enum_label(cfg.align_resample_filter, &RESAMPLE_FILTER_OPTIONS), false, entity,
                enum_select_options(
                    "align_resample_filter",
                    cfg.align_resample_filter,
                    &RESAMPLE_FILTER_OPTIONS,
                    |t, v| t.state.config.align_resample_filter = v,
                ),
            ),
        ],
    )
}

fn render_top_enhance_group(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let cfg = &state.config;
    setting_group(
        pal,
        "低清 / 褪色顶图增强",
        vec![
            setting_select_row(
                state, pal, anim, "top_tone_match", "黑白页色阶对齐",
                "自动将发灰、褪色顶图的黑场与白场校准至底图黑白阶，彩色页自动跳过",
                enum_label(cfg.top_tone_match, &TONE_MATCH_OPTIONS), true, entity.clone(),
                enum_select_options("top_tone_match", cfg.top_tone_match, &TONE_MATCH_OPTIONS, |t, v| {
                    t.state.config.top_tone_match = v;
                }),
            ),
            setting_select_row(
                state, pal, anim, "top_sharpen", "文字边缘锐化",
                "对模糊或重压顶图的文字笔画做轻量锐化，关闭则保持原始像素",
                enum_label(cfg.top_sharpen, &SHARPEN_LEVEL_OPTIONS), false, entity,
                enum_select_options("top_sharpen", cfg.top_sharpen, &SHARPEN_LEVEL_OPTIONS, |t, v| {
                    t.state.config.top_sharpen = v;
                }),
            ),
        ],
    )
}

fn render_export_rename_section(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let out_mode_label = match state.config.output_mode {
        OutputMode::DirectImage => "mrp",
        OutputMode::NativePsd => "psd",
        OutputMode::LayeredFolder => "分层包",
    };
    let fmt_label = match state.config.output_format {
        OutputFormat::Png => "PNG",
        OutputFormat::Jpg => "JPG",
        OutputFormat::Webp => "WebP",
    };

    let has_custom_out = state.rename_output_dir.is_some();
    let out_label = state
        .rename_output_dir
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "默认（同级 *_renamed）".to_string());
    let out_tooltip = out_label.clone();
    let pick_ent = entity.clone();
    let reset_ent = entity.clone();

    let export_group = setting_group(
        pal,
        "导出",
        vec![
            setting_select_row(
                state,
                pal,
                anim,
                "output_mode",
                "导出模式",
                "mrp：成图与工程；psd：分层 PSD；分层包：独立图层目录",
                out_mode_label,
                true,
                entity.clone(),
                vec![
                    (
                        "mrp",
                        state.config.output_mode == OutputMode::DirectImage,
                        Box::new(|this| {
                            this.state.config.output_mode = OutputMode::DirectImage;
                        }),
                    ),
                    (
                        "psd",
                        state.config.output_mode == OutputMode::NativePsd,
                        Box::new(|this| {
                            this.state.config.output_mode = OutputMode::NativePsd;
                        }),
                    ),
                    (
                        "分层包",
                        state.config.output_mode == OutputMode::LayeredFolder,
                        Box::new(|this| {
                            this.state.config.output_mode = OutputMode::LayeredFolder;
                        }),
                    ),
                ],
            ),
            setting_select_row(
                state,
                pal,
                anim,
                "output_format",
                "图片导出格式",
                "PNG 无损保留网点，也可选 JPG 或 WebP",
                fmt_label,
                true,
                entity.clone(),
                vec![
                    (
                        "PNG",
                        state.config.output_format == OutputFormat::Png,
                        Box::new(|this| {
                            this.state.config.output_format = OutputFormat::Png;
                        }),
                    ),
                    (
                        "JPG",
                        state.config.output_format == OutputFormat::Jpg,
                        Box::new(|this| {
                            this.state.config.output_format = OutputFormat::Jpg;
                        }),
                    ),
                    (
                        "WebP",
                        state.config.output_format == OutputFormat::Webp,
                        Box::new(|this| {
                            this.state.config.output_format = OutputFormat::Webp;
                        }),
                    ),
                ],
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "overwrite_existing_remake",
                "覆盖已重嵌文件",
                "开启后重头处理并覆盖旧文件；关闭则跳过已完成页",
                state.config.overwrite_existing_remake,
                false,
                entity.clone(),
                |this| {
                    this.state.config.overwrite_existing_remake =
                        !this.state.config.overwrite_existing_remake;
                },
            ),
        ],
    );

    let rename_group = setting_group(
        pal,
        "批量命名",
        vec![
            setting_row(
                state,
                pal,
                anim,
                "rename_output_dir",
                "重命名导出文件夹",
                &out_tooltip,
                true,
                entity.clone(),
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .max_w(px(220.0))
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .text_xs()
                            .text_color(rgb(pal.text_muted))
                            .child(out_label),
                    )
                    .child(
                        div()
                            .px(px(12.0))
                            .py(px(5.0))
                            .rounded(px(6.0))
                            .cursor_pointer()
                            .bg(rgb(pal.bg_panel))
                            .border_1()
                            .border_color(rgb(pal.border))
                            .text_xs()
                            .text_color(rgb(pal.text_main))
                            .child("选择...")
                            .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                pick_ent.update(cx, |this, cx| {
                                    this.state.pick_folder_for_rename_output();
                                    cx.notify();
                                });
                            }),
                    )
                    .when(has_custom_out, |el| {
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(rgb(pal.bg_hover))
                                .text_xs()
                                .text_color(rgb(pal.text_muted))
                                .child("恢复默认")
                                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                                    reset_ent.update(cx, |this, cx| {
                                        this.state.rename_output_dir = None;
                                        cx.notify();
                                    });
                                }),
                        )
                    })
                    .into_any_element(),
            ),
            setting_toggle_row(
                state,
                pal,
                anim,
                "rename_copy",
                "复制未匹配底图",
                "未匹配的底图也一起复制到输出目录",
                state.config.rename_copy,
                false,
                entity,
                |this| {
                    this.state.config.rename_copy = !this.state.config.rename_copy;
                },
            ),
        ],
    );

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .child(export_group)
        .child(rename_group)
        .into_any_element()
}

fn render_shortcuts_section(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let ent_reset_all = entity.clone();
    let all_default = state.shortcuts.is_all_default();
    let header = div()
        .w_full()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .child(
            div()
                .text_xs()
                .text_color(rgb(pal.text_muted))
                .child("点击按键修改，Esc 取消 · 方向键翻页、Esc 关闭固定不可改"),
        )
        .child(
            div()
                .px(px(12.0))
                .py(px(6.0))
                .rounded(px(6.0))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(pal.border))
                .text_xs()
                .text_color(rgb(if all_default {
                    pal.text_subtle
                } else {
                    pal.text_main
                }))
                .when(!all_default, |el| el.cursor_pointer())
                .child("恢复默认")
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    if all_default {
                        return;
                    }
                    ent_reset_all.update(cx, |this, cx| {
                        this.state.reset_all_shortcuts();
                        cx.notify();
                    });
                }),
        );

    let rows: Vec<AnyElement> = crate::shortcuts::ShortcutAction::ALL
        .iter()
        .enumerate()
        .map(|(i, &action)| {
            let has_divider = i + 1 < crate::shortcuts::ShortcutAction::ALL.len();
            render_shortcut_row(state, pal, action, has_divider, entity.clone())
        })
        .collect();

    let card = div()
        .w_full()
        .rounded(px(12.0))
        .bg(rgb(pal.bg_card))
        .border_1()
        .border_color(rgb(pal.border))
        .flex()
        .flex_col()
        .children(rows);

    div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        .child(header)
        .when_some(state.shortcut_feedback.as_ref(), |el, (is_error, msg)| {
            el.child(render_shortcut_feedback(pal, *is_error, msg))
        })
        .child(card)
        .into_any_element()
}

fn render_shortcut_feedback(pal: &ThemePalette, is_error: bool, msg: &str) -> AnyElement {
    let (bg, fg) = if is_error {
        (pal.heat_low_bg, pal.heat_low_text)
    } else {
        (pal.heat_mid_bg, pal.heat_mid_text)
    };
    div()
        .w_full()
        .px(px(12.0))
        .py(px(8.0))
        .rounded(px(8.0))
        .bg(rgb(bg))
        .text_xs()
        .text_color(rgb(fg))
        .child(msg.to_string())
        .into_any_element()
}

fn render_shortcut_row(
    state: &AppState,
    pal: &ThemePalette,
    action: crate::shortcuts::ShortcutAction,
    has_divider: bool,
    entity: Entity<MangaRemakeApp>,
) -> AnyElement {
    let is_recording = state.recording_shortcut == Some(action);
    let is_default = state.shortcuts.is_default(action);
    let binding = state.shortcuts.get(action);
    let is_unbound = !is_recording && binding.is_none();
    let combo_label = if is_recording {
        "按键… (Esc 取消)".to_string()
    } else {
        binding
            .map(|c| c.display_label())
            .unwrap_or_else(|| "未绑定".to_string())
    };
    let hover_border = pal.checkbox_border_hover;
    let ent_bind = entity.clone();
    let ent_reset = entity;

    div()
        .w_full()
        .px(px(16.0))
        .py(px(12.0))
        .when(has_divider, |el| {
            el.border_b_1().border_color(rgb(pal.border_row))
        })
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_sm()
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(rgb(pal.text_main))
                        .child(action.label_zh()),
                )
                .when_some(action.desc_zh(), |el, desc| {
                    el.child(
                        div()
                            .text_xs()
                            .text_color(rgb(pal.text_muted))
                            .child(desc),
                    )
                }),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .child(
                    div()
                        .min_w(px(108.0))
                        .px(px(12.0))
                        .py(px(5.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .bg(rgb(if is_recording {
                            pal.bg_hover
                        } else {
                            pal.bg_panel
                        }))
                        .border_1()
                        .border_color(rgb(if is_recording {
                            pal.accent
                        } else {
                            pal.checkbox_border
                        }))
                        .when(!is_recording, |el| {
                            el.hover(move |s| s.border_color(rgb(hover_border)))
                        })
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xs()
                        .font_family(crate::ui::theme::MONO_FONT)
                        .text_color(rgb(if is_recording {
                            pal.accent_text_fg
                        } else if is_unbound {
                            pal.text_subtle
                        } else {
                            pal.text_main
                        }))
                        .child(combo_label)
                        .on_mouse_down(MouseButton::Left, move |_, window, cx| {
                            ent_bind.update(cx, |this, cx| {
                                if this.state.recording_shortcut == Some(action) {
                                    this.state.recording_shortcut = None;
                                } else {
                                    this.state.recording_shortcut = Some(action);
                                    this.state.shortcut_feedback = None;
                                    this.settings_needs_focus = true;
                                    window.focus(&this.settings_focus);
                                }
                                cx.notify();
                            });
                        }),
                )
                .child(
                    div()
                        .px(px(10.0))
                        .py(px(5.0))
                        .rounded(px(6.0))
                        .text_xs()
                        .text_color(rgb(if is_default {
                            pal.text_subtle
                        } else {
                            pal.text_muted
                        }))
                        .when(!is_default, |el| el.cursor_pointer())
                        .child("重置")
                        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                            if is_default {
                                return;
                            }
                            ent_reset.update(cx, |this, cx| {
                                this.state.reset_shortcut(action);
                                cx.notify();
                            });
                        }),
                ),
        )
        .into_any_element()
}

/// Grouped settings container: small section heading + single rounded card with dividers.
fn setting_group(pal: &ThemePalette, title: &'static str, rows: Vec<AnyElement>) -> AnyElement {
    div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .child(
            div()
                .px(px(2.0))
                .text_xs()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(pal.text_muted))
                .child(title),
        )
        .child(
            div()
                .w_full()
                .rounded(px(12.0))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(pal.border))
                .flex()
                .flex_col()
                .children(rows),
        )
        .into_any_element()
}

#[allow(clippy::too_many_arguments)]
fn setting_row(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    row_id: &'static str,
    title: &str,
    description: &str,
    has_divider: bool,
    entity: Entity<MangaRemakeApp>,
    control: AnyElement,
) -> AnyElement {
    let tooltip_visual = if state.open_settings_dropdown.is_none() {
        anim.tooltip_visual(row_id)
    } else {
        None
    };
    let desc_text = description.to_string();

    let mut row = div()
        .relative()
        .w_full()
        .px(px(18.0))
        .py(px(12.0))
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_row()
                .items_center()
                .child(
                    div()
                        .id(row_id)
                        .flex_shrink_0()
                        .text_sm()
                        .text_color(rgb(pal.text_main))
                        .on_hover(move |hovered, _, cx| {
                            entity.update(cx, |this, cx| {
                                if *hovered {
                                    if this.state.hovered_setting_id != Some(row_id) {
                                        this.state.hovered_setting_id = Some(row_id);
                                        this.anim.start_tooltip_hover(row_id);
                                        this.kick_anim(cx);
                                    }
                                } else if this.state.hovered_setting_id == Some(row_id) {
                                    this.state.hovered_setting_id = None;
                                    this.anim.stop_tooltip_hover(row_id);
                                    cx.notify();
                                }
                            });
                        })
                        .child(title.to_string()),
                ),
        )
        .child(div().flex_shrink_0().child(control))
        .when_some(tooltip_visual, move |el, opacity| {
            let tooltip = div()
                .absolute()
                .left(px(18.0))
                .top(px(-30.0))
                .max_w(px(440.0))
                .px(px(10.0))
                .py(px(6.0))
                .rounded(px(6.0))
                .bg(rgb(0x18181b))
                .border_1()
                .border_color(rgb(0x3f3f46))
                .shadow_md()
                .opacity(opacity)
                .text_xs()
                .text_color(rgb(0xf4f4f5))
                .child(desc_text);
            el.child(gpui::deferred(tooltip).with_priority(2))
        });
    if has_divider {
        row = row.border_b_1().border_color(rgb(pal.border));
    }
    row.into_any_element()
}

#[allow(clippy::too_many_arguments)]
fn setting_toggle_row(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    row_id: &'static str,
    title: &str,
    description: &str,
    on: bool,
    has_divider: bool,
    entity: Entity<MangaRemakeApp>,
    toggle: impl Fn(&mut MangaRemakeApp) + 'static,
) -> AnyElement {
    let ent_toggle = entity.clone();
    let switch = div()
        .w(px(40.0))
        .h(px(22.0))
        .rounded(px(11.0))
        .p(px(2.0))
        .cursor_pointer()
        .bg(rgb(if on { pal.accent } else { pal.bg_hover }))
        .flex()
        .items_center()
        .justify_end()
        .when(!on, |el| el.justify_start())
        .child(
            div()
                .w(px(18.0))
                .h(px(18.0))
                .rounded_full()
                .bg(rgb(0xffffff)),
        )
        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
            ent_toggle.update(cx, |this, cx| {
                toggle(this);
                this.save_config();
                cx.notify();
            });
        })
        .into_any_element();

    setting_row(
        state,
        pal,
        anim,
        row_id,
        title,
        description,
        has_divider,
        entity,
        switch,
    )
}

type SelectOption = (&'static str, bool, Box<dyn Fn(&mut MangaRemakeApp)>);

#[allow(clippy::too_many_arguments)]
fn setting_select_row(
    state: &AppState,
    pal: &ThemePalette,
    anim: &UiAnimations,
    dropdown_id: &'static str,
    title: &str,
    description: &str,
    value_label: &str,
    has_divider: bool,
    entity: Entity<MangaRemakeApp>,
    options: Vec<SelectOption>,
) -> AnyElement {
    let is_open = state.open_settings_dropdown == Some(dropdown_id);
    let open_t = if is_open {
        anim.dropdown_progress(dropdown_id)
    } else {
        0.0
    };
    let eased = ease_out_cubic(open_t);
    let eased_opacity = eased.clamp(0.0, 1.0);
    let slide_y = -8.0 * (1.0 - eased);
    let full_menu_h = (options.len() as f32) * 32.0 + 10.0;
    let menu_max_h = (full_menu_h * eased.max(0.2)).max(12.0);

    let ent_toggle = entity.clone();
    let ent_menu = entity.clone();
    let dropdown = div()
        .relative()
        .w(px(DROPDOWN_WIDTH))
        .child(
            div()
                .w_full()
                .px(px(12.0))
                .py(px(6.0))
                .rounded(px(6.0))
                .cursor_pointer()
                .bg(rgb(pal.bg_panel))
                .border_1()
                .border_color(rgb(if is_open { pal.accent } else { pal.border }))
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(10.0))
                .child(
                    div()
                        .text_xs()
                        .whitespace_nowrap()
                        .text_color(rgb(pal.text_main))
                        .child(value_label.to_string()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(pal.text_subtle))
                        .child(if is_open { "▴" } else { "▾" }),
                )
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    ent_toggle.update(cx, |this, cx| {
                        let next = if is_open { None } else { Some(dropdown_id) };
                        this.state.open_settings_dropdown = next;
                        this.anim.notify_dropdown_state(next);
                        this.kick_anim(cx);
                        cx.notify();
                    });
                }),
        )
        .when(is_open, |el| {
            let pal = pal.clone();
            let menu = div()
                .absolute()
                .top(px(34.0 + slide_y))
                .left_0()
                .w(px(DROPDOWN_WIDTH))
                .max_h(px(menu_max_h))
                .overflow_hidden()
                .py(px(4.0))
                .rounded(px(8.0))
                .bg(rgb(pal.bg_card))
                .border_1()
                .border_color(rgb(pal.border))
                .shadow_md()
                .opacity(eased_opacity)
                .occlude()
                .flex()
                .flex_col()
                .children(options.into_iter().map(move |(opt_label, selected, on_select)| {
                    let ent_opt = ent_menu.clone();
                    let bg_hover = pal.bg_hover;
                    let bg_card = pal.bg_card;
                    let text_main = pal.text_main;
                    let accent_text_fg = pal.accent_text_fg;
                    div()
                        .px(px(12.0))
                        .py(px(7.0))
                        .cursor_pointer()
                        .bg(rgb(if selected { bg_hover } else { bg_card }))
                        .hover(move |s| s.bg(rgb(bg_hover)))
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_xs()
                                .whitespace_nowrap()
                                .font_weight(if selected {
                                    gpui::FontWeight::SEMIBOLD
                                } else {
                                    gpui::FontWeight::NORMAL
                                })
                                .text_color(rgb(if selected { accent_text_fg } else { text_main }))
                                .child(opt_label),
                        )
                        .child(
                            div()
                                .w(px(12.0))
                                .text_xs()
                                .text_color(rgb(accent_text_fg))
                                .child(if selected { "✓" } else { "" }),
                        )
                        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                            ent_opt.update(cx, |this, cx| {
                                on_select(this);
                                this.state.open_settings_dropdown = None;
                                this.anim.notify_dropdown_state(None);
                                this.save_config();
                                cx.notify();
                            });
                        })
                }));
            el.child(gpui::deferred(menu).with_priority(1))
        })
        .into_any_element();

    setting_row(
        state,
        pal,
        anim,
        dropdown_id,
        title,
        description,
        has_divider,
        entity,
        dropdown,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_scene_presets_apply_and_match_exclusively() {
        let mut cfg = RemakeConfig::default();
        assert!(ALIGN_SCENE_PRESETS[0].matches(&cfg));
        assert!(!ALIGN_SCENE_PRESETS[1].matches(&cfg));
        assert!(!ALIGN_SCENE_PRESETS[2].matches(&cfg));

        for (i, preset) in ALIGN_SCENE_PRESETS.iter().enumerate() {
            preset.apply(&mut cfg);
            for (j, other) in ALIGN_SCENE_PRESETS.iter().enumerate() {
                assert_eq!(other.matches(&cfg), i == j);
            }
        }

        ALIGN_SCENE_PRESETS[2].apply(&mut cfg);
        assert!(cfg.roma_refine);
        assert_eq!(cfg.roma_warp_mode, RomaWarpMode::SmoothNonRigid);
        assert_eq!(cfg.roma_nonrigid_strength, NonRigidStrength::Balanced);
        assert_eq!(cfg.align_resample_filter, AlignResampleFilter::Cubic);
        assert_eq!(cfg.top_tone_match, TopToneMatchMode::Strong);
        assert_eq!(cfg.top_sharpen, TopSharpenLevel::Medium);
        assert_eq!(cfg.mask_expand, MaskExpandLevel::Wide);

        let cfg = RemakeConfig {
            mask_coverage: MaskCoverageMode::PlainBubble,
            ..Default::default()
        };
        assert!(ALIGN_SCENE_PRESETS[0].matches(&cfg));
        assert_eq!(
            enum_label(MaskCoverageMode::TextOnly, &MASK_COVERAGE_OPTIONS),
            "仅覆盖文字"
        );
        assert_eq!(
            enum_label(MaskCoverageMode::PlainBubble, &MASK_COVERAGE_OPTIONS),
            "纯白气泡整框"
        );
    }
}
