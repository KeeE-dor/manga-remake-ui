use serde::{Deserialize, Serialize};

const MODIFIER_KEYS: &[&str] = &[
    "control",
    "ctrl",
    "shift",
    "alt",
    "option",
    "meta",
    "super",
    "platform",
    "cmd",
    "command",
    "win",
    "windows",
    "capslock",
    "numlock",
    "scrolllock",
];

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KeyCombo {
    pub key: String,
    #[serde(default)]
    pub ctrl: bool,
    #[serde(default)]
    pub alt: bool,
    #[serde(default)]
    pub shift: bool,
}

impl KeyCombo {
    pub fn new(key: &str, ctrl: bool, alt: bool, shift: bool) -> Self {
        Self {
            key: normalize_key_name(key),
            ctrl,
            alt,
            shift,
        }
    }

    pub fn from_keystroke(ks: &gpui::Keystroke) -> Option<Self> {
        let key = normalize_key_name(ks.key.as_str());
        if key.is_empty() || MODIFIER_KEYS.contains(&key.as_str()) {
            return None;
        }
        Some(Self {
            key,
            ctrl: ks.modifiers.control || ks.modifiers.platform,
            alt: ks.modifiers.alt,
            shift: ks.modifiers.shift,
        })
    }

    pub fn is_plain_escape(&self) -> bool {
        self.key == "escape" && !self.ctrl && !self.alt && !self.shift
    }

    pub fn display_label(&self) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(4);
        if self.ctrl {
            parts.push(if cfg!(target_os = "macos") {
                "Cmd".to_string()
            } else {
                "Ctrl".to_string()
            });
        }
        if self.alt {
            parts.push("Alt".to_string());
        }
        if self.shift {
            parts.push("Shift".to_string());
        }
        parts.push(format_key_name(&self.key));
        parts.join("+")
    }
}

fn normalize_key_name(raw: &str) -> String {
    if raw == " " {
        return "space".to_string();
    }
    raw.trim().to_ascii_lowercase()
}

fn is_function_key(key: &str) -> bool {
    let Some(rest) = key.strip_prefix('f') else {
        return false;
    };
    matches!(rest.parse::<u8>(), Ok(1..=12))
}

fn format_key_name(key: &str) -> String {
    match key {
        "space" => "空格".to_string(),
        "left" => "←".to_string(),
        "right" => "→".to_string(),
        "up" => "↑".to_string(),
        "down" => "↓".to_string(),
        "escape" => "Esc".to_string(),
        "enter" => "Enter".to_string(),
        "tab" => "Tab".to_string(),
        "backspace" => "Backspace".to_string(),
        "delete" => "Delete".to_string(),
        k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphabetic() => k.to_ascii_uppercase(),
        k if is_function_key(k) => k.to_ascii_uppercase(),
        k => k.to_string(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShortcutAction {
    CycleStageLayer,
    PrevPage,
    NextPage,
    BrushSmaller,
    BrushLarger,
    SavePage,
    Undo,
    ToggleMaskOverlay,
    ResetView,
    CloseEditor,
}

impl ShortcutAction {
    pub const ALL: [ShortcutAction; 10] = [
        Self::CycleStageLayer,
        Self::PrevPage,
        Self::NextPage,
        Self::BrushSmaller,
        Self::BrushLarger,
        Self::SavePage,
        Self::Undo,
        Self::ToggleMaskOverlay,
        Self::ResetView,
        Self::CloseEditor,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::CycleStageLayer => "cycle_stage_layer",
            Self::PrevPage => "prev_page",
            Self::NextPage => "next_page",
            Self::BrushSmaller => "brush_smaller",
            Self::BrushLarger => "brush_larger",
            Self::SavePage => "save_page",
            Self::Undo => "undo",
            Self::ToggleMaskOverlay => "toggle_mask_overlay",
            Self::ResetView => "reset_view",
            Self::CloseEditor => "close_editor",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::CycleStageLayer => "三图互切",
            Self::PrevPage => "上一页",
            Self::NextPage => "下一页",
            Self::BrushSmaller => "缩小笔刷",
            Self::BrushLarger => "放大笔刷",
            Self::SavePage => "保存当前页",
            Self::Undo => "撤销涂抹",
            Self::ToggleMaskOverlay => "切换蒙版叠加",
            Self::ResetView => "重置画布视图",
            Self::CloseEditor => "关闭编辑页",
        }
    }

    pub fn desc_zh(self) -> &'static str {
        match self {
            Self::CycleStageLayer => "在成图、顶图、底图之间循环切换",
            Self::PrevPage => "切换到队列中的上一张页面",
            Self::NextPage => "切换到队列中的下一张页面",
            Self::BrushSmaller => "减小当前涂抹笔刷半径",
            Self::BrushLarger => "增大当前涂抹笔刷半径",
            Self::SavePage => "异步保存当前页面的编辑结果",
            Self::Undo => "撤销最近一次笔刷操作",
            Self::ToggleMaskOverlay => "显示或隐藏成图上的蒙版叠加层",
            Self::ResetView => "恢复画布缩放与居中位置",
            Self::CloseEditor => "退出当前编辑视图返回列表",
        }
    }

    pub fn default_combo(self) -> KeyCombo {
        match self {
            Self::CycleStageLayer => KeyCombo::new("space", false, false, false),
            Self::PrevPage => KeyCombo::new("left", false, false, false),
            Self::NextPage => KeyCombo::new("right", false, false, false),
            Self::BrushSmaller => KeyCombo::new("[", false, false, false),
            Self::BrushLarger => KeyCombo::new("]", false, false, false),
            Self::SavePage => KeyCombo::new("s", true, false, false),
            Self::Undo => KeyCombo::new("z", true, false, false),
            Self::ToggleMaskOverlay => KeyCombo::new("\\", false, false, false),
            Self::ResetView => KeyCombo::new("0", false, false, false),
            Self::CloseEditor => KeyCombo::new("escape", false, false, false),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ShortcutBindings {
    pub cycle_stage_layer: Option<KeyCombo>,
    pub prev_page: Option<KeyCombo>,
    pub next_page: Option<KeyCombo>,
    pub brush_smaller: Option<KeyCombo>,
    pub brush_larger: Option<KeyCombo>,
    pub save_page: Option<KeyCombo>,
    pub undo: Option<KeyCombo>,
    pub toggle_mask_overlay: Option<KeyCombo>,
    pub reset_view: Option<KeyCombo>,
    pub close_editor: Option<KeyCombo>,
}

impl Default for ShortcutBindings {
    fn default() -> Self {
        Self {
            cycle_stage_layer: Some(ShortcutAction::CycleStageLayer.default_combo()),
            prev_page: Some(ShortcutAction::PrevPage.default_combo()),
            next_page: Some(ShortcutAction::NextPage.default_combo()),
            brush_smaller: Some(ShortcutAction::BrushSmaller.default_combo()),
            brush_larger: Some(ShortcutAction::BrushLarger.default_combo()),
            save_page: Some(ShortcutAction::SavePage.default_combo()),
            undo: Some(ShortcutAction::Undo.default_combo()),
            toggle_mask_overlay: Some(ShortcutAction::ToggleMaskOverlay.default_combo()),
            reset_view: Some(ShortcutAction::ResetView.default_combo()),
            close_editor: Some(ShortcutAction::CloseEditor.default_combo()),
        }
    }
}

impl ShortcutBindings {
    pub fn get(&self, action: ShortcutAction) -> Option<&KeyCombo> {
        match action {
            ShortcutAction::CycleStageLayer => self.cycle_stage_layer.as_ref(),
            ShortcutAction::PrevPage => self.prev_page.as_ref(),
            ShortcutAction::NextPage => self.next_page.as_ref(),
            ShortcutAction::BrushSmaller => self.brush_smaller.as_ref(),
            ShortcutAction::BrushLarger => self.brush_larger.as_ref(),
            ShortcutAction::SavePage => self.save_page.as_ref(),
            ShortcutAction::Undo => self.undo.as_ref(),
            ShortcutAction::ToggleMaskOverlay => self.toggle_mask_overlay.as_ref(),
            ShortcutAction::ResetView => self.reset_view.as_ref(),
            ShortcutAction::CloseEditor => self.close_editor.as_ref(),
        }
    }

    fn slot_mut(&mut self, action: ShortcutAction) -> &mut Option<KeyCombo> {
        match action {
            ShortcutAction::CycleStageLayer => &mut self.cycle_stage_layer,
            ShortcutAction::PrevPage => &mut self.prev_page,
            ShortcutAction::NextPage => &mut self.next_page,
            ShortcutAction::BrushSmaller => &mut self.brush_smaller,
            ShortcutAction::BrushLarger => &mut self.brush_larger,
            ShortcutAction::SavePage => &mut self.save_page,
            ShortcutAction::Undo => &mut self.undo,
            ShortcutAction::ToggleMaskOverlay => &mut self.toggle_mask_overlay,
            ShortcutAction::ResetView => &mut self.reset_view,
            ShortcutAction::CloseEditor => &mut self.close_editor,
        }
    }

    pub fn set(
        &mut self,
        action: ShortcutAction,
        combo: Option<KeyCombo>,
    ) -> Result<(), ShortcutAction> {
        if let Some(ref c) = combo {
            if let Some(conflict) = self.action_for_combo(c).filter(|&other| other != action) {
                return Err(conflict);
            }
        }
        *self.slot_mut(action) = combo;
        Ok(())
    }

    pub fn reset_action(&mut self, action: ShortcutAction) -> Option<ShortcutAction> {
        let default = action.default_combo();
        let conflict = self
            .action_for_combo(&default)
            .filter(|&other| other != action);
        if let Some(other) = conflict {
            *self.slot_mut(other) = None;
        }
        *self.slot_mut(action) = Some(default);
        conflict
    }

    pub fn reset_all(&mut self) {
        *self = Self::default();
    }

    pub fn action_for_combo(&self, combo: &KeyCombo) -> Option<ShortcutAction> {
        ShortcutAction::ALL
            .into_iter()
            .find(|&action| self.get(action) == Some(combo))
    }

    pub fn is_default(&self, action: ShortcutAction) -> bool {
        self.get(action) == Some(&action.default_combo())
    }

    pub fn is_all_default(&self) -> bool {
        ShortcutAction::ALL
            .into_iter()
            .all(|action| self.is_default(action))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ks(key: &str, ctrl: bool, alt: bool, shift: bool) -> gpui::Keystroke {
        gpui::Keystroke {
            modifiers: gpui::Modifiers {
                control: ctrl,
                alt,
                shift,
                platform: false,
                function: false,
            },
            key: key.to_string(),
            key_char: None,
        }
    }

    #[test]
    fn test_defaults_and_display_labels() {
        let bindings = ShortcutBindings::default();
        assert!(bindings.is_all_default());
        let space = bindings.get(ShortcutAction::CycleStageLayer).unwrap();
        assert_eq!(space.key, "space");
        assert_eq!(space.display_label(), "空格");

        let save = bindings.get(ShortcutAction::SavePage).unwrap();
        let expected_mod = if cfg!(target_os = "macos") {
            "Cmd+S"
        } else {
            "Ctrl+S"
        };
        assert_eq!(save.display_label(), expected_mod);
        assert_eq!(
            bindings.get(ShortcutAction::PrevPage).unwrap().display_label(),
            "←"
        );
        assert_eq!(
            bindings
                .get(ShortcutAction::CloseEditor)
                .unwrap()
                .display_label(),
            "Esc"
        );
    }

    #[test]
    fn test_from_keystroke_filters_modifiers_and_normalizes() {
        assert!(KeyCombo::from_keystroke(&ks("control", true, false, false)).is_none());
        assert!(KeyCombo::from_keystroke(&ks("shift", false, false, true)).is_none());
        assert!(KeyCombo::from_keystroke(&ks("Alt", false, true, false)).is_none());
        assert!(KeyCombo::from_keystroke(&ks("  ", false, false, false)).is_none());

        let space = KeyCombo::from_keystroke(&ks(" ", false, false, false)).unwrap();
        assert_eq!(space.key, "space");

        let upper = KeyCombo::from_keystroke(&ks("V", true, false, true)).unwrap();
        assert_eq!(upper.key, "v");
        assert!(upper.ctrl);
        assert!(upper.shift);
    }

    #[test]
    fn test_conflict_detection_and_resets() {
        let mut bindings = ShortcutBindings::default();
        let left = ShortcutAction::PrevPage.default_combo();
        let err = bindings.set(ShortcutAction::CycleStageLayer, Some(left.clone()));
        assert_eq!(err, Err(ShortcutAction::PrevPage));
        assert!(bindings.is_default(ShortcutAction::CycleStageLayer));

        let v = KeyCombo::new("v", false, false, false);
        assert!(bindings.set(ShortcutAction::CycleStageLayer, Some(v)).is_ok());
        assert!(!bindings.is_default(ShortcutAction::CycleStageLayer));

        // Occupy Space on Undo, then reset CycleStageLayer -> Undo gets unbound.
        let space = ShortcutAction::CycleStageLayer.default_combo();
        assert!(bindings.set(ShortcutAction::Undo, Some(space)).is_ok());
        let unbound = bindings.reset_action(ShortcutAction::CycleStageLayer);
        assert_eq!(unbound, Some(ShortcutAction::Undo));
        assert!(bindings.is_default(ShortcutAction::CycleStageLayer));
        assert!(bindings.get(ShortcutAction::Undo).is_none());

        bindings.reset_all();
        assert!(bindings.is_all_default());
    }

    #[test]
    fn test_partial_json_fills_defaults() {
        let raw = r#"{"cycle_stage_layer":{"key":"v"}}"#;
        let parsed: ShortcutBindings = serde_json::from_str(raw).unwrap();
        assert_eq!(
            parsed.get(ShortcutAction::CycleStageLayer),
            Some(&KeyCombo::new("v", false, false, false))
        );
        assert!(parsed.is_default(ShortcutAction::SavePage));
        assert!(parsed.is_default(ShortcutAction::CloseEditor));
    }
}
