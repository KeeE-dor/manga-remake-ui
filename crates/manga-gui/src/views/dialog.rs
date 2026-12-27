use crate::app::MangaRemakeApp;
use crate::state::{AppState, PendingUnsavedAction, UnsavedPrompt};
use crate::ui::theme::ThemePalette;
use gpui::{div, prelude::*, px, rgb, rgba, AnyElement, Entity, MouseButton};

fn prompt_heading(action: &PendingUnsavedAction) -> &'static str {
    match action {
        PendingUnsavedAction::Quit => "退出程序",
        PendingUnsavedAction::ChangeFolder { .. } => "切换目录",
        PendingUnsavedAction::NavigateEditor { .. } => "切换页面",
        PendingUnsavedAction::RemakeCurrentPage => "重嵌当前页",
    }
}

fn prompt_body(state: &AppState, prompt: &UnsavedPrompt) -> String {
    let dirty = state.has_unsaved_editor_edits();
    let failed = state.has_failed_save_snapshots();
    match &prompt.action {
        PendingUnsavedAction::Quit => {
            if dirty && failed {
                "当前页有未保存的修改，且存在保存失败的页面。无法全部保存后退出，可仅保存当前页，或放弃修改并退出。".to_string()
            } else if dirty {
                "当前页有未保存的修改，退出前是否保存？".to_string()
            } else {
                "存在保存失败且尚未处理的页面，无法保存退出；只能选择放弃修改并退出，或取消后先处理失败页面。".to_string()
            }
        }
        PendingUnsavedAction::ChangeFolder { folder, .. } => {
            let name = folder
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| folder.display().to_string());
            format!("当前页有未保存的修改。切换到「{name}」将关闭当前编辑器，是否先保存？")
        }
        PendingUnsavedAction::NavigateEditor { .. } => {
            "当前页有未保存的修改，是否先保存再切换页面？".to_string()
        }
        PendingUnsavedAction::RemakeCurrentPage => {
            "当前页有未保存的修改，重嵌会用新结果覆盖当前内容。".to_string()
        }
    }
}

fn dialog_btn(
    pal: &ThemePalette,
    label: &'static str,
    primary: bool,
    entity: Entity<MangaRemakeApp>,
    on_click: fn(&mut AppState),
) -> gpui::Div {
    let (bg, fg, border) = if primary {
        (rgb(pal.accent), rgb(pal.accent_text), rgb(pal.accent))
    } else {
        (rgb(pal.bg_card), rgb(pal.text_main), rgb(pal.border))
    };
    div()
        .px(px(12.0))
        .py(px(6.0))
        .rounded(px(6.0))
        .cursor_pointer()
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_xs()
        .font_weight(if primary {
            gpui::FontWeight::SEMIBOLD
        } else {
            gpui::FontWeight::NORMAL
        })
        .text_color(fg)
        .child(label)
        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
            entity.update(cx, |this, cx| {
                on_click(&mut this.state);
                cx.notify();
            });
        })
}

pub fn render_unsaved_prompt(
    state: &AppState,
    pal: &ThemePalette,
    entity: Entity<MangaRemakeApp>,
) -> Option<AnyElement> {
    let prompt = state.unsaved_prompt.as_ref()?;
    let action = &prompt.action;
    let is_remake = matches!(action, PendingUnsavedAction::RemakeCurrentPage);
    let failed = state.has_failed_save_snapshots();
    let can_save = state.has_unsaved_editor_edits() && !is_remake;
    let save_label = match action {
        PendingUnsavedAction::Quit if failed => "仅保存当前页",
        PendingUnsavedAction::Quit => "保存并退出",
        _ => "保存并切换",
    };
    let discard_label = match action {
        PendingUnsavedAction::Quit => "放弃修改并退出",
        PendingUnsavedAction::ChangeFolder { .. } | PendingUnsavedAction::NavigateEditor { .. } => {
            "放弃修改并切换"
        }
        PendingUnsavedAction::RemakeCurrentPage => "放弃修改并重嵌",
    };

    let mut card = div()
        .w(px(440.0))
        .p(px(18.0))
        .rounded(px(10.0))
        .bg(rgb(pal.bg_panel))
        .border_1()
        .border_color(rgb(pal.border))
        .shadow_md()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .child(
            div()
                .text_sm()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(pal.text_main))
                .child(prompt_heading(action)),
        )
        .child(
            div()
                .text_xs()
                .whitespace_normal()
                .text_color(rgb(pal.text_muted))
                .child(prompt_body(state, prompt)),
        );
    if let Some(err) = prompt.error.as_ref() {
        card = card.child(
            div()
                .text_xs()
                .whitespace_normal()
                .text_color(rgb(pal.heat_low_text))
                .child(err.clone()),
        );
    }
    let mut buttons = div().flex().flex_row().justify_end().gap(px(8.0));
    if can_save {
        buttons = buttons.child(dialog_btn(
            pal,
            save_label,
            true,
            entity.clone(),
            AppState::resolve_unsaved_prompt_save,
        ));
    }
    buttons = buttons
        .child(dialog_btn(
            pal,
            discard_label,
            is_remake && !can_save,
            entity.clone(),
            AppState::resolve_unsaved_prompt_discard,
        ))
        .child(dialog_btn(
            pal,
            "取消",
            false,
            entity,
            AppState::cancel_unsaved_prompt,
        ));
    card = card.child(buttons);

    Some(
        div()
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .bg(rgba(0x00000099))
            .occlude()
            .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
                cx.stop_propagation();
            })
            .child(card)
            .into_any_element(),
    )
}
