"""Deterministic clock and interaction regression tests for U6 Rust-parity UI animations."""
from __future__ import annotations

import os
from unittest.mock import Mock

import pytest
from PyQt6.QtCore import QEvent, QPoint, QRect, Qt
from PyQt6.QtGui import QEnterEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from manga_remake.ui.anim import (
    DROPDOWN_OPEN_DURATION,
    SPRING_DAMPING,
    SPRING_STIFFNESS,
    TOOLTIP_DELAY,
    TOOLTIP_FADE_DURATION,
    AnimationDriver,
    Spring1D,
    UiAnimations,
    clamp_popup_rect,
    ease_out_cubic,
)
from manga_remake.ui.model import Preferences
from manga_remake.ui.window import Window
from tools.reference.perf_ui import make_pair


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def anim_window(tmp_path, qt_app):
    win = Window(tmp_path / "config" / "settings.json", tmp_path)
    win.paths[2].setText(str(tmp_path))
    win.show()
    pairs = [make_pair(i) for i in range(4)]
    win.matched((pairs, [p.top for p in pairs]))
    QApplication.processEvents()
    yield win
    win.close()
    for pool in (win.tasks.pool, win.model.pool, win.files.pool, win.saves.pool):
        pool.shutdown(wait=True)
    win.deleteLater()
    qt_app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qt_app.processEvents()


def _install_fake_clock(win: Window, clock: FakeClock) -> None:
    win.anim_driver.anim._clock = clock
    win.anim_driver._frame_timer.stop()
    win.anim_driver._tooltip_timer.stop()


def _send_enter(widget) -> None:
    pt = widget.rect().center().toPointF()
    g = widget.mapToGlobal(widget.rect().center()).toPointF()
    QApplication.sendEvent(widget, QEnterEvent(pt, pt, g))


def _send_leave(widget) -> None:
    QApplication.sendEvent(widget, QEvent(QEvent.Type.Leave))


def test_spring_and_ease_out_cubic_match_rust_anim():
    assert ease_out_cubic(-0.5) == 0.0
    assert ease_out_cubic(0.0) == 0.0
    assert ease_out_cubic(0.5) == pytest.approx(0.875)
    assert ease_out_cubic(1.0) == 1.0
    assert ease_out_cubic(1.5) == 1.0

    sp = Spring1D.bouncy_tab(0.0)
    assert sp.stiffness == SPRING_STIFFNESS == 900.0
    assert sp.damping == SPRING_DAMPING == 57.0
    assert sp.is_settled()

    sp.set_target(1.0)
    assert not sp.is_settled()
    # Reference 4-substep Rust integrator
    ref_pos, ref_vel = 0.0, 0.0
    dt = 1.0 / 60.0
    frames = 0
    while sp.step(dt):
        sub_dt = dt / 4.0
        for _ in range(4):
            accel = 900.0 * (1.0 - ref_pos) - 57.0 * ref_vel
            ref_vel += accel * sub_dt
            ref_pos += ref_vel * sub_dt
        assert sp.pos == pytest.approx(ref_pos, rel=1e-6, abs=1e-6)
        assert sp.vel == pytest.approx(ref_vel, rel=1e-6, abs=1e-6)
        frames += 1
        assert frames < 60
    assert sp.pos == 1.0 and sp.vel == 0.0 and sp.is_settled()
    # Near-critically damped (~190 ms -> ~11-22 frames at 60 Hz)
    assert 8 <= frames <= 28


def test_scheduler_stops_after_idle_30s_and_on_hide_or_close(qt_app):
    clock = FakeClock(10.0)
    drv = AnimationDriver(clock=clock)
    try:
        drv.set_sidebar_target(2)
        assert drv.frame_timer_active and not drv.tooltip_timer_active
        for _ in range(40):
            if not drv.frame_timer_active:
                break
            clock.advance(1.0 / 60.0)
            drv._on_frame_tick()
        assert not drv.frame_timer_active
        assert drv.anim.sidebar_tab.pos == 2.0

        ticks_before = drv.frame_ticks
        fires_before = drv.tooltip_timer_fires
        # Simulate 30 seconds of idle time + real event loop dwell
        for _ in range(30):
            clock.advance(1.0)
            assert not drv.anim.needs_frame()
        QTest.qWait(50)
        assert drv.frame_ticks == ticks_before
        assert drv.tooltip_timer_fires == fires_before

        # Silent tooltip wait uses ONLY one-shot tooltip timer, NOT frame timer
        drv.start_tooltip("row_a")
        assert drv.tooltip_timer_active and not drv.frame_timer_active

        # Pause (hide) stops all timers immediately
        drv.set_settings_target(3)
        assert drv.frame_timer_active
        drv.pause()
        assert not drv.frame_timer_active and not drv.tooltip_timer_active
        ticks_paused = drv.frame_ticks
        QTest.qWait(50)
        assert drv.frame_ticks == ticks_paused

        # Close permanently halts timers even if kicked afterwards
        drv.resume()
        drv.close()
        drv.set_sidebar_target(0)
        drv.start_tooltip("row_b")
        assert not drv.frame_timer_active and not drv.tooltip_timer_active
    finally:
        drv.close()
        drv.deleteLater()


def test_window_hide_and_close_halt_animations(anim_window):
    win = anim_window
    win.sidebar.nav_buttons[2].click()
    assert win.anim_driver.frame_timer_active
    win.hide()
    assert not win.anim_driver.frame_timer_active
    assert not win.anim_driver.tooltip_timer_active
    ticks = win.anim_driver.frame_ticks
    QTest.qWait(50)
    assert win.anim_driver.frame_ticks == ticks
    win.show()
    assert win.isVisible()


def test_rail_icon_gestures(anim_window):
    rail = anim_window.sidebar
    for item in (*rail.nav_buttons, *rail.folder_cards):
        _send_enter(item)
        anim = item._gesture
        anim.setCurrentTime(0)
        resting = item.grab().toImage()
        anim.setCurrentTime(anim.duration() // 3)
        assert item.grab().toImage() != resting, item.glyph
        _send_leave(item)
        assert anim.phase() == 0
    anim_window.anim_driver.set_reduce_motion(True)
    for item in (*rail.nav_buttons, *rail.folder_cards):
        _send_enter(item)
        assert item._gesture.state() == item._gesture.State.Stopped
        _send_leave(item)


def test_rail_toggle_reverse_and_pipeline(anim_window):
    win = anim_window
    rail = win.sidebar
    assert [b.glyph for b in rail.nav_buttons] == ['copy', 'square-pen', 'settings']
    assert [b.glyph for b in rail.folder_cards] == ['folder-down', 'folder-up', 'folder-output']
    assert rail.width() == 144
    divider = rail._menu_divider
    assert divider.height() == 1 and divider.width() == rail.menu_btn.width()
    assert rail.menu_btn.geometry().bottom() < divider.y() < rail.nav_buttons[0].y()
    rail.menu_btn.click()
    rail._slide.setCurrentTime(110)
    assert rail.COLLAPSED < rail.width() < rail.EXPANDED
    mid = rail.width()
    rail.menu_btn.click()
    assert rail.width() == mid
    rail._slide.setCurrentTime(rail._slide.duration())
    assert rail.width() == rail.EXPANDED
    rail.menu_btn.click()
    rail._slide.setCurrentTime(0)
    assert rail.width() == rail.COLLAPSED
    rail.menu_btn.click()
    rail._slide.setCurrentTime(rail._slide.duration())
    assert rail.width() == rail.EXPANDED
    win.anim_driver.set_reduce_motion(True)
    rail.menu_btn.click()
    QApplication.processEvents()
    assert rail.width() == 48
    assert divider.width() == rail.menu_btn.width() == 38
    assert all(b.reveal == 0 and b.toolTip() for b in rail.nav_buttons + rail.folder_cards)
    picked = []
    rail.pickFolderRequested.disconnect(win.pick_folder_index)
    rail.pickFolderRequested.connect(picked.append)
    for card in rail.folder_cards:
        QTest.mouseClick(card, Qt.MouseButton.LeftButton)
    assert picked == [0, 1, 2]
    win.open_pipeline_diagnostics()
    assert rail.nav_buttons[2].isChecked() and win.pipeline_panel.isVisible()
    assert win.pipeline_panel.inspector_tabs.current_index() == 2
    win.configure(win.prefs.cfg, win.prefs.ui)
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    win.open_pipeline()
    assert win.pipeline_panel.isVisible()


def test_sidebar_and_settings_tabs_rapid_reverse_20_times(anim_window):
    win = anim_window
    clock = FakeClock(50.0)
    _install_fake_clock(win, clock)

    sidebar_seq = [2, 0, 1, 2, 0, 2, 1, 0, 2, 1, 0, 2, 1, 2, 0, 1, 2, 0, 1, 2]
    assert len(sidebar_seq) == 20
    saw_midflight = False
    for idx in sidebar_seq:
        win.sidebar.nav_buttons[idx].click()
        # Immediate page switch & checked highlight before spring settles
        assert win.stack.currentIndex() == idx
        assert win.sidebar.nav_buttons[idx].isChecked()
        clock.advance(1.0 / 60.0)
        win.anim_driver._on_frame_tick()
        if 0.05 < win.sidebar._anim_pos < 1.95:
            saw_midflight = True
    assert saw_midflight

    for _ in range(45):
        if not win.anim_driver.anim.needs_frame():
            break
        clock.advance(1.0 / 60.0)
        win.anim_driver._on_frame_tick()

    final_sb = sidebar_seq[-1]
    assert win.stack.currentIndex() == final_sb
    assert win.sidebar._anim_pos == pytest.approx(float(final_sb))
    assert [b.isChecked() for b in win.sidebar.nav_buttons] == [i == final_sb for i in range(len(win.sidebar.nav_buttons))]
    assert not win.anim_driver.frame_timer_active

    # Now rapid reverse 20 clicks on Settings SubTabBar
    settings_seq = [3, 0, 2, 1, 3, 1, 0, 3, 2, 0, 3, 2, 1, 0, 3, 2, 1, 3, 0, 1]
    assert len(settings_seq) == 20
    saw_tab_midflight = False
    for idx in settings_seq:
        win.controls.tab_bar._tabs[idx].click()
        assert win.controls.tab_bar.current_index() == idx
        assert win.controls.stack.currentIndex() == idx
        clock.advance(1.0 / 60.0)
        win.anim_driver._on_frame_tick()
        if abs(win.controls.tab_bar._anim_pos - idx) > 0.05:
            saw_tab_midflight = True
    assert saw_tab_midflight

    for _ in range(45):
        if not win.anim_driver.anim.needs_frame():
            break
        clock.advance(1.0 / 60.0)
        win.anim_driver._on_frame_tick()

    final_st = settings_seq[-1]
    assert win.controls.tab_bar.current_index() == final_st
    assert win.controls.stack.currentIndex() == final_st
    assert win.controls.tab_bar._anim_pos == pytest.approx(float(final_st))
    assert not win.anim_driver.frame_timer_active


def test_dropdown_animation_keyboard_esc_scroll_and_cross_screen(anim_window):
    win = anim_window
    clock = FakeClock(200.0)
    _install_fake_clock(win, clock)

    # Pure math parity for 160 ms ease_out_cubic
    anim = UiAnimations(clock=clock)
    anim.notify_dropdown_state("d1")
    assert anim.dropdown_progress("d1") == 0.0
    op0, sl0, hr0 = anim.dropdown_visual("d1")
    assert op0 == 0.0 and sl0 == 8.0 and hr0 == 0.2
    clock.advance(DROPDOWN_OPEN_DURATION / 2.0)
    op_mid, sl_mid, hr_mid = anim.dropdown_visual("d1")
    assert op_mid == pytest.approx(0.875)
    assert sl_mid == pytest.approx(1.0)
    assert hr_mid == pytest.approx(0.875)
    clock.advance(DROPDOWN_OPEN_DURATION / 2.0)
    assert anim.dropdown_progress("d1") == 1.0
    assert anim.dropdown_visual("d1") == (1.0, 0.0, 1.0)
    assert not anim.needs_frame()

    # Live ChoiceBox open/close, keyboard arrows, Esc, and scroll cancellation
    win.stack.setCurrentIndex(2)
    win.anim_driver.anim.sidebar_tab.snap(2.0)
    win.anim_driver.kick()
    QApplication.processEvents()
    combo = win.controls.desktop["color"]
    assert combo.currentIndex() == 0

    for _ in range(3):
        combo.showPopup()
        assert combo._popup_open
        assert win.anim_driver.anim.dropdown_id == combo._dropdown_id
        popup = combo.view().window()
        clock.advance(0.08)
        win.anim_driver._on_frame_tick()
        assert 0.5 < popup.windowOpacity() < 1.0
        clock.advance(0.10)
        win.anim_driver._on_frame_tick()
        assert popup.windowOpacity() == pytest.approx(1.0)
        assert popup.mask().isEmpty()
        combo.hidePopup()
        assert not combo._popup_open
        assert popup.mask().isEmpty()
        assert popup.windowOpacity() == pytest.approx(1.0)
        assert win.anim_driver.anim.dropdown_id is None

    # Keyboard navigation & Esc
    combo.showPopup()
    QTest.keyClick(combo.view(), Qt.Key.Key_Down)
    QTest.keyClick(combo.view(), Qt.Key.Key_Return)
    assert combo.currentIndex() == 1
    assert not combo._popup_open

    combo.showPopup()
    assert combo._popup_open
    QTest.keyClick(combo.view(), Qt.Key.Key_Escape)
    assert not combo._popup_open
    assert win.anim_driver.anim.dropdown_id is None

    # Parent scroll cancels active dropdown cleanly
    combo.showPopup()
    assert combo._popup_open
    scroll_bar = win.controls._scroll_areas[0].verticalScrollBar()
    scroll_bar.setRange(0, 200)
    scroll_bar.setValue(40)
    assert not combo._popup_open
    assert win.anim_driver.anim.dropdown_id is None

    # Remake sort_combo & Editor AnimatedMenu also support dropdown animation
    win.stack.setCurrentIndex(0)
    win.remake_view.sort_combo.showPopup()
    assert win.anim_driver.anim.dropdown_id == win.remake_view.sort_combo._dropdown_id
    win.remake_view.sort_combo.hidePopup()
    assert win.anim_driver.anim.dropdown_id is None

    menu = win._make_menu(win.ed_layer_btn)
    menu.addAction("A")
    menu.show()
    assert win.anim_driver.anim.dropdown_id == menu._dropdown_id
    clock.advance(0.20)
    win.anim_driver._on_frame_tick()
    assert menu.windowOpacity() == pytest.approx(1.0)
    assert menu.mask().isEmpty()
    menu.hide()
    assert win.anim_driver.anim.dropdown_id is None
    menu.deleteLater()

    # Cross-screen & bottom-edge flip clamping
    screen = QApplication.primaryScreen()
    avail = screen.availableGeometry()
    bottom_anchor = QRect(avail.left() + 40, avail.bottom() - 28, 160, 24)
    overflow_rect = QRect(avail.right() - 40, avail.bottom() - 4, 180, 140)
    clamped, upward = clamp_popup_rect(overflow_rect, bottom_anchor, prefer_above=False)
    assert upward
    assert avail.contains(clamped)


def test_unregistered_widget_uses_shared_tooltip(anim_window):
    from PyQt6.QtWidgets import QPushButton

    win = anim_window
    button = QPushButton(win)
    button.setToolTip("解除配对")
    button.move(200, 200)
    button.show()
    clock = FakeClock()
    _install_fake_clock(win, clock)
    win.tooltips.cancel()
    _send_enter(button)
    clock.advance(0.99)
    win.anim_driver._on_tooltip_ready()
    assert not win.tooltips.popup.isVisible()
    clock.advance(0.13)
    win.anim_driver._on_tooltip_ready()
    assert win.tooltips.popup._label.text() == button.toolTip()
    assert 0 < win.tooltips.popup.windowOpacity() < 1
    _send_leave(button)
    assert not win.tooltips.popup.isVisible()


def test_batch_tooltip_above_button_after_one_second(anim_window):
    win = anim_window
    # Leave room above the header even on the small offscreen display.
    win.move(win.screen().availableGeometry().topLeft() + QPoint(10, 100))
    QApplication.processEvents()
    button = win.remake_view.batch_btn
    clock = FakeClock(100.0)
    _install_fake_clock(win, clock)
    win.tooltips.cancel()
    _send_enter(button)
    assert win.tooltips.eventFilter(button, QEvent(QEvent.Type.ToolTip))
    clock.advance(0.999)
    win.anim_driver._on_tooltip_ready()
    assert not win.tooltips.popup.isVisible()
    clock.advance(0.001 + TOOLTIP_FADE_DURATION / 2)
    win.anim_driver._on_tooltip_ready()
    popup = win.tooltips.popup
    assert popup.isVisible() and 0 < popup.windowOpacity() < 1
    assert popup.geometry().bottom() < button.mapToGlobal(QPoint()).y()
    _send_leave(button)
    assert not popup.isVisible()


def test_scores_update_while_slider_held_and_moving(anim_window):
    model = anim_window.model
    scores = model.pair_scores
    bar = anim_window.table.verticalScrollBar()
    updates = []
    model.dataChanged.connect(lambda first, last, roles: updates.append(first.column()))
    bar.setSliderDown(True)
    try:
        scores.messages.put((scores.token, [(0, "test", None)], [0.864]))
        scores.receive()
        assert model.index(0, 2).data() == "86.4%"
        assert 2 in updates
        updates.clear()
        for i in range(7):
            bar.sliderMoved.emit(i)
            scores.messages.put((scores.token, [(0, "test", None)], [0.91]))
            scores.receive()
            QTest.qWait(20)
        assert bar.isSliderDown() and 2 in updates
        assert model.index(0, 2).data() == "91.0%"
    finally:
        bar.setSliderDown(False)


def test_drag_defers_uncached_thumbnails(anim_window, monkeypatch):
    win = anim_window
    model, view = win.model, win.table
    bar = view.verticalScrollBar()
    page = win.pairs.rows[0].raw
    idx = model.index(0, 1)
    model.cache.pop((model.epoch, page.page_id, page.content_fingerprint, model.size), None)
    load = Mock(return_value=None)
    monkeypatch.setattr(model, "thumbnail", load)
    bar.sliderMoved.emit(10)
    assert model.cell_thumbnail(page, view, idx) is None
    load.assert_not_called()
    bar.sliderReleased.emit()
    model.cell_thumbnail(page, view, idx)
    load.assert_called_once_with(page)


def test_tooltip_delay_fade_sweep_switch_and_cancellation(anim_window):
    win = anim_window
    clock = FakeClock(300.0)
    _install_fake_clock(win, clock)

    win.stack.setCurrentIndex(2)
    win.anim_driver.anim.sidebar_tab.snap(2.0)
    win.anim_driver.kick()
    QApplication.processEvents()
    rows = win.controls._cards[0]._rows
    title_a = rows[0]._title
    title_b = rows[1]._title
    assert title_a.toolTip() and title_b.toolTip()

    # Native Qt ToolTip event is consumed so duplicate native tooltip never shows
    assert win.tooltips.eventFilter(title_a, QEvent(QEvent.Type.ToolTip)) is True

    # Rapid sweep never flashes a tooltip.
    _send_enter(title_a)
    assert win.anim_driver.anim.tooltip_id == "setting_0_0"
    assert not win.tooltips.popup.isVisible()
    clock.advance(0.300)
    assert win.anim_driver.anim.tooltip_visual("setting_0_0") is None
    _send_leave(title_a)
    clock.advance(0.500)
    win.anim_driver._on_tooltip_ready()
    assert not win.tooltips.popup.isVisible()

    # Switching A -> B starts a fresh delay for B.
    _send_enter(title_a)
    clock.advance(0.300)
    _send_leave(title_a)
    _send_enter(title_b)
    assert win.anim_driver.anim.tooltip_id == "setting_0_1"
    clock.advance(0.250)  # 550 ms since A, only 250 ms since B
    assert win.anim_driver.anim.tooltip_visual("setting_0_0") is None
    assert win.anim_driver.anim.tooltip_visual("setting_0_1") is None
    assert not win.tooltips.popup.isVisible()

    # Reach the delay for B, then fade in over 240 ms.
    clock.advance(TOOLTIP_DELAY - 0.250)
    win.anim_driver._on_tooltip_ready()
    assert win.tooltips.popup.isVisible()
    assert win.tooltips.popup._label.text() == title_b.toolTip()
    pos_start = win.tooltips.popup.pos()
    assert win.tooltips.popup.windowOpacity() == pytest.approx(0.0)

    clock.advance(TOOLTIP_FADE_DURATION / 2.0)
    win.anim_driver._on_frame_tick()
    assert win.anim_driver.anim.tooltip_visual("setting_0_1") == pytest.approx(0.875)
    assert win.tooltips.popup.windowOpacity() == pytest.approx(0.875, abs=0.01)
    assert win.tooltips.popup.pos() == pos_start  # Pure fade, no slide

    clock.advance(TOOLTIP_FADE_DURATION / 2.0)
    win.anim_driver._on_frame_tick()
    assert win.tooltips.popup.windowOpacity() == pytest.approx(1.0)
    assert not win.anim_driver.frame_timer_active

    # Opening a dropdown cancels tooltip immediately
    combo = win.controls.desktop["theme"]
    combo.showPopup()
    assert not win.tooltips.popup.isVisible()
    assert win.anim_driver.anim.tooltip_id is None
    combo.hidePopup()

    # Switching settings tab or sidebar tab also cancels active tooltip
    _send_enter(title_a)
    clock.advance(TOOLTIP_DELAY + TOOLTIP_FADE_DURATION)
    win.anim_driver._on_tooltip_ready()
    assert win.tooltips.popup.isVisible()
    win.controls.tab_bar.set_current_index(1)
    assert not win.tooltips.popup.isVisible()
    assert win.anim_driver.anim.tooltip_id is None


def test_reduce_motion_themes_zoom_resize_and_no_side_effects(anim_window, monkeypatch):
    win = anim_window
    clock = FakeClock(500.0)
    _install_fake_clock(win, clock)

    # Track decode, render, and table reset side effects
    resets = []
    win.model.modelReset.connect(lambda: resets.append(1))
    decode_spy = Mock(side_effect=AssertionError("animation triggered decode"))
    render_spy = Mock(side_effect=AssertionError("animation triggered render"))
    monkeypatch.setattr(win.model.disk, "lookup", decode_spy)
    monkeypatch.setattr("manga_remake.application.workflow.Workspace.render", render_spy)

    # Toggle reduce_motion ON
    win.stack.setCurrentIndex(2)
    win.anim_driver.anim.sidebar_tab.snap(2.0)
    win.anim_driver.kick()
    QApplication.processEvents()
    rm_toggle = win.controls.desktop["reduce_motion"]
    assert not rm_toggle.isChecked()
    rm_toggle.setChecked(True)
    assert win.anim_driver.anim.reduce_motion is True

    # Springs snap instantaneously with zero frame ticks
    ticks = win.anim_driver.frame_ticks
    win.sidebar.nav_buttons[0].click()
    win.sidebar.nav_buttons[2].click()
    assert win.sidebar._anim_pos == 2.0
    assert not win.anim_driver.frame_timer_active
    assert win.anim_driver.frame_ticks == ticks

    win.controls.tab_bar._tabs[3].click()
    assert win.controls.tab_bar._anim_pos == 3.0
    assert not win.anim_driver.frame_timer_active

    # Dropdown opens directly at full opacity with no mask
    combo = win.controls.desktop["theme"]
    combo.showPopup()
    popup = combo.view().window()
    assert popup.windowOpacity() == pytest.approx(1.0)
    assert popup.mask().isEmpty()
    assert not win.anim_driver.frame_timer_active
    combo.hidePopup()

    # Reduced motion still observes the full delay.
    win.controls.tab_bar._tabs[0].click()
    title_a = win.controls._cards[0]._rows[0]._title
    _send_enter(title_a)
    clock.advance(TOOLTIP_DELAY - 0.001)
    assert win.anim_driver.anim.tooltip_visual("setting_0_0") is None
    clock.advance(0.002)
    win.anim_driver._on_tooltip_ready()
    assert win.tooltips.popup.isVisible()
    assert win.tooltips.popup.windowOpacity() == pytest.approx(1.0)
    assert not win.anim_driver.frame_timer_active
    _send_leave(title_a)

    # Persistence check
    win.save()
    QTest.qWait(50)
    while win.tasks.current:
        QTest.qWait(10)
    assert Preferences(win.prefs.path).ui["reduce_motion"] is True

    # Check both reduce_motion states across dark/light, 100%-200% zoom, and narrow/wide resize
    for rm_state in (True, False):
        rm_toggle.setChecked(rm_state)
        for theme_mode in ("dark", "light"):
            for zoom_pct in (100, 125, 150, 175, 200):
                win.apply_theme(theme_mode, "blue", zoom_pct)
                assert win.tooltips.popup._palette == win.palette
        for w, h in ((690, 540), (1440, 900)):
            win.resize(w, h)
            win.sidebar.nav_buttons[2].click()
            win.controls.tab_bar._tabs[2].click()
            QApplication.processEvents()
            assert win.sidebar._pill_rect() is not None
            assert win.controls.tab_bar._indicator_x() is not None

    assert not resets
    decode_spy.assert_not_called()
    render_spy.assert_not_called()


def test_import_preserves_replacement_tooltips_and_tab_selection(anim_window, qt_app):
    win = anim_window
    keys = {key for key in win.tooltips._targets if key.startswith("setting_")}
    assert "setting_0_0" in keys
    win.imported((win.prefs.cfg, {}))
    qt_app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qt_app.processEvents()
    assert keys <= win.tooltips._targets.keys()

    clock = FakeClock()
    _install_fake_clock(win, clock)
    title = win.controls._cards[0]._rows[0]._title
    assert win.tooltips._targets["setting_0_0"] is title
    _send_enter(title)
    clock.advance(TOOLTIP_DELAY + TOOLTIP_FADE_DURATION)
    win.anim_driver._on_tooltip_ready()
    assert win.tooltips.popup.isVisible()
    assert win.tooltips.popup._label.text() == title.toolTip()

    tabs = win.controls.tab_bar
    tabs._tabs[1].click()
    tabs._tabs[1].click()
    assert tabs.current_index() == 1
    assert [i for i, tab in enumerate(tabs._tabs) if tab.isChecked()] == [1]


def test_tooltip_events_after_import_and_close(anim_window, qt_app):
    import gc

    win = anim_window
    win.stack.setCurrentIndex(2)
    for _ in range(3):
        old = win.controls._cards[0]._rows[0]._title
        win.imported((win.prefs.cfg, {}))
        title = win.controls._cards[0]._rows[0]._title
        _send_enter(title)
        _send_leave(old)
        del old
        gc.collect()
        assert win.anim_driver.anim.tooltip_id == "setting_0_0"
        qt_app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qt_app.processEvents()
        assert win.tooltips._targets["setting_0_0"] is title
    win.close()
    qt_app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not win.tooltips._targets and not win.tooltips._ids
    _send_leave(title)
    win.anim_driver.frameAdvanced.emit()
    win.tooltips.close()
