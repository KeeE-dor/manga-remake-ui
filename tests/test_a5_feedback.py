"""A5 feedback lifecycle on Qt's event loop."""
from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from manga_remake.ui.status_bar import StatusBarWidget


def test_feedback_lifecycle():
    app = QApplication.instance() or QApplication([])
    bar = StatusBarWidget(lambda zh, en: zh)
    bar.resize(850, 36)
    bar.show()
    bar.set_running(True, 1, 5, remaking=True, pausable=True, avg_sec=2, eta_sec=8)
    QTest.qWait(260)
    assert bar.height() == 36 and bar.pause_btn.kind == "pause"
    for eta in (8, 30):
        bar.set_running(True, 1, 5, remaking=True, pausable=True, paused=True,
                        avg_sec=2, eta_sec=eta)
    QTest.qWait(210)
    assert bar._eta_sec == 8 and bar._ink.name() == "#efb452"
    assert bar.pause_btn.kind == "play"
    bar.stopping()
    bar.set_running(True, remaking=True, pausable=True)
    assert not bar.stop.isEnabled() and not bar.pause_btn.isEnabled()
    assert "正在停止" in bar.pace_label.text()
    bar.set_running(False)
    bar.result_banner(2, 0, 4, True)
    assert "取消" in bar.pace_label.text()
    bar.set_retry_count(2)
    bar.result_banner(182, 2, 206, False)
    retried = []
    bar.retryRequested.connect(lambda: retried.append(True))
    QTest.qWait(1300)
    assert bar.retry_btn.isVisible() and "3 分 26 秒" in bar.pace_label.text()
    bar.retry_btn.click()
    assert retried == [True]
    bar.dismiss.click()
    QTest.qWait(230)
    assert bar.isVisible() and bar.dismiss.isHidden() and bar.retry_btn.isHidden()
    assert bar.pace_label.text() == "正在检查运行环境…"
    bar.result_banner(2, 0, 4, False)
    QTest.qWait(1550)
    assert bar.isVisible() and bar.dismiss.isHidden() and bar.retry_btn.isHidden()
    assert bar.pace_label.text() == "正在检查运行环境…"
    bar.close()
    app.processEvents()


def test_row_feedback_clock_and_tip():
    from threading import Event
    from types import SimpleNamespace
    from PyQt6.QtCore import QRect, QPoint
    from PyQt6.QtGui import QImage, QPainter, QStandardItemModel
    from PyQt6.QtWidgets import QStyleOptionViewItem
    from manga_remake.ui.remake_view import MatchTableView

    app = QApplication.instance() or QApplication([])
    table = MatchTableView()
    table.resize(500, 340)
    model = QStandardItemModel()
    table.setModel(model)
    pair = SimpleNamespace(raw=SimpleNamespace(page_id="A"))
    paused = Event()
    model.owner = SimpleNamespace(table=table, _row_results={}, _batch_pending_pids={"A"},
                                  flow=SimpleNamespace(paused=paused), _is_batch_running=lambda: True)
    table.show()
    app.processEvents()
    opt = QStyleOptionViewItem()
    opt.widget = table
    image = QImage(110, 120, QImage.Format.Format_ARGB32)
    image.fill(0)
    rect = QRect(0, 0, 110, 120)
    def draw(state):
        model.owner._row_results["A"] = (pair, state, None if state != "failed" else "write error")
        with QPainter(image) as painter:
            table.delegate._paint_result(painter, rect, rect, pair, opt)
    draw("running")
    assert image.pixelColor(5, 119).alpha() and not image.pixelColor(5, 116).alpha()
    image.fill(0)
    draw("saving")
    assert image.pixelColor(109, 119).red() >= 120
    paused.set()
    draw("running")
    paused.clear()
    draw("failed")
    table._schedule_failure(pair, "write error", QPoint(90, 100))
    QTest.qWait(500)
    assert not table._tip_label.isVisible()
    QTest.qWait(730)
    assert table._tip_label.isVisible() and "write error" in table._tip_label.text()
    table._hide_failure()
    draw("done")
    assert "A" not in table.delegate._failure_hits
    draw("review")
    assert "A" not in table.delegate._failure_hits
    QTest.qWait(250)
    tick = getattr(table.viewport(), "_motion_tick", None)
    assert tick is None or not tick.state().value
    table.close()


def test_align_review_mae_control_and_queue_warning_icon():
    from types import SimpleNamespace
    from PyQt6.QtCore import QObject, QRect, Qt
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtWidgets import QListView, QStyleOptionViewItem
    from manga_remake.ui.controls import control
    from manga_remake.ui.delegates import EditorQueueDelegate
    from manga_remake.ui.table import EditorQueueModel, ROLE_QUEUE_STATUS
    from manga_remake.ui.theme import DARK_PALETTE

    app = QApplication.instance() or QApplication([])

    field = control("align_review_mae_threshold", 28.0)
    assert field._spin.decimals() == 1
    assert field._spin.minimum() == 5.0 and field._spin.maximum() == 80.0
    assert field._spin.singleStep() == 1.0
    assert field._spin.text() == "28.0"

    raw = SimpleNamespace(page_id="p1", display_name="006", relative_path="006.png")
    pair = SimpleNamespace(raw=raw, decision=SimpleNamespace(excluded=False))
    owner = QObject()
    owner.trx = lambda cn, en: cn
    owner.pairs = SimpleNamespace(pages=[raw], rows=[pair])
    owner.saved_pages = set()
    owner._row_results = {}
    owner.saves = SimpleNamespace(failed={})
    owner.canvas = SimpleNamespace(doc=None)
    owner.identity = None
    owner._batch_load_pending = False
    owner.tasks = SimpleNamespace(current=None)
    owner.flow = SimpleNamespace(paused=SimpleNamespace(is_set=lambda: False))
    owner.files = SimpleNamespace(cancel=lambda *a: None, submit=lambda *a: None)
    owner.paths = [SimpleNamespace(text=lambda: "") for _ in range(3)]
    owner.model = None
    owner.editor_queue_view = None
    owner._sync_ed_queue = lambda *a: None
    queue = EditorQueueModel(owner)
    queue.refresh()
    queue.mark_saved("p1", review_reason="对齐需复核（MAE 31.4 > 28.0）")
    idx = queue.index(0)
    assert queue.data(idx, ROLE_QUEUE_STATUS) == ("需复核", "review")
    assert "MAE 31.4 > 28.0" in queue.data(idx, Qt.ItemDataRole.ToolTipRole)
    assert queue._kind(pair) == "review"

    # Paint both normal and compact review warning badge on queue card.
    view = QListView()
    view.setModel(queue)
    delegate = EditorQueueDelegate(DARK_PALETTE, view)
    opt = QStyleOptionViewItem()
    opt.widget = view
    opt.rect = QRect(0, 0, 220, 76)
    img = QImage(220, 76, QImage.Format.Format_ARGB32)
    img.fill(0)
    with QPainter(img) as painter:
        delegate.paint(painter, opt, idx)
    # Normal review icon center is at (74, 49); top of exclamation stroke at (74, 47) uses heat_mid_text.
    c = img.pixelColor(74, 47)
    assert c.red() > 180 and c.green() > 140 and c.blue() < 150

    opt.rect = QRect(0, 0, 72, 76)
    img_compact = QImage(72, 76, QImage.Format.Format_ARGB32)
    img_compact.fill(0)
    with QPainter(img_compact) as painter:
        delegate.paint(painter, opt, idx)

    # Saving again without review reason clears the warning back to green checkmark ("high").
    queue.mark_saved("p1")
    assert queue.data(idx, ROLE_QUEUE_STATUS) == ("已保存", "high")

    bar = StatusBarWidget(lambda zh, en: zh)
    bar.result_banner(10, 0, 12, False, review=2)
    assert "2 张需复核" in bar.pace_label.text()

    from manga_remake.application.batch import outcome_info
    from manga_remake.domain.errors import PipelineStage, WARN_ALIGN_NEEDS_REVIEW
    from manga_remake.domain.types import PageBusinessStatus, PageOutcome, StageReport
    from manga_remake.ui.window import _row_review_reason

    align_rep = StageReport(
        None, PipelineStage.ALIGN, "align.direct_resize", "roma_direct", "cpu", 12.0,
        (WARN_ALIGN_NEEDS_REVIEW,), details={"mae_after": 31.4, "review_threshold": 28.0},
    )
    info = outcome_info(
        PageOutcome(None, PageBusinessStatus.NEEDS_REVIEW, None, (align_rep,), warnings=(WARN_ALIGN_NEEDS_REVIEW,))
    )
    assert info["status"] == "needs_review"
    assert abs(info["align_mae"] - 31.4) < 1e-4
    assert abs(info["review_threshold"] - 28.0) < 1e-4
    reason = _row_review_reason(info, lambda cn, en: cn)
    assert reason == "对齐需复核（MAE 31.4 > 28.0）"

    bar.close()
    view.close()
    app.processEvents()


def test_editor_autosave_toggle_and_page_switch(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from PIL import Image
    from PyQt6.QtCore import QEvent
    from manga_remake.domain.config import ConfigV2
    from manga_remake.domain.types import PageLayers
    from manga_remake.editor import Document
    from manga_remake.storage.files import open_project
    from manga_remake.ui.controls import Controls
    from manga_remake.ui.window import Window

    app = QApplication.instance() or QApplication([])
    controls = Controls(ConfigV2(), {}, lambda cn, en: cn)
    assert "auto_save" in controls.desktop
    assert controls.desktop["auto_save"].isChecked() is True
    _, ui = controls.values(["", "", ""])
    assert ui["auto_save"] is True
    controls.desktop["auto_save"].setChecked(False)
    _, ui = controls.values(["", "", ""])
    assert ui["auto_save"] is False
    controls.close()

    raw_dir, top_dir, out_dir = tmp_path / "raw", tmp_path / "top", tmp_path / "out"
    for d in (raw_dir, top_dir):
        d.mkdir()
        Image.new("RGB", (64, 64), (240, 240, 240)).save(d / "001.png")
        Image.new("RGB", (64, 64), (200, 200, 200)).save(d / "002.png")

    win = Window(tmp_path / "config" / "settings.json", tmp_path)
    try:
        for field, path in zip(win.paths, (raw_dir, top_dir, out_dir)):
            field.setText(str(path))
        win.match()
        for _ in range(40):
            app.processEvents()
            if win.pairs.rows:
                break
            QTest.qWait(25)
        pair0 = win.pairs.rows[0]
        base = np.full((64, 64, 3), 240, np.uint8)
        top = np.full((64, 64, 3), 40, np.uint8)
        doc = Document(PageLayers(base, top, np.zeros((64, 64), np.uint8), None, base.copy()), pair0.raw, pair0.top)
        win.canvas.attach(doc)
        doc.paint((10, 10), (20, 10), 4, 255)
        doc.finish()
        assert doc.dirty and win.controls.desktop["auto_save"].isChecked() is True

        # Page switch auto-saves asynchronously without prompting and marks page saved on completion.
        assert win._confirm_discard_edits() is True
        assert win.saves.pending
        for _ in range(80):
            win.tick()
            app.processEvents()
            if not win.saves.pending:
                break
            QTest.qWait(25)
        assert not win.saves.pending and not win.saves.failed
        assert not doc.dirty
        assert pair0.raw.page_id in win.saved_pages
        saved_mrp = win._batch_project_paths[pair0.raw.page_id]
        assert saved_mrp.is_file()
        assert open_project(saved_mrp)[1].mask[10, 15] == 255
    finally:
        win.close()
        win.saves.pool.shutdown(wait=True)
        win.tasks.pool.shutdown(wait=True)
        win.model.pool.shutdown(wait=True)
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
