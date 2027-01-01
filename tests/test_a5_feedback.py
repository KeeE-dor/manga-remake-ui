"""A5 feedback lifecycle on Qt's event loop."""
from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from manga_remake.ui.status_bar import StatusBarWidget


def test_feedback_lifecycle():
    app = QApplication.instance() or QApplication([])
    bar = StatusBarWidget(lambda zh, en: zh)
    bar.resize(850, 36)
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
    assert bar.isHidden()
    bar.result_banner(2, 0, 4, False)
    QTest.qWait(1550)
    assert bar.isHidden()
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
    QTest.qWait(250)
    tick = getattr(table.viewport(), "_motion_tick", None)
    assert tick is None or not tick.state().value
    table.close()
