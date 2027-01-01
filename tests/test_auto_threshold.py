"""Threshold changes reassign cached model scores, never filter remake jobs."""
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6.QtGui import QContextMenuEvent
from PyQt6.QtWidgets import QMenu, QSlider

from manga_remake.application.workflow import Pair, Workspace
from manga_remake.domain.config import ConfigV2
from manga_remake.domain.types import PageRef
from manga_remake.engines.match import MatchEngine, assign
from manga_remake.ui.model import Pairs
from conftest import wait_for


def install(pairs, scores, pages=None, tops=None):
    matrix = np.array(scores, dtype=np.float32)
    if pages is None:
        pages = [PageRef('raw', f'{i}.png', str(i), str(i)) for i in range(len(matrix))]
        tops = [PageRef('top', f'{i}.png', str(i), str(i)) for i in range(matrix.shape[1])]
    lookup = {top.page_id: top for top in tops}
    rows = [Pair(page, lookup.get(d.matched_page), d)
            for page, d in zip(pages, assign(pages, tops, matrix), strict=True)]
    pairs.install(rows, tops, matrix)


def test_five_pages_and_manual_decisions():
    book = Pairs()
    install(book, np.diag([.95, .83, .76, .72, .68]))
    cfg = ConfigV2()

    def change(threshold):
        book.apply_assignment(book.assignment(cfg, threshold)())
        return len(book.targets())

    assert len(book.targets()) == 3
    assert change(.65) == 5
    assert change(.90) == 1
    book.confirm_candidate(4, list(book.tops)[4])
    book.choose(0, 'lock')
    book.choose(1, 'unpair')
    book.choose(2, 'exclude')
    assert change(1) == 2
    assert change(.60) == 3
    assert book.rows[1].top is None and not book.rows[1].decision.excluded
    assert book.rows[2].decision.excluded
    assert book.rows[4].top.page_id == list(book.tops)[4]
    book.choose(1, 'restore')
    assert change(.60) == 4
    with pytest.raises(ValueError):
        book.confirm_candidate(0, list(book.tops)[2])


def test_reassignment_changes_global_optimum_and_reserves_manual_top():
    book = Pairs()
    install(book, [[.99, .76], [.76, .74]])
    x, y = book.tops.values()
    assert [r.top for r in book.rows] == [y, x]
    book.apply_assignment(book.assignment(ConfigV2(), .9)())
    assert [r.top for r in book.rows] == [x, None]
    book.confirm_candidate(1, x.page_id, transfer=True)
    book.choose(0, 'restore')
    assert book.occupants(x.page_id) == [1]
    book.apply_assignment(book.assignment(ConfigV2(), .75)())
    assert [r.top for r in book.rows] == [y, x]
    book.remove_pages({book.pages[0].page_id})
    assert book.matrix_score(0, x) == pytest.approx(.76)


def test_drag_preview_release_and_restore(window, monkeypatch):
    view, book = window.remake_view, window.pairs
    fake = Mock(return_value=np.diag(np.array([.95, .80, .68], np.float32)))
    monkeypatch.setattr(MatchEngine, 'similarity', fake)
    cfg, _, paths = window.values()
    work = Workspace(cfg, window.tasks.models)
    result = work.match(*paths[:2], 'model', with_matrix=True)
    window.matched(result)
    assert not book.matrix.flags.writeable
    assert len(book.targets()) == 2
    view.strategy.setCurrentIndex(view.strategy.findData("model"))
    view.threshold_stepper.click()
    slider = view._threshold_popup.findChild(QSlider)
    assert (slider.minimum(), slider.maximum(), slider.singleStep()) == (0, 100, 1)
    slider.setSliderDown(True)
    slider.setSliderPosition(90)
    slider.setSliderPosition(65)
    wait_for(lambda: '3/3' in view.stats_label.text())
    assert len(book.targets()) == 2 and window.values()[0].matching.similar_threshold == .75
    assert '65%' in view.threshold_stepper.text()
    slider.setSliderDown(False)
    view._threshold_popup.close()
    assert len(book.targets()) == 3 and '3' in view.batch_btn._label
    assert window.values()[0].matching.similar_threshold == .65
    window._handle_row_action(2, 'unpair')
    view.threshold_stepper.setValue(.60)
    wait_for(lambda: not window.files.pending)
    assert len(book.targets()) == 2
    window._handle_row_action(2, 'restore')
    assert len(book.targets()) == 3
    view.threshold_stepper.setValue(.9)
    wait_for(lambda: not window.files.pending)
    assert len(book.targets()) == 1 and '1/3' in view.stats_label.text()
    assert '1' in view.batch_btn._label and fake.call_count == 1
    window.reset_settings()
    assert len(book.targets()) == 2
    assert fake.call_count == 1
    work.close()


def test_context_exclude_and_restore(window, monkeypatch):
    table = window.table
    monkeypatch.setattr(QMenu, 'exec', lambda menu, pos: menu.actions()[0])
    pos = table.visualRect(window.proxy.index(0, 1)).center()
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos)
    table.contextMenuEvent(event)
    assert window.pairs.rows[0].decision.excluded
    window.remake_view.threshold_stepper.setValue(.81)
    assert len(window.pairs.targets()) == 2
    table.contextMenuEvent(event)
    assert len(window.pairs.targets()) == 3


def test_remake_ignores_low_failed_and_pending_scores(window, monkeypatch):
    book = window.pairs
    assert book.matrix is None  # filename matching
    book.confirm_candidate(0, book.rows[0].top.page_id)
    window.refresh()
    window.remake_view.threshold_stepper.setValue(1.)
    scores = window.model.pair_scores
    scores.scores = {0: .12}
    scores.failed = {1}
    export = Mock()
    monkeypatch.setattr(window, 'export', export)
    window.remake_view.batch_btn.click()
    export.assert_called_once_with(True, targets=tuple(book.rows))
    book.choose(1, 'exclude')
    book.choose(2, 'unpair')
    window.refresh()
    window._batch_action()
    export.assert_called_with(True, targets=(book.rows[0],))
    assert '1/3' in window.remake_view.stats_label.text()
    assert '1' in window.remake_view.batch_btn._label


@pytest.mark.parametrize("strategy", ["name", "order"])
def test_transfer_then_restore_reserves_top(window, strategy):
    view, book = window.remake_view, window.pairs
    view.strategy.setCurrentIndex(view.strategy.findData(strategy))
    assert view.threshold_stepper.isEnabled()
    window.match()
    wait_for(lambda: not window.tasks.current and not window.files.pending)
    target = book.rows[0].top.page_id
    window._handle_row_action(1, "swap")
    window._handle_candidate_replace(target, "transfer")
    assert book.rows[1].manual_choice and not book.rows[1].explicit_lock
    window._handle_row_action(0, "restore")
    assert book.occupants(target) == [1]
    assert len(book.targets()) == (2 if strategy == "name" else 3)
    window._handle_row_action(1, "lock")
    assert book.rows[1].explicit_lock
    view.strategy.setCurrentIndex(view.strategy.findData("model"))
    assert view.threshold_stepper.isEnabled()


def test_pending_drag_reuses_worker_and_rejects_stale_result(window, monkeypatch):
    from threading import Event, get_ident

    book, view = window.pairs, window.remake_view
    install(book, np.diag([.95, .8, .68]), book.pages, list(book.tops.values()))
    view.strategy.setCurrentIndex(view.strategy.findData("model"))
    original = book.assignment
    gate, calls = Event(), []

    def delayed(*args):
        solve = original(*args)

        def run():
            calls.append(get_ident())
            assert gate.wait(3)
            return solve()
        return run

    monkeypatch.setattr(book, "assignment", delayed)
    try:
        window._preview_threshold(.9)
        wait_for(lambda: bool(calls))
        view.threshold_stepper.setValue(.9)
        window._end_assignment_drag()
        assert not view.batch_btn.isEnabled()
        assert calls == [calls[0]] and calls[0] != get_ident()
        view.threshold_stepper.setValue(.65)
    finally:
        gate.set()
    wait_for(lambda: not window.files.pending)
    assert len(calls) == 2 and len(book.targets()) == 3
    assert view.batch_btn.isEnabled()
    assert window.values()[0].matching.similar_threshold == .65


@pytest.mark.parametrize("strategy", ["name", "order"])
def test_simple_threshold_restores_original_pairs_without_rescoring(window, strategy, monkeypatch):
    view, book = window.remake_view, window.pairs
    view.strategy.setCurrentIndex(view.strategy.findData(strategy))
    window.match()
    wait_for(lambda: not window.tasks.current and not window.files.pending)
    originals = tuple(book.rows)
    scores = window.model.pair_scores
    scores.token.cancel()
    scores.scores = {0: .99, 1: float(np.float32(.8)), 2: .45}
    scores.failed.clear()
    reset = Mock(side_effect=AssertionError("must not rescore"))
    monkeypatch.setattr(scores, "reset", reset)
    window._preview_threshold(.98)
    assert len(book.targets()) == 3 and "1/3" in view.stats_label.text()
    view.threshold_stepper.setValue(.98)
    assert book.targets() == originals[:1]
    assert "1/3" in view.stats_label.text() and "1" in view.batch_btn._label
    view.threshold_stepper.setValue(.8)
    assert book.targets() == originals[:2]
    view.threshold_stepper.setValue(.4)
    assert book.targets() == originals
    reset.assert_not_called()


def test_simple_late_scores_and_manual_pins(window):
    book, view = window.pairs, window.remake_view
    book.confirm_candidate(0, book.rows[0].top.page_id)
    book.choose(1, "lock")
    window.refresh()
    scores = window.model.pair_scores
    scores.token.cancel()
    scores.scores = {0: .1, 1: .2}
    scores.failed = {2}
    view.threshold_stepper.setValue(.98)
    assert len(book.targets()) == 3
    scores.failed.clear()
    scores.scores[2] = .3
    window.model._scores_changed(2, 2)
    assert len(book.targets()) == 2 and not book.rows[2].top
    assert book.rows[0].manual_choice and book.rows[1].explicit_lock
    book.choose(1, "exclude")
    book.choose(0, "unpair")
    window.refresh()
    view.threshold_stepper.setValue(0)
    assert book.targets() == (book.rows[2],)


def test_threshold_preserves_explicit_reuse_but_not_hidden_conflicts(window):
    book = window.pairs
    target = book.rows[0].top.page_id
    book.confirm_candidate(1, target, reuse=True)
    assert book.simple_rows({0: .9}, .8)[0].top.page_id == target
    book.rows = book.simple_rows({0: .9}, .98)
    assert not book.rows[0].top
    assert book.simple_rows({0: .9}, .8)[0].top.page_id == target
    book.confirm_candidate(1, book.rows[2].top.page_id, transfer=True)
    book.rows = book.simple_rows({0: .9}, .98)
    book.confirm_candidate(1, target)
    assert not book.simple_rows({0: .9}, .8)[0].top
