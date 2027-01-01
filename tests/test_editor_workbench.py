"""Editor workbench tests with synthetic pages and no model inference."""
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from test_ui_navigation import book, idle, wait


def test_numeric_entry_and_overlay(book):
    win, _ = book
    win.preview()
    idle(win)
    for slider, value, field in ((win.ed_size_slider, 37, "radius"),
                                 (win.ed_hardness_slider, 45, "hardness"),
                                 (win.ed_opacity_slider, 62, "top_opacity")):
        spin = slider._readout
        spin.setFocus()
        spin.selectAll()
        QTest.keyClicks(spin, str(value))
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert slider.value() == getattr(win.canvas, field) == value
    win._toggle_mask_overlay()
    wait(lambda: win.canvas.overlay_alpha == 1)
    win._toggle_mask_overlay()
    wait(lambda: win.canvas.overlay_alpha == 0)
    assert not win.canvas.doc.dirty


def test_filter_sort_jump_by_original_page(book):
    win, _ = book
    win.preview()
    idle(win)
    pages = win.pairs.pages
    queue = win.editor_queue_model
    from manga_remake.application import batch
    work = win.tasks.work
    work.runner.config = win.values()[0]
    jobs = batch.preflight(work, win.pairs.rows, win.paths[2].text())
    assert batch.execute(work, jobs)["ok"]
    for i in (0, 1):
        queue.mark_saved(pages[i].page_id)
    queue.set_filter("saved")
    win._toggle_queue_order()
    assert [queue.source_row(i) for i in range(queue.rowCount())] == [1, 0]
    win.step(-1)
    idle(win)
    assert win.canvas.doc.raw == pages[1]
    queue.set_filter(None)
    win._on_queue_clicked(queue.index(queue.row_for_source(2), 0))
    idle(win)
    assert win.canvas.doc.raw == pages[2]
    assert queue.filter_mode is None
    assert queue.source_row(0) == 2
    queue.set_filter("pending")
    queue.mark_saved(pages[2].page_id)
    wait(lambda: queue.rowCount() == 0)
    win.step(1)
    assert win.canvas.doc.raw == pages[2]


def test_tab_switch_restores_editor_and_queue(book):
    win, _ = book
    win.preview()
    idle(win)
    win._toggle_queue()
    wait(lambda: win.ed_queue_pane.width() == 78)
    assert not win.ed_filter_btn.isVisible()
    win.stack.setCurrentIndex(0)
    win.stack.setCurrentIndex(1)
    assert not win.ed_toolbar.isHidden() and not win.ed_queue_pane.isHidden()
    win._toggle_queue()
    wait(lambda: win.ed_queue_pane.width() >= 168)
    assert win.ed_filter_btn.isVisible()
    win.ed_splitter.setSizes([270, 500])
    first, second = win.ed_splitter.sizes()
    assert 0 < first < second
    win._toggle_dual_mode()
    wait(lambda: win.ed_ref_pane.isHidden())
    win._toggle_dual_mode()
    wait(lambda: abs(win.ed_splitter.sizes()[0] - first) <= 2)
    controls_width = win.ed_ref_toggle_btn.width() + win.ed_ref_pane.layout().spacing()
    assert abs(win.ref_canvas.width() + controls_width - win.ed_splitter.sizes()[0]) <= 2


def test_saved_layers_preserve_color_alpha_and_source_checks(tmp_path):
    import numpy as np
    import pytest
    from PIL import Image
    from manga_remake.domain.types import PageLayers, PageRef
    from manga_remake.engines.blend import blend_soft_alpha
    from manga_remake.storage.files import digest, open_project, project_bytes

    original = tmp_path / "color.png"
    base = np.full((513, 521, 3), [234, 97, 21], dtype=np.uint8)
    Image.fromarray(base).save(original)
    raw = PageRef("raw", original.name, original.stem, digest(original), path=original)
    top = base[:, :, ::-1].copy()
    mask = np.arange(base.shape[0] * base.shape[1], dtype=np.uint8).reshape(base.shape[:2])
    flat = blend_soft_alpha(base, top, mask)
    project = tmp_path / "color.mrp"
    project.write_bytes(project_bytes(PageLayers(base, top, mask, 255 - mask, flat), raw))
    _, result = open_project(project, expected_digest=digest(project), expected_raw=raw)
    for actual, expected in ((result.top, top), (result.mask, mask),
                             (result.review_text, 255 - mask), (result.flattened, flat)):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="checksum"):
        open_project(project, expected_digest="0" * 64)
    Image.fromarray(top).save(original)
    with pytest.raises(ValueError, match="original changed"):
        open_project(project)


def test_legacy_png_conversion_and_dimension_guard():
    from io import BytesIO
    import numpy as np
    import pytest
    from PIL import Image
    from manga_remake.storage.files import _plane

    for mode in ("P", "RGBA", "L", "RGB"):
        image = Image.new(mode, (21, 45), 17)
        if mode == "P":
            image.putpalette([255, 0, 127] * 256)
        data = BytesIO()
        image.save(data, format="PNG")
        for target in ("L", "RGB"):
            decoded = _plane(data.getvalue(), target, image.size)
            np.testing.assert_array_equal(decoded, np.asarray(image.convert(target)))
        with pytest.raises(ValueError, match="dimensions"):
            _plane(data.getvalue(), "RGB", (45, 21))
