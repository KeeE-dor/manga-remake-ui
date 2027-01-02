from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
from PIL import Image

from manga_remake.domain.types import CropRegion, PageLayers, PageRef
from manga_remake.editor import Document
from manga_remake.editor.saves import Saves
from manga_remake.storage.files import digest, open_project


def _doc(tmp_path):
    base = np.zeros((515, 525, 3), np.uint8)
    raw = tmp_path / "a.png"
    Image.fromarray(base).save(raw)
    page = PageRef("raw", "a.png", "a", digest(raw), CropRegion.FULL, path=raw)
    return Document(PageLayers(base, 255 - base, base[:, :, 0], None, base), page)


def _brush(doc, x):
    doc.paint((x, x), (x + 15, x), 12, 255)
    doc.finish()


def _settle(saves):
    for future, _, _ in list(saves.pending.values()):
        try:
            future.result(timeout=5)
        except OSError:
            pass
    saves.poll(lambda *_: None)


def test_freeze_isolated_from_subsequent_edit_and_undo(tmp_path):
    doc = _doc(tmp_path)
    _brush(doc, 256)
    frozen = doc.freeze()
    mask, flattened = frozen.mask.copy(), frozen.flattened.copy()
    assert doc._cow is True
    _brush(doc, 100)
    assert doc.mask is not frozen.mask
    np.testing.assert_array_equal(frozen.mask, mask)
    np.testing.assert_array_equal(frozen.flattened, flattened)
    doc.change()
    np.testing.assert_array_equal(frozen.mask, mask)
    np.testing.assert_array_equal(frozen.flattened, flattened)


def test_explicit_save_only_replaces_expected_revision(tmp_path):
    doc = _doc(tmp_path)
    target = tmp_path / "edit.mrp"
    target.write_bytes(b"old project")
    _brush(doc, 256)
    saves = Saves()
    try:
        saves.submit(doc, target, previous=digest(target))
        _settle(saves)
        assert not saves.failed
        assert target.read_bytes() != b"old project"
        layers = open_project(target)[1]
        assert layers.mask[256, 256] == 255

        _brush(doc, 100)
        stale = digest(target)
        target.write_bytes(b"external project")
        saves.submit(doc, target, previous=stale)
        _settle(saves)
        assert saves.failed
        assert target.read_bytes() == b"external project"
    finally:
        saves.pool.shutdown(wait=True)


def test_stale_failed_save_keeps_snapshot_without_current_alarm(tmp_path):
    doc = _doc(tmp_path)
    saves = Saves()
    notices = []
    started, resume = Event(), Event()
    executor = ThreadPoolExecutor(1)
    try:
        _brush(doc, 256)
        from manga_remake.editor.saves import Save

        def fail(token):
            started.set()
            assert resume.wait(5)
            raise OSError("old workspace")

        item = Save(None, doc.freeze(), doc.raw, doc.top, {}, tmp_path / "x.mrp",
                    generation=saves.generation)
        saves.pending[("old", 1, tmp_path / "x.mrp")] = (
            executor.submit(fail, None), None, item)
        assert started.wait(5)
        saves.generation += 1
        resume.set()
        executor.submit(lambda: None).result(timeout=5)
        saves.poll(notices.append)
        assert saves.failed
        assert not notices
    finally:
        executor.shutdown(wait=True)
        saves.pool.shutdown(wait=True)


def test_redirect_rescues_stale_failed_save(tmp_path):
    doc = _doc(tmp_path)
    target = tmp_path / "edit.mrp"
    target.write_bytes(b"external project")
    new_target = tmp_path / "rescued.mrp"
    _brush(doc, 256)
    saves = Saves()
    notices = []
    try:
        saves.submit(doc, target, previous="0" * 64)
        saves.generation += 1
        for future, _, _ in list(saves.pending.values()):
            try:
                future.result(timeout=5)
            except OSError:
                pass
        saves.poll(notices.append)
        key = (doc.id, doc.version, target)
        assert key in saves.failed
        assert not notices

        saves.redirect(key, new_target)
        for future, _, _ in list(saves.pending.values()):
            future.result(timeout=5)
        saves.poll(notices.append)
        assert new_target.is_file()
        assert not saves.failed
        assert saves.last_path == new_target
        assert len(notices) == 1 and notices[0].startswith("已保存")
        assert open_project(new_target)[1].mask[256, 256] == 255
    finally:
        saves.pool.shutdown(wait=True)
