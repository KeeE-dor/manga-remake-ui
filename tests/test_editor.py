from dataclasses import replace
from threading import Event
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from manga_remake.application.batch import preflight
from manga_remake.application.flow import Flow
from manga_remake.application.workflow import Workspace
from manga_remake.domain.config import ConfigV2
from manga_remake.domain.types import PageLayers, PageRef
from manga_remake.editor import Document
from manga_remake.editor.saves import Saves
from manga_remake.pipeline import CancelToken
from manga_remake.storage.files import digest, open_project
from tools.reference.cli_checks import fixture


@pytest.fixture
def doc(tmp_path):
    a = np.zeros((515,525,3),np.uint8)
    raw = tmp_path/"a.png"
    Image.fromarray(a).save(raw)
    page = PageRef("raw","a.png","a",digest(raw),path=raw)
    return Document(PageLayers(a,255-a,a[:,:,0],None,a),page)


def brush(doc,x=256):
    doc.paint((x,x),(x+15,x),12,255)
    doc.finish()


@pytest.mark.parametrize("pos",[0,255,256,511,514])
def test_brush_tiles(doc,pos):
    brush(doc,pos)
    before = doc.freeze()
    assert before.mask[pos,pos]==255 and not doc.auto.any()
    doc.change()
    assert not doc.mask.any() and not doc.composite.any()
    doc.change(True)
    np.testing.assert_array_equal(before.flattened,doc.composite)
    doc.paint((pos,pos),(pos,pos),12,None)
    assert doc.mask[pos,pos]==0 and before.mask[pos,pos]==255


def test_bound(doc):
    doc.budget=65536
    for x in (30,70,150,450):
        brush(doc,x)
    assert doc.history_bytes<=doc.budget and len(doc.undo)==1


def settle(q):
    for task,_,_ in q.pending.values():
        task.exception(5)
    q.poll(lambda message:None)


def test_late_save(doc,tmp_path):
    q = Saves(tmp_path/"recovery")
    brush(doc)
    q.submit(doc)
    q.submit(doc)
    assert len(q.pending)==1
    brush(doc,40)
    settle(q)
    assert doc.dirty and doc.saved==1
    assert open_project(q.last_path)[1].mask[40,40]==0
    q.submit(doc)
    settle(q)
    assert not doc.dirty
    q.pool.shutdown()


def test_failed_save_recovery(doc,tmp_path):
    dest = tmp_path/"occupied.mrp"
    dest.write_bytes(b"old")
    q = Saves(tmp_path/"recovery")
    brush(doc)
    q.submit(doc,dest)
    settle(q)
    assert q.failed and doc.dirty and dest.read_bytes()==b"old"
    archived = next(iter(q.failed.values())).recovery
    np.testing.assert_array_equal(open_project(archived)[1].mask,doc.mask)
    brush(doc,60)
    q.submit(doc,tmp_path/"next.mrp")
    settle(q)
    assert q.failed and not doc.dirty
    dest.rename(tmp_path/"preserved")
    q.retry()
    settle(q)
    assert doc.saved==2 and not q.failed and dest.read_bytes()==archived.read_bytes()
    q.pool.shutdown()


def test_queue_pause_cancel_resume(tmp_path):
    raw,top = fixture(tmp_path)
    work = Workspace(ConfigV2(),tmp_path)
    pairs,_ = work.match(raw,top,"name")
    flow = Flow()
    flow.toggle()
    token = CancelToken()
    jobs = preflight(work,pairs,tmp_path/"out")
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(flow.run,work,jobs,"fail",token,lambda *a:None)
        assert not pending.done()
        token.cancel()
        assert pending.result(2)["summary"]["cancelled"]==1
    flow.toggle()
    assert preflight(work,pairs,tmp_path/"out")[0].status=="ready"


def test_edited_receipt_and_manual(tmp_path):
    raw,top = fixture(tmp_path)
    cfg = ConfigV2()
    work = Workspace(cfg,tmp_path)
    pairs,_ = work.match(raw,top,"name")
    page = pairs[0].raw
    base = np.asarray(Image.open(page.path))
    doc = Document(PageLayers(base,255-base,np.zeros(base.shape[:2],np.uint8),None,base),page)
    brush(doc)
    def plan():
        return preflight(work,pairs,tmp_path/"out",edits={page.page_id:doc.freeze()})
    jobs = plan()
    result = Flow().run(work,jobs,"fail",CancelToken(),lambda *a:None)
    assert result["summary"]["processed"]==1
    assert open_project(jobs[0].paths["project"])[1].mask[256,256]==255
    assert plan()[0].status=="reused"
    brush(doc,40)
    assert plan()[0].status=="conflict"
    work.runner.config = replace(cfg,mask=replace(cfg.mask,manual_mode=True))
    assert preflight(work,pairs,tmp_path/"out")[0].status=="conflict"
