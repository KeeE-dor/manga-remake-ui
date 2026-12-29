import itertools
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from manga_remake.domain.config import ConfigV2, AlgorithmId
from manga_remake.domain.errors import EngineError
from manga_remake.domain.types import PageRef, MatchStatus, CropRegion, ReadingDirection
from manga_remake.engines.match import (assign, simple_match, hungarian, scan_pages, regions,
                                         load_rgb, MatchEngine, ManualPairs, changed_pages)
from manga_remake.pipeline.cache import BoundedMemoryCache
from manga_remake.pipeline.runner import SerialPipelineRunner
from manga_remake.pipeline.stage import CancelToken


def pages(n, source="raw"):
    return [PageRef(source, f"{i}.png", str(i), str(i)) for i in range(n)]


def image(path, w=5, h=3, x=1):
    path.parent.mkdir(exist_ok=True, parents=True)
    rgb = (np.arange(w*h*3).reshape(h,w,3) + x).astype(np.uint8)
    Image.fromarray(rgb).save(path)
    return rgb


def test_scan_split_and_recombine(tmp_path):
    base = tmp_path / "[日本 語] 底图"
    for name in ("第10.png", "第02.png", "第2.png", "remake_output/1.png", "export/1.png",
                 "__MACOSX/1.png", ".hidden.png", "A/1.png"):
        original = image(base / name)
    opts = dict(output_dirs=[base/"export"], split_spreads=False)
    raw = scan_pages(base, "a", **opts)
    assert [p.display_name for p in raw] == ["第2","第02","第10"]
    assert len(scan_pages(base, "a", recursive=True, **opts)) == 4
    split = scan_pages(base, "a", preserve_single_cover=True)
    first, right, left = split[:3]
    assert first == raw[0] and right.page_id != left.page_id
    assert regions(right, False) == (raw[1],)
    assert regions(raw[1], direction=ReadingDirection.LEFT_TO_RIGHT)[0].region == CropRegion.LEFT_HALF
    assert np.array_equal(np.hstack([load_rgb(left),load_rgb(right)]),original)
    image(first.path,x=9)
    with pytest.raises(EngineError):
        load_rgb(first)


def test_names_and_order():
    a = replace(pages(1)[0],relative_path="猫/がA.png")
    b = replace(a,source_root_id="top",relative_path="鳥/がa.jpg")
    c = replace(b,relative_path="猫/か\u3099a.jpg")
    assert simple_match([a],[b,c],"name")[0].matched_page == c.page_id
    assert simple_match([a],[b],"name")[0].matched_page is None
    assert simple_match([a],[b],"order")[0].status == MatchStatus.NEEDS_REVIEW


@pytest.mark.parametrize("matrix,target", [
    ([[.99,.76],[.76,.74]], [1,0]),
    ([[.9,.9],[.9,.9]], [0,1]),
    ([[.75,None,float("inf")],[.5,.74,.4]], [0,None]),
    ([[.9],[.99],[.89]], [None,0,None]),
    ([[.2,.3],[.4,.2]], [None,None]),
    ([[],[]],[None,None]),
])
def test_assignment(matrix,target):
    raw,tops = pages(len(matrix)),pages(len(matrix[0]),"top")
    ds = assign(raw,tops,matrix)
    assert [d.matched_page for d in ds] == [tops[j].page_id if j is not None else None for j in target]


@pytest.mark.parametrize("n,m", [(5,3),(3,5),(4,4)])
def test_hungarian_against_exhaustive_assignment(n,m):
    rng = np.random.default_rng(23)
    for _ in range(15):
        a = rng.integers(0,100,(n,m))/100
        got = hungarian(a,.45)
        def objective(edges):
            return (len(edges),sum(round(100*a[i,j]) for i,j in edges),sum((n-i)*(m-j) for i,j in edges))
        expected = max(objective([(i,j) for i,j in enumerate(cols) if j<m and a[i,j]>=.45])
                       for cols in itertools.permutations(range(m+n),n))
        assert objective(list(got.items())) == expected


def test_manual_ownership_exclude_undo_and_rescan():
    a,b,c = pages(3)
    x,y = pages(2,"top")
    state = ManualPairs()
    state.pair(a.page_id,x.page_id)
    with pytest.raises(ValueError):
        state.pair(b.page_id,x.page_id)
    state.pair(b.page_id,x.page_id,reuse=True)
    state.clear(c.page_id,exclude=True)
    restored = ManualPairs.restore(json.loads(json.dumps(state.snapshot())))
    assert restored.active([a],[y])[a.page_id].matched_page is None
    raw,tops = [b,c,a],[y,x]
    locks = restored.active(raw,tops)
    d = assign(raw,tops,np.ones((3,2)),locks=locks)
    assert d[0].matched_page == d[2].matched_page == x.page_id
    assert d[1].excluded
    restored.pair(a.page_id,x.page_id,transfer=True)
    assert restored.active(raw,tops)[b.page_id].matched_page is None
    assert restored.undo() and restored.active(raw,tops)==locks
    restored.unlock(c.page_id)
    result = assign(raw,tops,np.ones((3,2)),locks=restored.active(raw,tops))
    assert changed_pages(d,result) == {c.page_id}
    restored.swap(a.page_id,c.page_id,result)
    assert restored.active(raw,tops)[a.page_id].matched_page == y.page_id


def test_greedy_and_review():
    a,b = pages(2)
    x,y = pages(2,"top")
    ds = assign([a,b],[x,y],[[.9,.875],[.9,.865]],one_to_one=False)
    assert [d.matched_page for d in ds]==[x.page_id]*2
    assert [d.status for d in ds]==[MatchStatus.NEEDS_REVIEW, MatchStatus.CONFIRMED]


class Manager:
    def get_session(self,name):
        return SimpleNamespace(key=(name,"weights","cpu","fp32"), actual_device="cpu")

    def run_batch(self,name,tensor,**kwargs):
        if name.startswith("dino"):
            return {"last_hidden_state":np.ones((len(tensor),257,384),np.float32)}
        return {"embedding":np.ones((len(tensor),2048),np.float32)}


def test_recompute_invalidates_only_changed_features(tmp_path):
    image(tmp_path/"a.png")
    raw = scan_pages(tmp_path,"a")
    top = scan_pages(tmp_path,"b")
    engine = MatchEngine(Manager())
    cfg = ConfigV2()
    cache = BoundedMemoryCache()
    def run(config):
        return SerialPipelineRunner(config,cache).run_batch_match(raw,top,engine)
    ds, report = run(cfg)
    assert engine.extracted == 2 and not report.cache_hit
    assert run(replace(cfg,matching=replace(cfg.matching,similar_threshold=.8)))[1].cache_hit
    engine.manual.clear(raw[0].page_id)
    assert run(cfg)[0][0].matched_page is None and engine.extracted==2
    run(replace(cfg,matching=replace(cfg.matching,matcher_id=AlgorithmId.MATCHER_DINOV2)))
    assert engine.extracted==4
    image(tmp_path/"a.png",x=5)
    raw = scan_pages(tmp_path,"a")
    top = scan_pages(tmp_path,"b")
    run(cfg)
    assert engine.extracted==6
    token = CancelToken()
    token.cancel()
    with pytest.raises(EngineError):
        engine.similarity(raw,top,cfg.matching.matcher_id,token)


def test_workspace_reuses_features_across_thresholds(tmp_path):
    from unittest.mock import Mock
    from manga_remake.application.workflow import Workspace
    work = Workspace(ConfigV2(), tmp_path)
    manager = Manager()
    manager.run_batch = Mock(wraps=manager.run_batch)
    work.manager = manager
    image(tmp_path/"a.png")
    work.match(tmp_path, tmp_path, "model")
    cfg = work.runner.config
    work.runner.config = replace(cfg, matching=replace(cfg.matching, similar_threshold=.82))
    work.match(tmp_path, tmp_path, "model")
    assert manager.run_batch.call_count == 1 and work.match_cache.stats()["hits"] == 1
    image(tmp_path/"a.png", x=5)
    work.match(tmp_path, tmp_path, "model")
    assert manager.run_batch.call_count == 2
