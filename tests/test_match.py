import itertools
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from manga_remake.domain.config import ConfigV2, AlgorithmId
from manga_remake.domain.errors import EngineError
from manga_remake.domain.types import PageRef, MatchStatus
from manga_remake.engines.match import (assign, simple_match, hungarian, scan_pages,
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


def test_scan_keeps_landscape_pages_intact(tmp_path):
    base = tmp_path / "[日本 語] 底图"
    for name in ("第10.png", "第02.png", "第2.png", "remake_output/1.png", "export/1.png",
                 "__MACOSX/1.png", ".hidden.png", "A/1.png"):
        original = image(base / name)
    opts = dict(output_dirs=[base/"export"])
    raw = scan_pages(base, "a", **opts)
    assert [p.display_name for p in raw] == ["第2","第02","第10"]
    assert len(scan_pages(base, "a", recursive=True, **opts)) == 4
    first = raw[0]
    assert np.array_equal(load_rgb(first), original)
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
    image(tmp_path/"b.png", x=2)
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
    assert engine.extracted==5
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


# --- Consolidated from test_rename_top.py and test_match_progress.py ---

def _rt_page(path, role):
    from manga_remake.domain.types import PageRef
    from manga_remake.storage.files import digest
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(path.name.encode())
    return PageRef(role, path.name, path.stem, digest(path), path=path)


def _rt_pair(root, raw_name='001.png', top_name='汉化.JPG'):
    from manga_remake.application.workflow import Pair
    from manga_remake.domain.types import MatchSource, MatchStatus, PairDecision
    raw = _rt_page(root / 'base' / raw_name, 'raw')
    top = _rt_page(root / 'top' / top_name, 'top')
    return Pair(raw, top, PairDecision(raw.page_id, top.page_id, MatchSource.BY_ORDER, MatchStatus.CONFIRMED))


def test_rename_top_plan_apply_safety_and_rollback(tmp_path, monkeypatch):
    from manga_remake.application import rename_top
    from manga_remake.application.rename_top import apply_renames, plan_renames
    from manga_remake.domain.types import MatchStatus
    from manga_remake.storage.files import digest

    pair = _rt_pair(tmp_path, '卷.01.png')
    src = pair.top.path
    dst = src.with_name('卷.01.JPG')
    plan = plan_renames([pair, pair])
    assert plan == {src: dst} and not dst.exists()
    apply_renames(plan)
    assert not src.exists() and digest(dst) == pair.top.content_fingerprint

    # Skip unpaired/excluded/rejected/unchanged; reject collisions and overwrites.
    p2 = _rt_pair(tmp_path, '003.png', 'other.JPG')
    assert not plan_renames([
        replace(p2, top=None),
        replace(p2, decision=replace(p2.decision, excluded=True)),
        replace(p2, decision=replace(p2.decision, status=MatchStatus.REJECTED)),
        _rt_pair(tmp_path, '002.png', '002.jpg'),
    ])
    with pytest.raises(ValueError, match='多张底图'):
        plan_renames([p2, _rt_pair(tmp_path, '004.png', 'other.JPG')])
    with pytest.raises(ValueError, match='不能修改底图'):
        plan_renames([p2, replace(p2, raw=p2.top, top=None)])

    # Swap with rollback on mid-flight error.
    swap_root = tmp_path / 'swap'
    a, b = _rt_pair(swap_root, 'a.png', 'b.jpg'), _rt_pair(swap_root, 'b.png', 'a.jpg')
    swap_plan = plan_renames([a, b])
    orig_move = rename_top._move
    calls = 0

    def fail_second(s, d):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('busy')
        orig_move(s, d)

    monkeypatch.setattr(rename_top, '_move', fail_second)
    with pytest.raises(OSError, match='已还原'):
        apply_renames(swap_plan)
    assert digest(a.top.path) == a.top.content_fingerprint and digest(b.top.path) == b.top.content_fingerprint


def test_match_progress_batches_and_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from manga_remake.application.workflow import Workspace
    from manga_remake.engines.match import engine as match_engine

    raw, top = tmp_path / 'raw', tmp_path / 'top'
    for side, folder in enumerate((raw, top)):
        folder.mkdir()
        for i in range(5):
            Image.new('RGB', (12, 16), (side, i, 50)).save(folder / f'{i}.png')
    work = Workspace(ConfigV2(), tmp_path)
    session = SimpleNamespace(actual_device='cpu', key='test')
    monkeypatch.setattr(work, 'sessions', lambda: SimpleNamespace(get_session=lambda _: session))
    monkeypatch.setattr(match_engine, 'check_provider_policy', lambda *_: None)
    monkeypatch.setattr(match_engine, '_infer_batch', lambda _, t, *_a: np.ones((len(t), 4), np.float32))
    events = []
    work.runner.progress = lambda *event: events.append(event)
    work.match(raw, top, 'model')
    assert events[0] == ('match:扫描底图:0.png', 1, 5)
    assert [e[1] for e in events if e[0].startswith('match:提取特征:')] == [1, 8, 9, 10]
    assert events[-1] == ('match:算法匹配:4.png', 5, 5)
    events.clear()
    work.match(raw, top, 'model')
    assert not any(e[0].startswith('match:提取特征:') for e in events)
    work.close()


def test_prepare_batch_tensor_matches_letterbox_bit_exact(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from manga_remake.engines.match.engine import _prepare_batch_tensor
    from manga_remake.inference.preprocess import preprocess_imagenet_letterbox_rgb

    rng = np.random.default_rng(99)
    for idx, (w, h) in enumerate(((17, 23), (40, 15), (32, 32))):
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(tmp_path / f"{idx}.png")
    scanned = scan_pages(tmp_path, "raw")
    expected = preprocess_imagenet_letterbox_rgb([load_rgb(p) for p in scanned])

    np.testing.assert_array_equal(_prepare_batch_tensor(scanned, None), expected)
    with ThreadPoolExecutor(max_workers=2) as pool:
        np.testing.assert_array_equal(_prepare_batch_tensor(scanned, None, pool=pool), expected)
    np.testing.assert_array_equal(_prepare_batch_tensor(scanned[:1], None), expected[:1])


def test_feature_cache_put_batch_and_error_disable(tmp_path):
    import sqlite3
    from manga_remake.engines.match.feature_cache import FeatureCache
    from manga_remake.pipeline.cache import StageCacheKey

    rng = np.random.default_rng(11)
    feat_keys = [
        StageCacheKey("match.feature", "1", (f"fp-{i}",), "full", "rgb224", "m", "lanczos-cls")
        for i in range(3)
    ]
    vecs = [rng.random(16, dtype=np.float32) for _ in range(3)]
    non_feat = StageCacheKey("match.similarity", "1", ("fp-0",), "all", "batch", "m", "1")
    items = [(k, v, v.nbytes) for k, v in zip(feat_keys, vecs)]
    items.append((non_feat, np.zeros((2, 2), dtype=np.float32), 16))

    cache = FeatureCache(tmp_path)
    try:
        cache.put_batch(items)
        assert cache.writes == 3
        row = cache._open().execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_features_t'"
        ).fetchone()
        assert row is not None
    finally:
        cache.close()

    reloaded = FeatureCache(tmp_path)
    try:
        for k, v in zip(feat_keys, vecs):
            np.testing.assert_array_equal(reloaded.get(k), v)
        assert reloaded.get(non_feat) is None

        # Simulate DB error mid-transaction: rolls back and disables disk writes cleanly.
        reloaded._open()

        class _BrokenDB:
            in_transaction = True

            def __init__(self, real):
                self._real = real
                self.rolled_back = False

            def execute(self, sql, *args):
                if sql == "ROLLBACK":
                    self.rolled_back = True
                return self._real.execute(sql, *args)

            def executemany(self, *args):
                raise sqlite3.OperationalError("disk full")

            def close(self):
                self._real.close()

        broken = _BrokenDB(reloaded.db)
        reloaded.db = broken
        k_err = StageCacheKey("match.feature", "1", ("fp-err",), "full", "rgb224", "m", "lanczos-cls")
        reloaded.put_batch([(k_err, vecs[0], vecs[0].nbytes)])
        assert broken.rolled_back
        assert reloaded.disabled
    finally:
        reloaded.close()
