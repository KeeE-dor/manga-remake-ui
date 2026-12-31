from dataclasses import replace

import pytest

from manga_remake.application import rename_top
from manga_remake.application.rename_top import apply_renames, plan_renames
from manga_remake.application.workflow import Pair
from manga_remake.domain.types import CropRegion, MatchSource, MatchStatus, PageRef, PairDecision
from manga_remake.storage.files import digest


def _page(path, role):
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(path.name.encode())
    return PageRef(role, path.name, path.stem, digest(path), path=path)


def _pair(root, raw_name='001.png', top_name='汉化.JPG'):
    raw = _page(root / 'base' / raw_name, 'raw')
    top = _page(root / 'top' / top_name, 'top')
    decision = PairDecision(raw.page_id, top.page_id, MatchSource.BY_ORDER, MatchStatus.CONFIRMED)
    return Pair(raw, top, decision)


def test_rename_preserves_directory_suffix_content_and_deduplicates_spreads(tmp_path):
    pair = _pair(tmp_path, '卷.01.png')
    other = replace(pair, raw=replace(pair.raw, region=CropRegion.LEFT_HALF),
                    top=replace(pair.top, region=CropRegion.LEFT_HALF))
    src = pair.top.path
    dst = src.with_name('卷.01.JPG')
    plan = plan_renames([pair, other])
    assert plan == {src: dst} and not dst.exists()
    apply_renames(plan)
    assert not src.exists() and digest(dst) == pair.top.content_fingerprint
    assert digest(pair.raw.path) == pair.raw.content_fingerprint


def test_skip_unpaired_excluded_rejected_and_unchanged(tmp_path):
    pair = _pair(tmp_path)
    assert not plan_renames([
        replace(pair, top=None),
        replace(pair, decision=replace(pair.decision, excluded=True)),
        replace(pair, decision=replace(pair.decision, status=MatchStatus.REJECTED)),
        _pair(tmp_path, '002.png', '002.jpg'),
    ])


def test_reject_ambiguous_split_duplicate_targets_and_overlapping_roots(tmp_path):
    pair = _pair(tmp_path)
    with pytest.raises(ValueError, match='多张底图'):
        plan_renames([pair, _pair(tmp_path, '002.png')])
    with pytest.raises(ValueError, match='目标名称相同'):
        plan_renames([pair, _pair(tmp_path, '001.png', 'other.JPG')])
    with pytest.raises(ValueError, match='不能修改底图'):
        plan_renames([pair, replace(pair, raw=pair.top, top=None)])


def test_fixture_is_read_only_at_preview_and_execution(tmp_path, monkeypatch):
    pair = _pair(tmp_path)
    plan = plan_renames([pair])
    monkeypatch.setattr(rename_top, '_FIXTURE_ROOT', tmp_path)
    with pytest.raises(ValueError, match='只读'):
        plan_renames([pair])
    with pytest.raises(ValueError, match='只读'):
        apply_renames(plan)
    assert pair.top.path.exists()


def test_alias_to_fixture_rejected(tmp_path, monkeypatch):
    pair = _pair(tmp_path)
    protected = tmp_path / 'protected'
    protected.mkdir()
    monkeypatch.setattr(rename_top, '_FIXTURE_ROOT', protected)
    original_resolve = type(tmp_path).resolve

    def resolve(path, *args, **kwargs):
        if path == pair.top.path:
            return protected / path.name
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(type(tmp_path), 'resolve', resolve)
    with pytest.raises(ValueError, match='只读'):
        plan_renames([pair])


def test_rename_never_overwrites_an_unrelated_file(tmp_path):
    pair = _pair(tmp_path)
    plan = plan_renames([pair])
    target = next(iter(plan.values()))
    target.write_bytes(b'keep')
    with pytest.raises(ValueError, match='不会覆盖'):
        plan_renames([pair])
    with pytest.raises(ValueError, match='不会覆盖'):
        apply_renames(plan)
    assert target.read_bytes() == b'keep' and pair.top.path.exists()


@pytest.mark.parametrize('role', ['raw', 'top'])
def test_rename_rechecks_content_after_confirmation(tmp_path, role):
    pair = _pair(tmp_path)
    plan = plan_renames([pair])
    getattr(pair, role).path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='内容已变化'):
        apply_renames(plan)
    assert pair.top.path.exists()


@pytest.mark.parametrize('fail_at', [None, 2, 4])
def test_swap_and_rollback(tmp_path, monkeypatch, fail_at):
    a, b = _pair(tmp_path, 'a.png', 'b.jpg'), _pair(tmp_path, 'b.png', 'a.jpg')
    plan = plan_renames([a, b])
    move = rename_top._move
    calls = 0

    def fail_once(src, dst):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise OSError('busy')
        move(src, dst)

    monkeypatch.setattr(rename_top, '_move', fail_once)
    if fail_at:
        with pytest.raises(OSError, match='已还原'):
            apply_renames(plan)
    else:
        apply_renames(plan)
    assert set((tmp_path / 'top').iterdir()) == set(plan)
    for pair in (a, b):
        path = pair.top.path
        assert digest(path if fail_at else plan[path]) == pair.top.content_fingerprint
