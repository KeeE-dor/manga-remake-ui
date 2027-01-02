"""Rename paired top files in place, without overwriting unrelated files."""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Iterable
from uuid import uuid4

from ..domain.types import MatchStatus
from ..storage.files import _retry_nt_replace, atomic, digest, json_bytes, log

if TYPE_CHECKING:
    from .workflow import Pair

_FIXTURE_ROOT = Path(__file__).resolve().parents[3] / '测试图集'


class RenameRollbackError(OSError):
    def __init__(self, message: str, *, failures: list[str] | tuple[str, ...] = ()):
        super().__init__(message)
        self.failures = tuple(failures)
        self.needs_invalidate = True


class _RenamePlan(dict[Path, Path]):
    def __init__(self, moves, fingerprints):
        super().__init__(moves)
        self.moves = tuple(self.items())
        self.fingerprints = fingerprints


def _check_paths(moves):
    protected = _FIXTURE_ROOT.resolve()
    for src, dst in moves.items():
        absolute, resolved = src.absolute(), src.resolve()
        if (absolute.is_relative_to(_FIXTURE_ROOT) or resolved.is_relative_to(protected)
                or '测试图集' in absolute.parts or '测试图集' in resolved.parts):
            raise ValueError("测试图集为只读，请先复制到其他目录再进行重命名")
        if src.is_symlink() or not src.is_file() or src.stat().st_nlink > 1:
            raise ValueError(f"顶图不存在或为链接，不能重命名：{src}")
        if dst not in moves and os.path.lexists(dst):
            raise ValueError(f"目标已存在，不会覆盖：{dst}")


def plan_renames(pairs: Iterable[Pair]) -> dict[Path, Path]:
    """Build a preview from the full current table, including manual pairings."""
    raw_paths, targets, origins, fingerprints = set(), {}, {}, {}
    for pair in pairs:
        raw, top, decision = pair.raw, pair.top, pair.decision
        if raw.path is None:
            raise ValueError("缺少底图路径，请重新匹配")
        raw_paths.add(raw.path.resolve())
        if not top or decision.excluded or decision.status in (MatchStatus.REJECTED, MatchStatus.UNMATCHED):
            continue
        if top.path is None:
            raise ValueError("缺少顶图路径，请重新匹配")
        src = top.path
        stem = raw.path.stem
        dst = src.with_name(stem + src.suffix)
        if origins.setdefault(src, raw.path) != raw.path:
            raise ValueError(f"同一顶图对应多张底图，请先调整匹配：{src}")
        if targets.setdefault(dst, src) != src:
            raise ValueError(f"多张顶图的目标名称相同：{dst}")
        for page in (raw, top):
            if fingerprints.setdefault(page.path, page.content_fingerprint) != page.content_fingerprint:
                raise ValueError(f"文件版本不一致，请重新匹配：{page.path}")
    moves = {src: dst for dst, src in targets.items() if src.name != dst.name}
    if any(p.resolve() in raw_paths for p in (*moves, *moves.values())):
        raise ValueError("顶图与底图路径冲突，不能修改底图")
    _check_paths(moves)
    return _RenamePlan(moves, fingerprints)


def _move(src: Path, dst: Path) -> None:
    # Path.rename replaces an existing target silently on POSIX, unlike Windows.
    if os.name == 'nt':
        _retry_nt_replace(lambda: src.rename(dst))
        return
    os.link(src, dst, follow_symlinks=False)
    try:
        src.unlink()
    except OSError:
        dst.unlink()
        raise


def apply_renames(plan: dict[Path, Path]) -> None:
    """Apply the original preview. Stage all sources first to support cycles."""
    if not isinstance(plan, _RenamePlan) or tuple(plan.items()) != plan.moves:
        raise ValueError("重命名计划已变化，请重新确认")
    if not plan:
        return
    _check_paths(plan)
    for path, fingerprint in plan.fingerprints.items():
        if digest(path) != fingerprint:
            raise ValueError(f"文件内容已变化，请重新匹配：{path}")
    staged = {src: src.with_name(f'.{uuid4().hex}.tmp') for src in plan}
    journal_path = plan.moves[0][0].parent / '.manga-remake-rename-journal.json'
    journal = {
        'version': 1,
        'entries': [
            {'source': str(src), 'temp': str(staged[src]), 'target': str(dst)}
            for src, dst in plan.moves
        ],
    }
    previous_journal = digest(journal_path) if journal_path.is_file() else None
    atomic(journal_path, json_bytes(journal), previous=previous_journal)
    undo = []
    try:
        for src, tmp in staged.items():
            _move(src, tmp)
            undo.append((tmp, src))
        for src, dst in plan.moves:
            _move(staged[src], dst)
            undo.append((dst, staged[src]))
    except OSError as exc:
        failures = []
        for current, original in reversed(undo):
            try:
                _move(current, original)
            except OSError as error:
                failures.append(f"{current} → {original}: {error}")
        log("error", "top_rename_failed", rollback_errors=len(failures))
        if failures:
            raise RenameRollbackError(
                f"重命名失败：{exc}。请手动恢复：" + "；".join(failures),
                failures=failures,
            ) from exc
        journal_path.unlink(missing_ok=True)
        raise OSError(f"重命名失败，已还原：{exc}") from exc
    journal_path.unlink(missing_ok=True)
    log("info", "top_rename_completed", files=len(plan))
