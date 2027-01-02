"""Stable selection, manual decisions and asynchronous work, independent of Qt."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
from time import monotonic
from uuid import uuid4

from ..application.workflow import Pair, Workspace
from ..engines.match.assignment import assign, simple_match
from ..engines.match.engine import preserve_locks
from ..engines.match.manual import ManualPairs
from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..domain.types import MatchStatus
from ..pipeline import CancelToken
from ..pipeline.operations import Steps
from ..storage.files import config_dict, settings, digest, atomic, json_bytes, log
from .worker_proc import RemoteWorkspace


class Pairs:
    def __init__(self):
        self.pins = ManualPairs()
        # Candidate choices are fixed for the solver, but may still be edited
        # by the user. Only an explicit lock forbids a subsequent swap/transfer.
        self.editable_pins = set()
        self.reused_tops = {}
        self.auto = {}
        self.pages = []
        self.tops = {}
        self._rows = []
        self._occ_index = None
        self.matrix = None
        self.simple_strategy = None

    @property
    def rows(self):
        return self._rows

    @rows.setter
    def rows(self, value):
        self._rows = list(value) if not isinstance(value, list) else value
        self._occ_index = None

    def install(self, pairs, tops, matrix=None):
        self.tops = {t.page_id:t for t in tops}
        self.pages = [p.raw for p in pairs]
        self.auto = {p.raw.page_id:p for p in pairs}
        self.matrix = matrix
        self.simple_strategy = None
        if matrix is not None:
            matrix.setflags(write=False)
            self._columns = {pid: j for j, pid in enumerate(self.tops)}
        self.refresh()

    def remove_pages(self, removed):
        self.editable_pins.difference_update(removed)
        for pid in removed:
            self.reused_tops.pop(pid, None)
        keep = [i for i, page in enumerate(self.pages) if page.page_id not in removed]
        if self.matrix is not None:
            self.matrix = self.matrix[keep]
            self.matrix.setflags(write=False)
        self.pages = [self.pages[i] for i in keep]
        self.refresh()

    def targets(self, indices=None):
        rows = self.rows if indices is None else (self.rows[i] for i in indices)
        return tuple(p for p in rows if p.top is not None and not p.decision.excluded)

    def assignment(self, config, threshold, token=None):
        """Snapshot immutable inputs for a preview or commit, without any image IO."""
        raw, tops = tuple(self.pages), tuple(self.tops.values())
        locks = self.pins.active(raw, tops)
        matrix = self.matrix
        steps = Steps(config, token, PipelineStage.MATCH)

        strategy = self.simple_strategy

        def solve():
            if matrix is None and strategy in ("name", "order"):
                result = steps.run("match.simple", simple_match, raw, tops, strategy, locks)
                return preserve_locks(raw, result, locks)
            options = dict(one_to_one=config.matching.use_hungarian_matching, locks=locks, cancel_token=token)
            if "match.assign" in steps.bound:
                result = steps.run("match.assign", assign, raw, tops, matrix, threshold, **options)
            else:
                result = assign(raw, tops, matrix, threshold, **options)
            return preserve_locks(raw, result, locks)

        return solve

    def apply_assignment(self, decisions):
        for page, decision in zip(self.pages, decisions, strict=True):
            if not decision.locked:
                self.auto[page.page_id] = Pair(page, self.tops.get(decision.matched_page), decision)
        self.refresh()

    def refresh(self):
        active = self.pins.active(self.pages, self.tops.values())
        rows = []
        for page in self.pages:
            pin = active.get(page.page_id)
            pair = self.auto[page.page_id]
            if pin:
                manual = pin.matched_page is not None and page.page_id in self.editable_pins
                pair = Pair(page, self.tops.get(pin.matched_page), pin, manual)
            rows.append(pair)
        self.rows = rows

    def simple_rows(self, scores, threshold):
        """Filter original name/order pairs without shifting subsequent pages."""
        from numpy import float32

        reserved = {p.top.page_id for p in self.rows if p.top and p.decision.locked
                    and self.reused_tops.get(p.raw.page_id) != p.top.page_id}
        result = []
        for i, row in enumerate(self.rows):
            original = self.auto[row.raw.page_id]
            if row.decision.locked or not original.top:
                result.append(row)
                continue
            score = scores.get(i)
            if original.top.page_id in reserved:
                reason = "原顶图已被手动占用"
            elif score is not None and float32(score) < float32(threshold):
                reason = f"低于匹配阈值（{score:.2%} < {threshold:.2%}）"
            else:
                result.append(original)
                continue
            decision = original.decision.auto(row.raw.page_id, None, None,
                                              status=MatchStatus.UNMATCHED, reason=reason)
            result.append(Pair(row.raw, None, decision))
        return result

    def _occupant_index(self):
        if (
            self._occ_index is None
            or self._occ_index[2] != id(self._rows)
            or self._occ_index[3] != len(self._rows)
        ):
            by_pid, by_str = {}, {}
            for idx, pair in enumerate(self._rows):
                if not pair.top:
                    continue
                pid = pair.top.page_id
                by_pid.setdefault(pid, []).append(idx)
                rel = pid.relative_path
                text = str(pid)
                by_str.setdefault(rel, []).append(idx)
                if text != rel:
                    by_str.setdefault(text, []).append(idx)
            self._occ_index = (by_pid, by_str, id(self._rows), len(self._rows))
        return self._occ_index[0], self._occ_index[1]

    def occupants(self, top_page_id, exclude_row: int = -1) -> list[int]:
        if top_page_id is None:
            return []
        by_pid, by_str = self._occupant_index()
        matches = by_str.get(top_page_id, ()) if isinstance(top_page_id, str) else by_pid.get(top_page_id, ())
        if exclude_row < 0:
            return list(matches)
        return [idx for idx in matches if idx != exclude_row]

    def choose(self, row, action, target=None, reuse=False, transfer=False, swap=False):
        pair = self.rows[row]
        page = pair.raw.page_id
        if action in ("unlock", "restore"):
            self.pins.unlock(page)
            if self.auto[page].decision.locked:
                top = pair.top
                status = MatchStatus.CONFIRMED if top else MatchStatus.UNMATCHED
                decision = pair.decision.auto(page, top.page_id if top else None, None, status=status)
                self.auto[page] = Pair(pair.raw, top, decision)
            restored = self.auto[page]
            if restored.top and self.occupants(restored.top.page_id, exclude_row=row):
                decision = restored.decision.auto(page, None, None, candidates=restored.decision.candidates,
                                                  status=MatchStatus.UNMATCHED, reason="原顶图已被占用")
                self.auto[page] = Pair(pair.raw, None, decision)
        elif action == "exclude":
            self.pins.clear(page, exclude=True)
        elif action == "unpair":
            self.pins.clear(page)
        else:
            self._choose_pair(row, pair, page, action, target, reuse, transfer, swap)
        if action == "replace" and reuse:
            self.reused_tops[page] = target
        elif action != "lock":
            self.reused_tops.pop(page, None)
        self.editable_pins.discard(page)
        self.refresh()

    def explicitly_locked(self, row):
        pair = self.rows[row]
        return pair.explicit_lock

    def _choose_pair(self, row, pair, page, action, target, reuse, transfer, swap):
        if target is None and pair.top:
            target = pair.top.page_id
        decisions = [p.decision for p in self.rows]
        if action == "lock" and pair.top and pair.top.page_id == target:
            reuse = True
        if action == "replace" and (swap or transfer):
            if any(self.explicitly_locked(i) for i in self.occupants(target, exclude_row=row)):
                raise ValueError("该顶图已被锁定，请先解锁占用页，或选择复用")
        if action == "replace" and swap:
            owners = self.occupants(target, exclude_row=row)
            if len(owners) == 1:
                self.pins.swap(page, self.rows[owners[0]].raw.page_id, decisions)
                return
            if len(owners) > 1:
                raise ValueError("Target occupied by multiple pages; cannot swap")
        if action == "replace" and transfer:
            self.pins.pair(page, target, decisions=decisions, transfer=True)
            return
        self.pins.pair(page, target, decisions=decisions, reuse=reuse)

    def confirm_candidate(self, row, target, *, reuse=False, transfer=False, swap=False):
        if self.explicitly_locked(row):
            raise ValueError("当前页已锁定，请先解锁再换图")
        affected = [row]
        if transfer or swap:
            affected.extend(self.occupants(target, exclude_row=row))
        self.choose(row, "replace", target, reuse=reuse, transfer=transfer, swap=swap)
        self.editable_pins.update(self.rows[i].raw.page_id for i in affected)
        self.refresh()

    def matrix_score(self, row, top):
        return float(self.matrix[row, self._columns[top.page_id]])

    def candidates(self, row):
        scores = {c.page_id:c.score for c in self.auto[self.rows[row].raw.page_id].decision.candidates}
        return sorted(((p,scores.get(p.page_id)) for p in self.tops.values()),
                      key=lambda t: -t[1] if t[1] is not None else 2)


class Preferences:
    def __init__(self, path):
        self.path = Path(path)
        self.previous = digest(self.path) if self.path.exists() else None
        self.cfg, self.original = settings(self.path)
        self.ui = dict(self.original.get("desktop", {}))

    def save(self, cfg, ui):
        import hashlib
        data = config_dict(cfg, self.original)
        data["desktop"] = ui
        encoded = json_bytes(data)
        atomic(self.path, encoded, self.previous)
        self.previous = hashlib.sha256(encoded).hexdigest()
        self.cfg, self.ui, self.original = cfg, ui, data


def existing_dir(value: str | None) -> str:
    """Walk value up through its parents until an existing directory is found."""
    text = (value or "").strip()
    if not text:
        return ""
    try:
        current = Path(text)
        for candidate in (current, *current.parents):
            if candidate.is_dir():
                return str(candidate)
    except OSError:
        return ""
    return ""


class PathCache:
    """Persistent cache for last-opened folder slots and file dialog directories."""

    FOLDER_SLOTS = ("raw_dir", "candidate_dir", "output_root")

    def __init__(self, path: Path):
        self.path = Path(path)
        self._io_lock = threading.Lock()
        self._data_lock = threading.Lock()
        self._rev: int = 0
        self._persisted_rev: int = 0
        self.data: dict[str, str] = self._load()

    def _load(self) -> dict[str, str]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            log("warning", "path_cache_corrupt", path=str(self.path), reason=type(exc).__name__)
            return {}
        if not isinstance(raw, dict):
            log("warning", "path_cache_corrupt", path=str(self.path), reason=type(raw).__name__)
            return {}
        return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}

    def get(self, key: str) -> str:
        with self._data_lock:
            return self.data.get(key, "")

    def snapshot(self) -> tuple[int, str]:
        with self._data_lock:
            return self._rev, json.dumps(self.data, ensure_ascii=False, indent=2)

    def persist_snapshot(self, text: str, rev: int | None = None) -> bool:
        with self._io_lock:
            with self._data_lock:
                current_rev = self._rev
            if rev is not None and (rev < current_rev or rev <= self._persisted_rev):
                return False
            tmp: Path | None = None
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{uuid4().hex}.tmp")
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, self.path)
                tmp = None
            except OSError as exc:
                log("warning", "path_cache_persist_failed", path=str(self.path), reason=type(exc).__name__)
                return False
            finally:
                if tmp is not None:
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
            if rev is not None and rev > self._persisted_rev:
                self._persisted_rev = rev
            return True

    def _persist(self) -> None:
        rev, text = self.snapshot()
        self.persist_snapshot(text, rev=rev)

    def remember_folder(self, slot: str, folder: str) -> None:
        folder = folder.strip()
        if not folder:
            return
        p = Path(folder)
        parent = p.parent if p.parent != p else p
        with self._data_lock:
            self.data[slot] = folder
            self.data["last_dir"] = str(parent)
            self._rev += 1
        self._persist()

    def remember_folders(self, values: dict[str, str], *, persist: bool = True) -> bool:
        changed = False
        last_folder = ""
        with self._data_lock:
            for slot, raw_val in values.items():
                folder = raw_val.strip()
                if not folder:
                    continue
                if self.data.get(slot) != folder:
                    self.data[slot] = folder
                    changed = True
                last_folder = folder
            if last_folder:
                p = Path(last_folder)
                parent = str(p.parent if p.parent != p else p)
                if self.data.get("last_dir") != parent:
                    self.data["last_dir"] = parent
                    changed = True
            if changed:
                self._rev += 1
        if changed and persist:
            self._persist()
        return changed

    def remember_file(self, key: str, file_path: str) -> None:
        file_path = file_path.strip()
        if not file_path:
            return
        with self._data_lock:
            self.data[key] = str(Path(file_path).parent)
            self._rev += 1
        self._persist()

    def folder_start_dir(self, slot: str, current: str = "", siblings: tuple[str, ...] = ()) -> str:
        for candidate in (current, self.data.get(slot)):
            found = existing_dir(candidate)
            if found:
                return found
        for sib in siblings:
            cleaned = sib.strip()
            if not cleaned:
                continue
            found = existing_dir(str(Path(cleaned).parent))
            if found:
                return found
        return existing_dir(self.data.get("last_dir"))

    def mrp_start_dir(self, output_root: str = "") -> str:
        found = existing_dir(self.data.get("last_mrp_dir"))
        if found:
            return found
        root = output_root.strip()
        if root:
            projects_dir = Path(root) / "remake" / "remake_projects"
            try:
                if projects_dir.is_dir():
                    return str(projects_dir)
            except OSError:
                pass
            found = existing_dir(root)
            if found:
                return found
        return existing_dir(self.data.get("last_dir"))

    def file_start_dir(self, output_root: str = "") -> str:
        for candidate in (self.data.get("last_file_dir"), output_root, self.data.get("last_dir")):
            found = existing_dir(candidate)
            if found:
                return found
        return ""

    @staticmethod
    def dialog_file_target(base_dir: str, filename: str) -> str:
        return str(Path(base_dir) / filename) if base_dir else filename


_PREVIEW_TASKS = frozenset({"preview"})


class Tasks:
    """One inference owner. Preview-like tasks supersede only each other, never batch/export."""
    def __init__(self, models, worker_mode=None, *, extensions=()):
        self.pool = ThreadPoolExecutor(1, "pipeline")
        self.models = models
        self.extensions = tuple(extensions)
        self.worker_mode = (
            worker_mode or os.environ.get("MANGA_UI_WORKER_MODE") or "process"
        ).strip().lower()
        self.work = self.current = None
        self._work_lock = threading.Lock()
        self._score_cond = threading.Condition(self._work_lock)
        self._score_refs: dict[int, int] = {}
        self._closed = False
        self.stale = []
        self.progress = ""

    def _new_workspace(self, cfg):
        if self.worker_mode == "inproc":
            return Workspace(cfg, self.models)
        return RemoteWorkspace(cfg, self.models, extensions=self.extensions)

    def is_busy(self) -> bool:
        return self.current is not None

    def score_workspace(self, cfg) -> RemoteWorkspace | None:
        if self.worker_mode != "process":
            return None
        with self._work_lock:
            if self._closed:
                return None
            if self.work is None:
                self.work = self._new_workspace(cfg)
            return self.work if isinstance(self.work, RemoteWorkspace) else None

    @contextmanager
    def use_score_workspace(self, cfg):
        work = None
        with self._work_lock:
            if not self._closed and self.worker_mode == "process":
                if self.work is None:
                    self.work = self._new_workspace(cfg)
                if isinstance(self.work, RemoteWorkspace):
                    work = self.work
                    key = id(work)
                    self._score_refs[key] = self._score_refs.get(key, 0) + 1
        try:
            yield work
        finally:
            if work is not None:
                with self._score_cond:
                    key = id(work)
                    count = self._score_refs.get(key, 0) - 1
                    if count <= 0:
                        self._score_refs.pop(key, None)
                        self._score_cond.notify_all()
                    else:
                        self._score_refs[key] = count

    def submit(self, name, cfg, run, done, *, preview_read=None):
        if self._closed:
            return False
        if self.current:
            if self.current[0] not in _PREVIEW_TASKS or name not in _PREVIEW_TASKS:
                return False
            self.stale.append((self.current[0], self.current[1]))
            self.cancel()
        token = CancelToken()
        self.progress = f"{name}  1/1"
        self.match_progress = ('', 0, 0, '')
        position = (1,1)
        def notify(stage, i=None, total=None):
            nonlocal position
            if i is not None:
                position = (i,total)
            i,total = position
            if not token.is_cancelled():
                if name == 'match' and stage.startswith('match:'):
                    label, _, filename = stage[6:].partition(':')
                    self.match_progress = (label, i, total, filename)
                    stage = label
                self.progress = f"{stage}   {i}/{total}"
        def task():
            old_work = None
            with self._score_cond:
                if self._closed:
                    raise EngineError(PipelineStage.ALIGN, ErrorCode.CANCELLED, "任务队列已关闭")
                if self.work is None or self.work.runner.config.resource != cfg.resource:
                    old_work = self.work
                    self.work = self._new_workspace(cfg)
                work = self.work
                work.runner.config = cfg
                work.runner.progress = notify
                if old_work is not None:
                    key = id(old_work)
                    while self._score_refs.get(key, 0) > 0 and not self._closed:
                        self._score_cond.wait(timeout=0.1)
                closed = self._closed
            if old_work is not None:
                if closed and isinstance(old_work, RemoteWorkspace):
                    old_work.abort()
                else:
                    old_work.close()
            if closed:
                if isinstance(work, RemoteWorkspace):
                    work.abort()
                raise EngineError(PipelineStage.ALIGN, ErrorCode.CANCELLED, "任务队列已关闭")
            return run(work, token, notify)
        if preview_read is None:
            future = self.pool.submit(task)
        else:
            # Reads do not use the live inference workspace. A slow superseded
            # render must not hold up an already prepared page.
            executor, read = preview_read
            future = executor.submit(read, token)
        self.current = (name, future, token, done, monotonic())
        return True

    def drain_stale(self):
        """Release completed superseded futures without altering active task state."""
        errors = []
        still_running = []
        for name, future in self.stale:
            if not future.done():
                still_running.append((name, future))
                continue
            if future.cancelled():
                continue
            exc = future.exception()
            if exc is not None:
                errors.append((name, exc))
        self.stale = still_running
        return errors

    def cancel(self):
        if self.current:
            self.current[2].cancel()
            self.current[1].cancel()

    def close(self):
        self.cancel()
        self.stale.clear()
        with self._score_cond:
            self._closed = True
            work, self.work = self.work, None
            self._score_cond.notify_all()
        if work is not None:
            if isinstance(work, RemoteWorkspace):
                work.abort()
            else:
                self.pool.submit(work.close)
        self.pool.shutdown(wait=False)
