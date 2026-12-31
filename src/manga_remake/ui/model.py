"""Stable selection, manual decisions and asynchronous work, independent of Qt."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from time import monotonic

from ..application.workflow import Pair, Workspace
from ..engines.match.manual import ManualPairs
from ..pipeline import CancelToken
from ..storage.files import config_dict, settings, digest, atomic, json_bytes
from .worker_proc import RemoteWorkspace


class Pairs:
    def __init__(self):
        self.pins = ManualPairs()
        self.auto = {}
        self.pages = []
        self.tops = {}
        self.rows = []

    def install(self, pairs, tops):
        self.tops = {t.page_id:t for t in tops}
        self.pages = [p.raw for p in pairs]
        self.auto = {p.raw.page_id:p for p in pairs}
        self.refresh()

    def refresh(self):
        active = self.pins.active(self.pages, self.tops.values())
        self.rows = []
        for page in self.pages:
            pin = active.get(page.page_id)
            pair = self.auto[page.page_id]
            if pin:
                pair = Pair(page, self.tops.get(pin.matched_page), pin)
            self.rows.append(pair)

    def occupants(self, top_page_id, exclude_row: int = -1) -> list[int]:
        if top_page_id is None:
            return []
        result = []
        for idx, pair in enumerate(self.rows):
            if idx == exclude_row or not pair.top:
                continue
            pid = pair.top.page_id
            if pid == top_page_id or (
                isinstance(top_page_id, str)
                and top_page_id in (pid.relative_path, str(pid))
            ):
                result.append(idx)
        return result

    def choose(self, row, action, target=None, reuse=False, transfer=False, swap=False):
        pair = self.rows[row]
        page = pair.raw.page_id
        if action in ("unlock", "restore"):
            self.pins.unlock(page)
        elif action == "exclude":
            self.pins.clear(page, exclude=True)
        elif action == "unpair":
            self.pins.clear(page, exclude=False)
        else:
            self._choose_pair(row, pair, page, action, target, reuse, transfer, swap)
        self.refresh()

    def _choose_pair(self, row, pair, page, action, target, reuse, transfer, swap):
        if target is None and pair.top:
            target = pair.top.page_id
        decisions = [p.decision for p in self.rows]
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


_PREVIEW_TASKS = frozenset({"preview", "dry_run", "ab_compare"})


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
        self.stale = []
        self.progress = ""

    def _new_workspace(self, cfg):
        if self.worker_mode == "inproc":
            return Workspace(cfg, self.models)
        return RemoteWorkspace(cfg, self.models, extensions=self.extensions)

    def submit(self, name, cfg, run, done):
        if self.current:
            if self.current[0] not in _PREVIEW_TASKS or name not in _PREVIEW_TASKS:
                return False
            self.stale.append((self.current[0], self.current[1]))
            self.cancel()
        token = CancelToken()
        self.progress = f"{name}  1/1"
        position = (1,1)
        def notify(stage, i=None, total=None):
            nonlocal position
            if i is not None:
                position = (i,total)
            i,total = position
            if not token.is_cancelled():
                self.progress = f"{stage}   {i}/{total}"
        def task():
            if self.work is None or self.work.runner.config.resource != cfg.resource:
                if self.work:
                    self.work.close()
                self.work = self._new_workspace(cfg)
            self.work.runner.config = cfg
            self.work.runner.progress = notify
            return run(self.work, token, notify)
        self.current = (name, self.pool.submit(task), token, done, monotonic())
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
        self.pool.submit(lambda: self.work.close() if self.work else None)
        self.pool.shutdown(wait=False)
