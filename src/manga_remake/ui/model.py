"""Stable selection, manual decisions and asynchronous work, independent of Qt."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from ..application.workflow import Pair, Workspace
from ..engines.match.manual import ManualPairs
from ..pipeline import CancelToken
from ..storage.files import config_dict, settings, digest, atomic, json_bytes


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

    def choose(self, row, action, target=None, reuse=False):
        pair = self.rows[row]
        page = pair.raw.page_id
        if action == "unlock":
            self.pins.unlock(page)
        elif action == "exclude":
            self.pins.clear(page, exclude=True)
        else:
            if target is None and pair.top:
                target = pair.top.page_id
            self.pins.pair(page, target, decisions=[p.decision for p in self.rows], reuse=reuse)
        self.refresh()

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


class Tasks:
    """One inference owner. A newer preview supersedes only another preview."""
    def __init__(self, models):
        self.pool = ThreadPoolExecutor(1, "pipeline")
        self.models = models
        self.work = self.current = None
        self.stale = []
        self.progress = ""

    def submit(self, name, cfg, run, done):
        if self.current:
            if self.current[0] != "preview" or name != "preview":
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
                self.work = Workspace(cfg, self.models)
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
