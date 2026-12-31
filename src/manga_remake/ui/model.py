"""Stable selection, manual decisions and asynchronous work, independent of Qt."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

from ..application.workflow import Pair, Workspace
from ..engines.match.manual import ManualPairs
from ..pipeline import CancelToken
from ..storage.files import config_dict, settings, digest, atomic, json_bytes, log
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
        return self.data.get(key, "")

    def _persist(self) -> None:
        tmp: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{uuid4().hex}.tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
            tmp = None
        except OSError as exc:
            log("warning", "path_cache_persist_failed", path=str(self.path), reason=type(exc).__name__)
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    def remember_folder(self, slot: str, folder: str) -> None:
        folder = folder.strip()
        if not folder:
            return
        p = Path(folder)
        parent = p.parent if p.parent != p else p
        self.data[slot] = folder
        self.data["last_dir"] = str(parent)
        self._persist()

    def remember_folders(self, values: dict[str, str]) -> None:
        changed = False
        last_folder = ""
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
            self._persist()

    def remember_file(self, key: str, file_path: str) -> None:
        file_path = file_path.strip()
        if not file_path:
            return
        self.data[key] = str(Path(file_path).parent)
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
