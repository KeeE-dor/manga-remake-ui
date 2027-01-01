"""Bounded inactive editor documents and verified project reads for navigation."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from time import monotonic
from pathlib import Path
from types import SimpleNamespace

from ..application import batch
from ..domain.errors import EngineError
from ..editor import Document
from ..inference.manifest import resolve_models_dir
from ..storage.files import REGION, digest, log, open_project, project_path


def file_versions(paths):
    """Local, session-only hint. Never used to authorize an export or a write."""
    versions = []
    for path in paths:
        if path is None:
            return ()
        st = path.stat()
        versions.append((path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(versions)


def memory_budget():
    """Limit inactive documents to at most one quarter of available physical RAM."""
    mib = 1 << 20
    try:
        if os.name == "nt":
            import ctypes
            # MEMORYSTATUSEX: two DWORDs followed by seven DWORDLONGs.
            class Memory(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                            ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                            ("rest", ctypes.c_uint64 * 5)]
            mem = Memory()
            mem.length = ctypes.sizeof(mem)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                return 256 * mib
            total, available = mem.total, mem.available
        else:
            unit = os.sysconf("SC_PAGE_SIZE")
            total = os.sysconf("SC_PHYS_PAGES") * unit
            available = os.sysconf("SC_AVPHYS_PAGES") * unit
    except (AttributeError, ValueError, OSError):
        return 256 * mib
    gib = total / (1 << 30)
    cap = 384 if gib < 12 else 768 if gib < 24 else 1536 if gib < 48 else 2048
    return max(0, min(cap * mib, available // 4))


@dataclass
class ReadyPage:
    key: tuple
    doc: Document
    state: str
    devices: tuple
    proof: tuple = ()
    diagnostics: tuple | None = None
    versions: tuple = ()

    def paths(self):
        return (self.doc.raw.path, self.doc.top.path if self.doc.top else None,
                *(path for path, _ in self.proof))

    def size(self):
        d = self.doc
        arrays = (d.layers.base, d.layers.top, d.layers.mask, d.layers.review_text, d.layers.flattened,
                  d.auto, d.mask, d.composite)
        pixels = sum({id(a): a.nbytes for a in arrays if a is not None}.values())
        history = sum(tile.nbytes for step in (*d.undo, *d.redo) for tile in step.values())
        levels = getattr(d, "display_levels", {})
        return pixels + history + sum(img.sizeInBytes() for images in levels.values() for img in images)

    def valid(self, key, pair):
        if self.key != key:
            return False
        try:
            current = file_versions(self.paths())
        except OSError:
            current = ()
        if current and self.versions == current:
            return True
        batch._verify_inputs(batch.Job(pair))
        if self.doc.version != self.doc.layers.edit_version:
            return True  # The in-session edit takes precedence over disk.
        try:
            valid = all(path.is_file() and digest(path) == stamp for path, stamp in self.proof)
            if valid and current and current == file_versions(self.paths()):
                self.versions = current
            return valid
        except OSError:
            return False


class PageStore:
    """Only GUI code owns the LRU. Workers get a single inactive candidate."""
    def __init__(self, budget=None):
        self.adaptive = budget is None
        self.budget = memory_budget() if self.adaptive else budget
        self.next_check = monotonic() + 2
        self.items = OrderedDict()
        self.used = 0

    def discard(self, pid):
        previous = self.items.pop(pid, None)
        if previous:
            self.used -= previous[1]

    def get(self, pid):
        record = self.items.get(pid)
        if record:
            self.items.move_to_end(pid)
            return record[0]
        return None

    def put(self, page, *, prefetch=False, protect=()):
        if not page or not page.doc.raw.path:
            return
        if self.adaptive and monotonic() >= self.next_check:
            self.budget = memory_budget()
            self.next_check = monotonic() + 2
        pid = page.doc.raw.page_id
        if prefetch and pid in self.items:
            return
        size = page.size()
        if not prefetch:
            self.discard(pid)
        # Keep the next page ahead of more distant guesses. When the automatic
        # cache fills, a cold, clean page may make room for the next read.
        victims = sorted(self.items, key=lambda k: (
            self.items[k][0].doc.version != self.items[k][0].doc.layers.edit_version,
            not self.items[k][2]))
        for key in victims:
            if self.used + size <= self.budget and len(self.items) < 16:
                break
            old, _, speculative = self.items[key]
            if key in protect or old.doc.dirty:
                continue
            if prefetch and (old.doc.version != old.doc.layers.edit_version
                             or (not self.adaptive and not speculative)):
                continue
            if size <= self.budget or self.used > self.budget:
                self.discard(key)
        if self.used + size <= self.budget and len(self.items) < 16:
            self.items[pid] = page, size, prefetch
            self.used += size


def _project_key(pair, cfg, models, layers):
    # Reuse the exact batch config/model and input signature. No output probes or writes.
    work = SimpleNamespace(models=resolve_models_dir(models), runner=SimpleNamespace(config=cfg))
    key = batch._key(pair, batch._signature(work, "render"))
    if layers.edit_version:
        stamp = sha256(layers.mask).hexdigest() + sha256(layers.top).hexdigest()
        key = sha256((key + stamp).encode()).hexdigest()
    return key


def _matches_source(project, pair):
    # Automatic prefetch must not follow an unrelated raw_path from an MRP.
    with project.open("rb") as stream:
        if stream.read(4) != b"MRP1":
            return False
        length = int.from_bytes(stream.read(4), "little")
        if not 0 < length <= 1 << 20:
            return False
        lines = stream.read(length).decode().splitlines()
    header = dict(line.split("=", 1) for line in lines if "=" in line)
    return (Path(header.get("raw_path", "")) == pair.raw.path.resolve()
            and header.get("raw_sha256") == pair.raw.content_fingerprint
            and header.get("raw_region") == REGION[pair.raw.region])


def _read_verified(pair, key, cfg, root, models, cancelled, *, browsing=False):
    paths = batch._paths(pair, root, cfg, "render", "")
    project, receipt = paths["project"], paths["receipt"]
    if not receipt.is_file() or not project.is_file() or cancelled():
        return None
    if not all(p.resolve().is_relative_to(root) and not p.is_symlink() for p in (project, receipt)):
        return None
    sources = (pair.raw.path, pair.top.path, project, receipt)
    before = file_versions(sources)
    data = receipt.read_bytes()
    receipt_hash = sha256(data).hexdigest()
    record = json.loads(data.decode("utf-8-sig"))
    if not isinstance(record, dict) or not record.get("complete") or record.get("version") != batch.VERSION:
        return None
    files = record.get("files")
    if not isinstance(files, dict) or not isinstance(files.get("project"), str) or cancelled():
        return None
    if not _matches_source(project, pair):
        return None
    meta, layers = open_project(project, expected_digest=files["project"], expected_raw=pair.raw)
    if cancelled() or meta.get("raw_sha256") != pair.raw.content_fingerprint:
        return None
    if meta.get("raw_region") != REGION[pair.raw.region]:
        return None
    if browsing:
        # Explicit browsing can open a prior preset. Keep receipt and source checks.
        if not record.get("key") or not meta.get("top_path") or Path(meta["top_path"]) != pair.top.path.resolve():
            return None
    elif record.get("key") != _project_key(pair, cfg, models, layers):
        return None
    proof = ((project, files["project"]), (receipt, receipt_hash))
    entry = ReadyPage(key, Document(layers, pair.raw, pair.top, meta), "reused", ("MRP",), proof)
    if cancelled() or digest(pair.top.path) != pair.top.content_fingerprint:
        return None
    if not cancelled() and before == file_versions(sources):
        entry.versions = before
        return entry
    return None


def read_saved(pair, key, cfg, output, models, cancelled):
    if not output or not pair.raw.path or not pair.top.path or cancelled():
        return None
    try:
        return _read_verified(pair, key, cfg, Path(output).resolve(), models, cancelled)
    except (OSError, ValueError, EngineError, KeyError, TypeError) as exc:
        log("warning", "preview_project_rejected", reason=type(exc).__name__)
        return None


def browse_project(pair, key, cfg, output, models, cancelled):
    """Use the same current/legacy paths as the queue. Never render on a read failure."""
    if not output or cancelled():
        return None, "missing"
    try:
        root = Path(output).resolve()
        project = project_path(root, pair.raw)
        if not project.is_file():
            return None, "missing"
        paths = batch._paths(pair, root, cfg, "render", "")
        if project == paths["project"] and paths["receipt"].is_file():
            page = _read_verified(pair, key, cfg, root, models, cancelled, browsing=True)
        else:
            page = read_existing_project(pair, key, output, cancelled)
    except (OSError, ValueError, EngineError, KeyError, TypeError) as exc:
        log("warning", "editor_project_lookup_failed", reason=type(exc).__name__)
        return None, "rejected"
    if page is None and not cancelled():
        log("warning", "editor_project_load_failed", reason="project_rejected")
        return None, "rejected"
    return page, "mrp"


def read_existing_project(pair, key, output, cancelled, *, mrp_hint=None):
    """Open an existing page .mrp directly when verified receipt matching differs (e.g. preset switched)."""
    if not output or not pair.raw.path or cancelled():
        return None
    root = Path(output).resolve()
    candidates = [Path(mrp_hint)] if mrp_hint is not None else []
    candidates.append(project_path(root, pair.raw))
    for mrp in candidates:
        if cancelled():
            return None
        try:
            if not mrp.is_file() or mrp.is_symlink() or not mrp.resolve().is_relative_to(root):
                continue
            if not _matches_source(mrp, pair):
                continue
            if not pair.top or not pair.top.path:
                continue
            sources = (pair.raw.path, pair.top.path, mrp)
            before = file_versions(sources)
            mrp_digest = digest(mrp)
            meta, layers = open_project(mrp, expected_digest=mrp_digest, expected_raw=pair.raw)
            if cancelled():
                return None
            if not meta.get("top_path") or Path(meta["top_path"]) != pair.top.path.resolve():
                continue
            if digest(pair.top.path) != pair.top.content_fingerprint or before != file_versions(sources):
                continue
            doc = Document(layers, pair.raw, pair.top, meta)
            return ReadyPage(key, doc, "reused", ("MRP",), proof=((mrp, mrp_digest),), versions=before)
        except (OSError, ValueError, EngineError, KeyError, TypeError) as exc:
            log("warning", "batch_editor_project_rejected", reason=type(exc).__name__)
    return None
