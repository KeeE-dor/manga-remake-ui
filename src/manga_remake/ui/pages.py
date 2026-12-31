"""Bounded inactive editor documents and verified project reads for navigation."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from ..application import batch
from ..domain.errors import EngineError
from ..editor import Document
from ..inference.manifest import resolve_models_dir
from ..storage.files import REGION, digest, log, open_project, project_path, read_json


@dataclass
class ReadyPage:
    key: tuple
    doc: Document
    state: str
    devices: tuple
    proof: tuple = ()
    diagnostics: tuple | None = None

    def size(self):
        d = self.doc
        arrays = (d.layers.base, d.layers.top, d.layers.review_text, d.layers.flattened,
                  d.auto, d.mask, d.composite)
        pixels = sum(a.nbytes for a in arrays if a is not None)
        history = sum(tile.nbytes for step in (*d.undo, *d.redo) for tile in step.values())
        return pixels + history

    def valid(self, key, pair):
        if self.key != key:
            return False
        batch._verify_inputs(batch.Job(pair))
        if self.doc.version != self.doc.layers.edit_version:
            return True  # The in-session edit takes precedence over disk.
        try:
            return all(path.is_file() and digest(path) == stamp for path, stamp in self.proof)
        except OSError:
            return False


class PageStore:
    """Only GUI code owns the LRU. Workers get a single inactive candidate."""
    def __init__(self, budget=256 << 20):
        self.budget = budget
        self.items = OrderedDict()
        self.used = 0

    def discard(self, pid):
        previous = self.items.pop(pid, None)
        if previous:
            self.used -= previous[1]

    def get(self, pid):
        record = self.items.get(pid)
        return record[0] if record else None

    def put(self, page, *, prefetch=False):
        if not page or not page.doc.raw.path:
            return
        pid = page.doc.raw.page_id
        size = page.size()
        # Speculative work must not evict an edited document.
        if prefetch and (pid in self.items or len(self.items) >= 4 or size + self.used > self.budget):
            return
        self.discard(pid)
        if size > self.budget:
            return
        while self.used + size > self.budget or len(self.items) >= 4:
            self.discard(next(iter(self.items)))
        self.items[pid] = page, size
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


def _read_verified(pair, key, cfg, root, models, cancelled):
    paths = batch._paths(pair, root, cfg, "render", "")
    project, receipt = paths["project"], paths["receipt"]
    if not receipt.is_file() or not project.is_file() or cancelled():
        return None
    if not all(p.resolve().is_relative_to(root) and not p.is_symlink() for p in (project, receipt)):
        return None
    receipt_hash = digest(receipt)
    record = read_json(receipt)
    if not record.get("complete") or record.get("version") != batch.VERSION:
        return None
    files = record.get("files")
    if not isinstance(files, dict) or files.get("project") != digest(project) or cancelled():
        return None
    if not _matches_source(project, pair):
        return None
    meta, layers = open_project(project)
    if cancelled() or meta.get("raw_sha256") != pair.raw.content_fingerprint:
        return None
    if meta.get("raw_region") != REGION[pair.raw.region] or record.get("key") != _project_key(pair, cfg, models, layers):
        return None
    proof = ((project, files["project"]), (receipt, receipt_hash))
    entry = ReadyPage(key, Document(layers, pair.raw, pair.top, meta), "reused", ("MRP",), proof)
    if not cancelled() and entry.valid(key, pair):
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
            mrp_digest = digest(mrp)
            meta, layers = open_project(mrp)
            if cancelled():
                return None
            if meta.get("raw_sha256") != pair.raw.content_fingerprint or meta.get("raw_region") != REGION[pair.raw.region]:
                continue
            doc = Document(layers, pair.raw, pair.top, meta)
            return ReadyPage(key, doc, "reused", ("MRP",), proof=((mrp, mrp_digest),))
        except (OSError, ValueError, EngineError, KeyError, TypeError) as exc:
            log("warning", "batch_editor_project_rejected", reason=type(exc).__name__)
    return None
