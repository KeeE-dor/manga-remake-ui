"""Explicit project saves, serialized independently of inference."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from weakref import ref

from ..pipeline import CancelToken
from ..domain.errors import PipelineStage
from ..storage.files import atomic, log, project_bytes


@dataclass
class Save:
    owner: object
    layers: object
    raw: object
    top: object
    metadata: dict
    target: Path
    generation: int = field(default=0, kw_only=True)
    previous: str | None = field(default=None, kw_only=True)

    def write(self,token):
        data = project_bytes(self.layers,self.raw,self.top,metadata=self.metadata)
        token.check_cancelled(PipelineStage.EXPORT)
        atomic(self.target, data, previous=self.previous)
        return self.target


class Saves:
    def __init__(self):
        self.pool = ThreadPoolExecutor(1,"editor-save")
        self.pending = {}
        self.failed = {}
        self.last_path = None
        self.on_complete = None
        self.generation = 0

    def submit(self, doc, target, *, previous=None):
        doc.finish()
        key = (doc.id,doc.version,target)
        if key in self.pending:
            return
        if key in self.failed:
            item = self.failed[key]
            if previous is not None:
                item.previous = previous
            item.generation = self.generation
            self.enqueue(key, item)
            del self.failed[key]
            return
        snapshot = Save(ref(doc), doc.freeze(), doc.raw, doc.top, deepcopy(doc.meta),
                        target, generation=self.generation, previous=previous)
        self.enqueue(key,snapshot)

    def enqueue(self,key,item):
        token = CancelToken()
        self.pending[key] = (self.pool.submit(item.write,token),token,item)
        if self.on_complete is not None:
            self.pending[key][0].add_done_callback(self.on_complete)
        log("info","save_submitted",version=key[1],depth=len(self.pending))

    def retry(self):
        # A newer write may already be queued or finished but not yet polled.
        latest = {}
        for doc_id, version, target in (*self.pending, *self.failed):
            dest = (doc_id, target)
            latest[dest] = max(version, latest.get(dest, -1))
        for key in list(self.failed):
            doc_id, version, target = key
            if version == latest[doc_id, target] and key not in self.pending:
                self.enqueue(key, self.failed[key])
                del self.failed[key]

    def redirect(self, key, target, *, previous=None):
        """Save the exact failed revision, even if its editor has since closed."""
        new_key = (*key[:2], target)
        if new_key in self.pending or (previous is None and target.exists()):
            raise FileExistsError(target.name)
        item = self.failed[key]
        item = Save(item.owner, item.layers, item.raw, item.top, item.metadata,
                    target, generation=self.generation, previous=previous)
        self.enqueue(new_key, item)
        del self.failed[key]

    def resolve_revision(self, key):
        """Retire the saved revision or earlier revisions of this document at this target."""
        for old in list(self.failed):
            if old[:2] == key[:2] or (old[0] == key[0] and old[2] == key[2] and old[1] < key[1]):
                del self.failed[old]
                log("info", "failed_save_superseded", version=key[1])

    def poll(self,notify):
        for key,(future,token,item) in list(self.pending.items()):
            if not future.done():
                continue
            del self.pending[key]
            try:
                path = future.result()
            except Exception as exc:
                self.failed[key] = item
                if getattr(item, "generation", self.generation) != self.generation:
                    log("warning", "stale_save_failed", reason=type(exc).__name__, version=key[1])
                    continue
                log("error","save_failed",reason=type(exc).__name__,version=key[1])
                notify(f"保存失败 · {exc} · 可重试")
                continue
            if key[2] is not None:
                self.resolve_revision(key)
            if getattr(item, "generation", self.generation) != self.generation:
                log("info", "stale_save_completed", version=key[1])
                continue
            self.last_path = path
            doc = item.owner()
            if doc is not None:
                doc.confirm(key[1])
            log("info","save_complete",version=key[1])
            notify(f"已保存 v{key[1]} · {self.last_path.name}")
