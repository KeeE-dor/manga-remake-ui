"""Durable recovery copies, serialized independently of inference."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4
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
    recovery: Path
    target: Path | None
    journaled: bool = False

    def write(self,token):
        data = project_bytes(self.layers,self.raw,self.top,metadata=self.metadata)
        if not self.journaled:
            atomic(self.recovery,data)
            self.journaled = True
        token.check_cancelled(PipelineStage.EXPORT)
        if self.target:
            atomic(self.target,data)
        return self.target or self.recovery


class Saves:
    def __init__(self,folder):
        self.folder = folder
        self.pool = ThreadPoolExecutor(1,"editor-save")
        self.pending = {}
        self.failed = {}
        self.last_path = None
        self.on_complete = None

    def submit(self,doc,target=None):
        doc.finish()
        key = (doc.id,doc.version,target)
        if key in self.pending:
            return
        if key in self.failed:
            return self.enqueue(key,self.failed.pop(key))
        path = self.folder/f"{doc.id}-{doc.version}-{uuid4().hex[:8]}.mrp"
        snapshot = Save(ref(doc),doc.freeze(),doc.raw,doc.top,doc.meta,path,target)
        self.enqueue(key,snapshot)

    def enqueue(self,key,item):
        token = CancelToken()
        self.pending[key] = (self.pool.submit(item.write,token),token,item)
        if self.on_complete is not None:
            self.pending[key][0].add_done_callback(self.on_complete)
        log("info","save_submitted",version=key[1],depth=len(self.pending))

    def retry(self):
        for key in list(self.failed):
            self.enqueue(key,self.failed.pop(key))

    def redirect(self, key, target):
        """Save the exact failed revision, even if its editor has since closed."""
        new_key = (*key[:2], target)
        if new_key in self.pending or target.exists():
            raise FileExistsError(target.name)
        item = self.failed.pop(key)
        if item.journaled and item.recovery.is_file():
            item = replace(item, target=target)
        else:
            # A different writable destination can itself be the durable copy.
            item = replace(item, recovery=target, target=None, journaled=False)
        self.enqueue(new_key, item)

    def _resolve_revision(self, key):
        for old in list(self.failed):
            if old[:2] == key[:2]:
                del self.failed[old]
                log("info", "failed_save_superseded", version=key[1])

    def poll(self,notify):
        for key,(future,token,item) in list(self.pending.items()):
            if not future.done():
                continue
            del self.pending[key]
            try:
                self.last_path = future.result()
            except Exception as exc:
                self.failed[key] = item
                log("error","save_failed",reason=type(exc).__name__,version=key[1])
                notify(f"保存失败 · {exc} · 可重试")
                continue
            if key[2] is not None:
                self._resolve_revision(key)
            doc = item.owner()
            if doc is not None:
                doc.confirm(key[1])
            log("info","save_complete",version=key[1])
            notify(f"已保存 v{key[1]} · {self.last_path.name}")
