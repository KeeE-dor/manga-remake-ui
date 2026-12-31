"""Viewport-aware thumbnail requests. All model/index operations stay on Qt."""
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
from PyQt6.QtCore import QModelIndex, QPersistentModelIndex

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..domain.types import CropRegion
from ..engines.match import load_rgb


def thumbnail_rgb(page, size):
    # Keep the full-resolution decoder and original split point for spreads.
    if page.region != CropRegion.FULL or page.path.suffix.lower() not in (".jpg", ".jpeg"):
        return load_rgb(page)
    data = page.path.read_bytes()
    if sha256(data).hexdigest() != page.content_fingerprint:
        raise EngineError(PipelineStage.MATCH, ErrorCode.INPUT_CHANGED, "Input changed since scan")
    with Image.open(BytesIO(data)) as image:
        image.draft("RGB", (size, size))
        return np.ascontiguousarray(image.convert("RGB"))


def visible_cells(cells):
    for view, persistent in cells:
        if not persistent.isValid() or not view.isVisible():
            continue
        index = QModelIndex(persistent)
        if index.model() is not view.model():
            index = view.model().mapFromSource(index)
        if index.isValid() and view.visualRect(index).intersects(view.viewport().rect()):
            yield view, index


class Requests:
    """Only submit work when a decoder is free. Recheck visibility at dispatch."""
    def __init__(self):
        self.waiting = OrderedDict()
        self.cells = {}

    def watch(self, key, view, index):
        self.cells.setdefault(key, set()).add((view, QPersistentModelIndex(index)))

    def offer(self, key, page):
        self.waiting[key] = page
        self.waiting.move_to_end(key)
        if len(self.waiting) > 64:
            dropped, _ = self.waiting.popitem(last=False)
            self.cells.pop(dropped, None)

    def take(self):
        while self.waiting:
            key, page = self.waiting.popitem()
            cells = self.cells.get(key)
            if not cells or any(visible_cells(cells)):
                return key, page
            del self.cells[key]
        return None

    def complete(self, key):
        for view, index in visible_cells(self.cells.pop(key, ())):
            view.viewport().update(view.visualRect(index))
