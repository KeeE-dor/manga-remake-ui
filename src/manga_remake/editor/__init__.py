"""Mask edits are deltas over a fixed geometry, never transferred between renders."""
from dataclasses import replace
from uuid import uuid4

import cv2
import numpy as np

from ..storage.files import opaque_mask

TILE = 256


def _soft_alpha(shape, origin, a, b, radius, hardness):
    """Compute smoothstep [0, 1] falloff weights to segment (a, b) inside a tile."""
    th, tw = shape
    x, y = origin
    px = np.arange(x, x + tw, dtype=np.float32)[None, :] - a[0]
    py = np.arange(y, y + th, dtype=np.float32)[:, None] - a[1]
    dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
    len2 = dx * dx + dy * dy
    if len2 > 0.0:
        t = np.clip((px * dx + py * dy) / len2, 0.0, 1.0)
        px = px - t * dx
        py = py - t * dy
    dist = np.sqrt(px * px + py * py)
    inner = radius * (max(0, hardness) / 100.0)
    span = max(1e-6, float(radius) - inner)
    u = np.clip((dist - inner) / span, 0.0, 1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)


class Document:
    def __init__(self, layers, raw, top=None, meta=None, budget=64 << 20):
        self.layers, self.raw, self.top = layers, raw, top
        self.meta = dict(meta or {})
        self.id = uuid4().hex
        self.auto = opaque_mask(layers)
        self.mask = self.auto
        self.composite = layers.flattened
        self._cow = True
        self._buffer_gen = 0
        self.version = self.saved = layers.edit_version
        self._state_id = 0
        self._saved_state_id = 0
        self._next_state_id = 1
        self._undo_states: list[int] = []
        self._redo_states: list[int] = []
        self._version_states: dict[int, int] = {self.version: self._state_id}
        self.undo, self.redo = [], []
        self.budget = budget
        self.before = {}
        self.history_bytes = 0
        self._stroke_buf = np.zeros((TILE, TILE), dtype=np.uint8)

    @classmethod
    def from_unsaved_snapshot(cls, snapshot, document_id):
        doc = cls(snapshot.layers, snapshot.raw, snapshot.top, snapshot.metadata)
        doc.id = document_id
        # The snapshot has no confirmed on-disk undo state until the write succeeds.
        doc._saved_state_id = None
        return doc

    @property
    def dirty(self):
        return self._state_id != self._saved_state_id or bool(self.before)

    def region(self, x, y):
        return np.s_[y:y+TILE,x:x+TILE]

    def _ensure_mutable(self):
        if self._cow:
            self.mask = self.mask.copy()
            self.composite = self.composite.copy()
            self._cow = False
            self._buffer_gen += 1

    def _remember(self, x, y):
        if (x, y) not in self.before:
            self.before[x, y] = self.mask[self.region(x, y)].copy()

    def _paint_soft_tile(self, x, y, a, b, radius, value, hardness, bounds):
        left, top, right, bottom = bounds
        ox, oy = max(left, x), max(top, y)
        roi = np.s_[oy:min(bottom, y+TILE), ox:min(right, x+TILE)]
        tile = self.mask[roi]
        alpha = _soft_alpha(tile.shape, (ox, oy), a, b, radius, hardness)
        target = self.auto[roi] if value is None else np.float32(value)
        if not np.any((alpha > 0.0) & (tile != target)):
            return False
        blended = np.rint(tile * (1.0 - alpha) + target * alpha).astype(np.uint8)
        if np.array_equal(blended, tile):
            return False
        self._remember(x, y)
        self._ensure_mutable()
        tile = self.mask[roi]
        np.copyto(tile, blended, where=alpha > 0.0)
        self.blend(roi)
        return True

    def _paint_hard_tile(self, x, y, a, b, radius, value):
        tile_full = self.mask[self.region(x, y)]
        th, tw = tile_full.shape
        lx0 = max(0, min(a[0], b[0]) - x - radius - 1)
        ly0 = max(0, min(a[1], b[1]) - y - radius - 1)
        lx1 = min(tw, max(a[0], b[0]) - x + radius + 2)
        ly1 = min(th, max(a[1], b[1]) - y + radius + 2)
        if lx0 >= lx1 or ly0 >= ly1:
            return False
        stroke = self._stroke_buf[:ly1 - ly0, :lx1 - lx0]
        stroke.fill(0)
        cv2.line(stroke, (a[0] - x - lx0, a[1] - y - ly0), (b[0] - x - lx0, b[1] - y - ly0), 1, 2 * radius)
        roi = np.s_[y + ly0:y + ly1, x + lx0:x + lx1]
        tile = self.mask[roi]
        target = self.auto[roi] if value is None else value
        changed = (tile != target) & (stroke != 0)
        if not np.any(changed):
            return False
        self._remember(x, y)
        self._ensure_mutable()
        tile = self.mask[roi]
        np.copyto(tile, target, where=changed, casting="unsafe")
        self.blend(roi)
        return True

    def paint(self, a, b, radius, value, hardness: int = 100):
        h, w = self.mask.shape
        x0, y0 = max(0, min(a[0],b[0])-radius), max(0, min(a[1],b[1])-radius)
        x1, y1 = min(w, max(a[0],b[0])+radius+1), min(h, max(a[1],b[1])+radius+1)
        dirty = []
        if x0 >= x1 or y0 >= y1:
            return dirty
        for y in range(y0//TILE*TILE, y1, TILE):
            for x in range(x0//TILE*TILE, x1, TILE):
                if hardness < 100:
                    changed = self._paint_soft_tile(x, y, a, b, radius, value, hardness, (x0, y0, x1, y1))
                else:
                    changed = self._paint_hard_tile(x, y, a, b, radius, value)
                if changed:
                    dirty.append((x, y))
        return dirty

    def blend(self, roi):
        self._ensure_mutable()
        base = self.layers.base[roi]
        top = self.layers.top[roi]
        mask = self.mask[roi]
        out = self.composite[roi]
        opaque = mask == 255
        if not ((mask != 0) & ~opaque).any():
            np.copyto(out, base)
            np.copyto(out, top, where=opaque[..., None])
            return
        alpha = mask[..., None].astype(np.uint16)
        out[:] = (base * (255 - alpha) + top * alpha + 127) // 255

    def clear_mask(self):
        self.finish()
        h, w = self.mask.shape
        for y in range(0, h, TILE):
            for x in range(0, w, TILE):
                if self.mask[self.region(x, y)].any():
                    self._remember(x, y)
        dirty = tuple(self.before)
        if dirty:
            self._ensure_mutable()
            self.mask.fill(0)
            np.copyto(self.composite, self.layers.base)
            self.finish(keep_latest=True)
        return dirty

    def finish(self, *, keep_latest=False):
        if not self.before:
            return
        self.version += 1
        self.redo.clear()
        self._redo_states.clear()
        self.undo.append(self.before)
        self._undo_states.append(self._state_id)
        self._state_id = self._next_state_id
        self._next_state_id += 1
        self._version_states[self.version] = self._state_id
        self.before = {}
        self.history_bytes = sum(t.nbytes for step in self.undo for t in step.values())
        # A whole-page clear must remain reversible even on oversized pages.
        while self.history_bytes > self.budget and (not keep_latest or len(self.undo) > 1):
            self.history_bytes -= sum(t.nbytes for t in self.undo.pop(0).values())
            self._undo_states.pop(0)

    def change(self, redo=False):
        self.finish()
        src, dst = (self.redo, self.undo) if redo else (self.undo, self.redo)
        src_states, dst_states = (self._redo_states, self._undo_states) if redo else (self._undo_states, self._redo_states)
        if not src:
            return
        self._ensure_mutable()
        step = src.pop()
        for pos, old in step.items():
            roi = self.region(*pos)
            step[pos] = self.mask[roi].copy()
            self.mask[roi] = old
            self.blend(roi)
        dst.append(step)
        dst_states.append(self._state_id)
        self._state_id = src_states.pop()
        self.version += 1
        self._version_states[self.version] = self._state_id
        return tuple(step)

    def freeze(self):
        self.finish()
        self._cow = True
        return replace(self.layers, mask=self.mask, flattened=self.composite,
                       edit_version=self.version, edit_document_id=self.id)

    def confirm(self,version):
        if version >= self.saved:
            self.saved = version
            if version in self._version_states:
                self._saved_state_id = self._version_states[version]
            elif version == self.version:
                self._saved_state_id = self._state_id
