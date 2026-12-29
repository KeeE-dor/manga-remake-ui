"""Mask edits are deltas over a fixed geometry, never transferred between renders."""
from dataclasses import replace
from uuid import uuid4

import cv2
import numpy as np

from ..engines.blend import blend_soft_alpha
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
        self.mask = self.auto.copy()
        self.composite = layers.flattened.copy()
        self.version = self.saved = layers.edit_version
        self.undo, self.redo = [], []
        self.budget = budget
        self.before = {}
        self.history_bytes = 0

    @property
    def dirty(self):
        return self.version != self.saved or bool(self.before)

    def region(self, x, y):
        return np.s_[y:y+TILE,x:x+TILE]

    def _paint_soft_tile(self, x, y, a, b, radius, value, hardness):
        region = self.region(x, y)
        tile = self.mask[region]
        alpha = _soft_alpha(tile.shape, (x, y), a, b, radius, hardness)
        target = self.auto[region] if value is None else value
        if not np.any((alpha > 0.0) & (tile != target)):
            return False
        target_f = target.astype(np.float32) if value is None else np.float32(value)
        blended = np.rint(tile.astype(np.float32) * (1.0 - alpha) + target_f * alpha).astype(np.uint8)
        if np.array_equal(blended, tile):
            return False
        if (x, y) not in self.before:
            self.before[x, y] = tile.copy()
        np.copyto(tile, blended, where=alpha > 0.0)
        self.blend(region)
        return True

    def paint(self, a, b, radius, value, hardness: int = 100):
        h,w = self.mask.shape
        x0,y0 = max(0,min(a[0],b[0])-radius),max(0,min(a[1],b[1])-radius)
        x1,y1 = min(w,max(a[0],b[0])+radius+1),min(h,max(a[1],b[1])+radius+1)
        dirty = []
        if hardness < 100:
            for y in range(y0//TILE*TILE,y1,TILE):
                for x in range(x0//TILE*TILE,x1,TILE):
                    if self._paint_soft_tile(x,y,a,b,radius,value,hardness):
                        dirty.append((x,y))
            return dirty
        for y in range(y0//TILE*TILE,y1,TILE):
            for x in range(x0//TILE*TILE,x1,TILE):
                region = self.region(x,y)
                tile = self.mask[region]
                stroke = np.zeros_like(tile)
                cv2.line(stroke,(a[0]-x,a[1]-y),(b[0]-x,b[1]-y),1,2*radius)
                target = self.auto[region] if value is None else value
                if not np.any((tile!=target) & (stroke!=0)):
                    continue
                if (x,y) not in self.before:
                    self.before[x,y] = tile.copy()
                np.copyto(tile,target,where=stroke!=0,casting="unsafe")
                self.blend(region)
                dirty.append((x,y))
        return dirty

    def blend(self, roi):
        self.composite[roi] = blend_soft_alpha(self.layers.base[roi],self.layers.top[roi],self.mask[roi])

    def finish(self):
        if not self.before:
            return
        self.version += 1
        self.redo.clear()
        self.undo.append(self.before)
        self.before = {}
        self.history_bytes = sum(t.nbytes for step in self.undo for t in step.values())
        while self.history_bytes > self.budget:
            self.history_bytes -= sum(t.nbytes for t in self.undo.pop(0).values())

    def change(self, redo=False):
        self.finish()
        src,dst = (self.redo,self.undo) if redo else (self.undo,self.redo)
        if not src:
            return
        step = src.pop()
        for pos,old in step.items():
            roi = self.region(*pos)
            step[pos] = self.mask[roi].copy()
            self.mask[roi] = old
            self.blend(roi)
        dst.append(step)
        self.version += 1

    def freeze(self):
        self.finish()
        return replace(self.layers,mask=self.mask,flattened=self.composite,edit_version=self.version)

    def confirm(self,version):
        self.saved = max(self.saved,version)
