"""Mask edits are deltas over a fixed geometry, never transferred between renders."""
from dataclasses import replace
from uuid import uuid4

import cv2
import numpy as np

from ..engines.blend import blend_soft_alpha
from ..storage.files import opaque_mask

TILE = 256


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

    def paint(self, a, b, radius, value):
        h,w = self.mask.shape
        x0,y0 = max(0,min(a[0],b[0])-radius),max(0,min(a[1],b[1])-radius)
        x1,y1 = min(w,max(a[0],b[0])+radius+1),min(h,max(a[1],b[1])+radius+1)
        dirty = []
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
