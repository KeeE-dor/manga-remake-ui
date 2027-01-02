"""Koharu Layout 3 (release candidate): finds the lettering on a manga or comic page, dialogue and
hand-drawn sound effects alike, and masks its ink.

    model = KoharuLayout.from_pretrained("mayocream/koharu-layout-3-rc", "apexH1")
    page = model(Image.open("page.png"))      # page.mask, page.boxes, page.kinds, page.scores

How a page is read:

    ConvNeXt   DINOv3 ConvNeXt-Tiny, the whole page: maps at strides 4 to 32
    ViT        DINOv3 ViT-L/16, the page at 0.5625 of that size: the outputs of blocks 12, 18 and 24
    Detector   RT-DETRv4's hybrid encoder and D-FINE's decoder over both: boxes, kinds, scores
    Check      the ViT's maps round each sound effect: is it lettering at all?
    Close      the page's own pixels round each doubtful one, enlarged: the same question again
    Ink        BiRefNet-V2's decoder on the ConvNeXt's maps: where on the page there is ink
    Letters    each kept box's query against the ink's last map: a first mask for each
    Detail     ViTMatte's detail module: what to add to those logits at the page's full size

Parts adapted from, with their names kept where the weights are named by them:
    D-FINE-seg   https://github.com/ArgoHA/D-FINE-seg (fe23779)            Apache 2.0
    BiRefNet-V2  https://github.com/ZhengPeng7/BiRefNet-V2 (48156c6)       MIT
    DINOv3, ViTMatte  as in https://github.com/huggingface/transformers    Apache 2.0
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import roi_align

TEXT, EFFECT = 0, 1
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HALF = torch.bfloat16


# --- DINOv3 -----------------------------------------------------------------------------------


class ConvNextLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.layer_norm = nn.LayerNorm(c, eps=1e-6)
        self.pointwise_conv1 = nn.Linear(c, 4 * c)
        self.pointwise_conv2 = nn.Linear(4 * c, c)
        self.gamma = nn.Parameter(torch.empty(c))

    def forward(self, x):
        y = self.layer_norm(self.depthwise_conv(x).permute(0, 2, 3, 1))
        y = self.pointwise_conv2(F.gelu(self.pointwise_conv1(y))) * self.gamma
        return x + y.permute(0, 3, 1, 2)


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNextStage(nn.Module):
    def __init__(self, before, c, depth):
        super().__init__()
        if before is None:
            down = [nn.Conv2d(3, c, 4, stride=4), LayerNorm2d(c, eps=1e-6)]
        else:
            down = [LayerNorm2d(before, eps=1e-6), nn.Conv2d(before, c, 2, stride=2)]
        self.downsample_layers = nn.ModuleList(down)
        self.layers = nn.ModuleList(ConvNextLayer(c) for _ in range(depth))

    def forward(self, x):
        for layer in (*self.downsample_layers, *self.layers):
            x = layer(x)
        return x


class ConvNext(nn.Module):
    """Its four stages' outputs, at strides 4, 8, 16 and 32."""

    widths = (96, 192, 384, 768)

    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList(
            ConvNextStage(b, c, d) for b, c, d in zip((None, *self.widths), self.widths, (3, 3, 9, 3))
        )

    def forward(self, x):
        maps = []
        for stage in self.stages:
            x = stage(x)
            maps.append(x)
        return maps


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class ViTAttention(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.v_proj, self.o_proj = (nn.Linear(c, c) for _ in range(3))
        self.k_proj = nn.Linear(c, c, bias=False)

    def forward(self, x, rope):
        n, tokens, c = x.shape

        def split(t):
            return t.view(n, tokens, self.heads, c // self.heads).transpose(1, 2)

        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        cos, sin = rope
        prefix = tokens - len(cos)  # the class token and the registers have no place on the page

        def turn(t):
            return torch.cat(
                (t[:, :, :prefix], t[:, :, prefix:] * cos + rotate_half(t[:, :, prefix:]) * sin), dim=-2
            )

        out = F.scaled_dot_product_attention(turn(q), turn(k), v, scale=(c // self.heads) ** -0.5)
        return self.o_proj(out.transpose(1, 2).reshape(n, tokens, c))


class LayerScale(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.empty(c))

    def forward(self, x):
        return x * self.lambda1


class ViTMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up_proj, self.down_proj = nn.Linear(c, 4 * c), nn.Linear(4 * c, c)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


class ViTLayer(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(c, eps=1e-5), nn.LayerNorm(c, eps=1e-5)
        self.attention, self.mlp = ViTAttention(c, heads), ViTMLP(c)
        self.layer_scale1, self.layer_scale2 = LayerScale(c), LayerScale(c)

    def forward(self, x, rope):
        x = self.layer_scale1(self.attention(self.norm1(x), rope)) + x
        return self.layer_scale2(self.mlp(self.norm2(x))) + x


class ViTEmbeddings(nn.Module):
    def __init__(self, c, registers):
        super().__init__()
        self.cls_token = nn.Parameter(torch.empty(1, 1, c))
        self.register_tokens = nn.Parameter(torch.empty(1, registers, c))
        self.patch_embeddings = nn.Conv2d(3, c, 16, stride=16)

    def forward(self, x):
        patches = self.patch_embeddings(x).flatten(2).transpose(1, 2)
        n = len(x)
        return torch.cat(
            (self.cls_token.expand(n, -1, -1), self.register_tokens.expand(n, -1, -1), patches), dim=1
        )


class ViT(nn.Module):
    """forward(page): the maps after the blocks `taps`, normed, at stride 16; and what `LateViT` goes on from."""

    def __init__(self, scale, taps, c=1024, depth=24, heads=16, registers=4):
        super().__init__()
        self.scale, self.taps, self.prefix, self.head = scale, taps, 1 + registers, c // heads
        self.embeddings = ViTEmbeddings(c, registers)
        self.layer = nn.ModuleList(ViTLayer(c, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(c, eps=1e-5)

    def rope(self, h, w, like):
        ys, xs = (torch.arange(0.5, n, dtype=torch.float32, device=like.device) / n for n in (h, w))
        at = 2.0 * torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=-1).flatten(0, 1) - 1.0
        # (the frequencies were rounded to bf16 with the rest of the ViT, and are here as well)
        turns = 1 / 100.0 ** torch.arange(0, 1, 4 / self.head, dtype=torch.float32, device=like.device)
        angles = (2 * math.pi * at[:, :, None] * turns.to(HALF)[None, None]).flatten(1, 2).tile(2)
        return torch.cos(angles).to(like.dtype), torch.sin(angles).to(like.dtype)

    def forward(self, x):
        size = [round(v * self.scale / 16) * 16 for v in x.shape[2:]]
        x = x.to(HALF) if x.is_cuda else x  # (PyTorch cannot do this in bf16 on a CPU)
        x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False).to(HALF)
        h, w = size[0] // 16, size[1] // 16
        t, rope, maps, middle = self.embeddings(x), self.rope(h, w, x), [], None
        for n, layer in enumerate(self.layer):
            t = layer(t, rope)
            if n in self.taps:
                maps.append(self.norm(t)[:, self.prefix :].transpose(1, 2).reshape(len(x), -1, h, w))
            if n == self.taps[0]:
                middle = t
        return maps, (middle, rope)


class LateViT(nn.Module):
    """The ViT's blocks after its first tap once more, taught on the masks alone (`apexD1`)."""

    def __init__(self, taps, c=1024, depth=24, heads=16, registers=4):
        super().__init__()
        self.taps, self.prefix = taps, 1 + registers
        self.layer = nn.ModuleList(ViTLayer(c, heads) for _ in range(depth - taps[0] - 1))
        self.norm = nn.LayerNorm(c, eps=1e-5)

    def forward(self, middle, first):
        t, rope = middle
        maps = [first]
        for n, layer in enumerate(self.layer, self.taps[0] + 1):
            t = layer(t, rope)
            if n in self.taps:
                maps.append(self.norm(t)[:, self.prefix :].transpose(1, 2).reshape(first.shape))
        return maps


# --- The detector: RT-DETRv4's hybrid encoder, D-FINE's decoder --------------------------------


class ConvAct(nn.Module):
    """A convolution with its batch norm (and RepVGG's second branch) already inside it."""

    def __init__(self, a, b, kernel, stride=1, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(a, b, kernel, stride, padding=(kernel - 1) // 2, groups=groups)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.conv(x))


class CSPLayer(nn.Module):
    def __init__(self, a, b, blocks=2):
        super().__init__()
        self.conv1, self.conv2 = ConvAct(a, b, 1), ConvAct(a, b, 1)
        self.bottlenecks = nn.Sequential(*(ConvAct(b, b, 3) for _ in range(blocks)))

    def forward(self, x):
        return self.bottlenecks(self.conv1(x)) + self.conv2(x)


class RepNCSPELAN4(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cv1 = ConvAct(2 * c, 2 * c, 1)
        self.cv2 = nn.Sequential(CSPLayer(c, c // 2), ConvAct(c // 2, c // 2, 3))
        self.cv3 = nn.Sequential(CSPLayer(c // 2, c // 2), ConvAct(c // 2, c // 2, 3))
        self.cv4 = ConvAct(3 * c, c, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.append(self.cv2(y[-1]))
        y.append(self.cv3(y[-1]))
        return self.cv4(torch.cat(y, 1))


class SCDown(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cv1, self.cv2 = ConvAct(c, c, 1, act=False), ConvAct(c, c, 3, 2, groups=c, act=False)

    def forward(self, x):
        return self.cv2(self.cv1(x))


class EncoderLayer(nn.Module):
    def __init__(self, c, heads=8, hidden=1024):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(c, hidden), nn.Linear(hidden, c)
        self.norm1, self.norm2 = nn.LayerNorm(c), nn.LayerNorm(c)

    def forward(self, x, place):
        q = x + place
        x = self.norm1(x + self.self_attn(q, q, value=x)[0])
        return self.norm2(x + self.linear2(F.gelu(self.linear1(x))))


class HybridEncoder(nn.Module):
    """forward(maps, vit): `maps` the ConvNeXt's last three, `vit` the ViT's three, each joined under one norm."""

    def __init__(self, c=256, vit=1024):
        super().__init__()
        self.c = c
        self.input_proj = nn.ModuleList(
            nn.ModuleDict(dict(conv=nn.Conv2d(n, c, 1, bias=False), norm=nn.BatchNorm2d(c)))
            for n in ConvNext.widths[1:]
        )
        self.join = nn.ModuleList(nn.Conv2d(vit, c, 1, bias=False) for _ in range(3))
        self.encoder = EncoderLayer(c)
        self.lateral_convs = nn.ModuleList(ConvAct(c, c, 1, act=False) for _ in range(2))
        self.fpn_blocks = nn.ModuleList(RepNCSPELAN4(c) for _ in range(2))
        self.downsample_convs = nn.ModuleList(SCDown(c) for _ in range(2))
        self.pan_blocks = nn.ModuleList(RepNCSPELAN4(c) for _ in range(2))
        self.places = {}

    def place(self, h, w, device):
        if (h, w, device) not in self.places:
            self.places.clear()
            ys, xs = torch.meshgrid(
                torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij"
            )
            n = self.c // 4
            omega = 1.0 / (10000 ** (torch.arange(n, dtype=torch.float32) / n))
            y, x = (v.flatten()[..., None] @ omega[None] for v in (ys, xs))
            self.places[h, w, device] = torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], 1)[None].to(device)
        return self.places[h, w, device]

    def forward(self, maps, vit):
        x = []
        for m, proj, join, t in zip(maps, self.input_proj, self.join, vit):
            if t.shape[2:] != m.shape[2:]:
                t = F.interpolate(t, size=m.shape[2:], mode="bilinear", align_corners=False)
            x.append(proj["norm"](proj["conv"](m) + join(t)))
        n, c, h, w = x[2].shape
        deep = self.encoder(x[2].flatten(2).permute(0, 2, 1), self.place(h, w, x[2].device))
        deep = self.lateral_convs[0](deep.permute(0, 2, 1).reshape(n, c, h, w).contiguous())

        def up(v):
            return F.interpolate(v, scale_factor=2.0, mode="nearest")

        middle = self.lateral_convs[1](self.fpn_blocks[0](torch.cat([up(deep), x[1]], 1)))
        fine = self.fpn_blocks[1](torch.cat([up(middle), x[0]], 1))
        middle = self.pan_blocks[0](torch.cat([self.downsample_convs[0](fine), middle], 1))
        return [fine, middle, self.pan_blocks[1](torch.cat([self.downsample_convs[1](middle), deep], 1))]


class MLP(nn.Module):
    def __init__(self, *widths):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths, widths[1:]))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


class DeformableAttention(nn.Module):
    def __init__(self, c, heads=8, points=(3, 6, 3)):
        super().__init__()
        self.heads, self.points = heads, points
        self.share = None  # one over the number of points of a point's level
        self.sampling_offsets = nn.Linear(c, heads * sum(points) * 2)
        self.attention_weights = nn.Linear(c, heads * sum(points))

    def forward(self, query, boxes, values, shapes):
        n, count = query.shape[:2]
        offsets = self.sampling_offsets(query).reshape(n, count, self.heads, sum(self.points), 2)
        weights = self.attention_weights(query).reshape(n, count, self.heads, sum(self.points)).softmax(-1)
        if self.share is None or self.share.device != query.device:
            self.share = query.new_tensor([[1 / k] for k in self.points for _ in range(k)])
        at = boxes[:, :, None, None, :2] + offsets * self.share * boxes[:, :, None, None, 2:] * 0.5
        grids = at.permute(0, 2, 1, 3, 4).flatten(0, 1).split(self.points, dim=-2)
        seen = [
            F.grid_sample(
                v.reshape(n * self.heads, -1, h, w), 2 * g - 1, "bilinear", "zeros", align_corners=False
            )
            for v, g, (h, w) in zip(values, grids, shapes)
        ]
        weights = weights.permute(0, 2, 1, 3).reshape(n * self.heads, 1, count, sum(self.points))
        out = (torch.cat(seen, -1) * weights).sum(-1)
        return out.reshape(n, -1, count).permute(0, 2, 1)


class Gate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate, self.norm = nn.Linear(2 * c, 2 * c), nn.LayerNorm(c)

    def forward(self, a, b):
        x, y = torch.sigmoid(self.gate(torch.cat([a, b], -1))).chunk(2, -1)
        return self.norm(x * a + y * b)


class DecoderLayer(nn.Module):
    def __init__(self, c, heads=8, hidden=1024):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.cross_attn, self.gateway = DeformableAttention(c, heads), Gate(c)
        self.linear1, self.linear2 = nn.Linear(c, hidden), nn.Linear(hidden, c)
        self.norm1, self.norm3 = nn.LayerNorm(c), nn.LayerNorm(c)

    def forward(self, x, boxes, values, shapes, place):
        q = x + place
        x = self.norm1(x + self.self_attn(q, q, value=x)[0])
        x = self.gateway(x, self.cross_attn(x + place, boxes, values, shapes))
        x = x + self.linear2(F.relu(self.linear1(x)))
        return self.norm3(x.clamp(min=-65504, max=65504))


class Decoder(nn.Module):
    """D-FINE's decoder as it answers. forward(maps): logits, boxes (centre and size, 0 to 1), queries."""

    def __init__(self, c=256, layers=4, queries=300, classes=4, bins=32):
        super().__init__()
        self.queries, self.bins, self.heads = queries, bins, 8
        self.enc_output = nn.ModuleDict(dict(proj=nn.Linear(c, c), norm=nn.LayerNorm(c)))
        self.enc_score_head, self.enc_bbox_head = nn.Linear(c, classes), MLP(c, c, c, 4)
        self.query_pos_head, self.pre_bbox_head = MLP(4, 2 * c, c), MLP(c, c, c, 4)
        self.layers = nn.ModuleList(DecoderLayer(c) for _ in range(layers))
        self.dec_bbox_head = nn.ModuleList(MLP(c, c, c, 4 * (bins + 1)) for _ in range(layers))
        self.dec_score_head, self.lqe = nn.Linear(c, classes), MLP(20, 64, 1)
        self.register_buffer("up", torch.empty(1))
        self.register_buffer("reg_scale", torch.empty(1))
        self.anchors, self.project = {}, None

    def bin_values(self):
        """D-FINE's weighting function W(n)."""
        if self.project is None or self.project.device != self.up.device:
            bound = (abs(self.up[0]) * abs(self.reg_scale)).item()
            step = (bound + 1) ** (2 / (self.bins - 2))
            half = range(1, self.bins // 2)
            values = [-2 * bound, *(-(step**i) + 1 for i in reversed(half)), 0.0, *(step**i - 1 for i in half), 2 * bound]
            self.project = torch.tensor(values, dtype=self.up.dtype, device=self.up.device)
        return self.project

    def anchors_for(self, shapes, device):
        key = (*map(tuple, shapes), device)
        if key not in self.anchors:
            self.anchors.clear()
            every = []
            for level, (h, w) in enumerate(shapes):
                y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
                xy = (torch.stack([x, y], -1).unsqueeze(0) + 0.5) / torch.tensor([w, h], dtype=torch.float32)
                wh = torch.ones_like(xy) * 0.05 * (2.0**level)
                every.append(torch.cat([xy, wh], -1).reshape(-1, h * w, 4))
            a = torch.cat(every, 1).to(device)
            good = ((a > 0.01) * (a < 0.99)).all(-1, keepdim=True)
            self.anchors[key] = torch.where(good, torch.log(a / (1 - a)), torch.inf), good
        return self.anchors[key]

    def forward(self, maps):
        shapes = [list(m.shape[2:]) for m in maps]
        memory = torch.cat([m.flatten(2).permute(0, 2, 1) for m in maps], 1)
        n, _, c = memory.shape
        anchors, good = self.anchors_for(shapes, memory.device)
        found = self.enc_output["norm"](self.enc_output["proj"](good.to(memory.dtype) * memory))
        count = min(self.queries, memory.shape[1])
        top = self.enc_score_head(found).max(-1).values.topk(count, dim=-1).indices[..., None]
        x = found.gather(1, top.expand(-1, -1, c))
        boxes = (self.enc_bbox_head(x) + anchors.expand(n, -1, -1).gather(1, top.expand(-1, -1, 4))).sigmoid()

        values = memory.reshape(n, -1, self.heads, c // self.heads).permute(0, 2, 3, 1)
        values = values.split([h * w for h, w in shapes], dim=-1)
        project, scale, before, corners, start = self.bin_values(), self.reg_scale, 0, 0, None
        for i, layer in enumerate(self.layers):
            place = self.query_pos_head(boxes).clamp(min=-10, max=10)
            x = layer(x, boxes, values, shapes, place)
            if start is None:
                clipped = boxes.clip(0.0, 1.0)
                start = torch.log(clipped.clip(min=1e-5) / (1 - clipped).clip(min=1e-5))
                start = (self.pre_bbox_head(x) + start).sigmoid()
            corners = self.dec_bbox_head[i](x + before) + corners
            far = (corners.reshape(-1, self.bins + 1).softmax(1) @ project[:, None]).reshape(n, -1, 4)
            unit = start[..., 2:] / scale
            low = start[..., :2] - (0.5 * scale + far[..., :2]) * unit
            high = start[..., :2] + (0.5 * scale + far[..., 2:]) * unit
            boxes, before = torch.cat([(low + high) / 2, high - low], -1), x
        spread = corners.reshape(n, -1, 4, self.bins + 1).softmax(-1).topk(4, dim=-1).values
        spread = torch.cat([spread, spread.mean(-1, keepdim=True)], -1)
        return self.dec_score_head(x) + self.lqe(spread.reshape(n, -1, 20)), boxes, x


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.decoder = HybridEncoder(), Decoder()

    def forward(self, maps, vit):
        return self.decoder(self.encoder(maps, vit))


# --- Is it lettering? --------------------------------------------------------------------------


class Check(nn.Module):
    """A second look at each proposal by the ViT's maps round it: logits, lettering or not."""

    def __init__(self, c=192):
        super().__init__()
        act = nn.GELU
        self.query = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), act())
        self.said = nn.Linear(9, 64)
        self.tall = nn.ModuleList(nn.Conv2d(1024, c, 1) for _ in range(3))
        self.look = nn.Sequential(
            *(m for _ in range(3) for m in (nn.Conv2d(c, c, 3, 1, 1), nn.GroupNorm(12, c), act()))
        )
        self.out = nn.Sequential(nn.Linear(320 + 2 * c, 256), act(), nn.Identity(), nn.Linear(256, 1))

    def forward(self, boxes, score, kind, queries, vit, size):
        h, w = size
        z = torch.logit(score.clamp(1e-4, 1 - 1e-4))
        wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1)
        c, s = (boxes[:, :2] + boxes[:, 2:]) / 2, boxes.new_tensor([w, h])
        named = F.one_hot(kind, 3).float()[:, :2]
        said = [z[:, None], named, wh.log() - 4, (wh[:, :1] / wh[:, 1:]).log(), c / s, (wh / s).amax(1, keepdim=True)]
        parts = [self.query(queries), self.said(torch.cat(said, 1))]
        wide = torch.cat([c - wh * 0.75 - 4, c + wh * 0.75 + 4], 1)
        rois, v = torch.cat([wide.new_zeros(len(wide), 1), wide], 1), 0
        for conv, t in zip(self.tall, vit):
            on_map = rois * rois.new_tensor([1, *[t.shape[3] / w, t.shape[2] / h] * 2])
            v = v + roi_align(conv(t.float()), on_map, 8, 1.0, 2, True)
        v = self.look(v)
        parts.append(torch.cat([v.mean((2, 3)), v.amax((2, 3))], 1))
        return z + self.out(torch.cat(parts, 1))[:, 0]


class EyesLayer(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.heads = heads
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(c, 1e-6), nn.LayerNorm(c, 1e-6)
        self.qkv, self.out = nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.fc1, self.fc2 = nn.Linear(c, 4 * c), nn.Linear(4 * c, c)

    def forward(self, t):
        n, k, c = t.shape
        q, u, v = self.qkv(self.layer_norm1(t)).view(n, k, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        t = t + self.out(F.scaled_dot_product_attention(q, u, v).transpose(1, 2).reshape(n, k, c))
        return t + self.fc2(F.gelu(self.fc1(self.layer_norm2(t)), approximate="tanh"))


class Eyes(nn.Module):
    """Hayai OCR v2.7's image encoder (SigLIP2 NaFlex, base), taught further; for crops of one size."""

    def __init__(self, side, patch=16, c=768, depth=12):
        super().__init__()
        self.patch = nn.Conv2d(3, c, patch, patch)
        self.place = nn.Parameter(torch.empty(1, (side // patch) ** 2, c))
        self.layers = nn.ModuleList(EyesLayer(c, 12) for _ in range(depth))
        self.norm = nn.LayerNorm(c, 1e-6)

    def forward(self, crops, mark):
        t = self.patch(crops * 2 - 1).flatten(2).transpose(1, 2) + self.place + mark
        for layer in self.layers:
            t = layer(t)
        return self.norm(t)


class Close(nn.Module):
    """A close look at the page's own pixels round each box; its answer is added to the check's logits."""

    side, patch = 160, 16

    def __init__(self, c=768):
        super().__init__()
        self.eyes, self.inside = Eyes(self.side, self.patch, c), nn.Linear(1, c, bias=False)
        self.said = nn.Sequential(nn.Linear(6, 64), nn.GELU())
        self.out = nn.Sequential(
            nn.LayerNorm(2 * c + 64), nn.Linear(2 * c + 64, 512), nn.GELU(), nn.Identity(), nn.Linear(512, 1)
        )

    def forward(self, page, boxes, score, check):
        wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1)
        c, cut = (boxes[:, :2] + boxes[:, 2:]) / 2, wh * 1.5 + 12
        cut = torch.maximum(cut, cut.amax(1, keepdim=True) / 2)  # (no crop is stretched more than twice)
        rois = torch.cat([c.new_zeros(len(c), 1), c - cut / 2, c + cut / 2], 1)
        crops = roi_align(page, rois, self.side, 1.0, 2, True)
        g = self.side // self.patch
        edge = torch.arange(g + 1, device=c.device) / g
        low, high = (0.5 - wh / cut / 2)[:, None], (0.5 + wh / cut / 2)[:, None]
        part = (torch.minimum(edge[1:, None], high) - torch.maximum(edge[:-1, None], low)).clamp_min(0) * g
        inside = (part[:, None, :, 0] * part[:, :, None, 1]).flatten(1)[..., None]
        t = self.eyes(crops, self.inside(inside)).float()
        own = (t * inside).sum(1) / inside.sum(1).clamp_min(1e-4)
        z = torch.logit(score.clamp(1e-4, 1 - 1e-4))
        said = [z[:, None] / 3, check[:, None] / 3, wh.log() - 4, (wh[:, :1] / wh[:, 1:]).log()]
        said.append((cut.amax(1, keepdim=True) / self.side).log())
        said = self.said(torch.cat(said, 1).float())
        return check + self.out(torch.cat([own, t.mean(1), said], 1))[:, 0]


# --- The masks ---------------------------------------------------------------------------------


class Permute(nn.Module):
    def __init__(self, *order):
        super().__init__()
        self.order = order

    def forward(self, x):
        return x.permute(self.order)


def norm2d(c):
    return nn.Sequential(Permute(0, 2, 3, 1), nn.LayerNorm(c, eps=1e-6), Permute(0, 3, 1, 2))


def larger(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=True)


class LargeKernelAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 5, 1, 2, groups=c)
        self.dw_dilated = nn.Conv2d(c, c, 7, 1, 9, groups=c, dilation=3)
        self.pw = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x * self.pw(self.dw_dilated(self.dw(x)))


class InkFFN(nn.Module):
    def __init__(self, c, hidden):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(c, hidden), nn.Linear(hidden, c)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LKABlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = norm2d(c), nn.LayerNorm(c)
        self.proj_in, self.proj_out = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.lka, self.ffn = LargeKernelAttention(c), InkFFN(c, 2 * c)

    def forward(self, x):
        x = x + self.proj_out(self.lka(F.gelu(self.proj_in(self.norm1(x)))))
        return x + self.ffn(self.norm2(x.flatten(2).transpose(1, 2))).transpose(1, 2).reshape(x.shape)


class DualBranch(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.boundary_branch = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False),
            norm2d(c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False),
            norm2d(c),
        )
        self.context_branch = LKABlock(c)
        self.fusion_gate = nn.Sequential(nn.Conv2d(2 * c, c, 1), nn.Sigmoid())
        self.fusion_proj = nn.Conv2d(2 * c, c, 1)

    def forward(self, x):
        a, b = self.boundary_branch(x), self.context_branch(x)
        both = torch.cat([a, b], 1)
        gate = self.fusion_gate(both)
        return gate * a + (1 - gate) * b + self.fusion_proj(both) * 0.1


class InkBlock(nn.Module):
    def __init__(self, a, b, c=64):
        super().__init__()
        self.conv_in, self.norm_in = nn.Conv2d(a, c, 1), norm2d(c)
        self.dual_branch = DualBranch(c)
        self.conv_out, self.norm_out = nn.Conv2d(c, b, 3, 1, 1), norm2d(b)
        self.shortcut = nn.Sequential(nn.Conv2d(a, b, 1, bias=False), norm2d(b))

    def forward(self, x):
        y = self.dual_branch(F.gelu(self.norm_in(self.conv_in(x))))
        return self.norm_out(self.conv_out(y)) + self.shortcut(x)


class Compress(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.proj, self.norm = nn.Conv2d(a, b, 1, bias=False), norm2d(b)

    def forward(self, x):
        return F.gelu(self.norm(self.proj(x)))


class PixelConvs(nn.Module):
    def __init__(self, a, b, c=64):
        super().__init__()
        self.compress = Compress(a, c) if a > c else None
        self.blocks = nn.Sequential(
            nn.Conv2d(min(a, c), c, 3, 1, 1, bias=False), norm2d(c), nn.GELU(),
            nn.Conv2d(c, b, 3, 1, 1, bias=False), norm2d(b), nn.GELU(),
        )  # fmt: skip

    def forward(self, x):
        return self.blocks(x if self.compress is None else self.compress(x))


class WindowGate(nn.Module):
    """What the pixels say, let through where the decoder's own map asks for it; attention in 16x16 windows."""

    window, head = 16, 16

    def __init__(self, a, c):
        super().__init__()
        self.q_proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), norm2d(c))
        self.kv_proj = nn.Sequential(nn.Conv2d(a, 2 * c, 1, bias=False), norm2d(2 * c))
        self.out_proj, self.gate_proj = nn.Conv2d(c, c, 1, bias=False), nn.Conv2d(c, c, 1)

    def forward(self, map_, pixels):
        q, kv, (n, c, h, w), s = self.q_proj(pixels), self.kv_proj(map_), pixels.shape, self.window
        if h <= s and w <= s:
            rows, columns, sh, sw = 1, 1, h, w
        else:
            q, kv = (F.pad(v, (0, -w % s, 0, -h % s)) for v in (q, kv))
            rows, columns, sh, sw = q.shape[2] // s, q.shape[3] // s, s, s

        def windows(v, parts):
            v = v.reshape(n, parts * c, rows, sh, columns, sw).permute(0, 2, 4, 1, 3, 5)
            v = v.reshape(n * rows * columns, parts, c // self.head, self.head, sh * sw)
            return v.permute(1, 0, 2, 4, 3).contiguous()

        k, v = windows(kv, 2)
        out = F.scaled_dot_product_attention(windows(q, 1)[0], k, v).transpose(2, 3)
        out = out.reshape(n, rows, columns, c, sh, sw).permute(0, 3, 1, 4, 2, 5)
        out = out.reshape(n, c, rows * sh, columns * sw)[:, :, :h, :w]
        return pixels * torch.sigmoid(self.gate_proj(self.out_proj(out)))


class ConvGate(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        c = max(16, b // 4)
        self.conv_sem_align, self.conv_det_align = nn.Conv2d(a, c, 1, bias=False), nn.Conv2d(b, c, 1, bias=False)
        self.branch_1x1 = nn.Conv2d(2 * c, c, 1, bias=False)
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c, bias=False), nn.Conv2d(2 * c, c, 1, bias=False)
        )
        self.norm, self.conv_out = norm2d(c), nn.Conv2d(c, b, 1)

    def forward(self, map_, pixels):
        x = torch.cat([self.conv_sem_align(map_), self.conv_det_align(pixels)], 1)
        return pixels * torch.sigmoid(self.conv_out(F.gelu(self.norm(self.branch_1x1(x) + self.branch_3x3(x)))))


class PixelReference(nn.Module):
    """BiRefNet-V2's inward reference: the page's pixels folded to a stage's size, gated by its map."""

    def __init__(self, stride, a, b=96, overlap=0.2):
        super().__init__()
        self.stride, self.over = stride, int(overlap * stride)
        self.ipt_blk = PixelConvs(3 * (stride + 2 * self.over) ** 2, b)
        self.gate = WindowGate(a, b) if stride > 1 else ConvGate(a, b)

    def forward(self, page, map_):
        s, o = self.stride, self.over
        if o:
            v = F.pad(page, (o, o, o, o), mode="reflect").unfold(2, s + 2 * o, s).unfold(3, s + 2 * o, s)
            v = v.permute(0, 1, 4, 5, 2, 3).contiguous().flatten(1, 3)
        else:
            v = F.pixel_unshuffle(page, s) if s > 1 else page
        return self.gate(map_, self.ipt_blk(v))


class OutwardReference(nn.Module):
    def __init__(self, c, hidden=16):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False), norm2d(c), nn.GELU(),
            nn.Conv2d(c, hidden, 1, bias=False), norm2d(hidden), nn.GELU(),
        )  # fmt: skip
        self.gdt_convs_attn = nn.Conv2d(hidden, c, 1)

    def forward(self, x):
        return x * (1 + self.gdt_convs_attn(self.feat(x)).sigmoid())


class Ink(nn.Module):
    """BiRefNet-V2's decoder on the ConvNeXt's maps. forward(page, maps, vit): logits [1, 2, H, W] (strokes,
    outline), its last map, and its map at stride 16."""

    widths = (1536, 768, 384, 192)

    def __init__(self):
        super().__init__()
        out = (*self.widths[1:], 96)
        self.pyramid_necks = nn.ModuleList(nn.Conv2d(a, b, 1) for a, b in zip(ConvNext.widths[::-1], self.widths))
        self.feed = nn.ModuleList(nn.Conv2d(1024, c, 1, bias=False) for c in self.widths[:3])
        self.inward_refs = nn.ModuleList(PixelReference(s, c) for s, c in zip((32, 16, 8, 4, 1), (*self.widths, 96)))
        self.decoder_blocks = nn.ModuleList(InkBlock(a + 96, b) for a, b in zip(self.widths, out))
        self.or_module = nn.ModuleList(OutwardReference(c) for c in out[:3])
        self.conv_out1 = nn.Conv2d(192, 2, 1)

    def forward(self, page, maps, vit):
        h, w = page.shape[2:]
        x, middle = None, None
        for k, m in enumerate(maps[::-1]):
            y = self.pyramid_necks[k](larger(m, (h // 2 ** (5 - k), w // 2 ** (5 - k))))
            if k < 3:  # (the ViT's last block for the coarsest)
                more = self.feed[k](vit[2 - k].to(y.dtype))
                y = y + F.interpolate(more, size=y.shape[2:], mode="bilinear", align_corners=False)
            y = y if x is None else y + larger(x, y.shape[2:])
            x = self.decoder_blocks[k](torch.cat((y, self.inward_refs[k](page, y)), 1))
            if k == 1:
                middle = x
            if k < 3:
                x = self.or_module[k](x)
        x = larger(x, (h, w))
        x = torch.cat((x, self.inward_refs[4](page, x)), 1)
        return self.conv_out1(x), x, middle


class ConvNormRelu(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.conv, self.batch_norm = nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b)

    def forward(self, x):
        return F.relu(self.batch_norm(self.conv(x)))


class Detail(nn.Module):
    """ViTMatte's detail module: what to add to the logits of text and of effects, from coarse context and the page."""

    def __init__(self, context=1792, page=6):
        super().__init__()
        self.convstream = nn.ModuleList(ConvNormRelu(a, b, 2) for a, b in ((page, 16), (16, 32), (32, 64)))
        widths = ((context + 64, 96), (96 + 32, 48), (48 + 16, 24), (24 + page, 16))
        self.fusion_blocks = nn.ModuleList(ConvNormRelu(a, b) for a, b in widths)
        self.matting_convs = nn.Sequential(nn.Conv2d(16, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.Conv2d(16, 2, 1))

    def forward(self, context, page, logits):
        maps = [torch.cat([page, 2 * logits.sigmoid() - 1], 1)]
        for conv in self.convstream:
            maps.append(conv(maps[-1]))
        for block, m in zip(self.fusion_blocks, maps[::-1]):
            up = F.interpolate(context, scale_factor=2, mode="bilinear", align_corners=False)
            context = block(torch.cat([m, up], 1))
        return self.matting_convs(context).float()


# --- The model ---------------------------------------------------------------------------------


@dataclass
class Page:
    mask: np.ndarray  # bool [H, W]: the lettering's ink, at the page's size
    boxes: np.ndarray  # float32 [N, 4]: x0, y0, x1, y1 in the page's pixels, dialogue first
    kinds: np.ndarray  # int64 [N]: 0 text, 1 sound effect
    scores: np.ndarray  # float32 [N], 0 to 1


class KoharuLayout(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        taps = tuple(config["vit_taps"])
        self.backbone, self.vit = ConvNext(), ViT(config["vit_scale"], taps)
        self.detector, self.check = Detector(), Check()
        self.close = Close() if config["close"] else None
        self.late_vit = LateViT(taps) if config["late_vit"] else None
        self.ink, self.letters, self.detail = Ink(), MLP(256, 256, 256, 384), Detail()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    @classmethod
    def from_pretrained(cls, source, name="apexH1", device=None, revision=None):
        """`source`: a .safetensors file, a folder that holds NAME.safetensors, or a Hugging Face repository."""
        from safetensors import safe_open

        path = Path(source)
        if path.is_dir():
            path = path / f"{name}.safetensors"
        elif path.suffix != ".safetensors":
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(str(source), f"{name}.safetensors", revision=revision))
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with safe_open(path, "pt", device=str(device)) as f:
            config = json.loads(f.metadata()["config"])
            weights = {k: f.get_tensor(k) for k in f.keys()}
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(weights, strict=True, assign=True)
        # The file is bf16 throughout. The backbones and the mask stage run in it; the rest in fp32, as it
        # was taught, and so do the close look's norms and the sums between its blocks.
        for part in (model.detector, model.check, model.letters):
            part.float()
        if model.close is not None:
            model.close.eyes.place.data = model.close.eyes.place.data.float()
            for m in model.close.modules():
                if isinstance(m, nn.LayerNorm):
                    m.float()
        for k, v in (("mean", MEAN), ("std", STD)):
            setattr(model, k, torch.tensor(v, device=device).view(1, 3, 1, 1))
        return model.eval().requires_grad_(False)

    @property
    def device(self):
        return self.mean.device

    def size_for(self, h, w):
        """The size a page is read at: `long_side`, or less where it would have more than `area` pixels."""
        if min(h, w) <= 0:
            raise ValueError("image dimensions must be positive")
        area, long = self.config["area"], self.config["long_side"]
        side = min(long, int((area * max(h, w) / min(h, w)) ** 0.5) // 32 * 32)
        return max(1, round(h * side / max(h, w))), max(1, round(w * side / max(h, w)))

    def clear_device_cache(self):
        self.detector.encoder.places.clear()
        self.detector.decoder.anchors.clear()
        self.detector.decoder.project = None
        for layer in self.detector.decoder.layers:
            layer.cross_attn.share = None

    @torch.inference_mode()
    def forward(self, image):
        """image: a PIL image, or uint8 RGB [H, W, 3]."""
        rgb = np.ascontiguousarray(image if isinstance(image, np.ndarray) else np.asarray(image.convert("RGB")))
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"expected uint8 RGB [H, W, 3], got {rgb.dtype} {rgb.shape}")
        shape = rgb.shape[:2]
        h, w = self.size_for(*shape)
        page = torch.tensor(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
        if (h, w) != shape:
            page = F.interpolate(page, (h, w), mode="bilinear", align_corners=False, antialias=True)
        x = (F.pad(page, (0, -w % 32, 0, -h % 32), value=1.0) - self.mean) / self.std

        found = self.find(x)
        keep, texts, boxes, kinds, scores = self.choose(x, found)
        z = self.paint(x, h, w, found, keep, texts).amax(0)
        if (h, w) != shape:
            z = F.interpolate(z[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]
        boxes = (boxes * (max(shape) / max(h, w))).copy()
        return Page((z >= 0).cpu().numpy().copy(), boxes, kinds.copy(), scores.copy())

    def find(self, x):
        """The likeliest proposals: boxes in x's pixels, scores, kinds (0 text, 1 effect, 2 on an object)."""
        maps = self.backbone(x.to(HALF))
        vit, middle = self.vit(x)
        logits, boxes, queries = self.detector([m.float() for m in maps[1:]], [t.float() for t in vit])
        score, kind = logits[0].float().sigmoid()[:, [0, 1, 3]].max(1)
        score, top = score.topk(min(self.config["proposals"], score.numel()))
        b = boxes[0, top].float() * x.new_tensor([x.shape[3], x.shape[2]] * 2)
        boxes = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
        return dict(
            maps=maps, vit=vit, middle=middle, boxes=boxes, score=score, kind=kind[top], queries=queries[0, top].float()
        )

    def choose(self, x, found):
        """Text needs the detector's `bar`. A sound effect needs `rule.bar` of the detector's logit and the
        check's together; one the detector gives less than `bar` is taken only where the boxes taken already
        cover less than half of it."""
        bar, rule = self.config["bar"], self.config["rule"]
        boxes, score, kind = found["boxes"], found["score"], found["kind"]
        said = self.check(boxes, score, kind.clamp_max(1), found["queries"], found["vit"], x.shape[2:])
        if self.close is not None:
            at = ((kind == EFFECT) & (score >= rule["second_chance"])).nonzero()[:, 0]
            if len(at):
                with torch.autocast(x.device.type, dtype=HALF):
                    own = self.close(x * self.std + self.mean, boxes[at], score[at], said[at])
                said = said.index_copy(0, at, own.float())
        z = torch.logit(score.clamp(1e-5, 1 - 1e-5)) * (1 - rule["share"]) + rule["share"] * said
        table = torch.cat([boxes, score[:, None], kind[:, None], z[:, None]], 1).cpu().numpy()
        b, s, k, z = table[:, :4], table[:, 4], table[:, 5], table[:, 6]
        texts = np.where((k == TEXT) & (s >= bar))[0]
        effects = (k == EFFECT) & (z >= rule["bar"])
        keep = [*texts, *np.where(effects & (s >= bar))[0]]
        second = np.where(effects & (s < bar) & (s >= rule["second_chance"]))[0]
        for i in sorted(second, key=lambda i: -z[i]):
            xs, ys = (np.linspace(b[i, j], b[i, j + 2], 26)[1:-1] for j in (0, 1))
            o = b[keep]
            across = (xs >= o[:, :1]) & (xs <= o[:, 2:3])
            down = (ys >= o[:, 1:2]) & (ys <= o[:, 3:])
            if not len(o) or (across[:, None] & down[:, :, None]).any(0).mean() < 0.5:
                keep.append(i)
        keep = np.array(keep, np.int64)
        kinds = k[keep].astype(np.int64)
        scores = np.where(kinds == TEXT, s[keep], 1 / (1 + np.exp(-z[keep]))).astype(np.float32)
        return torch.from_numpy(keep).to(x.device), len(texts), b[keep], kinds, scores

    @staticmethod
    def _layer_norm_2d(m):
        return F.layer_norm(m.movedim(1, 3).float(), (m.shape[1],)).movedim(3, 1)

    @staticmethod
    def _near_band(at, lo, hi):
        return (at >= lo - 3) & (at <= hi + 3)

    def _build_letter_prior(
        self, boxes_t, queries_t, last_f, bias, rows, columns, sub_keep, sub_texts, h, w, low
    ):
        n = len(sub_keep)
        if n == 0:
            return None
        size = last_f.shape[1:]
        b = boxes_t[sub_keep].floor()
        live = (
            self._near_band(rows, b[:, 1:2], b[:, 3:4])[:, :, None]
            & self._near_band(columns, b[:, 0:1], b[:, 2:3])[:, None]
        )
        live[:, h:] = False
        live[:, :, w:] = False
        del b
        read = self.letters(queries_t[sub_keep])
        read = (read * read.shape[-1] ** -0.5).view(2 * n, len(last_f))
        z = torch.addmm(bias.repeat(n)[:, None], read, last_f.flatten(1)).view(n, 2, *size)
        del read
        z = z.amax(1)
        z.clamp_min_(low)
        z.masked_fill_(~live, low)
        priors = []
        wheres = []
        for sl in (slice(None, sub_texts), slice(sub_texts, None)):
            if len(z[sl]) > 0:
                priors.append(z[sl].amax(0))
                wheres.append(live[sl].any(0))
            else:
                priors.append(z.new_full(size, low))
                wheres.append(torch.full(size, low > 0, dtype=torch.bool, device=z.device))
        prior = torch.stack(priors)
        where = torch.stack(wheres)
        del z, live
        return prior, where

    def paint(self, x, h, w, found, keep, texts):
        """Logits [2, h, w] of the page's text and of its effects: ink where 0 and more."""
        low, vit, maps = self.config["low"], found["vit"], found["maps"]
        if self.late_vit is not None:
            vit = self.late_vit(found["middle"], vit[0])
        y = x.to(HALF)
        ink, last, middle = self.ink(y, maps, vit)
        ink, last, bias = ink.float(), last[0].float(), self.ink.conv_out1.bias.float()
        size, n = last.shape[1:], len(keep)
        rows, columns = (torch.arange(v, device=x.device)[None] for v in size)
        b = found["boxes"][keep].floor()
        live = (
            self._near_band(rows, b[:, 1:2], b[:, 3:4])[:, :, None]
            & self._near_band(columns, b[:, 0:1], b[:, 2:3])[:, None]
        )
        live[:, h:] = False
        live[:, :, w:] = False
        read = self.letters(found["queries"][keep])
        read = (read * read.shape[-1] ** -0.5).view(2 * n, len(last))
        z = torch.addmm(bias.repeat(n)[:, None], read, last.flatten(1)).view(n, 2, *size)
        z = z.amax(1).clamp_min(low).masked_fill(~live, low)
        none = z.new_full((1, *size), low)
        halves = (slice(None, texts), slice(texts, None))
        prior = torch.stack([torch.cat([z[s], none]).amax(0) for s in halves])
        where = torch.stack([torch.cat([live[s], none > 0]).any(0) for s in halves])

        coarse = F.interpolate(vit[-1].float(), size=maps[2].shape[2:], mode="bilinear", align_corners=False)
        context = torch.cat([self._layer_norm_2d(maps[2]), middle.float(), self._layer_norm_2d(coarse)], 1).to(HALF)
        more = self.detail(context, y, torch.cat([ink, prior.amax(0)[None, None]], 1).to(HALF))[0]
        return (prior + more).masked_fill(~where, low)[:, :h, :w]

    @torch.inference_mode()
    def infer_shared(self, image, low_score=0.10, obj_score=0.40, need_extra=True):
        """Single-pass inference sharing backbone, ViT, late_vit, ink, and context between normal
        and recovered low-confidence / on-object proposals."""
        rgb = np.ascontiguousarray(image if isinstance(image, np.ndarray) else np.asarray(image.convert("RGB")))
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"expected uint8 RGB [H, W, 3], got {rgb.dtype} {rgb.shape}")
        shape = rgb.shape[:2]
        h, w = self.size_for(*shape)
        page = torch.tensor(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
        if (h, w) != shape:
            page = F.interpolate(page, (h, w), mode="bilinear", align_corners=False, antialias=True)
        x = (F.pad(page, (0, -w % 32, 0, -h % 32), value=1.0) - self.mean) / self.std
        del page

        found = self.find(x)
        keep, texts, boxes, kinds, _scores = self.choose(x, found)

        if need_extra:
            s, k = found["score"], found["kind"]
            sub = ((s >= low_score) & (k < 2)) | ((s >= obj_score) & (k == 2))
            sub[keep] = False
            t_idx = torch.where(sub & (k != EFFECT))[0]
            e_idx = torch.where(sub & (k == EFFECT))[0]
            extra_keep = torch.cat([t_idx, e_idx])
            del s, k, sub, e_idx

        low = self.config["low"]
        boxes_t = found["boxes"]
        queries_t = found["queries"]
        vit = found["vit"]
        maps = found["maps"]
        middle_vit = found["middle"]
        del found

        if self.late_vit is not None:
            vit = self.late_vit(middle_vit, vit[0])
        del middle_vit

        y = x.to(HALF)
        del x

        ink, last, middle = self.ink(y, maps, vit)
        coarse = F.interpolate(vit[-1].float(), size=maps[2].shape[2:], mode="bilinear", align_corners=False)
        context = torch.cat([self._layer_norm_2d(maps[2]), middle.float(), self._layer_norm_2d(coarse)], 1).to(HALF)
        del maps, vit, middle, coarse

        ink_f = ink.float()
        del ink
        last_f = last[0].float()
        del last
        bias = self.ink.conv_out1.bias.float()
        size = last_f.shape[1:]
        rows, columns = (torch.arange(v, device=y.device)[None] for v in size)

        norm_prior = self._build_letter_prior(
            boxes_t, queries_t, last_f, bias, rows, columns, keep, texts, h, w, low
        )
        extra_prior = (
            self._build_letter_prior(
                boxes_t, queries_t, last_f, bias, rows, columns, extra_keep, len(t_idx), h, w, low
            )
            if need_extra
            else None
        )
        del last_f, boxes_t, queries_t, bias, rows, columns
        if need_extra:
            del extra_keep, t_idx

        def finish_detail(prior_pair, split=False):
            if prior_pair is None:
                empty = np.zeros(shape, dtype=bool)
                return (empty, empty.copy()) if split else empty
            prior, where = prior_pair
            more = self.detail(context, y, torch.cat([ink_f, prior.amax(0)[None, None]], 1).to(HALF))[0]
            out = (prior + more).masked_fill(~where, low)[:, :h, :w]
            del more
            if split:
                if (h, w) != shape:
                    out = F.interpolate(out[None], size=shape, mode="bilinear", align_corners=False)[0]
                arr = (out >= 0).cpu().numpy()
                return arr[0].copy(), arr[1].copy()
            merged = out.amax(0)
            if (h, w) != shape:
                merged = F.interpolate(merged[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]
            return (merged >= 0).cpu().numpy().copy()

        text_mask, effect_mask = finish_detail(norm_prior, split=True)
        del norm_prior
        extra_mask = finish_detail(extra_prior, split=False) if need_extra else np.zeros(shape, dtype=bool)
        del extra_prior
        scale = max(shape) / max(h, w)
        return (
            text_mask,
            effect_mask,
            extra_mask,
            np.array(boxes * scale, dtype=np.float32, copy=True),
            np.array(kinds, dtype=np.int64, copy=True),
        )
