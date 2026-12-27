#!/usr/bin/env python3
"""Generate synthetic manga-like page pairs for the macOS full-chain E2E workflow.

Raw pages contain panels and screentone; top pages add speech bubbles with Japanese
text so Koharu/RoMa still have to detect and align real overlays.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
)


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def draw_raw_page(page_idx: int, width: int, height: int, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (width, height), (248, 246, 242))
    draw = ImageDraw.Draw(img)
    margin, gap, cols, rows = 40, 24, 2, 2
    panel_w = (width - 2 * margin - gap) // cols
    panel_h = (height - 2 * margin - gap) // rows
    for row in range(rows):
        for col in range(cols):
            x0 = margin + col * (panel_w + gap)
            y0 = margin + row * (panel_h + gap)
            x1, y1 = x0 + panel_w, y0 + panel_h
            tone = rng.randint(190, 235)
            draw.rectangle([x0, y0, x1, y1], fill=(tone, tone, tone - 4), outline=(20, 20, 20), width=5)
            step = rng.choice((14, 18, 22))
            for yy in range(y0 + 10, y1 - 8, step):
                for xx in range(x0 + 10, x1 - 8, step):
                    if rng.random() < 0.55:
                        radius = rng.choice((2, 3, 4))
                        draw.ellipse([xx - radius, yy - radius, xx + radius, yy + radius], fill=(70, 70, 70))
            cx, cy, radius = rng.randint(x0 + 30, x1 - 30), rng.randint(y0 + 30, y1 - 30), rng.randint(18, 55)
            if rng.random() < 0.5:
                draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=(25, 25, 25), width=4)
            else:
                draw.line([x0 + 16, y1 - 18, x1 - 16, y0 + 18], fill=(25, 25, 25), width=3)
    draw.text((width - 150, height - 110), f"{page_idx + 1:02d}", fill=(15, 15, 15), font=load_font(64))
    return img


def draw_top_page(raw: Image.Image, page_idx: int, width: int, height: int) -> Image.Image:
    img = raw.copy()
    draw = ImageDraw.Draw(img)
    font = load_font(42)
    bubbles = (
        (width // 2, height // 4, 220, 130, f"第{page_idx + 1}話\nテストページです！"),
        (width // 2, height * 3 // 4, 230, 140, "この文字と吹き出しを\n検出してください"),
    )
    for cx, cy, rx, ry, text in bubbles:
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(255, 255, 255), outline=(15, 15, 15), width=5)
        draw.multiline_text((cx, cy), text, fill=(10, 10, 10), font=font, anchor="mm", align="center", spacing=10)
    return img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pages", type=int, default=10)
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--height", type=int, default=1300)
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    raw_dir, top_dir = args.out / "raw", args.out / "top"
    raw_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(args.pages):
        raw = draw_raw_page(idx, args.width, args.height, rng)
        name = f"{idx + 1:03d}.png"
        raw.save(raw_dir / name)
        draw_top_page(raw, idx, args.width, args.height).save(top_dir / name)
    print(f"generated {args.pages} page pairs in {args.out}")


if __name__ == "__main__":
    main()
