"""Stable page identities, natural file ordering and reversible spread views."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import file_digest, sha256
import os
from pathlib import Path
import re
import unicodedata

import numpy as np
from PIL import Image

from ...domain.errors import EngineError, ErrorCode, PipelineStage
from ...domain.types import CropRegion, PageRef, ReadingDirection
from ...inference.device import emit_inference_log

EXCLUDED = frozenset(("remake", "remake_projects", "remake_output", "remake_psd",
                      "remake_layers", "auto_psd", "temp_mask", "temp_align", "__macosx"))
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def natural_key(name):
    def token(t):
        if t.isascii() and t.isdigit():
            digits = t.lstrip("0")
            return ("0", len(digits), digits, len(t))
        return (t.lower() if t.isascii() else t, t)
    return tuple(token(t) for t in re.findall(r"[0-9]+|[^0-9]", name))


def _paths(directory, recursive, outputs):
    for path in directory.iterdir():
        if path.name.startswith(".") or path.is_symlink() or path.resolve() in outputs:
            continue
        if path.is_dir():
            if recursive and path.name.lower() not in EXCLUDED and not getattr(path, "is_junction", lambda: False)():
                yield from _paths(path, recursive, outputs)
        elif path.is_file() and path.suffix.lower() in EXTENSIONS:
            yield path


def regions(page, split=True, direction=ReadingDirection.RIGHT_TO_LEFT):
    stem = Path(page.relative_path).stem
    if not split:
        return (replace(page, region=CropRegion.FULL, display_name=stem),)
    order = [CropRegion.RIGHT_HALF, CropRegion.LEFT_HALF]
    if ReadingDirection(direction) == ReadingDirection.LEFT_TO_RIGHT:
        order.reverse()
    return tuple(replace(page, region=r, display_name=f"{stem}_{n}") for n, r in enumerate(order, 1))


def _scan_one(idx, path, split_candidate, cancel_token, skip_unreadable, metadata_only=False):
    if cancel_token:
        cancel_token.check_cancelled(PipelineStage.SCAN)
    try:
        digest = ""
        if not metadata_only:
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        if not skip_unreadable:
            raise
        emit_inference_log("warning", "plan_file_unreadable", reason=type(exc).__name__)
        return idx, None, False
    split = split_candidate
    if split:
        with Image.open(path) as img:
            split = img.width > img.height
    return idx, digest, split


def _scan_parallel(paths, split_spreads, preserve_single_cover, cancel_token, skip_unreadable, report, metadata_only):
    total = len(paths)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        futures = [
            pool.submit(
                _scan_one,
                idx,
                path,
                split_spreads and not (preserve_single_cover and idx == 0 and total > 1),
                cancel_token,
                skip_unreadable,
                metadata_only,
            )
            for idx, path in enumerate(paths)
        ]
        try:
            entries = []
            for idx, fut in enumerate(futures):
                if cancel_token:
                    cancel_token.check_cancelled(PipelineStage.SCAN)
                report(idx)
                entries.append(fut.result())
            return entries
        except BaseException:
            for fut in futures:
                fut.cancel()
            raise


def scan_pages(directory, root_id, *, recursive=False, split_spreads=True,
               preserve_single_cover=False, direction=ReadingDirection.RIGHT_TO_LEFT,
               output_dirs=(), cancel_token=None, skip_unreadable=False, progress=None, metadata_only=False):
    root = Path(directory).resolve(strict=True)
    outputs = {Path(p).resolve() for p in output_dirs}
    if not root_id or any(root.is_relative_to(p) for p in outputs):
        raise ValueError("A distinct input root and source ID are required")
    paths = sorted(_paths(root, recursive, outputs),
                   key=lambda p: tuple(map(natural_key, p.relative_to(root).parts)))
    total = len(paths)

    def report(idx):
        if progress:
            progress('扫描底图' if root_id == 'raw' else '扫描顶图', idx + 1, total, paths[idx])

    if total >= 4:
        if cancel_token:
            cancel_token.check_cancelled(PipelineStage.SCAN)
        entries = _scan_parallel(paths, split_spreads, preserve_single_cover, cancel_token,
                                 skip_unreadable, report, metadata_only)
    else:
        entries = []
        for idx, path in enumerate(paths):
            report(idx)
            split = split_spreads and not (preserve_single_cover and idx == 0 and total > 1)
            entries.append(_scan_one(idx, path, split, cancel_token, skip_unreadable, metadata_only))
    result = []
    for idx, digest, split in entries:
        if digest is None:
            continue
        path = paths[idx]
        page = PageRef(root_id, path.relative_to(root).as_posix(), path.stem, digest, path=path)
        result.extend(regions(page, split, direction))
    emit_inference_log("info", "pages_scanned", files=total, regions=len(result))
    return tuple(result)


def fingerprint_pages(pages, candidates, token, split):
    """Finish the read-only name preview before publishing usable PageRefs."""
    paths = dict.fromkeys(p.path for p in (*pages, *candidates))

    def fingerprint(path):
        _, digest, spread = _scan_one(0, path, split, token, False)
        return digest, spread

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="page-digest") as pool:
        results = dict(zip(paths, pool.map(fingerprint, paths), strict=True))

    def verified(page):
        digest, spread = results[page.path]
        if spread != (page.region != CropRegion.FULL):
            raise EngineError(PipelineStage.SCAN, ErrorCode.INPUT_CHANGED, "Spread changed during scan")
        return replace(page, content_fingerprint=digest)

    return tuple(map(verified, pages)), tuple(map(verified, candidates))


def load_rgb(page):
    import cv2
    data = page.path.read_bytes()
    if sha256(data).hexdigest() != page.content_fingerprint:
        raise EngineError(PipelineStage.MATCH, ErrorCode.INPUT_CHANGED, "Input changed since scan")
    rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None:
        raise EngineError(PipelineStage.MATCH, ErrorCode.IO, "Page decode failed")
    mid = rgb.shape[1] // 2
    if page.region == CropRegion.LEFT_HALF:
        rgb = rgb[:, :mid]
    elif page.region == CropRegion.RIGHT_HALF:
        rgb = rgb[:, mid:]
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def _normalize(text):
    # Legacy keys fold ASCII only, composing Japanese dakuten and handakuten.
    text = re.sub(r".[\u3099\u309a]", lambda m: unicodedata.normalize("NFC", m[0]), text)
    return "".join(c.lower() if c.isascii() else c for c in text)


def name_key(page):
    rel = Path(page.relative_path)
    suffix = {CropRegion.FULL: "", CropRegion.RIGHT_HALF: "_1", CropRegion.LEFT_HALF: "_2"}
    return _normalize(rel.stem + suffix[page.region]), _normalize("/".join(rel.parts[:-1]))
