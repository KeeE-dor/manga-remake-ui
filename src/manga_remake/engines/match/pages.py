"""Stable page identities, natural file ordering."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import file_digest, sha256
from io import BytesIO
import os
from pathlib import Path
import re
import unicodedata

import numpy as np

from ...domain.errors import EngineError, ErrorCode, PipelineStage
from ...domain.types import PageRef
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


def _scan_one(idx, path, cancel_token, skip_unreadable, metadata_only=False):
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
        return idx, None
    return idx, digest


def _scan_parallel(paths, cancel_token, skip_unreadable, report, metadata_only):
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        futures = [
            pool.submit(
                _scan_one,
                idx,
                path,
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


def scan_pages(directory, root_id, *, recursive=False,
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
        entries = _scan_parallel(paths, cancel_token,
                                 skip_unreadable, report, metadata_only)
    else:
        entries = []
        for idx, path in enumerate(paths):
            report(idx)
            entries.append(_scan_one(idx, path, cancel_token, skip_unreadable, metadata_only))
    result = []
    for idx, digest in entries:
        if digest is None:
            continue
        path = paths[idx]
        page = PageRef(root_id, path.relative_to(root).as_posix(), path.stem, digest, path=path)
        result.append(page)
    emit_inference_log("info", "pages_scanned", files=total, regions=len(result))
    return tuple(result)


def fingerprint_pages(pages, candidates, token):
    """Finish the read-only name preview before publishing usable PageRefs."""
    paths = dict.fromkeys(p.path for p in (*pages, *candidates))

    def fingerprint(path):
        return _scan_one(0, path, token, False)[1]

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="page-digest") as pool:
        results = dict(zip(paths, pool.map(fingerprint, paths), strict=True))

    def verified(page):
        return replace(page, content_fingerprint=results[page.path])

    return tuple(map(verified, pages)), tuple(map(verified, candidates))


def _cv2_to_rgb(cv2, raw):
    if raw.size == 0:
        return None
    if raw.dtype == np.uint16:
        raw = (raw >> 8).astype(np.uint8)
    if raw.dtype != np.uint8:
        return None
    if raw.ndim == 3 and raw.shape[2] == 3:
        return np.ascontiguousarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    if raw.ndim == 2:
        return np.ascontiguousarray(cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB))
    if raw.ndim == 3 and raw.shape[2] == 4:
        bgr = raw[:, :, :3].astype(np.uint16)
        alpha = raw[:, :, 3:4].astype(np.uint16)
        composited = ((bgr * alpha + 255 * (255 - alpha) + 127) // 255).astype(np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(composited, cv2.COLOR_BGR2RGB))
    return None


def _pillow_to_rgb(data):
    from PIL import Image

    try:
        with Image.open(BytesIO(data)) as img:
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                rgb_img = bg
            else:
                rgb_img = img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.uint8)
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise EngineError(PipelineStage.MATCH, ErrorCode.IO, "Page decode failed") from exc
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        raise EngineError(PipelineStage.MATCH, ErrorCode.IO, "Page decode failed")
    return np.ascontiguousarray(arr)


def load_rgb(page):
    import cv2

    data = page.path.read_bytes()
    if sha256(data).hexdigest() != page.content_fingerprint:
        raise EngineError(PipelineStage.MATCH, ErrorCode.INPUT_CHANGED, "Input changed since scan")
    raw = cv2.imdecode(
        np.frombuffer(data, np.uint8),
        cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if raw is not None:
        rgb = _cv2_to_rgb(cv2, raw)
        if rgb is not None:
            return rgb
    return _pillow_to_rgb(data)


def _normalize(text):
    # Legacy keys fold ASCII only, composing Japanese dakuten and handakuten.
    text = re.sub(r".[\u3099\u309a]", lambda m: unicodedata.normalize("NFC", m[0]), text)
    return "".join(c.lower() if c.isascii() else c for c in text)


def name_key(page):
    rel = Path(page.relative_path)
    return _normalize(rel.stem), _normalize("/".join(rel.parts[:-1]))
