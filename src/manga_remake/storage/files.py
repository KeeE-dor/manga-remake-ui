"""Portable settings, verified atomic writes and legacy MRP1 projects."""
import atexit
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
from struct import pack
import threading
import time
from uuid import uuid4

import numpy as np
from PIL import Image

from ..domain.config import RETIRED_SETTINGS, load_config_dict
from ..domain.errors import EngineError, ErrorCode
from ..domain.types import CropRegion, PageLayers, PageRef
from ..engines.blend import blend_soft_alpha
from ..engines.match import load_rgb
from ..inference.device import emit_inference_log as log

LIMIT = 256 * 1024 * 1024
REGION = {CropRegion.FULL: "full"}
_ENCODE_POOL_LOCK = threading.Lock()
_ENCODE_POOL: ThreadPoolExecutor | None = None


def encode_pool() -> ThreadPoolExecutor:
    global _ENCODE_POOL
    if _ENCODE_POOL is not None:
        return _ENCODE_POOL
    with _ENCODE_POOL_LOCK:
        if _ENCODE_POOL is None:
            pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="png-encode")
            atexit.register(pool.shutdown, wait=False)
            _ENCODE_POOL = pool
        return _ENCODE_POOL


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _retry_nt_replace(op):
    if os.name != "nt":
        return op()
    for attempt in range(6):
        try:
            return op()
        except PermissionError as exc:
            if attempt == 5 or getattr(exc, "winerror", None) not in (5, 32, None):
                raise
            time.sleep(0.02 * (attempt + 1))


def atomic(path, data, previous=None):
    """Install with no-clobber semantics unless replacing a verified prior version."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as stream:
            written = stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if written != len(data) or tmp.stat().st_size != len(data):
            raise OSError("Truncated atomic write")
        if previous is None:
            if os.name == "nt":
                _retry_nt_replace(lambda: tmp.rename(path))
            else:
                os.link(tmp, path)
        else:
            if path.is_symlink() or digest(path) != previous:
                raise FileExistsError(path.name)
            _retry_nt_replace(lambda: os.replace(tmp, path))
        log("info", "file_committed", suffix=path.suffix, size=len(data))
    except OSError as exc:
        log("error", "commit_failed", reason=type(exc).__name__, suffix=path.suffix)
        raise
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode()


def config_dict(config, original=None):
    obj = dict(original or {})
    obj.pop("config", None)
    fields = asdict(config)
    obj.update(fields.pop("unknown_fields"))
    fields.pop("warnings")
    for retired in RETIRED_SETTINGS.values():
        for key in retired:
            obj.pop(key, None)
    for key, value in fields.items():
        if isinstance(value, dict) and isinstance(obj.get(key), dict):
            value = {**obj[key], **value}
        for retired in RETIRED_SETTINGS.get(key, ()):
            value.pop(retired, None)
        obj[key] = value
    if not config.stage_order:
        obj.pop("stage_order", None)
    return obj


def settings(path, *, base=None, desktop=None):
    obj = read_json(path) if path.exists() else {}
    if isinstance(obj, dict) and "schema_version" in obj and "overrides" in obj:
        from ..pipeline.plan import apply_preset
        config = apply_preset(base or load_config_dict({"version": 2}), obj)
        return config, dict(config_dict(config), desktop=desktop or {})
    config = load_config_dict(obj or {"version": 2})
    known = config_dict(config)
    for key in ("matching", "align", "mask", "output", "resource"):
        extra = set(obj.get(key, {})) - set(known[key])
        if extra:
            log("warning", "unknown_settings", section=key, fields=sorted(extra))
    for warning in config.warnings:
        log("warning", "config_migration", reason=warning)
    return config, obj


_MAGIC = {
    "PNG": lambda d: d.startswith(b"\x89PNG\r\n\x1a\n"),
    "JPEG": lambda d: d.startswith(b"\xff\xd8\xff"),
    "JPG": lambda d: d.startswith(b"\xff\xd8\xff"),
    "WEBP": lambda d: len(d) >= 12 and d[:4] == b"RIFF" and d[8:12] == b"WEBP",
}


def image_bytes(array, fmt="PNG", **kwargs):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format=fmt, **kwargs)
    data = stream.getvalue()
    check = _MAGIC.get(fmt.upper())
    if not data or (check is not None and not check(data)):
        raise ValueError("Invalid encoded image")
    return data


def opaque_mask(layers):
    return layers.mask if layers.mask is not None else np.full(layers.base.shape[:2], 255, np.uint8)


def project_bytes(layers, raw, top=None, saved=None, metadata=None, *, preencoded=None):
    if not raw.path.is_file():
        raise FileNotFoundError(raw.path.name)
    if digest(raw.path) != raw.content_fingerprint:
        raise ValueError("Original file changed")
    h, w = layers.base.shape[:2]
    meta = dict(metadata or {})
    meta.update(version=1, raw_path=raw.path.resolve(), raw_region=REGION[raw.region],
                raw_sha256=raw.content_fingerprint,
                width=w, height=h, edited=int(bool(layers.edit_version)))
    if top:
        meta["top_path"] = top.path
    if saved:
        meta["saved_png_path"] = saved
    if any(set("\r\n") & set(str(v)) or set("\r\n=") & set(k) for k, v in meta.items()):
        raise ValueError("Invalid MRP metadata")
    header = "".join(f"{k}={v}\n" for k, v in meta.items()).encode()
    wanted = [("mask", opaque_mask(layers)), ("top", layers.top)]
    if layers.review_text is not None:
        wanted.append(("review", layers.review_text))
    cached = preencoded or {}
    encoded = {name: cached[name] for name, _ in wanted if name in cached}
    tasks = [(name, arr) for name, arr in wanted if name not in encoded]
    if len(tasks) > 1:
        encoded.update(
            zip(
                (name for name, _ in tasks),
                encode_pool().map(lambda item: image_bytes(item[1], compress_level=1), tasks),
            )
        )
    elif len(tasks) == 1:
        encoded[tasks[0][0]] = image_bytes(tasks[0][1], compress_level=1)
    chunks = (header, encoded["mask"], encoded.get("review", b""), encoded["top"])
    if max(map(len, chunks)) > LIMIT:
        raise ValueError("MRP chunk exceeds 256 MiB")
    return b"MRP1" + b"".join(pack("<I", len(c)) + c for c in chunks)


def _chunk(stream, checksum=None):
    prefix = stream.read(4)
    size = int.from_bytes(prefix, "little")
    if len(prefix) != 4 or size > LIMIT or size > os.fstat(stream.fileno()).st_size - stream.tell():
        raise ValueError("Invalid MRP chunk size")
    block = stream.read(size)
    if len(block) != size:
        raise ValueError("Truncated MRP")
    if checksum is not None:
        checksum.update(prefix)
        checksum.update(block)
    return block


def _plane(data, mode, size):
    with Image.open(BytesIO(data), formats=["PNG"]) as img:
        if img.size != size:
            raise ValueError("MRP layer dimensions changed")
        # Native MRP planes are 8-bit grayscale or RGB PNG. Keep Pillow's
        # conversions for older palettes, alpha, 16-bit and animated PNGs.
        if img.mode == mode and data[24:25] == b"\x08" and not getattr(img, "is_animated", False):
            import cv2
            try:
                pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            except cv2.error:
                pixels = None
            if pixels is not None and pixels.shape[:2] == size[::-1] and pixels.dtype == np.uint8:
                if mode == "RGB" and pixels.shape[2:] == (3,):
                    pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
                elif mode != "L" or pixels.ndim != 2:
                    return np.asarray(img)
                pixels.setflags(write=False)
                return pixels
        return np.asarray(img if img.mode == mode else img.convert(mode))


def open_project(path, *, expected_digest=None, expected_raw=None):
    path = Path(path)
    with path.open("rb") as stream:
        if stream.read(4) != b"MRP1":
            raise ValueError("Not an MRP1 project")
        checksum = sha256(b"MRP1") if expected_digest is not None else None
        header, mask, review, top = (_chunk(stream, checksum) for _ in range(4))
        if checksum is not None and checksum.hexdigest() != expected_digest:
            raise ValueError("Project checksum mismatch")
        if stream.read(1):
            raise ValueError("Trailing MRP bytes")
    try:
        header_text = header.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Invalid MRP header encoding") from exc
    meta = dict(line.split("=", 1) for line in header_text.splitlines() if "=" in line)
    if "version" in meta and meta["version"] != "1":
        raise ValueError(f"Unsupported MRP version: {meta['version']}")
    if meta.get("raw_region", "full") != "full":
        raise ValueError("不支持非整页工程，请使用原版本打开")
    raw_str = meta.get("raw_path", "").strip()
    if expected_raw is None:
        if not raw_str:
            raise ValueError("Missing MRP raw_path")
        if raw_str.startswith(("\\\\", "//")):
            raise ValueError("Unsafe UNC raw_path in MRP")
        raw = Path(raw_str)
        if not raw.is_absolute() and ".." in raw.parts:
            raise ValueError("Unsafe relative raw_path in MRP")
    else:
        raw = Path(raw_str)
        if (
            raw != expected_raw.path.resolve()
            or meta.get("raw_sha256") != expected_raw.content_fingerprint
            or meta.get("raw_region") != REGION[expected_raw.region]
        ):
            raise ValueError("Project does not match selected source")
    try:
        size = (int(meta.get("width", 0)), int(meta.get("height", 0)))
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid MRP dimensions") from exc
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError("Invalid MRP dimensions")
    if not raw.is_absolute():
        raw = path.parent / raw
    if not raw.is_file():
        raise FileNotFoundError(f"缺少工程原图 {raw.name}")
    has_sha = "raw_sha256" in meta
    if expected_raw is not None:
        fingerprint = expected_raw.content_fingerprint
    elif has_sha:
        fingerprint = meta["raw_sha256"]
    else:
        log("warning", "project_original_unverified", reason="legacy_no_fingerprint")
        fingerprint = digest(raw)
    page = PageRef("raw", raw.name, raw.stem, fingerprint, path=raw)

    def read_base():
        try:
            base = load_rgb(page)
        except EngineError as exc:
            if exc.code == ErrorCode.INPUT_CHANGED and expected_raw is None and has_sha:
                log("error", "project_original_changed", reason="fingerprint_mismatch")
                raise ValueError("工程原图内容已改变 / Project original changed") from exc
            raise
        if size != base.shape[1::-1]:
            raise ValueError("Original dimensions changed")
        return base

    # Bound concurrent allocations. Compare each PNG header to the project
    # dimensions before decoding and check them against the original as well.
    if min(size) > 0 and 512 * 512 <= size[0] * size[1] <= 16_000_000:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="mrp") as pool:
            color = pool.submit(_plane, top, "RGB", size)
            alpha = pool.submit(_plane, mask, "L", size)
            base = read_base()
            text = _plane(review, "L", size) if review else None
            a, b = alpha.result(), color.result()
    else:
        base = read_base()
        a, b = _plane(mask, "L", size), _plane(top, "RGB", size)
        text = _plane(review, "L", size) if review else None
    edited = meta.get("edited") in ("true", "1")
    log("info", "project_opened", edited=edited, width=size[0], height=size[1])
    return meta, PageLayers(base, b, a, text, blend_soft_alpha(base, b, a), edit_version=int(edited))


def project_path(root, page):
    rel = Path(page.relative_path).parent / (page.display_name + ".mrp")
    current = root / "remake" / "remake_projects" / rel
    old = root / "remake_projects" / rel
    return old if old.is_file() and not current.is_file() else current
