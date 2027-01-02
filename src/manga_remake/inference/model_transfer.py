"""Bounded HTTPS transfers and local imports. Only manifest-matching bytes are installed."""
from __future__ import annotations

import hashlib
import http.client
import os
from pathlib import Path
import shutil
import urllib.request

from .device import emit_inference_log
from .manifest import ModelSpec


class Cancelled(Exception):
    pass


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise OSError("拒绝非 HTTPS 重定向")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _copy(stream, part, size, offset, progress, cancelled):
    with part.open("ab" if offset else "wb") as out:
        while True:
            if cancelled():
                raise Cancelled()
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            if offset + len(chunk) > size:
                raise OSError("文件超出清单大小")
            out.write(chunk)
            offset += len(chunk)
            progress(offset, size)
    if offset != size:
        raise OSError("传输中断，已保留下载进度")


def _http(url, part, size, timeout, progress, cancelled):
    from .downloader import validate_download_url

    offset = part.stat().st_size if part.exists() else 0
    if offset >= size:
        offset = 0
    headers = {"User-Agent": "MangaRemake/2", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(validate_download_url(url), headers=headers)
    with urllib.request.build_opener(SecureRedirect()).open(req, timeout=timeout) as resp:
        if resp.status == 200:
            offset = 0
        elif resp.status == 206:
            expected = f"bytes {offset}-{size - 1}/{size}"
            if resp.headers.get("Content-Range") != expected:
                part.unlink(missing_ok=True)
                raise OSError("服务器返回的续传区间不匹配")
        else:
            raise OSError(f"HTTP {resp.status}")
        _copy(resp, part, size, offset, progress, cancelled)


def _install(part, dest, spec, cancelled):
    digest = hashlib.sha256()
    with part.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            if cancelled():
                raise Cancelled()
            digest.update(chunk)
    if part.stat().st_size != spec.size or digest.hexdigest() != spec.sha256.lower():
        part.unlink(missing_ok=True)
        raise OSError("SHA-256 不匹配，未替换原文件")
    if cancelled():
        raise Cancelled()
    os.replace(part, dest)
    emit_inference_log("info", "model_installed", model=spec.name)


def transfer(dest: Path, spec: ModelSpec, sources, *, timeout=15,
             progress=lambda done, total: None, cancelled=lambda: False):
    """Try sources in order; never append bytes from a different mirror."""
    from .downloader import validate_model_filename

    if dest.name != validate_model_filename(spec.name):
        raise ValueError("模型名与清单不符")
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not sources:
        raise OSError("没有已核实的原作者导出文件，请本地导入或填写镜像")
    for source in sources:
        local = isinstance(source, Path)
        key = hashlib.sha256(str(source).encode()).hexdigest()[:16]
        part = dest.with_name(f"{dest.name}.{key}.part")
        if part.is_symlink() or dest.is_symlink():
            raise OSError("不允许通过符号链接安装模型")
        for attempt in range(1 if local else 2):
            if cancelled():
                raise Cancelled()
            try:
                have = part.stat().st_size if part.exists() and not local else 0
                if shutil.disk_usage(dest.parent).free < spec.size - min(spec.size, have):
                    raise OSError("磁盘空间不足")
                if local:
                    if source.stat().st_size != spec.size:
                        raise OSError("本地文件大小不匹配")
                    with source.open("rb") as stream:
                        _copy(stream, part, spec.size, 0, progress, cancelled)
                elif have != spec.size:
                    _http(source, part, spec.size, timeout, progress, cancelled)
                _install(part, dest, spec, cancelled)
                return
            except (OSError, http.client.HTTPException) as exc:
                if getattr(exc, "code", None) == 416:
                    part.unlink(missing_ok=True)
                error = str(exc)
                emit_inference_log("warning", "model_transfer_failed", model=spec.name,
                                   attempt=attempt + 1, reason=type(exc).__name__)
            finally:
                if local:
                    part.unlink(missing_ok=True)
    raise OSError(error)


def is_cached_ready(root: Path, specs) -> bool:
    """Return True when every spec exists with exact size matching `.verified-v1.json`."""
    import json

    if not specs:
        return False
    path = Path(root) / ".verified-v1.json"
    try:
        cache = json.loads(path.read_text("utf8"))
    except (OSError, ValueError):
        return False
    if not isinstance(cache, dict):
        return False
    for name, spec in specs.items():
        file = Path(root) / name
        if not file.is_file():
            return False
        st = file.stat()
        key = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, spec.sha256.lower()]
        if st.st_size != spec.size or cache.get(name) != key:
            return False
    return True


def _write_verified_cache(path: Path, verified: dict) -> None:
    import json

    if not verified:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            emit_inference_log("warning", "model_cache_write_failed", reason=type(exc).__name__)
        return
    tmp = path.parent / f".verified-{os.getpid()}.tmp"
    try:
        with tmp.open("x", encoding="utf8") as out:
            json.dump(verified, out)
        os.replace(tmp, path)
    except OSError as exc:
        emit_inference_log("warning", "model_cache_write_failed", reason=type(exc).__name__)


def check_files(root: Path, specs, *, cancelled=lambda: False, report=lambda *args: None, full=False):
    """Persist verified metadata for ordinary launches; manager rechecks on request."""
    import json

    path = root / ".verified-v1.json"
    try:
        cache = json.loads(path.read_text("utf8"))
    except (OSError, ValueError):
        cache = {}
    verified, states = {}, {}
    for name, spec in specs.items():
        if cancelled():
            raise Cancelled()
        file = root / name
        state = "缺失"
        if file.is_file():
            st = file.stat()
            expected_sha = spec.sha256.lower()
            key = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, expected_sha]
            state = "损坏"
            if st.st_size == spec.size:
                if not full and isinstance(cache, dict) and cache.get(name) == key:
                    state = "已就绪"
                else:
                    report(name, "校验中")
                    h = hashlib.sha256()
                    with file.open("rb") as f:
                        while chunk := f.read(1024 * 1024):
                            if cancelled():
                                raise Cancelled()
                            h.update(chunk)
                    if h.hexdigest() == expected_sha:
                        state = "已就绪"
            if state == "已就绪":
                verified[name] = key
        states[name] = state
        report(name, state)
    if verified != cache:
        _write_verified_cache(path, verified)
    return states
