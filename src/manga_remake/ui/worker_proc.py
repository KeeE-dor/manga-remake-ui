"""Isolated inference worker subprocess and Workspace-compatible client proxy.

Runs ONNX sessions, PyTorch/Koharu/RoMa loading, and heavy pipeline stages in a
dedicated child Python process with its own GIL and cyclic GC so the PyQt6 GUI
event loop can keep processing input during cold model initialization.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import multiprocessing
from multiprocessing.connection import answer_challenge, deliver_challenge
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import pickle
import queue
import secrets
import select
import socket
import struct
import sys
import threading
from typing import Any

import numpy as np

from ..application.workflow import Workspace
from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..domain.types import PageLayers, PageOutcome
from ..inference.manifest import resolve_models_dir
from ..pipeline import BoundedMemoryCache, CancelToken, SerialPipelineRunner
from ..pipeline.cache import NoopCache
from ..storage.files import log

_HEADER_STRUCT = struct.Struct("<I")
_MAX_FRAME_BYTES = 128 << 20
_ORIG_WORKSPACE_RENDER = Workspace.render
_ORIG_WORKSPACE_RENDER_INPUTS = Workspace.render_inputs
_ORIG_WORKSPACE_MATCH = Workspace.match


def _write_frame(sock: socket.socket, payload: Any) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(_HEADER_STRUCT.pack(len(data)) + data)


def _read_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("worker socket closed")
        buf.extend(chunk)
    return bytes(buf)


class _Handshake:
    """Bounded raw messages for multiprocessing's mutual challenge protocol."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock

    def send_bytes(self, data: bytes) -> None:
        self.sock.sendall(_HEADER_STRUCT.pack(len(data)) + data)

    def recv_bytes(self, maxlength: int) -> bytes:
        size, = _HEADER_STRUCT.unpack(_read_exact(self.sock, _HEADER_STRUCT.size))
        if not 0 < size <= maxlength:
            raise multiprocessing.AuthenticationError("Invalid handshake size")
        return _read_exact(self.sock, size)


def _authenticate(sock: socket.socket, key: bytes, *, parent: bool) -> None:
    channel = _Handshake(sock)
    steps = (deliver_challenge, answer_challenge) if parent else (answer_challenge, deliver_challenge)
    for step in steps:
        step(channel, key)
    sock.settimeout(None)


def _read_frame(sock: socket.socket) -> Any:
    header = _read_exact(sock, _HEADER_STRUCT.size)
    (size,) = _HEADER_STRUCT.unpack(header)
    if size <= 0 or size > _MAX_FRAME_BYTES:
        raise ValueError(f"Invalid worker frame size: {size}")
    return pickle.loads(_read_exact(sock, size))


def _pack_arrays(arrays: dict[str, np.ndarray | None]) -> tuple[dict[str, Any], SharedMemory | None]:
    contiguous: list[tuple[str, np.ndarray]] = []
    total = 0
    for name, arr in arrays.items():
        if arr is None:
            continue
        c_arr = np.ascontiguousarray(arr)
        if c_arr.dtype.hasobject:
            raise TypeError("Shared image data must not contain Python objects")
        contiguous.append((name, c_arr))
        total += c_arr.nbytes
    if total == 0:
        return {"shm": None, "specs": {}}, None
    shm = SharedMemory(create=True, size=total)
    specs: dict[str, tuple[tuple[int, ...], str, int, int]] = {}
    offset = 0
    for name, c_arr in contiguous:
        nbytes = c_arr.nbytes
        dst = np.frombuffer(shm.buf, dtype=np.uint8, count=nbytes, offset=offset)
        dst[:] = c_arr.view(np.uint8).reshape(-1)
        del dst
        specs[name] = (tuple(c_arr.shape), c_arr.dtype.str, offset, nbytes)
        offset += nbytes
    return {"shm": shm.name, "specs": specs}, shm


def _release_owned(shm: SharedMemory) -> None:
    # Only the creating process unlinks the segment, after the reader has copied it.
    try:
        shm.unlink()
    finally:
        shm.close()


def _unpack_arrays(payload: dict[str, Any], *, immutable=False) -> dict[str, np.ndarray | None]:
    shm_name = payload.get("shm")
    specs = payload.get("specs") or {}
    result: dict[str, np.ndarray | None] = {}
    if not shm_name or not specs:
        return result
    shm = SharedMemory(name=shm_name, create=False)
    try:
        for name, (shape, dtype_str, offset, nbytes) in specs.items():
            # PageLayers accepts immutable byte-backed arrays without a second snapshot.
            with shm.buf[offset:offset + nbytes] as block:
                data = bytes(block) if immutable else bytearray(block)
            result[name] = np.frombuffer(data, dtype=dtype_str).reshape(shape)
    finally:
        shm.close()
    return result


def _pack_layers(layers: PageLayers) -> tuple[dict[str, Any], SharedMemory | None]:
    meta, shm = _pack_arrays(
        {
            "base": layers.base,
            "top": layers.top,
            "mask": layers.mask,
            "review_text": layers.review_text,
            "flattened": layers.flattened,
        }
    )
    meta["edit_version"] = layers.edit_version
    meta["reports"] = layers.reports
    return meta, shm


def _unpack_layers(payload: dict[str, Any]) -> PageLayers:
    arrs = _unpack_arrays(payload, immutable=True)
    return PageLayers(
        base=arrs["base"],
        top=arrs["top"],
        mask=arrs.get("mask"),
        review_text=arrs.get("review_text"),
        flattened=arrs.get("flattened"),
        edit_version=int(payload.get("edit_version", 0)),
        reports=payload["reports"],
    )


def _worker_vram_snapshot() -> dict[str, Any]:
    info: dict[str, Any] = {"pid": os.getpid()}
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            info["torch_alloc_mb"] = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
            info["torch_max_alloc_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            info["torch_max_reserved_mb"] = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
            info["cuda_used_mb"] = round((total_b - free_b) / (1024 * 1024), 1)
            info["cuda_total_mb"] = round(total_b / (1024 * 1024), 1)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _MemCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            proc = ctypes.windll.kernel32.GetCurrentProcess()
            counters = _MemCounters(cb=ctypes.sizeof(_MemCounters))
            if ctypes.windll.psapi.GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
                info["worker_rss"] = int(counters.WorkingSetSize)
                info["worker_peak_rss"] = int(counters.PeakWorkingSetSize)
        except Exception:
            pass
    return info


class _WorkerServer:
    """Child-process execution loop owning one persistent `Workspace`."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._write_lock = threading.Lock()
        self._jobs: queue.Queue[dict | None] = queue.Queue()
        self._token_lock = threading.Lock()
        self._tokens: dict[int, CancelToken] = {}
        self._shm_lock = threading.Lock()
        self._held_shm: dict[str, SharedMemory] = {}
        self._work: Workspace | None = None

    def _send(self, msg: dict[str, Any]) -> None:
        with self._write_lock:
            _write_frame(self._sock, msg)

    def _release_shm(self, name: str) -> None:
        with self._shm_lock:
            shm = self._held_shm.pop(name, None)
        if shm is not None:
            _release_owned(shm)

    def _release_all_shm(self) -> None:
        with self._shm_lock:
            items = list(self._held_shm.values())
            self._held_shm.clear()
        for shm in items:
            _release_owned(shm)

    def _ensure_work(self, cfg, models_dir) -> Workspace:
        if self._work is None or self._work.runner.config.resource != cfg.resource:
            if self._work is not None:
                self._work.close()
            self._work = Workspace(cfg, models_dir)
        self._work.runner.config = cfg
        return self._work

    def _enqueue(self, req: dict[str, Any]) -> None:
        # Register before publishing so cancellation covers waiting and running jobs.
        with self._token_lock:
            self._tokens[req["req_id"]] = CancelToken()
        self._jobs.put(req)

    def _cancel_current(self, req_id: int) -> None:
        with self._token_lock:
            token = self._tokens.get(req_id)
            if token is not None:
                token.cancel()

    def _reader_loop(self) -> None:
        try:
            while True:
                req = _read_frame(self._sock)
                cmd = req.get("cmd")
                if cmd == "cancel":
                    self._cancel_current(req["req_id"])
                elif cmd == "release_shm":
                    self._release_shm(str(req.get("name") or ""))
                elif cmd == "shutdown":
                    return
                else:
                    self._enqueue(req)
        except (EOFError, OSError):
            return
        finally:
            with self._token_lock:
                for token in self._tokens.values():
                    token.cancel()
            self._jobs.put(None)

    def _handle_job(self, req: dict[str, Any]) -> None:
        req_id = req["req_id"]
        with self._token_lock:
            token = self._tokens[req_id]
        try:
            stage = PipelineStage.MATCH if req["cmd"] == "match" else PipelineStage.ALIGN
            token.check_cancelled(stage)
            reply = self._dispatch(req, req_id, token)
            self._send({"kind": "result", "req_id": req_id, "ok": True, "data": reply})
        except BaseException as exc:
            if isinstance(exc, EngineError):
                err = {
                    "type": "EngineError",
                    "stage": exc.stage,
                    "code": exc.code,
                    "message": exc.message,
                    "page_id": exc.page_id,
                    "source_chain": exc.source_chain,
                }
            else:
                err = {"type": type(exc).__name__, "message": str(exc)}
            self._send({"kind": "result", "req_id": req_id, "ok": False, "error": err})
        finally:
            with self._token_lock:
                del self._tokens[req_id]

    def _progress_cb(self, req_id: int):
        return lambda stage, i=None, total=None: self._send(
            {"kind": "progress", "req_id": req_id, "stage": stage, "i": i, "total": total}
        )

    def _dispatch_render(self, req: dict[str, Any], req_id: int, token: CancelToken) -> dict[str, Any]:
        work = self._ensure_work(req["cfg"], req["models"])
        prev_cache = work.runner.cache
        if req.get("use_cache") is False:
            work.runner.cache = NoopCache()
        work.runner.recompute = req.get("recompute")
        work.runner.progress = self._progress_cb(req_id)
        try:
            if req["cmd"] == "render_inputs":
                out = work.render_inputs(req["pair"], token, _unpack_arrays(req["inputs_shm"]))
            else:
                out = work.render(req["pair"], token)
        finally:
            work.runner.cache = prev_cache
            work.runner.recompute = None
        layers = out.layers
        actual_device = work.layout.actual_device if work.layout else work.options["requested_device"]
        packed, shm = _pack_layers(layers)
        if shm is not None:
            with self._shm_lock:
                self._held_shm[shm.name] = shm
        return {
            "layers": packed,
            "outcome": replace(out, layers=None),
            "actual_device": actual_device,
        }

    def _dispatch(self, req: dict[str, Any], req_id: int, token: CancelToken) -> Any:
        cmd = req["cmd"]
        if cmd == "ping":
            return {"pid": os.getpid()}
        if cmd == "vram":
            return _worker_vram_snapshot()
        if cmd == "clear":
            if self._work is not None:
                self._work.close()
                self._work.runner.cache = BoundedMemoryCache()
            return {"cleared": True}
        if cmd == "match":
            work = self._ensure_work(req["cfg"], req["models"])
            work.runner.progress = self._progress_cb(req_id)
            pairs, candidates, matrix = work.match(
                req["raw"], req["top"], req["strategy"], manual=req["manual"], token=token, outputs=req["outputs"],
                excluded_raw=req.get("excluded_raw", ()),
                feature_folder=req.get("feature_folder"), with_matrix=True,
            )
            return {"pairs": pairs, "candidates": candidates, "matrix": matrix if req.get("with_matrix") else None}
        if cmd in ("render", "render_inputs"):
            return self._dispatch_render(req, req_id, token)
        raise ValueError(f"Unknown worker command: {cmd!r}")

    def serve(self) -> None:
        reader = threading.Thread(target=self._reader_loop, name="worker-stdin", daemon=True)
        reader.start()
        try:
            while True:
                req = self._jobs.get()
                if req is None:
                    break
                self._handle_job(req)
        finally:
            if self._work is not None:
                try:
                    self._work.close()
                except Exception:
                    pass
                self._work = None
            self._release_all_shm()


def serve_socket(port: int, token: bytes, trusted=(), models=None) -> None:
    """Entry point executed inside the isolated inference worker process."""
    sys.stdout = sys.stderr
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with socket.create_connection(("127.0.0.1", port), timeout=15.0) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        _authenticate(sock, token, parent=False)
        if trusted:
            # Trust comes exclusively from this launch, never from a preset or a job.
            from ..pipeline.plugins import enable
            loaded = enable([folder for folder, _, _ in trusted], models)
            if tuple((ext.folder, ext.name, ext.version) for ext in loaded) != trusted:
                raise ValueError("Plugin changed since launch. Review and restart.")
        _WorkerServer(sock).serve()


def _reconstruct_error(err: dict[str, Any]) -> Exception:
    etype = err.get("type", "RuntimeError")
    msg = err.get("message", "worker error")
    if etype == "EngineError":
        return EngineError(err["stage"], err["code"], msg, err["page_id"], err["source_chain"])
    mapping = {
        "ValueError": ValueError,
        "FileNotFoundError": FileNotFoundError,
        "FileExistsError": FileExistsError,
        "OSError": OSError,
        "RuntimeError": RuntimeError,
    }
    cls = mapping.get(etype, RuntimeError)
    return cls(msg)


@dataclass
class _DeviceStub:
    actual_device: str = ""


class WorkerProcessClient:
    """Manages one lazy persistent inference worker process with cancel & crash recovery."""

    def __init__(self, models_dir: Path, *, extensions=()) -> None:
        self._trusted = tuple((ext.folder, ext.name, ext.version) for ext in extensions)
        self._models_dir = models_dir
        self._proc: multiprocessing.Process | None = None
        self._sock: socket.socket | None = None
        self._write_lock = threading.Lock()
        self._req_seq = 0
        self._last_spawn_ms: float = 0.0
        self.spawn_count = 0

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None and self._proc.is_alive() else None

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive() and self._sock is not None

    def ensure_started(self) -> socket.socket:
        if self._proc is not None and self._proc.is_alive() and self._sock is not None:
            return self._sock
        from time import perf_counter

        t0 = perf_counter()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        srv.settimeout(30.0)
        token = secrets.token_bytes(32)
        ctx = multiprocessing.get_context("spawn")
        proc = ctx.Process(
            target=serve_socket,
            args=(port, token, self._trusted, self._models_dir),
            name="manga-inference-worker",
            daemon=True,
        )
        conn = None
        try:
            proc.start()
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(15.0)
            _authenticate(conn, token, parent=True)
        except Exception:
            if conn is not None:
                conn.close()
            if proc.pid is None:
                raise
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=3.0)
            raise
        finally:
            srv.close()
        self._proc = proc
        self._sock = conn
        self.spawn_count += 1
        self._last_spawn_ms = round((perf_counter() - t0) * 1000.0, 2)
        log("info", "inference_worker_started", pid=proc.pid, spawn_ms=self._last_spawn_ms)
        return conn

    def _send(self, msg: dict[str, Any]) -> None:
        sock = self._sock
        if sock is None:
            raise BrokenPipeError("worker not running")
        with self._write_lock:
            _write_frame(sock, msg)

    def _cleanup_dead(self) -> int | None:
        proc, sock = self._proc, self._sock
        self._proc = None
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if proc is None:
            return None
        proc.join(timeout=1.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)
        return proc.exitcode

    def _wait_reply(self, sock, req_id, token, progress):
        # Only the pipeline thread writes requests/cancellation. Qt merely sets the token.
        while True:
            if token is not None:
                if token.is_cancelled():
                    self._send({"cmd": "cancel", "req_id": req_id})
                    token = None
                elif not select.select([sock], [], [], 0.025)[0]:
                    continue
            msg = _read_frame(sock)
            if msg.get("req_id") != req_id:
                raise ValueError("Unexpected worker reply")
            if msg.get("kind") == "result":
                return msg
            if msg.get("kind") == "progress" and progress is not None:
                progress(msg.get("stage"), msg.get("i"), msg.get("total"))

    def request(self, payload: dict[str, Any], *, token: CancelToken | None = None, progress=None) -> Any:
        stage = PipelineStage.MATCH if payload["cmd"] == "match" else PipelineStage.ALIGN
        if token is not None:
            token.check_cancelled(stage)
        sock = self.ensure_started()
        if token is not None:
            token.check_cancelled(stage)
        self._req_seq += 1
        req_id = self._req_seq
        try:
            self._send({**payload, "req_id": req_id})
            reply = self._wait_reply(sock, req_id, token, progress)
        except (EOFError, OSError, ValueError, pickle.UnpicklingError) as exc:
            rc = self._cleanup_dead()
            log("error", "inference_worker_crashed", returncode=rc, reason=type(exc).__name__)
            raise EngineError(
                stage,
                ErrorCode.EXTERNAL_TOOL_FAILED,
                f"推理子进程异常退出 (exit={rc})，下次操作将自动重启",
            ) from exc
        # Application errors are valid replies. Keep the worker and its model cache.
        if not reply["ok"]:
            raise _reconstruct_error(reply["error"])
        return reply["data"]

    def release_shm(self, name: str | None) -> None:
        if not name or not self.alive:
            return
        try:
            self._send({"cmd": "release_shm", "name": name})
        except OSError:
            pass

    def close(self) -> None:
        proc, sock = self._proc, self._sock
        self._proc = None
        self._sock = None
        if proc is None:
            return
        try:
            if proc.is_alive() and sock is not None:
                with self._write_lock:
                    _write_frame(sock, {"cmd": "shutdown"})
                proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
        except Exception:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            log("info", "inference_worker_closed", pid=proc.pid)


class RemoteWorkspace:
    """Drop-in Workspace proxy backed by an isolated inference subprocess."""

    def __init__(self, config, models=None, *, extensions=()) -> None:
        self.models = resolve_models_dir(models)
        self.runner = SerialPipelineRunner(config)
        self.match_cache = BoundedMemoryCache(max_entries=4096)
        force_cpu = os.environ.get("MANGA_LAYOUT_FORCE_CPU") == "1"
        if force_cpu:
            log("info", "workspace_forced_cpu")
        self.options = dict(
            requested_device="auto" if config.resource.use_gpu_directml and not force_cpu else "cpu",
            allow_cpu_fallback=config.resource.allow_cpu_fallback,
        )
        self.layout = _DeviceStub(self.options["requested_device"])
        self.manager = None
        self.graph = None
        self._client = WorkerProcessClient(self.models, extensions=extensions)
        self._inproc_fallback: Workspace | None = None

    def _use_inproc_fallback(self) -> bool:
        return (
            Workspace.render is not _ORIG_WORKSPACE_RENDER
            or Workspace.render_inputs is not _ORIG_WORKSPACE_RENDER_INPUTS
            or Workspace.match is not _ORIG_WORKSPACE_MATCH
        )

    def _fallback_work(self) -> Workspace:
        if self._inproc_fallback is None:
            self._inproc_fallback = Workspace(self.runner.config, self.models)
            self._inproc_fallback.match_cache = self.match_cache
        self._inproc_fallback.runner.config = self.runner.config
        self._inproc_fallback.runner.recompute = self.runner.recompute
        self._inproc_fallback.runner.progress = self.runner.progress
        return self._inproc_fallback

    def sessions(self):
        return self._fallback_work().sessions()

    def vram_stats(self) -> dict[str, Any]:
        if not self._client.alive:
            return {}
        try:
            return self._client.request({"cmd": "vram"})
        except Exception:
            return {}

    def match(self, raw, top, strategy, *, manual=None, token=None, outputs=(),
              excluded_raw=(), preview=None, feature_folder=None, with_matrix=False):
        if strategy != "model" or self._use_inproc_fallback():
            # Keep model-free matching local and share the application's configured steps.
            return self._fallback_work().match(
                raw, top, strategy, manual=manual, token=token, outputs=outputs, excluded_raw=excluded_raw,
                preview=preview, feature_folder=feature_folder, with_matrix=with_matrix,
            )
        data = self._client.request(
            {
                "cmd": "match",
                "cfg": self.runner.config,
                "models": self.models,
                "raw": raw,
                "top": top,
                "strategy": strategy,
                "manual": manual,
                "outputs": outputs,
                "excluded_raw": excluded_raw,
                "feature_folder": feature_folder,
                "with_matrix": with_matrix,
            },
            token=token,
            progress=self.runner.progress,
        )
        result = data["pairs"], data["candidates"]
        return (*result, data["matrix"]) if with_matrix else result

    def _decode_render_reply(self, data: dict[str, Any]) -> PageOutcome:
        self.layout.actual_device = str(data.get("actual_device") or self.options["requested_device"])
        packed = data["layers"]
        try:
            return replace(data["outcome"], layers=_unpack_layers(packed))
        finally:
            self._client.release_shm(packed.get("shm"))

    def _run_inproc(self, method_name: str, *args):
        fb = self._fallback_work()
        prev_cache = fb.runner.cache
        if isinstance(self.runner.cache, NoopCache):
            fb.runner.cache = NoopCache()
        try:
            return getattr(fb, method_name)(*args)
        finally:
            fb.runner.cache = prev_cache

    def render(self, pair, token=None):
        if self._use_inproc_fallback():
            return self._run_inproc("render", pair, token)
        token = token or CancelToken()
        token.check_cancelled(PipelineStage.ALIGN)
        data = self._client.request(
            {
                "cmd": "render",
                "cfg": self.runner.config,
                "models": self.models,
                "pair": pair,
                "recompute": self.runner.recompute,
                "use_cache": not isinstance(self.runner.cache, NoopCache),
            },
            token=token,
            progress=self.runner.progress,
        )
        return self._decode_render_reply(data)

    def render_inputs(self, pair, token, inputs):
        if self._use_inproc_fallback():
            return self._run_inproc("render_inputs", pair, token, inputs)
        token = token or CancelToken()
        token.check_cancelled(PipelineStage.ALIGN)
        packed, shm = _pack_arrays(inputs)
        try:
            data = self._client.request(
                {
                    "cmd": "render_inputs",
                    "cfg": self.runner.config,
                    "models": self.models,
                    "pair": pair,
                    "recompute": self.runner.recompute,
                    "use_cache": not isinstance(self.runner.cache, NoopCache),
                    "inputs_shm": packed,
                },
                token=token,
                progress=self.runner.progress,
            )
            return self._decode_render_reply(data)
        finally:
            if shm is not None:
                _release_owned(shm)

    def close(self) -> None:
        if self._inproc_fallback is not None:
            self._inproc_fallback.close()
            self._inproc_fallback = None
        self._client.close()
        self.match_cache = BoundedMemoryCache(max_entries=4096)
