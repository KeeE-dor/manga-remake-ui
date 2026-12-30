"""Isolated inference worker subprocess and Workspace-compatible client proxy.

Runs ONNX sessions, PyTorch/Koharu/RoMa loading, and heavy pipeline stages in a
dedicated child Python process with its own GIL and cyclic GC so the PyQt6 GUI
event loop never stalls during cold model initialization.
"""
from __future__ import annotations

from dataclasses import dataclass
import multiprocessing
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import pickle
import queue
import secrets
import socket
import struct
import sys
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..application.workflow import Workspace
from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..domain.types import PageLayers
from ..engines.match import MatchEngine, scan_pages
from ..inference.manifest import resolve_models_dir
from ..pipeline import BoundedMemoryCache, CancelToken, SerialPipelineRunner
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


def _unpack_arrays(payload: dict[str, Any]) -> dict[str, np.ndarray | None]:
    shm_name = payload.get("shm")
    specs = payload.get("specs") or {}
    result: dict[str, np.ndarray | None] = {}
    if not shm_name or not specs:
        return result
    shm = SharedMemory(name=shm_name, create=False)
    try:
        for name, (shape, dtype_str, offset, nbytes) in specs.items():
            dtype = np.dtype(dtype_str)
            count = nbytes // dtype.itemsize if dtype.itemsize else 0
            view = np.frombuffer(shm.buf, dtype=dtype, count=count, offset=offset)
            result[name] = view.reshape(shape).copy()
            del view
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
    return meta, shm


def _unpack_layers(payload: dict[str, Any]) -> PageLayers:
    arrs = _unpack_arrays(payload)
    return PageLayers(
        base=arrs["base"],
        top=arrs["top"],
        mask=arrs.get("mask"),
        review_text=arrs.get("review_text"),
        flattened=arrs.get("flattened"),
        edit_version=int(payload.get("edit_version", 0)),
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
        self._active_req: int | None = None
        self._active_token: CancelToken | None = None
        self._shm_lock = threading.Lock()
        self._held_shm: dict[str, SharedMemory] = {}
        self._work: Workspace | None = None
        self._stop = threading.Event()

    def _send(self, msg: dict[str, Any]) -> None:
        with self._write_lock:
            _write_frame(self._sock, msg)

    def _release_shm(self, name: str) -> None:
        with self._shm_lock:
            shm = self._held_shm.pop(name, None)
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass

    def _release_all_shm(self) -> None:
        with self._shm_lock:
            items = list(self._held_shm.values())
            self._held_shm.clear()
        for shm in items:
            try:
                shm.close()
            except Exception:
                pass

    def _ensure_work(self, cfg, models_dir) -> Workspace:
        if self._work is None or self._work.runner.config.resource != cfg.resource:
            if self._work is not None:
                self._work.close()
            self._work = Workspace(cfg, models_dir)
        self._work.runner.config = cfg
        return self._work

    def _cancel_current(self, req_id: int | None) -> None:
        with self._token_lock:
            if self._active_token is not None and (req_id is None or self._active_req == req_id):
                self._active_token.cancel()

    def _reader_loop(self) -> None:
        try:
            while not self._stop.is_set():
                req = _read_frame(self._sock)
                cmd = req.get("cmd")
                if cmd == "cancel":
                    self._cancel_current(req.get("req_id"))
                elif cmd == "release_shm":
                    self._release_shm(str(req.get("name") or ""))
                elif cmd == "shutdown":
                    self._cancel_current(None)
                    self._stop.set()
                    self._jobs.put(None)
                    return
                else:
                    self._jobs.put(req)
        except (EOFError, OSError):
            self._cancel_current(None)
            self._stop.set()
            self._jobs.put(None)

    def _handle_job(self, req: dict[str, Any]) -> None:
        req_id = req["req_id"]
        cmd = req["cmd"]
        token = CancelToken()
        with self._token_lock:
            self._active_req = req_id
            self._active_token = token
        try:
            reply = self._dispatch(req, req_id, token)
            self._send({"kind": "result", "req_id": req_id, "ok": True, "data": reply})
        except BaseException as exc:
            if isinstance(exc, EngineError):
                err = {
                    "type": "EngineError",
                    "stage": exc.stage,
                    "code": exc.code,
                    "message": exc.message,
                }
            else:
                err = {"type": type(exc).__name__, "message": str(exc)}
            self._send({"kind": "result", "req_id": req_id, "ok": False, "error": err})
        finally:
            with self._token_lock:
                self._active_req = None
                self._active_token = None

    def _progress_cb(self, req_id: int):
        return lambda stage, i=None, total=None: self._send(
            {"kind": "progress", "req_id": req_id, "stage": stage, "i": i, "total": total}
        )

    def _dispatch_render(self, req: dict[str, Any], req_id: int, token: CancelToken) -> dict[str, Any]:
        work = self._ensure_work(req["cfg"], req["models"])
        work.runner.recompute = req.get("recompute")
        work.runner.progress = self._progress_cb(req_id)
        try:
            if req["cmd"] == "render_inputs":
                out = work.render_inputs(req["pair"], token, _unpack_arrays(req["inputs_shm"]))
            else:
                out = work.render(req["pair"], token)
        finally:
            work.runner.recompute = None
        layers = out.layers
        actual_device = work.layout.actual_device if work.layout else work.options["requested_device"]
        if isinstance(layers, PageLayers):
            packed, shm = _pack_layers(layers)
            kind, field = "layers", "layers"
        else:
            packed, shm = _pack_arrays({"flattened": layers.flattened})
            kind, field = "flattened", "flattened"
        if shm is not None:
            with self._shm_lock:
                self._held_shm[shm.name] = shm
        return {
            "kind": kind,
            field: packed,
            "status": out.status,
            "reports": tuple(out.reports),
            "warnings": tuple(getattr(out, "warnings", ())),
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
            pairs, candidates = work.match(
                req["raw"], req["top"], req["strategy"], req["split"], req["manual"], token, req["outputs"]
            )
            return {"pairs": pairs, "candidates": candidates}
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


def serve_socket(port: int, token: str = "") -> None:
    """Entry point executed inside the isolated inference worker process."""
    sys.stdout = sys.stderr
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    auth = (token or os.environ.pop("MANGA_WORKER_TOKEN", "")).encode("ascii")
    sock = socket.create_connection(("127.0.0.1", int(port)), timeout=15.0)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        _write_frame(sock, {"hello": auth})
        _WorkerServer(sock).serve()
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _reconstruct_error(err: dict[str, Any]) -> Exception:
    etype = err.get("type", "RuntimeError")
    msg = err.get("message", "worker error")
    if etype == "EngineError":
        return EngineError(err["stage"], err["code"], msg)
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

    def __init__(self, models_dir: Path) -> None:
        self._models_dir = models_dir
        self._proc: multiprocessing.Process | None = None
        self._sock: socket.socket | None = None
        self._write_lock = threading.Lock()
        self._req_seq = 0
        self._active_req_id: int | None = None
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
        token = secrets.token_hex(16)
        ctx = multiprocessing.get_context("spawn")
        proc = ctx.Process(
            target=serve_socket,
            args=(port, token),
            name="manga-inference-worker",
            daemon=True,
        )
        proc.start()
        try:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(30.0)
            hello = _read_frame(conn)
            if not isinstance(hello, dict) or not secrets.compare_digest(
                hello.get("hello", b""), token.encode("ascii")
            ):
                conn.close()
                raise RuntimeError("Worker handshake failed")
            conn.settimeout(None)
        except Exception:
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

    def cancel_active(self) -> None:
        req_id = self._active_req_id
        if req_id is None or not self.alive:
            return
        try:
            self._send({"cmd": "cancel", "req_id": req_id})
        except OSError:
            pass

    def _cleanup_dead(self) -> int | None:
        proc, sock = self._proc, self._sock
        self._proc = None
        self._sock = None
        self._active_req_id = None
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

    def request(self, payload: dict[str, Any], *, token: CancelToken | None = None, progress=None) -> Any:
        sock = self.ensure_started()
        self._req_seq += 1
        req_id = self._req_seq
        payload = {**payload, "req_id": req_id}
        self._active_req_id = req_id
        try:
            self._send(payload)
            if token is not None and token.is_cancelled():
                self.cancel_active()
            while True:
                msg = _read_frame(sock)
                if msg.get("req_id") != req_id:
                    continue
                if msg.get("kind") == "progress":
                    if progress is not None:
                        progress(msg.get("stage"), msg.get("i"), msg.get("total"))
                    if token is not None and token.is_cancelled():
                        self.cancel_active()
                    continue
                if msg.get("kind") == "result":
                    if not msg.get("ok"):
                        raise _reconstruct_error(msg["error"])
                    return msg["data"]
        except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
            rc = self._cleanup_dead()
            log("error", "inference_worker_crashed", returncode=rc, reason=type(exc).__name__)
            raise EngineError(
                PipelineStage.SEGMENT,
                ErrorCode.EXTERNAL_TOOL_FAILED,
                f"推理子进程异常退出 (exit={rc})，下次操作将自动重启",
            ) from exc
        finally:
            self._active_req_id = None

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
        self._active_req_id = None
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

    def __init__(self, config, models=None) -> None:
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
        self._client = WorkerProcessClient(self.models)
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
        self._inproc_fallback.runner.config = self.runner.config
        self._inproc_fallback.runner.recompute = self.runner.recompute
        self._inproc_fallback.runner.progress = self.runner.progress
        return self._inproc_fallback

    def sessions(self):
        return self._fallback_work().sessions()

    def cancel_active(self) -> None:
        self._client.cancel_active()

    def vram_stats(self) -> dict[str, Any]:
        if not self._client.alive:
            return {}
        try:
            return self._client.request({"cmd": "vram"})
        except Exception:
            return {}

    def match(self, raw, top, strategy, split=False, manual=None, token=None, outputs=()):
        if self._use_inproc_fallback():
            return self._fallback_work().match(raw, top, strategy, split, manual, token, outputs)
        if strategy != "model":
            # Name / order matching uses zero models; keep it instant in-process.
            m = self.runner.config.matching
            opts = dict(split_spreads=split, output_dirs=outputs, cancel_token=token)
            pages = scan_pages(raw, "raw", recursive=m.raw_recursive, **opts)
            candidates = scan_pages(top, "top", recursive=m.top_recursive, **opts)
            if not pages or not candidates:
                raise ValueError("目录中未找到可用图像")
            engine = MatchEngine(None, strategy=strategy, manual=manual, cache=self.match_cache)
            decisions, _ = self.runner.run_batch_match(pages, candidates, engine, token)
            lookup = {p.page_id: p for p in candidates}
            return [
                SimpleNamespace_pair(a, lookup.get(d.matched_page), d)
                for a, d in zip(pages, decisions, strict=True)
            ], candidates
        data = self._client.request(
            {
                "cmd": "match",
                "cfg": self.runner.config,
                "models": self.models,
                "raw": raw,
                "top": top,
                "strategy": strategy,
                "split": split,
                "manual": manual,
                "outputs": outputs,
            },
            token=token,
            progress=self.runner.progress,
        )
        return data["pairs"], data["candidates"]

    def _decode_render_reply(self, data: dict[str, Any]):
        self.layout.actual_device = str(data.get("actual_device") or self.options["requested_device"])
        if data["kind"] == "layers":
            packed = data["layers"]
            try:
                layers = _unpack_layers(packed)
            finally:
                self._client.release_shm(packed.get("shm"))
        else:
            packed = data["flattened"]
            try:
                arrs = _unpack_arrays(packed)
                layers = SimpleNamespace(flattened=arrs["flattened"])
            finally:
                self._client.release_shm(packed.get("shm"))
        return SimpleNamespace(
            layers=layers,
            status=data["status"],
            reports=data["reports"],
            warnings=data.get("warnings", ()),
        )

    def render(self, pair, token=None):
        if self._use_inproc_fallback():
            return self._fallback_work().render(pair, token)
        token = token or CancelToken()
        token.check_cancelled(PipelineStage.ALIGN)
        data = self._client.request(
            {
                "cmd": "render",
                "cfg": self.runner.config,
                "models": self.models,
                "pair": pair,
                "recompute": self.runner.recompute,
            },
            token=token,
            progress=self.runner.progress,
        )
        return self._decode_render_reply(data)

    def render_inputs(self, pair, token, inputs):
        if self._use_inproc_fallback():
            return self._fallback_work().render_inputs(pair, token, inputs)
        token = token or CancelToken()
        token.check_cancelled(PipelineStage.ALIGN)
        if pair.raw.path and pair.top and pair.top.path and pair.raw.path.is_file() and pair.top.path.is_file():
            return self.render(pair, token)
        packed, shm = _pack_arrays({"base_rgb": inputs["base_rgb"], "top_rgb": inputs["top_rgb"]})
        try:
            data = self._client.request(
                {
                    "cmd": "render_inputs",
                    "cfg": self.runner.config,
                    "models": self.models,
                    "pair": pair,
                    "recompute": self.runner.recompute,
                    "inputs_shm": packed,
                },
                token=token,
                progress=self.runner.progress,
            )
            return self._decode_render_reply(data)
        finally:
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass

    def close(self) -> None:
        if self._inproc_fallback is not None:
            self._inproc_fallback.close()
            self._inproc_fallback = None
        self._client.close()
        self.match_cache = BoundedMemoryCache(max_entries=4096)


def SimpleNamespace_pair(raw, top, decision):
    from ..application.workflow import Pair

    return Pair(raw, top, decision)
