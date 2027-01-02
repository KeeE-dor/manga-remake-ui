"""CPU inference policy shared by batch and interactive workers. No eager ML imports."""
from functools import lru_cache
import os
import struct

from .device import emit_inference_log


def _performance_cores(data):
    # SYSTEM_CPU_SET_INFORMATION is a variable-length sequence. Count SMT siblings once.
    cores = {}
    offset = 0
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        if size < 8 or offset + size > len(data):
            return 0
        if kind == 0 and size >= 20:
            group, core, efficiency, flags = struct.unpack_from("<HxB2xBB", data, offset + 12)
            if not flags & 2 or flags & 4:  # unallocated or allocated to this process
                cores[group, core] = efficiency
        offset += size
    best = max(cores.values(), default=0)
    return sum(level == best for level in cores.values())


def _windows_cores():
    import ctypes as c

    kernel = c.WinDLL("kernel32")
    query = getattr(kernel, "GetSystemCpuSetInformation", None)
    if query is None:
        return 0
    length = c.c_uint32()
    process = c.c_void_p(-1)  # GetCurrentProcess pseudo-handle
    query(None, 0, c.byref(length), process, 0)
    if not length.value:
        return 0
    data = c.create_string_buffer(length.value)
    if not query(data, len(data), c.byref(length), process, 0):
        return 0
    return _performance_cores(data.raw[:length.value])


@lru_cache(maxsize=1)
def cpu_threads():
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        available = min(available, len(os.sched_getaffinity(0)))
    fast = _windows_cores() if os.name == "nt" else 0
    threads = max(1, min(available, fast or max(1, available // 2), 12))
    override = os.getenv("MANGA_CPU_THREADS", "").strip()
    if override.isdecimal() and len(override) <= 5 and int(override):
        threads = min(available, int(override))
    emit_inference_log("info", "cpu_thread_budget", logical=available, performance=fast, threads=threads)
    return threads


def configure_torch_cpu():
    import torch

    # Respect explicit native runtime settings unless the app has its own override.
    if not os.getenv("MANGA_CPU_THREADS") and (os.getenv("OMP_NUM_THREADS") or os.getenv("MKL_NUM_THREADS")):
        return
    threads = cpu_threads()
    # Keep the reference CPU reduction width for the layout and registration models.
    if not os.getenv("MANGA_CPU_THREADS"):
        threads = min(threads, 6)
    if torch.get_num_threads() != threads:
        torch.set_num_threads(threads)
    emit_inference_log("info", "torch_cpu_configured", threads=threads)


def session_options(ort, *, background=False):
    options = ort.SessionOptions()
    threads = cpu_threads()
    options.intra_op_num_threads = max(1, threads // 2) if background else threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = True
    options.enable_mem_pattern = True
    options.enable_mem_reuse = True
    # Avoid wake-up stalls between convolutions, but keep idle background scoring quiet.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0" if background else "1")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options
