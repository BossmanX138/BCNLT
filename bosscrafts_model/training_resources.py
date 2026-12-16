"""Resource measurements and placement for guarded Pantheon training."""
from __future__ import annotations

import ctypes
import os

from .config import ModelConfig
from .pantheon_stages import pantheon_parameter_count


def guarded_stage_devices(value: object) -> tuple[str, str, str]:
    """The guarded controller supports CUDA device zero and host CPU stages."""
    if (
        type(value) is not list or len(value) != 3
        or value[0] != "cuda" or any(item not in ("cuda", "cpu") for item in value)
    ):
        raise ValueError("stage_devices must contain three cuda or cpu entries, starting with cuda")
    return value[0], value[1], value[2]


def placement_parameter_counts(config: ModelConfig, devices: tuple[str, str, str]) -> tuple[int, int]:
    embedding = config.vocab_size * config.width
    stage = (pantheon_parameter_count(config) - embedding) // 3
    cpu = devices.count("cpu") * stage
    return pantheon_parameter_count(config) - cpu, cpu


def process_memory_counters() -> dict[str, int]:
    """Return resident and committed memory counters on Windows."""
    if os.name != "nt":
        raise ValueError("Windows process memory measurements are required")
    from ctypes import wintypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = kernel.K32GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError(ctypes.get_last_error(), "cannot read process memory")
    return {
        "working_set": int(counters.WorkingSetSize),
        "peak_working_set": int(counters.PeakWorkingSetSize),
        "committed": int(counters.PagefileUsage),
        "peak_committed": int(counters.PeakPagefileUsage),
    }


def host_memory_status() -> tuple[int, int]:
    if os.name != "nt":
        raise ValueError("Windows memory status is required")

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
            ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
            ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
            ("avail_extended", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("cannot read available host memory")
    return int(status.avail_phys), int(status.avail_page)


def available_host_bytes() -> int:
    return host_memory_status()[0]
