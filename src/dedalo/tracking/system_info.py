"""Informações de hardware e versões para o manifest."""

import ctypes
import os
import platform
import subprocess


def _ram_gb() -> float | None:
    try:
        if hasattr(os, "sysconf"):
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return round(status.ullTotalPhys / 1e9, 1)
    except (AttributeError, OSError):
        return None


def hardware_info() -> dict:
    return {
        "cpu": platform.processor() or platform.machine() or "desconhecida",
        "cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "os": platform.platform(),
    }


def library_versions() -> dict:
    import numpy

    versions = {"python": platform.python_version(), "numpy": numpy.__version__}
    for name, module in (("torch", "torch"), ("gymnasium", "gymnasium"),
                         ("stable_baselines3", "stable_baselines3"),
                         ("pygame", "pygame")):
        try:
            mod = __import__(module)
            versions[name] = getattr(mod, "__version__", "desconhecida")
        except ImportError:
            versions[name] = None
    return versions


def git_commit(cwd: str | None = None) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL,
            text=True, timeout=5,
        )
        return out.strip() or None
    except (subprocess.SubprocessError, OSError):
        return None
