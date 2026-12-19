"""GPU vendor detection without torch or drivers being installed yet.

Used by the installer (which must decide *before* torch exists) and by the
GPU status UI. ``gpustat`` only speaks ``nvidia-smi``, so AMD cards need a
separate query; on Windows that is the WMI video-controller list.
"""

from __future__ import annotations

import platform as _platform
import subprocess
from typing import Iterable

#: Vendor ids as reported by Linux ``/sys/class/drm``.
_SYSFS_VENDOR_IDS = {"0x1002": "amd", "0x10de": "nvidia"}

_NVIDIA_KEYWORDS = ("nvidia", "rtx", "gtx", "quadro", "tesla", "titan", "mx")
_AMD_KEYWORDS = ("amd", "radeon", "ryzen", "gfx")


def _matches(name: str, keywords: Iterable[str]) -> bool:
    lowered = name.lower()
    return any(keyword in lowered for keyword in keywords)


def _linux_vendors() -> list[str]:
    """Vendor of each DRM card, read from sysfs (no external process needed)."""
    from pathlib import Path

    vendors: list[str] = []
    for path in sorted(Path("/sys/class/drm").glob("card*/device/vendor")):
        try:
            vendor = path.read_text().strip().lower()
        except OSError:
            continue
        name = _SYSFS_VENDOR_IDS.get(vendor)
        if name:
            vendors.append(name)
    return vendors


def _windows_adapter_names() -> list[str]:
    """Adapter names from WMI; empty when PowerShell is unavailable."""
    command = [
        "powershell",
        "-NoProfile",
        "-Command",
        "(Get-CimInstance Win32_VideoController).Name",
    ]
    try:
        out = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:
        return []
    if out.returncode != 0:
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def detect_gpu_vendor() -> str:
    """Return ``"nvidia"``, ``"amd"``, ``"apple"`` or ``"cpu"``.

    Only the vendor of a *usable* graphics adapter is reported; integrated
    adapters that are not driving inference are still listed, so a machine
    with both an iGPU and a Radeon card returns ``"amd"``.
    """
    system = _platform.system()

    if system == "Darwin":
        return "apple" if _platform.processor() == "arm" else "cpu"

    if system == "Windows":
        names = _windows_adapter_names()
        if names:
            # A discrete AMD card beats an Intel iGPU; NVIDIA wins over both.
            if any(_matches(name, _NVIDIA_KEYWORDS) for name in names):
                return "nvidia"
            if any(_matches(name, _AMD_KEYWORDS) for name in names):
                return "amd"
            return "cpu"
        # No WMI: fall back to nvidia-smi, which is all gpustat can read.
        return "nvidia" if _gpustat_has_nvidia() else "cpu"

    vendors = _linux_vendors()
    if "nvidia" in vendors:
        return "nvidia"
    if "amd" in vendors:
        return "amd"
    return "cpu"


def _gpustat_has_nvidia() -> bool:
    try:
        import gpustat  # type: ignore[import-not-found]
        stats = gpustat.new_query()
    except Exception:
        return False
    return any(_matches(gpu.name, _NVIDIA_KEYWORDS) for gpu in stats.gpus)


def check():
    """True when an AMD GPU is present — installer counterpart of ``is_nvidia``."""
    return detect_gpu_vendor() == "amd"


if __name__ == "__main__":
    print(detect_gpu_vendor())
