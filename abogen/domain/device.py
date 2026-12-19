from __future__ import annotations

import platform as _platform

#: GPU backends abogen knows about. ``dml`` is DirectML, which only ONNX
#: Runtime engines (supertonic) can use — torch has no DirectML backend.
GPU_BACKENDS = ("cuda", "rocm", "dml", "mps", "cpu")

#: Name fragments that identify an AMD/ROCm device on the ``torch.cuda`` API.
_AMD_NAME_HINTS = ("amd", "radeon", "gfx")


def _torch_cuda_available(torch) -> bool:
    try:
        return bool(torch.cuda.is_available())  # type: ignore[union-attr]
    except Exception:
        return False


def _torch_mps_available(torch) -> bool:
    try:
        return bool(torch.backends.mps.is_available())  # type: ignore[union-attr]
    except Exception:
        return False


def _gpu_device_name(torch) -> str:
    try:
        return str(torch.cuda.get_device_name(0))  # type: ignore[union-attr]
    except Exception:
        return ""


def detect_backend() -> str:
    """Return the GPU backend behind the selected torch device.

    ROCm builds of torch expose the HIP runtime and reuse the ``torch.cuda``
    API, so a Radeon card selects ``"cuda"`` as a device but is reported here
    as ``"rocm"``. Returns ``"cpu"`` when no GPU is usable.
    """
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return "cpu"

    if _platform.system() == "Darwin" and _platform.processor() == "arm":
        return "mps" if _torch_mps_available(torch) else "cpu"

    if not _torch_cuda_available(torch):
        return "cpu"

    if getattr(torch.version, "hip", None):  # type: ignore[union-attr]
        return "rocm"

    # Defensive: a build without ``torch.version.hip`` can still drive an AMD
    # card, so fall back to the device name.
    if any(hint in _gpu_device_name(torch).lower() for hint in _AMD_NAME_HINTS):
        return "rocm"
    return "cuda"


def gpu_device_name() -> str:
    """Human-readable name of the active GPU device, or ``""``."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return ""
    if detect_backend() == "mps":
        return "Apple Silicon (MPS)"
    return _gpu_device_name(torch)


def select_device(backend: str = "auto") -> str:
    """Return the best available compute device (``"mps"``, ``"cuda"``, or ``"cpu"``).

    Checks ``torch`` availability at runtime so this can be called from
    any context without requiring torch at import time.

    ``backend`` honours an explicit user choice (``"cuda"``, ``"rocm"``,
    ``"mps"``, ``"cpu"``); ``"auto"`` and ``"dml"`` keep the automatic pick,
    since DirectML is not a torch device. A requested backend that is not
    available on this machine falls back to ``"cpu"`` rather than running on a
    different vendor's GPU.
    """
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return "cpu"

    system = _platform.system()
    if system == "Darwin" and _platform.processor() == "arm":
        if _torch_mps_available(torch):
            device = "mps"
        else:
            return "cpu"
    elif _torch_cuda_available(torch):
        device = "cuda"
    else:
        return "cpu"

    if backend in ("auto", "", "dml", None):
        return device
    if backend == "cpu":
        return "cpu"
    return device if detect_backend() == backend else "cpu"
