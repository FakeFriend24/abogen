"""GPU backend selection: vendor detection, device choice, ONNX providers.

These cover the AMD paths (ROCm for torch engines, DirectML for ONNX engines)
without needing a GPU, torch or onnxruntime installed.
"""

from __future__ import annotations

import sys
import types

import pytest

import abogen.gpu_backend as gpu_backend
from abogen.application.cleanup import flush_gpu, flush_cuda
from abogen.domain import device


def fake_torch(*, cuda_available=False, hip=None, name="", mps_available=False):
    """Minimal stand-in for the parts of ``torch`` these helpers touch."""
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda index=0: name,
    )
    torch.version = types.SimpleNamespace(hip=hip)
    torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: mps_available)
    )
    return torch


@pytest.fixture
def no_real_platform(monkeypatch):
    """Neutralize OS detection so tests describe one OS at a time."""
    monkeypatch.setattr(device._platform, "system", lambda: "Linux")
    monkeypatch.setattr(device._platform, "processor", lambda: "x86")


class TestDetectBackend:
    def test_no_gpu_is_cpu(self, monkeypatch, no_real_platform):
        monkeypatch.setitem(sys.modules, "torch", fake_torch())
        assert device.detect_backend() == "cpu"

    def test_nvidia_is_cuda(self, monkeypatch, no_real_platform):
        monkeypatch.setitem(
            sys.modules, "torch", fake_torch(cuda_available=True, name="NVIDIA GeForce RTX 4060")
        )
        assert device.detect_backend() == "cuda"

    def test_rocm_build_reports_rocm(self, monkeypatch, no_real_platform):
        # ROCm reuses the torch.cuda API, so the device says "cuda" while
        # torch.version.hip identifies the ROCm runtime.
        monkeypatch.setitem(
            sys.modules, "torch",
            fake_torch(cuda_available=True, hip="6.4.32000", name="AMD Radeon RX 9070 XT"),
        )
        assert device.detect_backend() == "rocm"

    def test_amd_without_hip_version_falls_back_to_name(self, monkeypatch, no_real_platform):
        monkeypatch.setitem(
            sys.modules, "torch", fake_torch(cuda_available=True, name="AMD Radeon RX 7900 XTX")
        )
        assert device.detect_backend() == "rocm"

    def test_apple_silicon_is_mps(self, monkeypatch):
        monkeypatch.setattr(device._platform, "system", lambda: "Darwin")
        monkeypatch.setattr(device._platform, "processor", lambda: "arm")
        monkeypatch.setitem(sys.modules, "torch", fake_torch(mps_available=True))
        assert device.detect_backend() == "mps"
        assert device.gpu_device_name() == "Apple Silicon (MPS)"

    def test_missing_torch_is_cpu(self, monkeypatch, no_real_platform):
        monkeypatch.delitem(sys.modules, "torch", raising=False)
        monkeypatch.setattr(device, "_torch_cuda_available", lambda t: True)
        assert device.detect_backend() == "cpu"


class TestSelectDevice:
    def test_auto_uses_detected_device(self, monkeypatch, no_real_platform):
        monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda_available=True, hip="x", name="Radeon"))
        # ROCm is still the "cuda" device for torch.
        assert device.select_device("auto") == "cuda"

    def test_requested_rocm_on_amd_works(self, monkeypatch, no_real_platform):
        monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda_available=True, hip="x"))
        assert device.select_device("rocm") == "cuda"

    def test_requested_cuda_on_amd_falls_back_to_cpu(self, monkeypatch, no_real_platform):
        # Pinning a vendor must never run on the other vendor's GPU.
        monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda_available=True, hip="x"))
        assert device.select_device("cuda") == "cpu"

    def test_requested_cpu_is_cpu(self, monkeypatch, no_real_platform):
        monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda_available=True))
        assert device.select_device("cpu") == "cpu"

    def test_dml_is_not_a_torch_device(self, monkeypatch, no_real_platform):
        # DirectML belongs to ONNX Runtime; "dml" keeps the torch pick instead
        # of failing, and supertonic gets it through the ONNX provider list.
        monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda_available=True, name="GeForce"))
        assert device.select_device("dml") == "cuda"

    def test_empty_backend_is_auto(self, monkeypatch, no_real_platform):
        monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda_available=True, name="GeForce"))
        assert device.select_device("") == "cuda"

    def test_unavailable_backend_is_cpu(self, monkeypatch, no_real_platform):
        monkeypatch.setitem(sys.modules, "torch", fake_torch(cuda_available=True, name="GeForce"))
        assert device.select_device("rocm") == "cpu"


class TestVendorDetection:
    def test_windows_amd_adapter(self, monkeypatch):
        monkeypatch.setattr(gpu_backend._platform, "system", lambda: "Windows")
        monkeypatch.setattr(
            gpu_backend, "_windows_adapter_names",
            lambda: ["Intel(R) UHD Graphics", "AMD Radeon RX 9070 XT"],
        )
        assert gpu_backend.detect_gpu_vendor() == "amd"
        assert gpu_backend.check() is True

    def test_windows_nvidia_wins_over_amd(self, monkeypatch):
        monkeypatch.setattr(gpu_backend._platform, "system", lambda: "Windows")
        monkeypatch.setattr(
            gpu_backend, "_windows_adapter_names",
            lambda: ["AMD Radeon RX 9070 XT", "NVIDIA GeForce RTX 4060"],
        )
        assert gpu_backend.detect_gpu_vendor() == "nvidia"
        assert gpu_backend.check() is False

    def test_windows_iGPU_only_is_cpu(self, monkeypatch):
        monkeypatch.setattr(gpu_backend._platform, "system", lambda: "Windows")
        monkeypatch.setattr(gpu_backend, "_windows_adapter_names", lambda: ["Intel(R) UHD Graphics"])
        assert gpu_backend.detect_gpu_vendor() == "cpu"

    def test_windows_without_wmi_falls_back_to_gpustat(self, monkeypatch):
        monkeypatch.setattr(gpu_backend._platform, "system", lambda: "Windows")
        monkeypatch.setattr(gpu_backend, "_windows_adapter_names", lambda: [])
        monkeypatch.setattr(gpu_backend, "_gpustat_has_nvidia", lambda: False)
        assert gpu_backend.detect_gpu_vendor() == "cpu"

    def test_linux_sysfs_amd(self, monkeypatch):
        monkeypatch.setattr(gpu_backend._platform, "system", lambda: "Linux")
        monkeypatch.setattr(gpu_backend, "_linux_vendors", lambda: ["amd"])
        assert gpu_backend.detect_gpu_vendor() == "amd"

    def test_linux_sysfs_nvidia_wins(self, monkeypatch):
        monkeypatch.setattr(gpu_backend._platform, "system", lambda: "Linux")
        monkeypatch.setattr(gpu_backend, "_linux_vendors", lambda: ["amd", "nvidia"])
        assert gpu_backend.detect_gpu_vendor() == "nvidia"

    def test_apple_arm(self, monkeypatch):
        monkeypatch.setattr(gpu_backend._platform, "system", lambda: "Darwin")
        monkeypatch.setattr(gpu_backend._platform, "processor", lambda: "arm")
        assert gpu_backend.detect_gpu_vendor() == "apple"


def fake_onnx(providers):
    ort = types.ModuleType("onnxruntime")
    ort.get_available_providers = lambda: list(providers)
    return ort


class TestSupertonicProviders:
    @pytest.fixture(autouse=True)
    def _plugin(self):
        from plugins.supertonic.pipeline import _onnx_providers, set_onnx_backend
        self._providers = _onnx_providers
        self._set = set_onnx_backend

    def test_directml_build_offers_dml(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnx(["DmlExecutionProvider", "CPUExecutionProvider"]))
        assert self._providers("dml") == ["DmlExecutionProvider", "CPUExecutionProvider"]
        assert self._providers("auto") == ["DmlExecutionProvider", "CPUExecutionProvider"]

    def test_plain_onnx_falls_back_to_cpu(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnx(["CPUExecutionProvider"]))
        assert self._providers("dml") == ["CPUExecutionProvider"]
        assert self._providers("auto") == ["CPUExecutionProvider"]

    def test_rocm_request_has_no_provider(self, monkeypatch):
        # ONNX Runtime removed its ROCm provider in 1.23, so AMD ROCm users
        # get CPU here and DirectML as the real GPU path.
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnx(["DmlExecutionProvider", "CPUExecutionProvider"]))
        assert self._providers("rocm") == ["CPUExecutionProvider"]

    def test_cpu_request_is_cpu_only(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnx(["CUDAExecutionProvider", "CPUExecutionProvider"]))
        assert self._providers("cpu") == ["CPUExecutionProvider"]

    def test_cuda_request(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnx(["CUDAExecutionProvider", "CPUExecutionProvider"]))
        assert self._providers("cuda") == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def test_unknown_backend_behaves_like_auto(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnx(["CUDAExecutionProvider", "CPUExecutionProvider"]))
        assert self._providers("nonsense") == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def test_set_onnx_backend_records_request(self):
        self._set("rocm")
        from plugins.supertonic import pipeline
        assert pipeline._ONNX_BACKEND_REQUEST == "rocm"
        self._set("auto")
        assert pipeline._ONNX_BACKEND_REQUEST == "auto"


class TestFlushGpu:
    def test_flush_gpu_clears_cache(self, monkeypatch):
        calls = []
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: calls.append("empty"),
            ipc_collect=lambda: calls.append("ipc"),
        )
        monkeypatch.setitem(sys.modules, "torch", torch)
        flush_gpu()
        assert calls == ["empty", "ipc"]

    def test_flush_gpu_skips_without_torch(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "torch", raising=False)
        flush_gpu()  # must not import torch or raise

    def test_flush_gpu_tolerates_gpu_errors(self, monkeypatch):
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        monkeypatch.setitem(sys.modules, "torch", torch)
        flush_gpu()

    def test_flush_cuda_alias_keeps_old_callers(self):
        assert flush_cuda is flush_gpu


class TestGpuStatusMessage:
    @pytest.fixture(autouse=True)
    def _utils(self):
        from abogen.utils import get_gpu_acceleration
        self._status = get_gpu_acceleration

    def test_requested_backend_that_is_missing_reports_cpu(self, monkeypatch):
        monkeypatch.setattr(device, "detect_backend", lambda: "cuda")
        monkeypatch.setattr(device, "gpu_device_name", lambda: "NVIDIA GeForce RTX 4060")
        message, ok = self._status(True, "rocm")
        assert ok is False
        assert "ROCm" in message and "Using CPU" in message

    def test_rocm_backend_is_named_not_called_cuda(self, monkeypatch):
        monkeypatch.setattr(device, "detect_backend", lambda: "rocm")
        monkeypatch.setattr(device, "gpu_device_name", lambda: "AMD Radeon RX 9070 XT")
        message, ok = self._status(True, "auto")
        assert ok is True
        assert "ROCm" in message and "CUDA" not in message

    def test_directml_reports_onnx_only_support(self, monkeypatch):
        monkeypatch.setattr(device, "detect_backend", lambda: "cpu")
        monkeypatch.setattr("abogen.utils._has_directml", lambda: True)
        message, ok = self._status(True, "dml")
        assert ok is False
        assert "DirectML" in message and "ONNX" in message

    def test_directml_missing_is_actionable(self, monkeypatch):
        monkeypatch.setattr(device, "detect_backend", lambda: "cpu")
        monkeypatch.setattr("abogen.utils._has_directml", lambda: False)
        message, ok = self._status(True, "dml")
        assert ok is False
        assert "abogen[dml]" in message
