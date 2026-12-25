"""GPU helpers: CUDA checks, memory reporting and cleanup."""

from __future__ import annotations

import gc
from dataclasses import dataclass

import torch

GIB = 1024 ** 3


class CudaUnavailableError(RuntimeError):
    """A GPU job was requested but CUDA is not usable. The message is for end users."""


def require_cuda() -> str:
    """Return the GPU name, or raise CudaUnavailableError. Never falls back to the CPU."""
    if not torch.cuda.is_available():
        cause = (
            "this PyTorch build has no CUDA support"
            if torch.version.cuda is None
            else "no usable NVIDIA GPU or driver was found"
        )
        raise CudaUnavailableError(
            f"GPU training is unavailable: {cause}. This app does not fall back to the CPU. "
            "Run 'python scripts/check_gpu.py' to diagnose the problem."
        )
    return torch.cuda.get_device_name(0)


def to_gib(num_bytes: float) -> float:
    """Convert bytes to GiB."""
    return num_bytes / GIB


@dataclass(frozen=True)
class GpuMemory:
    """A snapshot of GPU memory in bytes."""

    allocated: int
    reserved: int
    peak_allocated: int
    free: int
    total: int


def gpu_memory() -> GpuMemory:
    """Read current GPU memory numbers (requires CUDA)."""
    free, total = torch.cuda.mem_get_info()
    return GpuMemory(
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        peak_allocated=torch.cuda.max_memory_allocated(),
        free=free,
        total=total,
    )


def release_gpu() -> None:
    """Free cached GPU memory. Callers must drop their own model references first."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class GpuSummary:
    """Basic GPU facts that can be read without loading anything onto the GPU."""

    available: bool
    name: str
    total_gib: float
    message: str   # why the GPU is unavailable (empty when available)


def gpu_summary() -> GpuSummary:
    """Describe the GPU for the UI. Never raises; reports problems in `message`."""
    if not torch.cuda.is_available():
        message = (
            "This PyTorch build has no CUDA support."
            if torch.version.cuda is None
            else "No usable NVIDIA GPU or driver was found."
        )
        return GpuSummary(False, "", 0.0, message + " Run 'python scripts/check_gpu.py'.")
    props = torch.cuda.get_device_properties(0)
    return GpuSummary(True, props.name, to_gib(props.total_memory), "")

