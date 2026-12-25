"""GPU / environment diagnostic for the No-Code Fine-Tuning Platform.

Run this BEFORE loading any model. It verifies Python, PyTorch, CUDA, the GPU,
usable VRAM, and that real GPU compute works. It never falls back to CPU:
if CUDA is unavailable it explains why and exits with a non-zero code.

Usage:
    python scripts/check_gpu.py
"""

from __future__ import annotations

import importlib.metadata as metadata
import platform
import shutil
import subprocess
import sys
from typing import Optional

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SUPPORTED_PYTHON = ((3, 10), (3, 11))
GOOD_FREE_VRAM_GB = 3.0   # comfortable for a 0.5B model + LoRA
MIN_FREE_VRAM_GB = 2.0    # below this, training is very likely to fail
ALLOCATION_PROBES_GB = (1.0, 2.0, 3.0)
GIB = 1024 ** 3

# Libraries needed later in the project (informational only).
LATER_PACKAGES = (
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "streamlit",
    "pandas",
    "numpy",
    "scikit-learn",
    "matplotlib",
    "bitsandbytes",  # optional (QLoRA); often unavailable on Windows
)

failures: list[str] = []
warnings: list[str] = []


# ----------------------------------------------------------------------------
# Output helpers (ASCII only, so Windows consoles never choke on symbols)
# ----------------------------------------------------------------------------
def header(title: str) -> None:
    print()
    print("=" * 64)
    print(title)
    print("=" * 64)


def ok(message: str) -> None:
    print(f"[ OK ]   {message}")


def info(message: str) -> None:
    print(f"[INFO]   {message}")


def warn(message: str) -> None:
    warnings.append(message)
    print(f"[WARN]   {message}")


def fail(message: str) -> None:
    failures.append(message)
    print(f"[FAIL]   {message}")


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def check_python() -> None:
    """Report the Python version and warn if it is outside 3.10 / 3.11."""
    header("1. Python")
    version = sys.version_info
    info(f"Python version : {platform.python_version()}")
    info(f"Executable     : {sys.executable}")
    info(f"Platform       : {platform.platform()}")
    if (version.major, version.minor) in SUPPORTED_PYTHON:
        ok("Python version is supported (3.10 or 3.11).")
    else:
        warn(
            f"Python {version.major}.{version.minor} is outside the tested "
            "range (3.10 / 3.11). Some libraries may not install correctly."
        )
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if in_venv:
        ok("Running inside a virtual environment.")
    else:
        warn("Not running inside a virtual environment (recommended: .venv).")


def import_torch():
    """Import torch and return the module, or None if it cannot be imported."""
    header("2. PyTorch")
    try:
        import torch  # noqa: WPS433 (deliberate late import)
    except ImportError:
        fail("PyTorch is not installed. See the setup commands in the README.")
        return None
    except Exception as exc:  # noqa: BLE001 - report the real import problem
        fail(f"PyTorch failed to import: {type(exc).__name__}: {exc}")
        return None

    info(f"PyTorch version   : {torch.__version__}")
    cuda_build = torch.version.cuda
    info(f"Built with CUDA   : {cuda_build if cuda_build else 'None (CPU-only build)'}")
    if cuda_build is None:
        fail(
            "This is a CPU-ONLY build of PyTorch. Training on the GPU is "
            "impossible until you install a CUDA build (see instructions below)."
        )
    else:
        ok("PyTorch is a CUDA-enabled build.")
    return torch


def check_cuda(torch) -> bool:
    """Check CUDA availability. Returns True if a CUDA device can be used."""
    header("3. CUDA availability")
    available = torch.cuda.is_available()
    info(f"torch.cuda.is_available() : {available}")

    if not available:
        fail("CUDA is NOT available to PyTorch. Training will not run.")
        print()
        print("Likely causes and fixes:")
        if torch.version.cuda is None:
            print("  * You have a CPU-only PyTorch. Reinstall a CUDA build:")
            print("      pip uninstall -y torch torchvision torchaudio")
            print("      pip install torch --index-url https://download.pytorch.org/whl/cu121")
        else:
            print("  * NVIDIA driver missing/outdated. Update it from nvidia.com")
            print("    (GeForce Game Ready or Studio driver), then reboot.")
            print("  * Run `nvidia-smi` in a terminal. If that fails, the driver is the problem.")
            print("  * The laptop may be using the integrated GPU. Set the NVIDIA GPU")
            print("    as preferred in Windows Settings > System > Display > Graphics.")
        return False

    ok("CUDA is available.")
    try:
        info(f"cuDNN version   : {torch.backends.cudnn.version()}")
        info(f"cuDNN enabled   : {torch.backends.cudnn.enabled}")
    except Exception as exc:  # noqa: BLE001
        warn(f"Could not query cuDNN: {type(exc).__name__}: {exc}")
    info(f"CUDA device count: {torch.cuda.device_count()}")
    return True


def query_nvidia_smi() -> None:
    """Print driver information from nvidia-smi if it is on PATH."""
    header("4. NVIDIA driver (nvidia-smi)")
    exe = shutil.which("nvidia-smi")
    if exe is None:
        warn("nvidia-smi not found on PATH (not fatal if CUDA works above).")
        return
    try:
        result = subprocess.run(
            [
                exe,
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        warn(f"nvidia-smi could not be executed: {type(exc).__name__}: {exc}")
        return
    if result.returncode != 0:
        warn(f"nvidia-smi returned an error: {result.stderr.strip()}")
        return
    for line in result.stdout.strip().splitlines():
        info(f"name, driver, total, used, free -> {line.strip()}")
    ok("nvidia-smi responded.")


def check_gpu_devices(torch) -> Optional[int]:
    """Report every CUDA device. Returns the index of device 0's free bytes."""
    header("5. GPU device information")
    free_bytes_device0: Optional[int] = None

    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        total_gb = props.total_memory / GIB
        print(f"--- Device {index} ---")
        info(f"Name               : {props.name}")
        info(f"Compute capability : {props.major}.{props.minor}")
        info(f"Total VRAM         : {total_gb:.2f} GiB")
        info(f"Multiprocessors    : {props.multi_processor_count}")

        try:
            free_b, total_b = torch.cuda.mem_get_info(index)
        except Exception as exc:  # noqa: BLE001
            warn(f"Could not query free memory on device {index}: {exc}")
            continue
        info(f"Free VRAM now      : {free_b / GIB:.2f} GiB of {total_b / GIB:.2f} GiB")
        info(f"Used by other apps : {(total_b - free_b) / GIB:.2f} GiB")
        if index == 0:
            free_bytes_device0 = free_b

    props0 = torch.cuda.get_device_properties(0)
    if "1650" in props0.name:
        ok("GTX 1650 detected, as expected for this project.")
    else:
        info(f"GPU is '{props0.name}' (not a GTX 1650). Config stays conservative anyway.")

    if props0.major < 8:
        info(
            "Compute capability < 8.0: NO native bf16. This project will use "
            "fp16 or fp32 only."
        )
    return free_bytes_device0


def judge_vram(free_bytes: Optional[int]) -> None:
    """Classify usable VRAM for the project's training plans."""
    header("6. Usable VRAM assessment")
    if free_bytes is None:
        warn("Free VRAM could not be determined.")
        return
    free_gb = free_bytes / GIB
    info(f"Free VRAM right now: {free_gb:.2f} GiB")
    if free_gb >= GOOD_FREE_VRAM_GB:
        ok(f"{free_gb:.2f} GiB free: enough for Qwen2.5-0.5B (fp16) + LoRA.")
    elif free_gb >= MIN_FREE_VRAM_GB:
        warn(
            f"Only {free_gb:.2f} GiB free. Training may work with very "
            "conservative settings. Close browsers/games and re-run to free VRAM."
        )
    else:
        fail(
            f"Only {free_gb:.2f} GiB free: too little for reliable training. "
            "Close GPU-heavy apps (browser hardware acceleration, games, video)."
        )


def check_compute(torch) -> None:
    """Run real matrix multiplications on the GPU and validate vs the CPU."""
    header("7. GPU compute test")
    torch.manual_seed(0)
    a_cpu = torch.randn(1024, 1024)
    b_cpu = torch.randn(1024, 1024)
    reference = a_cpu @ b_cpu

    for name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        try:
            a = a_cpu.to("cuda", dtype)
            b = b_cpu.to("cuda", dtype)
            result = (a @ b).float().cpu()
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            fail(f"{name} matmul on GPU failed: {type(exc).__name__}: {exc}")
            continue

        if not torch.isfinite(result).all():
            fail(f"{name} matmul produced NaN/Inf values.")
            continue

        rel_error = ((result - reference).norm() / reference.norm()).item()
        limit = 1e-3 if dtype == torch.float32 else 1e-2
        if rel_error < limit:
            ok(f"{name} matmul correct (relative error {rel_error:.2e}).")
        else:
            fail(f"{name} matmul result deviates from CPU (relative error {rel_error:.2e}).")

    torch.cuda.empty_cache()


def check_allocation_probe(torch) -> None:
    """Try allocating 1/2/3 GiB blocks to find what the GPU can really hold."""
    header("8. VRAM allocation probe")
    largest_ok = 0.0
    for size_gb in ALLOCATION_PROBES_GB:
        block = None
        try:
            num_floats = int(size_gb * GIB / 4)
            block = torch.empty(num_floats, dtype=torch.float32, device="cuda")
            block.fill_(1.0)
            torch.cuda.synchronize()
            largest_ok = size_gb
            ok(f"Allocated and wrote {size_gb:.1f} GiB successfully.")
        except torch.cuda.OutOfMemoryError:
            warn(f"Could not allocate {size_gb:.1f} GiB (out of memory).")
            break
        except Exception as exc:  # noqa: BLE001
            fail(f"Allocation probe error at {size_gb:.1f} GiB: {type(exc).__name__}: {exc}")
            break
        finally:
            del block
            torch.cuda.empty_cache()

    info(f"Largest single block allocated: {largest_ok:.1f} GiB")
    if largest_ok < 1.0:
        fail("Could not even allocate 1 GiB on the GPU.")


def check_packages() -> None:
    """List versions of libraries needed in later milestones."""
    header("9. Libraries needed later (informational)")
    for package in LATER_PACKAGES:
        try:
            info(f"{package:<14}: {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            info(f"{package:<14}: not installed yet")
    print("Missing packages are expected at this stage; they are installed later.")


def print_summary() -> int:
    """Print the final verdict and return a process exit code."""
    header("SUMMARY")
    print(f"Warnings: {len(warnings)}    Failures: {len(failures)}")
    for message in warnings:
        print(f"  [WARN] {message}")
    for message in failures:
        print(f"  [FAIL] {message}")
    print()
    if failures:
        print("RESULT: NOT READY. Fix the failures above before continuing.")
        return 1
    print("RESULT: READY. GPU environment verified. Send me this full output")
    print("        so we can proceed to Milestone 2 (model loading).")
    return 0


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def main() -> int:
    print("AI Fine-Tuning Platform - GPU / Environment Check")
    check_python()
    torch = import_torch()
    if torch is not None and check_cuda(torch):
        query_nvidia_smi()
        free_bytes = check_gpu_devices(torch)
        judge_vram(free_bytes)
        check_compute(torch)
        check_allocation_probe(torch)
    elif torch is not None:
        query_nvidia_smi()  # still useful to diagnose driver problems
    check_packages()
    return print_summary()


if __name__ == "__main__":
    sys.exit(main())