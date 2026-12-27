"""Pick the best available accelerator: NVIDIA GPU (cuda), Apple Silicon GPU (mps) or CPU."""

from __future__ import annotations


def best_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def auto_dtype():
    """bf16 where the hardware supports it (recent NVIDIA GPUs, Apple Silicon on macOS 14+),
    fp16 on older NVIDIA GPUs, fp32 on CPU."""
    import torch

    device = best_device()
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.bfloat16
    return torch.float32


def describe() -> str:
    import torch

    device = best_device()
    if device == "cuda":
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
        return f"cuda ({name}, {mem:.0f} GB)"
    if device == "mps":
        return "mps (Apple Silicon GPU)"
    return "cpu (no GPU found: fine for testing, very slow for training)"
