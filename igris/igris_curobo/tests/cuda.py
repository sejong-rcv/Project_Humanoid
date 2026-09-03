"""Shared CUDA availability probe for the GPU-dependent tests."""

from __future__ import annotations


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


CUDA_AVAILABLE = _cuda_available()
