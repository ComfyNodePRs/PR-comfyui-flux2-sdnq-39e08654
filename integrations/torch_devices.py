"""Torch device and dtype resolution."""

from __future__ import annotations

from dataclasses import dataclass

import torch

_DTYPE_ALIASES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}

_MPS_BF16_AVAILABLE: bool | None = None


def _mps_supports_bf16() -> bool:
    global _MPS_BF16_AVAILABLE
    if _MPS_BF16_AVAILABLE is not None:
        return _MPS_BF16_AVAILABLE
    if not torch.backends.mps.is_available():
        _MPS_BF16_AVAILABLE = False
        return _MPS_BF16_AVAILABLE
    try:
        torch.zeros(1, device="mps", dtype=torch.bfloat16)
        _MPS_BF16_AVAILABLE = True
    except Exception:
        _MPS_BF16_AVAILABLE = False
    return _MPS_BF16_AVAILABLE


def _auto_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_device(device_override: str | None) -> torch.device:
    device_text = (device_override or "auto").strip().lower()
    if device_text in {"", "auto"}:
        return _auto_device()
    device = torch.device(device_text)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available.")
    return device


def is_rocm_device(device: torch.device) -> bool:
    return device.type == "cuda" and bool(getattr(torch.version, "hip", None))


def accelerator_total_memory(device: torch.device) -> int | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    try:
        return int(torch.cuda.get_device_properties(index).total_memory)
    except Exception:
        return None


def resolve_dtype(dtype_override: str | None, device: torch.device) -> torch.dtype:
    dtype_text = (dtype_override or "auto").strip().lower()
    if dtype_text not in {"", "auto"}:
        dtype = _DTYPE_ALIASES.get(dtype_text)
        if dtype is None:
            raise ValueError(f"Unsupported dtype override: {dtype_override}")
        if device.type == "mps" and dtype == torch.bfloat16 and not _mps_supports_bf16():
            raise RuntimeError("MPS bfloat16 was requested but is not supported on this system.")
        return dtype

    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16 if _mps_supports_bf16() else torch.float16
    return torch.float32


@dataclass(frozen=True)
class DeviceContext:
    device: torch.device
    dtype: torch.dtype

    @property
    def device_type(self) -> str:
        return self.device.type

    @property
    def dtype_name(self) -> str:
        return str(self.dtype).replace("torch.", "")


def resolve_device_and_dtype(
    device_override: str | None, dtype_override: str | None
) -> DeviceContext:
    device = resolve_device(device_override)
    dtype = resolve_dtype(dtype_override, device)
    return DeviceContext(device=device, dtype=dtype)
