"""Thin SDNQ integration helpers."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import torch


def sdnq_available() -> bool:
    return importlib.util.find_spec("sdnq") is not None


def ensure_sdnq_registered() -> None:
    if not sdnq_available():
        raise RuntimeError("The sdnq package is required to load SDNQ checkpoints.")
    importlib.import_module("sdnq")


def is_triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


def mps_affine_linear_available() -> tuple[bool, str]:
    if not sdnq_available():
        return False, "sdnq_missing"
    try:
        from sdnq.backends.mps import (
            mps_affine_linear_enabled,
            mps_affine_linear_reason_unavailable,
        )
    except Exception as exc:
        return False, f"mps_backend_import_failed:{exc.__class__.__name__}"
    if mps_affine_linear_enabled():
        return True, "mps_affine_enabled"
    return False, mps_affine_linear_reason_unavailable() or "mps_affine_unavailable"


def find_quantization_configs(model_path: str) -> list[Path]:
    root = Path(model_path)
    if not root.exists():
        return []
    configs: list[Path] = []
    root_config = root / "quantization_config.json"
    if root_config.is_file():
        configs.append(root_config)
    for child in root.iterdir():
        if child.is_dir():
            candidate = child / "quantization_config.json"
            if candidate.is_file():
                configs.append(candidate)
    return configs


def is_quantized_checkpoint(model_path: str) -> bool:
    return bool(find_quantization_configs(model_path))


def resolve_quantized_matmul(requested: bool, device: torch.device) -> tuple[bool, str]:
    if not requested:
        return False, "disabled"
    if device.type == "cuda":
        if not torch.cuda.is_available():
            return False, "cuda_unavailable"
        if not is_triton_available():
            return False, "triton_missing"
        return True, "cuda_enabled"
    if device.type == "mps":
        return mps_affine_linear_available()
    return False, f"unsupported_device:{device.type}"


def apply_sdnq_options_to_model(
    model,
    dtype: torch.dtype | None = None,
    use_quantized_matmul: bool | None = None,
):
    if not sdnq_available():
        return model
    from sdnq.loader import apply_sdnq_options_to_model as _apply

    return _apply(
        model,
        dtype=dtype,
        use_quantized_matmul=use_quantized_matmul,
    )
