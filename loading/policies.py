"""Loader-side policy resolution for runtime options."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..integrations.sdnq import resolve_quantized_matmul
from ..integrations.torch_devices import accelerator_total_memory, is_rocm_device
from ..runtime import Flux2RuntimeSpec

TEXT_ENCODER_RESIDENCY_OPTIONS = (
    "auto",
    "keep_loaded",
    "park_after_prompt",
)
DECODE_RESIDENCY_OPTIONS = (
    "auto",
    "keep_loaded",
    "offload_transformer",
)

EDIT_ATTENTION_CHUNKING_OPTIONS = (
    "auto",
    "disable",
    "enable",
)
DEFAULT_EDIT_ATTENTION_QUERY_CHUNK_SIZE = 1024
AUTO_PARK_VRAM_THRESHOLD_BYTES = 24 * 1024**3


@dataclass(frozen=True)
class LoaderPolicyResolution:
    text_encoder_residency: str
    decode_residency: str
    edit_attention_query_chunk_size: int
    edit_attention_chunking_reason: str
    quantized_matmul_requested: bool
    quantized_matmul: bool
    quantized_matmul_policy_reason: str
    quantized_matmul_reason: str


def resolve_text_encoder_residency(
    requested: str | None,
    device: torch.device,
) -> str:
    residency = (requested or "auto").strip().lower()
    if residency not in TEXT_ENCODER_RESIDENCY_OPTIONS:
        raise ValueError(f"Unsupported text encoder residency: {requested}")
    if residency == "auto":
        if device.type == "mps":
            return "park_after_prompt"
        if device.type == "cuda":
            total_memory = accelerator_total_memory(device)
            if total_memory is not None and total_memory <= AUTO_PARK_VRAM_THRESHOLD_BYTES:
                return "park_after_prompt"
        return "keep_loaded"
    return residency


def resolve_decode_residency(requested: str | None) -> str:
    residency = (requested or "auto").strip().lower()
    if residency not in DECODE_RESIDENCY_OPTIONS:
        raise ValueError(f"Unsupported decode residency: {requested}")
    return residency


def _resolve_edit_attention_query_chunk_size(
    requested_mode: str | None,
    requested_size: int | None,
    device: torch.device,
    runtime_spec: Flux2RuntimeSpec,
) -> tuple[int, str]:
    mode = (requested_mode or "auto").strip().lower()
    if mode not in EDIT_ATTENTION_CHUNKING_OPTIONS:
        raise ValueError(f"Unsupported edit attention chunking mode: {requested_mode}")

    size = int(requested_size or 0)
    if size < 0:
        raise ValueError("edit_attention_query_chunk_size must be >= 0")
    if size == 0:
        size = DEFAULT_EDIT_ATTENTION_QUERY_CHUNK_SIZE

    if not runtime_spec.supports_edit_attention_chunking:
        return 0, "runtime_unsupported"
    if mode == "disable":
        return 0, "explicit_disable"
    if mode == "enable":
        return size, "explicit_enable"
    if device.type == "mps":
        return size, "auto_mps_enable"
    return 0, "auto_disable"


def _resolve_quantized_matmul_request(
    quantized_matmul: str,
    device: torch.device,
    model_variant: str | None,
) -> tuple[bool, str]:
    mode = quantized_matmul.strip().lower()
    if mode == "enable":
        return True, "explicit_enable"
    if mode == "disable":
        return False, "explicit_disable"
    if device.type == "mps" and model_variant == "klein-4b":
        return False, "auto_mps_klein_4b_disable"
    if is_rocm_device(device):
        return False, "auto_rocm_disable"
    if device.type in {"cuda", "mps"}:
        return True, "auto_accelerator_enable"
    return False, "auto_cpu_disable"


def resolve_loader_policies(
    *,
    quantized_matmul: str,
    text_encoder_residency: str,
    decode_residency: str,
    edit_attention_chunking: str,
    edit_attention_query_chunk_size: int,
    device: torch.device,
    model_variant: str | None,
    runtime_spec: Flux2RuntimeSpec,
) -> LoaderPolicyResolution:
    resolved_text_encoder_residency = resolve_text_encoder_residency(
        text_encoder_residency,
        device,
    )
    resolved_decode_residency = resolve_decode_residency(decode_residency)
    resolved_edit_attention_query_chunk_size, edit_attention_chunking_reason = (
        _resolve_edit_attention_query_chunk_size(
            edit_attention_chunking,
            edit_attention_query_chunk_size,
            device,
            runtime_spec,
        )
    )
    requested_qmm, requested_qmm_reason = _resolve_quantized_matmul_request(
        quantized_matmul,
        device,
        model_variant,
    )
    use_qmm, qmm_reason = resolve_quantized_matmul(requested_qmm, device)
    return LoaderPolicyResolution(
        text_encoder_residency=resolved_text_encoder_residency,
        decode_residency=resolved_decode_residency,
        edit_attention_query_chunk_size=resolved_edit_attention_query_chunk_size,
        edit_attention_chunking_reason=edit_attention_chunking_reason,
        quantized_matmul_requested=requested_qmm,
        quantized_matmul=use_qmm,
        quantized_matmul_policy_reason=requested_qmm_reason,
        quantized_matmul_reason=qmm_reason,
    )
