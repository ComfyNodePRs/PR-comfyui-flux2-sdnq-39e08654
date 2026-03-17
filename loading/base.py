"""FLUX.2 SDNQ pipeline loading."""

from __future__ import annotations

import os
from pathlib import Path

from diffusers import Flux2KleinPipeline

from ..catalog import MANUAL_ENTRY
from ..catalog.models import (
    default_model_source,
    infer_flux2_klein_variant,
    resolve_model_source_selection,
)
from ..diagnostics import log_info
from ..integrations.sdnq import (
    apply_sdnq_options_to_model,
    ensure_sdnq_registered,
    is_quantized_checkpoint,
    resolve_quantized_matmul,
    sdnq_available,
)
from ..integrations.torch_devices import resolve_device_and_dtype
from ..session.cache import clear_session_cache, get_cached_session, store_session
from ..session.models import (
    Flux2PipelineSession,
    resolve_edit_attention_query_chunk_size,
    resolve_text_encoder_residency,
)


def _log_affine_summary(module_name: str, model) -> None:
    summary = getattr(model, "_sdnq_mps_affine_summary", None)
    if not summary:
        return
    log_info(
        f"{module_name} mps_affine "
        f"prepared={summary.get('prepared_count', 0)}/{summary.get('supported_count', 0)} "
        f"fallbacks={summary.get('fallback_count', 0)} "
        f"payload_bytes={summary.get('prepared_payload_bytes', 0)} "
        f"storage={summary.get('storage_policy', 'unknown')}"
    )


def _resolve_quantized_matmul_request(
    quantized_matmul: str,
    device_type: str,
    model_variant: str | None,
) -> tuple[bool, str]:
    mode = quantized_matmul.strip().lower()
    if mode == "enable":
        return True, "explicit_enable"
    if mode == "disable":
        return False, "explicit_disable"
    if device_type == "mps" and model_variant == "klein-4b":
        return False, "auto_mps_klein_4b_disable"
    if device_type in {"cuda", "mps"}:
        return True, "auto_accelerator_enable"
    return False, "auto_cpu_disable"


def load_flux2_pipeline(
    model_source: str,
    device: str,
    dtype: str,
    quantized_matmul: str,
    local_files_only: bool,
    low_cpu_mem_usage: bool,
    model_source_custom: str | None = None,
    text_encoder_residency: str = "auto",
    edit_attention_chunking: str = "auto",
    edit_attention_query_chunk_size: int = 1024,
) -> Flux2PipelineSession:
    selected_source = resolve_model_source_selection(model_source, model_source_custom)
    if not selected_source:
        fallback_source = default_model_source()
        if fallback_source != MANUAL_ENTRY:
            selected_source = resolve_model_source_selection(fallback_source, None)
    if not selected_source:
        raise ValueError("Select a FLUX.2 Klein model or provide a custom model source.")

    device_ctx = resolve_device_and_dtype(device, dtype)
    model_variant = infer_flux2_klein_variant(selected_source)
    resolved_text_encoder_residency = resolve_text_encoder_residency(
        text_encoder_residency,
        device_ctx.device,
    )
    resolved_edit_attention_query_chunk_size = resolve_edit_attention_query_chunk_size(
        edit_attention_chunking,
        edit_attention_query_chunk_size,
        device_ctx.device,
    )

    requested_qmm, requested_qmm_reason = _resolve_quantized_matmul_request(
        quantized_matmul,
        device_ctx.device_type,
        model_variant,
    )
    use_qmm, qmm_reason = resolve_quantized_matmul(requested_qmm, device_ctx.device)

    cache_key = (
        selected_source,
        device_ctx.device_type,
        device_ctx.dtype,
        use_qmm,
        resolved_text_encoder_residency,
        resolved_edit_attention_query_chunk_size,
        local_files_only,
        low_cpu_mem_usage,
    )
    cached = get_cached_session(cache_key)
    if cached is not None:
        log_info("Reusing cached pipeline session.")
        return cached

    clear_session_cache()

    expanded_source = os.path.expanduser(selected_source)
    model_path = Path(expanded_source)
    is_local = model_path.exists()
    is_quantized = is_local and is_quantized_checkpoint(str(model_path))

    if is_quantized:
        ensure_sdnq_registered()
    elif sdnq_available():
        ensure_sdnq_registered()

    log_info(
        f"Loading model={selected_source} device={device_ctx.device_type} "
        f"dtype={device_ctx.dtype_name} quantized_matmul={use_qmm} "
        f"quantized_matmul_policy={requested_qmm_reason} "
        f"quantized_matmul_reason={qmm_reason} "
        f"text_encoder_residency={resolved_text_encoder_residency} "
        f"edit_attention_query_chunk_size={resolved_edit_attention_query_chunk_size}"
    )

    pipeline = Flux2KleinPipeline.from_pretrained(
        selected_source,
        torch_dtype=device_ctx.dtype,
        local_files_only=local_files_only,
        low_cpu_mem_usage=low_cpu_mem_usage,
    )
    pipeline = pipeline.to(device_ctx.device)

    if sdnq_available() and (is_quantized or use_qmm):
        if getattr(pipeline, "transformer", None) is not None:
            pipeline.transformer = apply_sdnq_options_to_model(
                pipeline.transformer,
                dtype=device_ctx.dtype,
                use_quantized_matmul=use_qmm,
            )
            _log_affine_summary("transformer", pipeline.transformer)
        if getattr(pipeline, "text_encoder", None) is not None:
            pipeline.text_encoder = apply_sdnq_options_to_model(
                pipeline.text_encoder,
                dtype=device_ctx.dtype,
                use_quantized_matmul=use_qmm,
            )
            _log_affine_summary("text_encoder", pipeline.text_encoder)
    elif requested_qmm and not use_qmm:
        log_info(f"Quantized matmul disabled: {qmm_reason}")

    session = Flux2PipelineSession(
        pipeline=pipeline,
        device=device_ctx.device,
        dtype=device_ctx.dtype,
        model_source=selected_source,
        quantized_matmul=use_qmm,
        is_distilled=bool(getattr(pipeline.config, "is_distilled", False)),
        text_encoder_residency=resolved_text_encoder_residency,
        edit_attention_query_chunk_size=resolved_edit_attention_query_chunk_size,
    )
    store_session(cache_key, session)
    return session
