"""FLUX.2 SDNQ pipeline loading."""

from __future__ import annotations

import os
from pathlib import Path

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
    sdnq_available,
)
from ..integrations.torch_devices import resolve_device_and_dtype
from .policies import resolve_loader_policies
from ..runtime import pipeline_class_for_runtime, resolve_runtime_spec
from ..session.cache import clear_session_cache, get_cached_session, store_session
from ..session.models import Flux2PipelineSession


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

def load_flux2_pipeline(
    model_source: str,
    device: str,
    dtype: str,
    quantized_matmul: str,
    local_files_only: bool,
    low_cpu_mem_usage: bool,
    model_source_custom: str | None = None,
    pipeline_variant: str = "auto",
    text_encoder_residency: str = "auto",
    decode_residency: str = "auto",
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
    runtime_spec = resolve_runtime_spec(selected_source, pipeline_variant)
    policies = resolve_loader_policies(
        quantized_matmul=quantized_matmul,
        text_encoder_residency=text_encoder_residency,
        decode_residency=decode_residency,
        edit_attention_chunking=edit_attention_chunking,
        edit_attention_query_chunk_size=edit_attention_query_chunk_size,
        device=device_ctx.device,
        model_variant=model_variant,
        runtime_spec=runtime_spec,
    )

    cache_key = (
        selected_source,
        runtime_spec.kind_name,
        device_ctx.device_type,
        device_ctx.dtype,
        policies.quantized_matmul,
        policies.text_encoder_residency,
        policies.decode_residency,
        policies.edit_attention_query_chunk_size,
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
        f"Loading model={selected_source} runtime={runtime_spec.kind_name} "
        f"runtime_reason={runtime_spec.resolution_reason} "
        f"device={device_ctx.device_type} "
        f"dtype={device_ctx.dtype_name} quantized_matmul={policies.quantized_matmul} "
        f"quantized_matmul_policy={policies.quantized_matmul_policy_reason} "
        f"quantized_matmul_reason={policies.quantized_matmul_reason} "
        f"text_encoder_residency={policies.text_encoder_residency} "
        f"decode_residency={policies.decode_residency} "
        f"edit_attention_query_chunk_size={policies.edit_attention_query_chunk_size} "
        f"edit_attention_chunking_reason={policies.edit_attention_chunking_reason}"
    )

    pipeline_class = pipeline_class_for_runtime(runtime_spec)
    pipeline = pipeline_class.from_pretrained(
        selected_source,
        torch_dtype=device_ctx.dtype,
        local_files_only=local_files_only,
        low_cpu_mem_usage=low_cpu_mem_usage,
    )
    pipeline = pipeline.to(device_ctx.device)

    if sdnq_available() and (is_quantized or policies.quantized_matmul):
        if getattr(pipeline, "transformer", None) is not None:
            pipeline.transformer = apply_sdnq_options_to_model(
                pipeline.transformer,
                dtype=device_ctx.dtype,
                use_quantized_matmul=policies.quantized_matmul,
            )
            _log_affine_summary("transformer", pipeline.transformer)
        if getattr(pipeline, "text_encoder", None) is not None:
            pipeline.text_encoder = apply_sdnq_options_to_model(
                pipeline.text_encoder,
                dtype=device_ctx.dtype,
                use_quantized_matmul=policies.quantized_matmul,
            )
            _log_affine_summary("text_encoder", pipeline.text_encoder)
    elif policies.quantized_matmul_requested and not policies.quantized_matmul:
        log_info(f"Quantized matmul disabled: {policies.quantized_matmul_reason}")

    session = Flux2PipelineSession(
        pipeline=pipeline,
        device=device_ctx.device,
        dtype=device_ctx.dtype,
        model_source=selected_source,
        runtime=runtime_spec,
        quantized_matmul=policies.quantized_matmul,
        is_distilled=bool(getattr(pipeline.config, "is_distilled", False)),
        text_encoder_residency=policies.text_encoder_residency,
        decode_residency=policies.decode_residency,
        edit_attention_query_chunk_size=policies.edit_attention_query_chunk_size,
    )
    store_session(cache_key, session)
    return session
