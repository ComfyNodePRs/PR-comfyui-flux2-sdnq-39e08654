"""Loader node."""

from __future__ import annotations

from comfy_api.latest import io

from ..catalog.models import default_model_source, list_flux2_klein_models
from ..loading.base import load_flux2_pipeline
from ..loading.policies import (
    DECODE_RESIDENCY_OPTIONS,
    DEFAULT_EDIT_ATTENTION_QUERY_CHUNK_SIZE,
    EDIT_ATTENTION_CHUNKING_OPTIONS,
    TEXT_ENCODER_RESIDENCY_OPTIONS,
)
from ..runtime import PIPELINE_VARIANT_OPTIONS
from .io_types import Flux2PipelineIO


class Flux2SDNQLoadPipelineNode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        model_options = list_flux2_klein_models()
        return io.Schema(
            node_id="Flux2SDNQLoadPipeline",
            display_name="FLUX.2 SDNQ Loader",
            search_aliases=["flux2", "flux 2", "klein", "sdnq", "loader"],
            category="flux2/sdnq",
            description="Load a FLUX.2 Klein diffusers checkpoint through the installed SDNQ and diffusers runtime.",
            inputs=[
                io.Combo.Input(
                    "model_source",
                    options=model_options,
                    default=default_model_source(),
                    tooltip="Diffusers model folder discovered under ComfyUI models/diffusers.",
                ),
                io.Combo.Input(
                    "device",
                    options=["auto", "mps", "cuda", "cpu"],
                    default="auto",
                    advanced=True,
                    tooltip="Execution device. Auto prefers MPS, then CUDA, then CPU.",
                ),
                io.Combo.Input(
                    "dtype",
                    options=["auto", "bf16", "fp16", "fp32"],
                    default="auto",
                    advanced=True,
                    tooltip="Floating-point dtype for non-quantized modules.",
                ),
                io.Combo.Input(
                    "quantized_matmul",
                    options=["auto", "enable", "disable"],
                    default="auto",
                    advanced=True,
                    tooltip="Enable SDNQ quantized matmul when the backend supports it. Auto uses model-aware defaults.",
                ),
                io.Combo.Input(
                    "text_encoder_residency",
                    options=list(TEXT_ENCODER_RESIDENCY_OPTIONS),
                    default="auto",
                    advanced=True,
                    tooltip="Keep loaded, or park after prompt. Auto parks on MPS and <=24 GiB CUDA/ROCm.",
                ),
                io.Combo.Input(
                    "decode_residency",
                    options=list(DECODE_RESIDENCY_OPTIONS),
                    default="auto",
                    advanced=True,
                    tooltip="Keep the transformer loaded for decode, or offload it before large PIL decodes. Auto is request-time memory-aware.",
                ),
                io.Combo.Input(
                    "edit_attention_chunking",
                    options=list(EDIT_ATTENTION_CHUNKING_OPTIONS),
                    default="auto",
                    advanced=True,
                    tooltip="Chunk plain Klein edit attention. KV suppresses this.",
                ),
                io.Int.Input(
                    "edit_attention_query_chunk_size",
                    default=DEFAULT_EDIT_ATTENTION_QUERY_CHUNK_SIZE,
                    min=0,
                    max=8192,
                    step=64,
                    advanced=True,
                    tooltip="Chunk size for plain Klein edit attention.",
                ),
                io.Boolean.Input(
                    "local_files_only",
                    default=True,
                    advanced=True,
                    tooltip="Restrict loading to local files only.",
                ),
                io.Boolean.Input(
                    "low_cpu_mem_usage",
                    default=True,
                    advanced=True,
                    tooltip="Use diffusers low-CPU-memory loading path when available.",
                ),
                io.String.Input(
                    "model_source_custom",
                    default="",
                    advanced=True,
                    tooltip="Optional local path or Hugging Face model id that overrides the combo selection.",
                ),
                io.Combo.Input(
                    "pipeline_variant",
                    options=list(PIPELINE_VARIANT_OPTIONS),
                    default="auto",
                    advanced=True,
                    tooltip="Resolve the runtime as the plain Klein pipeline or the KV-cache Klein pipeline. Auto uses model-source heuristics.",
                ),
            ],
            outputs=[Flux2PipelineIO.Output(display_name="pipeline")],
        )

    @classmethod
    def execute(
        cls,
        model_source: str,
        device: str,
        dtype: str,
        quantized_matmul: str,
        text_encoder_residency: str,
        decode_residency: str,
        edit_attention_chunking: str,
        edit_attention_query_chunk_size: int,
        local_files_only: bool,
        low_cpu_mem_usage: bool,
        model_source_custom: str = "",
        pipeline_variant: str = "auto",
    ) -> io.NodeOutput:
        session = load_flux2_pipeline(
            model_source=model_source,
            device=device,
            pipeline_variant=pipeline_variant,
            dtype=dtype,
            quantized_matmul=quantized_matmul,
            text_encoder_residency=text_encoder_residency,
            decode_residency=decode_residency,
            edit_attention_chunking=edit_attention_chunking,
            edit_attention_query_chunk_size=edit_attention_query_chunk_size,
            local_files_only=local_files_only,
            low_cpu_mem_usage=low_cpu_mem_usage,
            model_source_custom=model_source_custom,
        )
        return io.NodeOutput(session)
