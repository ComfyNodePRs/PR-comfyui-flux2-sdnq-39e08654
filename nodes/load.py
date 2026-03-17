"""Loader node."""

from __future__ import annotations

from comfy_api.latest import io

from ..catalog.models import default_model_source, list_flux2_klein_models
from ..loading.base import load_flux2_pipeline
from ..session.models import TEXT_ENCODER_RESIDENCY_OPTIONS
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
                    tooltip="Enable SDNQ quantized matmul when the backend supports it.",
                ),
                io.Combo.Input(
                    "text_encoder_residency",
                    options=list(TEXT_ENCODER_RESIDENCY_OPTIONS),
                    default="auto",
                    advanced=True,
                    tooltip="Keep the text encoder loaded or park it after prompt encoding to reduce accelerator memory.",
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
        local_files_only: bool,
        low_cpu_mem_usage: bool,
        model_source_custom: str = "",
    ) -> io.NodeOutput:
        session = load_flux2_pipeline(
            model_source=model_source,
            device=device,
            dtype=dtype,
            quantized_matmul=quantized_matmul,
            text_encoder_residency=text_encoder_residency,
            local_files_only=local_files_only,
            low_cpu_mem_usage=low_cpu_mem_usage,
            model_source_custom=model_source_custom,
        )
        return io.NodeOutput(session)
