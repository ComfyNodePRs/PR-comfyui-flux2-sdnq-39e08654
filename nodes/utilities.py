"""Utility nodes."""

from __future__ import annotations

from comfy_api.latest import io

from ..session.cache import clear_session_cache, clear_torch_memory
from .io_types import Flux2PipelineIO


class Flux2SDNQClearCachesNode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Flux2SDNQClearCaches",
            display_name="FLUX.2 SDNQ Clear Caches",
            search_aliases=["flux2", "sdnq", "clear cache", "memory"],
            category="flux2/sdnq",
            description="Clear the cached FLUX.2 SDNQ pipeline session and optionally release torch memory.",
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip="Pass-through image so the clear node can be inserted into a workflow chain.",
                ),
                io.Boolean.Input(
                    "clear_torch_cache",
                    default=True,
                    tooltip="Clear CUDA or MPS torch cache after the node runs.",
                ),
                io.Boolean.Input(
                    "clear_pipeline_cache",
                    default=True,
                    tooltip="Release the cached FLUX.2 SDNQ pipeline session.",
                ),
                Flux2PipelineIO.Input(
                    "pipeline",
                    optional=True,
                    advanced=True,
                ),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        image,
        clear_torch_cache: bool,
        clear_pipeline_cache: bool,
        pipeline=None,
    ) -> io.NodeOutput:
        del pipeline
        if clear_pipeline_cache:
            clear_session_cache()
        elif clear_torch_cache:
            clear_torch_memory()
        return io.NodeOutput(image)
