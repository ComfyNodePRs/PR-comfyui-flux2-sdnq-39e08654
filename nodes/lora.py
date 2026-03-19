"""Adapter node definitions."""

from __future__ import annotations

from comfy_api.latest import io

from ..catalog import MANUAL_ENTRY
from ..catalog.loras import list_loras, resolve_lora_selection
from ..session.lora import with_desired_lora
from .io_types import Flux2PipelineIO


def _node_id(node_cls) -> str | None:
    hidden = getattr(node_cls, "hidden", None)
    return getattr(hidden, "unique_id", None)


class Flux2SDNQLoRAApplyNode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Flux2SDNQLoRAApply",
            display_name="FLUX.2 SDNQ Adapter Apply",
            search_aliases=["flux2", "klein", "sdnq", "lora", "adapter"],
            category="flux2/sdnq",
            description=(
                "Apply a transformer adapter to the active FLUX.2 Klein pipeline. "
                "Standard LoRA uses the native diffusers path; LoKr uses the custom FLUX.2 adapter path. "
                "Chain multiple nodes to stack multiple adapters."
            ),
            inputs=[
                Flux2PipelineIO.Input("pipeline"),
                io.Combo.Input(
                    "lora_name",
                    options=list_loras(),
                    default=MANUAL_ENTRY,
                    tooltip="Adapter file from models/loras. Use <manual> to provide a custom path.",
                ),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=-5.0,
                    max=5.0,
                    step=0.05,
                    tooltip="Adapter weight. Set to 0 to remove this adapter request.",
                ),
                io.String.Input(
                    "lora_source_custom",
                    default="",
                    advanced=True,
                    tooltip="Optional local adapter path that overrides the combo selection.",
                ),
            ],
            outputs=[Flux2PipelineIO.Output(display_name="pipeline")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(
        cls,
        pipeline,
        lora_name: str,
        strength: float,
        lora_source_custom: str = "",
    ) -> io.NodeOutput:
        lora_source = resolve_lora_selection(lora_name, lora_source_custom)
        node_id = _node_id(cls)
        state_key = f"lora-{node_id}" if node_id else f"lora-{id(pipeline)}-{lora_name}"
        return io.NodeOutput(
            with_desired_lora(
                pipeline,
                state_key,
                lora_source,
                strength,
            )
        )
