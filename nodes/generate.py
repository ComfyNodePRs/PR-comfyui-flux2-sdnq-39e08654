"""FLUX.2 SDNQ generation nodes."""

from __future__ import annotations

from comfy_api.latest import io
import nodes as comfy_nodes

from ..generation.runners import run_reference_edit, run_text_to_image
from .io_types import Flux2PipelineIO

_MAX_EDIT_REFERENCES = 8


def _node_id(node_cls) -> str | None:
    hidden = getattr(node_cls, "hidden", None)
    return getattr(hidden, "unique_id", None)


class Flux2SDNQTextToImageNode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Flux2SDNQTextToImage",
            display_name="FLUX.2 SDNQ Text to Image",
            search_aliases=["flux2", "klein", "sdnq", "text to image", "t2i"],
            category="flux2/sdnq",
            description="Generate distilled FLUX.2 Klein images from text.",
            inputs=[
                Flux2PipelineIO.Input("pipeline"),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    dynamic_prompts=True,
                    tooltip="Prompt text for the FLUX.2 Klein generation.",
                ),
                io.Int.Input(
                    "steps",
                    default=4,
                    min=1,
                    max=100,
                    tooltip="Number of denoising steps. Distilled defaults are intentionally low.",
                ),
                io.Int.Input(
                    "width",
                    default=1024,
                    min=64,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=16,
                    tooltip="Output width in pixels.",
                ),
                io.Int.Input(
                    "height",
                    default=1024,
                    min=64,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=16,
                    tooltip="Output height in pixels.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Random seed for the latent noise.",
                ),
                io.Int.Input(
                    "num_images",
                    default=1,
                    min=1,
                    max=8,
                    tooltip="Number of images to generate for the prompt.",
                ),
            ],
            outputs=[io.Image.Output()],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(
        cls,
        pipeline,
        prompt: str,
        steps: int,
        width: int,
        height: int,
        seed: int,
        num_images: int,
    ) -> io.NodeOutput:
        return io.NodeOutput(
            run_text_to_image(
                session=pipeline,
                prompt=prompt,
                steps=steps,
                width=width,
                height=height,
                seed=seed,
                num_images=num_images,
                node_id=_node_id(cls),
            )
        )


class Flux2SDNQImageEditNode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        reference_template = io.Autogrow.TemplatePrefix(
            io.Image.Input(
                "reference",
                tooltip=(
                    "Ordered FLUX.2 reference image. Add sockets as needed. "
                    "Each socket can take a single image or a batch, and batches are flattened in order."
                ),
            ),
            prefix="reference",
            min=1,
            max=_MAX_EDIT_REFERENCES,
        )
        return io.Schema(
            node_id="Flux2SDNQImageEdit",
            display_name="FLUX.2 SDNQ Image Edit",
            search_aliases=["flux2", "klein", "sdnq", "image edit", "reference edit"],
            category="flux2/sdnq",
            description=(
                "Edit with one or more ordered FLUX.2 Klein reference images. "
                "Add reference sockets as needed. When width and height stay at 0, reference0 sets the default output size."
            ),
            inputs=[
                Flux2PipelineIO.Input("pipeline"),
                io.Autogrow.Input(
                    "references",
                    template=reference_template,
                    tooltip=(
                        "Ordered FLUX.2 references. Connect only the sockets you need. "
                        "reference0 anchors the default output size when width and height are 0."
                    ),
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    dynamic_prompts=True,
                    tooltip="Prompt describing the desired edit.",
                ),
                io.Int.Input(
                    "steps",
                    default=4,
                    min=1,
                    max=100,
                    tooltip="Number of denoising steps. Distilled defaults are intentionally low.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Random seed for the latent noise.",
                ),
                io.Int.Input(
                    "num_images",
                    default=1,
                    min=1,
                    max=8,
                    tooltip="Number of images to generate for the prompt.",
                ),
                io.Int.Input(
                    "width",
                    default=0,
                    min=0,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=16,
                    advanced=True,
                    tooltip="Optional output width override. Leave at 0 to match the reference-image size.",
                ),
                io.Int.Input(
                    "height",
                    default=0,
                    min=0,
                    max=comfy_nodes.MAX_RESOLUTION,
                    step=16,
                    advanced=True,
                    tooltip="Optional output height override. Leave at 0 to match the reference-image size.",
                ),
            ],
            outputs=[io.Image.Output()],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(
        cls,
        pipeline,
        references: io.Autogrow.Type,
        prompt: str,
        steps: int,
        seed: int,
        num_images: int,
        width: int,
        height: int,
    ) -> io.NodeOutput:
        return io.NodeOutput(
            run_reference_edit(
                session=pipeline,
                references=references,
                prompt=prompt,
                steps=steps,
                seed=seed,
                num_images=num_images,
                width=width or None,
                height=height or None,
                node_id=_node_id(cls),
            )
        )
