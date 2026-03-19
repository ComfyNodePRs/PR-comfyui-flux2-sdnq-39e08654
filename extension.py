"""ComfyUI extension entrypoint."""

from __future__ import annotations

from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .integrations.comfy_lifecycle import install_comfy_lifecycle_hooks
from .nodes.generate import Flux2SDNQImageEditNode, Flux2SDNQTextToImageNode
from .nodes.lora import Flux2SDNQLoRAApplyNode
from .nodes.load import Flux2SDNQLoadPipelineNode
from .nodes.utilities import Flux2SDNQClearCachesNode


class Flux2SDNQExtension(ComfyExtension):
    @override
    async def on_load(self) -> None:
        install_comfy_lifecycle_hooks()

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            Flux2SDNQLoadPipelineNode,
            Flux2SDNQLoRAApplyNode,
            Flux2SDNQTextToImageNode,
            Flux2SDNQImageEditNode,
            Flux2SDNQClearCachesNode,
        ]


async def comfy_entrypoint() -> Flux2SDNQExtension:
    return Flux2SDNQExtension()
