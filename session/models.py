"""Typed runtime session state."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import torch

from ..runtime import Flux2RuntimeSpec
from .prompt_cache import PromptEmbeddingCache


@dataclass(frozen=True)
class LoRARequest:
    path: str
    strength: float


@dataclass
class Flux2LoRARuntimeState:
    native_loaded_adapters_by_path: dict[str, str] = field(default_factory=dict)
    native_active_signature: tuple[tuple[str, float], ...] = ()
    custom_loaded_bundles_by_path: dict[str, Any] = field(default_factory=dict)
    custom_direct_hooks: dict[str, Any] = field(default_factory=dict)
    custom_packed_qkv_hooks: dict[str, Any] = field(default_factory=dict)
    custom_active_signature: tuple[tuple[str, float], ...] = ()


@dataclass
class Flux2PipelineSharedState:
    """Mutable runtime state that must survive shallow session clones."""

    parked_text_encoder: Any | None = None
    prompt_cache: PromptEmbeddingCache = field(default_factory=PromptEmbeddingCache)
    lora_runtime: Flux2LoRARuntimeState = field(default_factory=Flux2LoRARuntimeState)


@dataclass
class Flux2PipelineSession:
    pipeline: Any
    device: torch.device
    dtype: torch.dtype
    model_source: str
    runtime: Flux2RuntimeSpec
    quantized_matmul: bool
    is_distilled: bool
    text_encoder_residency: str = "keep_loaded"
    decode_residency: str = "auto"
    edit_attention_query_chunk_size: int = 0
    desired_loras: dict[str, LoRARequest] = field(default_factory=dict)
    shared_state: Flux2PipelineSharedState = field(
        default_factory=Flux2PipelineSharedState,
        repr=False,
    )

    @property
    def parks_text_encoder(self) -> bool:
        return self.text_encoder_residency == "park_after_prompt"

    @property
    def parked_text_encoder(self) -> Any | None:
        return self.shared_state.parked_text_encoder

    @parked_text_encoder.setter
    def parked_text_encoder(self, value: Any | None) -> None:
        self.shared_state.parked_text_encoder = value

    @property
    def prompt_cache(self) -> PromptEmbeddingCache:
        return self.shared_state.prompt_cache

    @property
    def lora_runtime(self) -> Flux2LoRARuntimeState:
        return self.shared_state.lora_runtime

    @property
    def text_encoder_is_parked(self) -> bool:
        return self.parked_text_encoder is not None and getattr(
            self.pipeline, "text_encoder", None
        ) is None

    @property
    def pipeline_kind(self) -> str:
        return self.runtime.kind_name

    @property
    def accepts_guidance_scale(self) -> bool:
        return self.runtime.accepts_guidance_scale

    @property
    def supports_edit_attention_chunking(self) -> bool:
        return self.runtime.supports_edit_attention_chunking

    @property
    def uses_kv_cache(self) -> bool:
        return self.runtime.uses_kv_cache


def clone_with_desired_loras(
    session: Flux2PipelineSession,
    desired_loras: dict[str, LoRARequest],
) -> Flux2PipelineSession:
    return replace(
        session,
        desired_loras=desired_loras,
        shared_state=session.shared_state,
    )
