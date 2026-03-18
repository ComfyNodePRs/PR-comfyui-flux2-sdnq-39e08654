"""Typed runtime session state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from ..runtime import Flux2RuntimeSpec
from .prompt_cache import PromptEmbeddingCache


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
    edit_attention_query_chunk_size: int = 0
    parked_text_encoder: Any | None = None
    prompt_cache: PromptEmbeddingCache = field(default_factory=PromptEmbeddingCache)

    @property
    def parks_text_encoder(self) -> bool:
        return self.text_encoder_residency == "park_after_prompt"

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
