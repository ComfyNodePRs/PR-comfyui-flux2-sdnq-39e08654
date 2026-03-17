"""Typed runtime session state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .prompt_cache import PromptEmbeddingCache

TEXT_ENCODER_RESIDENCY_OPTIONS = (
    "auto",
    "keep_loaded",
    "park_after_prompt",
)


def resolve_text_encoder_residency(
    requested: str | None, device: torch.device
) -> str:
    residency = (requested or "auto").strip().lower()
    if residency not in TEXT_ENCODER_RESIDENCY_OPTIONS:
        raise ValueError(f"Unsupported text encoder residency: {requested}")
    if residency == "auto":
        if device.type == "mps":
            return "park_after_prompt"
        return "keep_loaded"
    return residency


@dataclass
class Flux2PipelineSession:
    pipeline: Any
    device: torch.device
    dtype: torch.dtype
    model_source: str
    quantized_matmul: bool
    is_distilled: bool
    text_encoder_residency: str = "keep_loaded"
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
