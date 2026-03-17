"""A tiny prompt embedding cache for the active session."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PromptCacheKey:
    prompt: str
    max_sequence_length: int
    text_encoder_out_layers: tuple[int, ...]


@dataclass
class PromptCacheValue:
    prompt_embeds: torch.Tensor

    def clone(self) -> torch.Tensor:
        return self.prompt_embeds.clone()


@dataclass
class PromptEmbeddingCache:
    key: PromptCacheKey | None = None
    value: PromptCacheValue | None = None

    def get(self, key: PromptCacheKey) -> PromptCacheValue | None:
        if self.key != key:
            return None
        return self.value

    def put(self, key: PromptCacheKey, value: PromptCacheValue) -> None:
        self.key = key
        self.value = value

    def clear(self) -> None:
        self.key = None
        self.value = None
