"""Typed runtime session state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .prompt_cache import PromptEmbeddingCache


@dataclass
class Flux2PipelineSession:
    pipeline: Any
    device: torch.device
    dtype: torch.dtype
    model_source: str
    quantized_matmul: bool
    is_distilled: bool
    prompt_cache: PromptEmbeddingCache = field(default_factory=PromptEmbeddingCache)
