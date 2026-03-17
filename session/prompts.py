"""Prompt embedding resolution for the active session."""

from __future__ import annotations

from typing import Any

import torch

from ..diagnostics import log_info
from .models import Flux2PipelineSession
from .prompt_cache import PromptCacheKey, PromptCacheValue


def _summarize_prompt(prompt: str) -> str:
    single_line = " ".join(prompt.split())
    if len(single_line) <= 96:
        return single_line
    return single_line[:93] + "..."


def prompt_kwargs_for_request(
    session: Flux2PipelineSession,
    prompt: str,
    num_images: int,
    max_sequence_length: int = 512,
    text_encoder_out_layers: tuple[int, ...] = (9, 18, 27),
) -> dict[str, Any]:
    del num_images
    key = PromptCacheKey(
        prompt=prompt,
        max_sequence_length=max_sequence_length,
        text_encoder_out_layers=text_encoder_out_layers,
    )
    cached = session.prompt_cache.get(key)
    prompt_summary = _summarize_prompt(prompt)
    if cached is None:
        log_info(f'prompt_cache=miss prompt="{prompt_summary}"')
        with torch.no_grad():
            prompt_embeds, _text_ids = session.pipeline.encode_prompt(
                prompt=prompt,
                device=session.device,
                num_images_per_prompt=1,
                max_sequence_length=max_sequence_length,
                text_encoder_out_layers=text_encoder_out_layers,
            )
        cached = PromptCacheValue(prompt_embeds=prompt_embeds.detach())
        session.prompt_cache.put(key, cached)
    else:
        log_info(f'prompt_cache=hit prompt="{prompt_summary}"')
    return {
        "prompt": None,
        "prompt_embeds": cached.clone(),
    }
