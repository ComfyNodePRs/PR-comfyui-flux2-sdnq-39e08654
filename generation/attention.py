"""Edit-time attention helpers.

These helpers keep FLUX.2 edit outputs identical while reducing attention
workspace pressure by chunking the query sequence during attention dispatch.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections


def _ensure_sdpa_available(processor_name: str) -> None:
    if not hasattr(F, "scaled_dot_product_attention"):
        raise ImportError(f"{processor_name} requires PyTorch 2.0. Please upgrade your pytorch version.")


def _slice_attention_mask(
    attn_mask: torch.Tensor | None,
    start: int,
    end: int,
    query_len: int,
) -> torch.Tensor | None:
    if attn_mask is None:
        return None
    if attn_mask.ndim >= 2 and attn_mask.shape[-2] == query_len:
        return attn_mask[..., start:end, :]
    return attn_mask


def _query_chunked_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    backend: Any,
    parallel_config: Any,
    query_chunk_size: int,
) -> torch.Tensor:
    if query.shape[1] <= query_chunk_size:
        return dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attn_mask,
            backend=backend,
            parallel_config=parallel_config,
        )

    outputs = []
    query_len = query.shape[1]
    for start in range(0, query_len, query_chunk_size):
        end = min(start + query_chunk_size, query_len)
        outputs.append(
            dispatch_attention_fn(
                query[:, start:end, :, :],
                key,
                value,
                attn_mask=_slice_attention_mask(attn_mask, start, end, query_len),
                backend=backend,
                parallel_config=parallel_config,
            )
        )
    return torch.cat(outputs, dim=1)


def _flatten_attention_output(hidden_states: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    hidden_states = hidden_states.flatten(2, 3)
    return hidden_states.to(dtype)


class _ChunkedProcessorBase:
    _attention_backend = None
    _parallel_config = None

    def __init__(self, query_chunk_size: int):
        _ensure_sdpa_available(self.__class__.__name__)
        self.query_chunk_size = query_chunk_size

    def _dispatch(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return _query_chunked_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
            query_chunk_size=self.query_chunk_size,
        )


class Flux2QueryChunkedAttnProcessor(_ChunkedProcessorBase):
    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if attn.added_kv_proj_dim is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))

            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)

            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        hidden_states = self._dispatch(
            query,
            key,
            value,
            attention_mask=attention_mask,
        )
        hidden_states = _flatten_attention_output(hidden_states, query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]],
                dim=1,
            )
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states


class Flux2QueryChunkedParallelSelfAttnProcessor(_ChunkedProcessorBase):
    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states,
            [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor],
            dim=-1,
        )

        query, key, value = qkv.chunk(3, dim=-1)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        hidden_states = self._dispatch(
            query,
            key,
            value,
            attention_mask=attention_mask,
        )
        hidden_states = _flatten_attention_output(hidden_states, query.dtype)

        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        hidden_states = torch.cat([hidden_states, mlp_hidden_states], dim=-1)
        hidden_states = attn.to_out(hidden_states)
        return hidden_states


def _copy_processor_runtime_state(target, source) -> None:
    target._attention_backend = getattr(source, "_attention_backend", None)
    target._parallel_config = getattr(source, "_parallel_config", None)


@contextmanager
def flux2_edit_attention_chunking(transformer, query_chunk_size: int):
    if query_chunk_size <= 0:
        yield
        return

    double_blocks = getattr(transformer, "transformer_blocks", None)
    single_blocks = getattr(transformer, "single_transformer_blocks", None)
    if not double_blocks or not single_blocks:
        yield
        return

    original_double = [block.attn.processor for block in double_blocks]
    original_single = [block.attn.processor for block in single_blocks]

    try:
        for block, original in zip(double_blocks, original_double, strict=True):
            processor = Flux2QueryChunkedAttnProcessor(query_chunk_size)
            _copy_processor_runtime_state(processor, original)
            block.attn.set_processor(processor)
        for block, original in zip(single_blocks, original_single, strict=True):
            processor = Flux2QueryChunkedParallelSelfAttnProcessor(query_chunk_size)
            _copy_processor_runtime_state(processor, original)
            block.attn.set_processor(processor)
        yield
    finally:
        for block, processor in zip(double_blocks, original_double, strict=True):
            block.attn.set_processor(processor)
        for block, processor in zip(single_blocks, original_single, strict=True):
            block.attn.set_processor(processor)
