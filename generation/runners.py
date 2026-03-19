"""Shared generation runners."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from comfy.utils import ProgressBar

from .attention import flux2_edit_attention_chunking
from .decode_residency import (
    apply_decode_plan,
    decode_latents_to_pil,
    latents_from_result,
    make_decode_plan,
    restore_transformer_for_generation,
)
from ..imaging.convert import comfy_references_to_pil, pil_to_comfy
from ..session.lora import sync_pipeline_loras
from ..session.models import Flux2PipelineSession
from ..session.prompts import prompt_kwargs_for_request
from .seeds import make_generator, resolve_seed


def _make_progress_callback(steps: int, node_id: str | None):
    progress = ProgressBar(steps, node_id=node_id)
    progress.update_absolute(0, steps)

    def _callback(_pipeline, step: int, _timestep, _kwargs):
        progress.update_absolute(step + 1, steps)
        return {}

    return _callback


def _build_pipeline_call_kwargs(
    session: Flux2PipelineSession,
    *,
    steps: int,
    num_images: int,
    generator,
    prompt_kwargs: dict,
    node_id: str | None,
    width: int | None = None,
    height: int | None = None,
    image=None,
) -> dict:
    kwargs = {
        "num_inference_steps": steps,
        "num_images_per_prompt": num_images,
        "generator": generator,
        "output_type": "latent",
        "return_dict": True,
        "callback_on_step_end": _make_progress_callback(steps, node_id),
        "callback_on_step_end_tensor_inputs": [],
        **prompt_kwargs,
    }
    if width is not None:
        kwargs["width"] = width
    if height is not None:
        kwargs["height"] = height
    if image is not None:
        kwargs["image"] = image
    if session.accepts_guidance_scale:
        kwargs["guidance_scale"] = 1.0
    return kwargs


def _pipeline_call_with_optional_edit_attention_chunking(
    session: Flux2PipelineSession, **kwargs
):
    query_chunk_size = 0
    if session.supports_edit_attention_chunking:
        query_chunk_size = session.edit_attention_query_chunk_size
    with flux2_edit_attention_chunking(
        getattr(session.pipeline, "transformer", None),
        query_chunk_size,
    ):
        return session.pipeline(**kwargs)


def _decode_result_to_comfy(
    session: Flux2PipelineSession,
    result,
) -> torch.Tensor:
    latents = latents_from_result(result)
    decode_plan = make_decode_plan(
        session,
        latents=latents,
    )
    apply_decode_plan(session, decode_plan)
    return pil_to_comfy(decode_latents_to_pil(session, latents))


def _run_generation_request(
    session: Flux2PipelineSession,
    *,
    prompt: str,
    steps: int,
    seed: int,
    num_images: int,
    node_id: str | None,
    width: int | None = None,
    height: int | None = None,
    image=None,
) -> torch.Tensor:
    restore_transformer_for_generation(session)
    sync_pipeline_loras(session)
    generator = make_generator(session.device, resolve_seed(seed))
    prompt_kwargs = prompt_kwargs_for_request(
        session,
        prompt=prompt,
        num_images=num_images,
    )
    pipeline_kwargs = _build_pipeline_call_kwargs(
        session,
        steps=steps,
        width=width,
        height=height,
        image=image,
        num_images=num_images,
        generator=generator,
        prompt_kwargs=prompt_kwargs,
        node_id=node_id,
    )
    if image is None:
        result = session.pipeline(**pipeline_kwargs)
    else:
        result = _pipeline_call_with_optional_edit_attention_chunking(
            session,
            **pipeline_kwargs,
        )
    return _decode_result_to_comfy(session, result)


def run_text_to_image(
    session: Flux2PipelineSession,
    prompt: str,
    steps: int,
    width: int,
    height: int,
    seed: int,
    num_images: int,
    node_id: str | None = None,
) -> torch.Tensor:
    return _run_generation_request(
        session,
        prompt=prompt,
        steps=steps,
        seed=seed,
        num_images=num_images,
        width=width,
        height=height,
        node_id=node_id,
    )


def run_reference_edit(
    session: Flux2PipelineSession,
    references: Mapping[str, torch.Tensor],
    prompt: str,
    steps: int,
    seed: int,
    num_images: int,
    width: int | None = None,
    height: int | None = None,
    node_id: str | None = None,
) -> torch.Tensor:
    return _run_generation_request(
        session,
        image=comfy_references_to_pil(references),
        prompt=prompt,
        steps=steps,
        seed=seed,
        num_images=num_images,
        width=width,
        height=height,
        node_id=node_id,
    )
