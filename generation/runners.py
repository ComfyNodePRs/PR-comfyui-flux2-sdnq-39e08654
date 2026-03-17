"""Shared generation runners."""

from __future__ import annotations

import torch
from comfy.utils import ProgressBar

from ..imaging.convert import comfy_to_pil, pil_to_comfy
from ..session.models import Flux2PipelineSession
from ..session.prompts import prompt_kwargs_for_request
from .seeds import images_from_result, make_generator, resolve_seed


def _make_progress_callback(steps: int, node_id: str | None):
    progress = ProgressBar(steps, node_id=node_id)
    progress.update_absolute(0, steps)

    def _callback(_pipeline, step: int, _timestep, _kwargs):
        progress.update_absolute(step + 1, steps)
        return {}

    return _callback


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
    generator = make_generator(session.device, resolve_seed(seed))
    prompt_kwargs = prompt_kwargs_for_request(
        session,
        prompt=prompt,
        num_images=num_images,
    )
    result = session.pipeline(
        num_inference_steps=steps,
        width=width,
        height=height,
        guidance_scale=1.0,
        num_images_per_prompt=num_images,
        generator=generator,
        output_type="pil",
        return_dict=True,
        callback_on_step_end=_make_progress_callback(steps, node_id),
        callback_on_step_end_tensor_inputs=[],
        **prompt_kwargs,
    )
    return pil_to_comfy(images_from_result(result))


def run_reference_edit(
    session: Flux2PipelineSession,
    image: torch.Tensor,
    prompt: str,
    steps: int,
    seed: int,
    num_images: int,
    width: int | None = None,
    height: int | None = None,
    node_id: str | None = None,
) -> torch.Tensor:
    generator = make_generator(session.device, resolve_seed(seed))
    prompt_kwargs = prompt_kwargs_for_request(
        session,
        prompt=prompt,
        num_images=num_images,
    )
    result = session.pipeline(
        image=comfy_to_pil(image),
        num_inference_steps=steps,
        guidance_scale=1.0,
        num_images_per_prompt=num_images,
        generator=generator,
        width=width,
        height=height,
        output_type="pil",
        return_dict=True,
        callback_on_step_end=_make_progress_callback(steps, node_id),
        callback_on_step_end_tensor_inputs=[],
        **prompt_kwargs,
    )
    return pil_to_comfy(images_from_result(result))
