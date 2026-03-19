"""Request-time decode residency decisions for large PIL outputs."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..diagnostics import log_info
from ..integrations.torch_devices import accelerator_total_memory
from ..session.cache import clear_torch_memory
from ..session.models import Flux2PipelineSession

_ESTIMATED_DECODE_BYTES_PER_PIXEL = 6656
_AUTO_DECODE_HEADROOM_BYTES = 5 * 1024**3 // 2


@dataclass(frozen=True)
class DecodePlan:
    offload_transformer_before_decode: bool
    reason: str
    width: int | None = None
    height: int | None = None
    estimated_decode_bytes: int | None = None
    memory_allocated_bytes: int | None = None
    memory_reserved_bytes: int | None = None
    total_memory_bytes: int | None = None


def restore_generation_models(session: Flux2PipelineSession) -> None:
    restored_modules: list[str] = []
    if _restore_pipeline_module(session, "transformer"):
        restored_modules.append("transformer")
    if _restore_pipeline_module(session, "vae"):
        restored_modules.append("vae")
    if restored_modules:
        joined = ",".join(restored_modules)
        log_info(
            f"decode_residency=restore_modules device={session.device.type} modules={joined}"
        )


def make_decode_plan(
    session: Flux2PipelineSession,
    *,
    latents: torch.Tensor,
) -> DecodePlan:
    width, height = _latent_output_size(session, latents)
    if session.decode_residency == "keep_loaded":
        return DecodePlan(
            offload_transformer_before_decode=False,
            reason="explicit_keep_loaded",
            width=width,
            height=height,
        )
    if session.decode_residency == "offload_transformer":
        return DecodePlan(
            offload_transformer_before_decode=True,
            reason="explicit_offload_transformer",
            width=width,
            height=height,
        )

    if session.device.type != "cuda" or not torch.cuda.is_available():
        return DecodePlan(
            offload_transformer_before_decode=False,
            reason="auto_non_cuda",
            width=width,
            height=height,
        )

    total_memory = accelerator_total_memory(session.device)
    if total_memory is None:
        return DecodePlan(
            offload_transformer_before_decode=False,
            reason="auto_unknown_total_memory",
            width=width,
            height=height,
        )

    device_index = (
        session.device.index
        if session.device.index is not None
        else torch.cuda.current_device()
    )
    allocated = int(torch.cuda.memory_allocated(device_index))
    reserved = int(torch.cuda.memory_reserved(device_index))
    estimated_decode_bytes = _estimate_decode_bytes(width, height)
    predicted_peak_bytes = _predict_decode_peak_bytes(
        allocated=allocated,
        reserved=reserved,
        estimated_decode_bytes=estimated_decode_bytes,
    )
    should_offload = predicted_peak_bytes >= total_memory
    return DecodePlan(
        offload_transformer_before_decode=should_offload,
        reason=(
            "auto_predicted_peak_exceeds_total_memory"
            if should_offload
            else "auto_predicted_peak_within_budget"
        ),
        width=width,
        height=height,
        estimated_decode_bytes=estimated_decode_bytes,
        memory_allocated_bytes=allocated,
        memory_reserved_bytes=reserved,
        total_memory_bytes=total_memory,
    )


def apply_decode_plan(session: Flux2PipelineSession, plan: DecodePlan) -> None:
    if not plan.offload_transformer_before_decode:
        return
    transformer = getattr(session.pipeline, "transformer", None)
    if transformer is None:
        return
    session.pipeline.transformer = transformer.to("cpu")
    clear_torch_memory()
    log_info(
        "decode_residency=offload_transformer "
        f"reason={plan.reason} "
        f"resolution={plan.width}x{plan.height} "
        f"allocated={plan.memory_allocated_bytes} "
        f"reserved={plan.memory_reserved_bytes} "
        f"estimated_decode_bytes={plan.estimated_decode_bytes} "
        f"total_memory={plan.total_memory_bytes}"
    )


def decode_latents_to_pil(
    session: Flux2PipelineSession,
    latents: torch.Tensor,
) -> list:
    with torch.no_grad():
        image = session.pipeline.vae.decode(latents, return_dict=False)[0]
        return session.pipeline.image_processor.postprocess(image, output_type="pil")


def latents_from_result(result) -> torch.Tensor:
    latents = result.images
    if not isinstance(latents, torch.Tensor):
        raise RuntimeError("Pipeline did not return a latent tensor.")
    return latents


def _latent_output_size(
    session: Flux2PipelineSession,
    latents: torch.Tensor,
) -> tuple[int, int]:
    if latents.ndim < 4:
        raise RuntimeError(f"Unexpected latent shape: {tuple(latents.shape)}")
    latent_height = int(latents.shape[-2])
    latent_width = int(latents.shape[-1])
    scale = int(getattr(session.pipeline, "vae_scale_factor", 8))
    return latent_width * scale, latent_height * scale


def _module_device(module) -> torch.device | None:
    device = getattr(module, "device", None)
    if isinstance(device, torch.device):
        return device
    try:
        return next(module.parameters()).device
    except StopIteration:
        pass
    except Exception:
        return None
    try:
        return next(module.buffers()).device
    except StopIteration:
        return None
    except Exception:
        return None


def _restore_pipeline_module(
    session: Flux2PipelineSession,
    module_name: str,
) -> bool:
    module = getattr(session.pipeline, module_name, None)
    if module is None:
        return False
    if _module_device(module) == session.device:
        return False
    setattr(session.pipeline, module_name, module.to(device=session.device))
    return True


def _estimate_decode_bytes(width: int, height: int) -> int:
    return int(width * height * _ESTIMATED_DECODE_BYTES_PER_PIXEL)


def _predict_decode_peak_bytes(
    *,
    allocated: int,
    reserved: int,
    estimated_decode_bytes: int,
) -> int:
    reserved_slack = max(reserved - allocated, 0)
    return (
        allocated
        + reserved_slack
        + estimated_decode_bytes
        + _AUTO_DECODE_HEADROOM_BYTES
    )
