"""Thin LoRA orchestration for FLUX.2 pipeline sessions."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ..catalog.loras import resolve_lora_path
from ..diagnostics import log_info
from .models import LoRARequest, Flux2PipelineSession, clone_with_desired_loras


def _adapter_name_for_path(path: str) -> str:
    stem = Path(path).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem).strip("_") or "lora"
    digest = hashlib.blake2s(path.encode("utf-8"), digest_size=6).hexdigest()
    return f"flux2_{stem}_{digest}"


def _ensure_lora_backend(session: Flux2PipelineSession) -> None:
    try:
        import peft  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "PEFT is required for FLUX.2 LoRA support. Install `peft` in the ComfyUI environment."
        ) from exc

    pipeline = session.pipeline
    required_methods = (
        "load_lora_weights",
        "set_adapters",
        "disable_lora",
        "delete_adapters",
    )
    missing = [name for name in required_methods if not hasattr(pipeline, name)]
    if missing:
        missing_csv = ", ".join(missing)
        raise RuntimeError(
            f"The active pipeline does not support LoRA adapters: missing {missing_csv}."
        )


def _move_transformer_lora_layers_to_session_device(
    session: Flux2PipelineSession,
) -> None:
    transformer = getattr(session.pipeline, "transformer", None)
    if transformer is None:
        return

    from peft.tuners.tuners_utils import BaseTunerLayer

    moved_layers = 0
    for module in transformer.modules():
        if isinstance(module, BaseTunerLayer):
            module.to(device=session.device, dtype=session.dtype)
            moved_layers += 1
    if moved_layers:
        log_info(f"Moved LoRA layers to {session.device.type}: {moved_layers}")


def with_desired_lora(
    session: Flux2PipelineSession,
    state_key: str,
    lora_source: str,
    strength: float,
) -> Flux2PipelineSession:
    desired_loras = dict(session.desired_loras)
    lora_path = resolve_lora_path(lora_source)

    if not lora_path or strength == 0:
        desired_loras.pop(state_key, None)
        return clone_with_desired_loras(session, desired_loras)

    if not Path(lora_path).exists():
        raise FileNotFoundError(f"LoRA not found: {lora_path}")

    desired_loras[state_key] = LoRARequest(path=lora_path, strength=float(strength))
    return clone_with_desired_loras(session, desired_loras)


def _delete_inactive_adapters(
    session: Flux2PipelineSession,
    desired_paths: set[str],
) -> None:
    runtime = session.lora_runtime
    stale_paths = [
        path
        for path in runtime.loaded_adapters_by_path.keys()
        if path not in desired_paths
    ]
    if not stale_paths:
        return

    adapter_names = [runtime.loaded_adapters_by_path[path] for path in stale_paths]
    session.pipeline.delete_adapters(adapter_names)
    for path in stale_paths:
        runtime.loaded_adapters_by_path.pop(path, None)
    runtime.active_signature = ()
    log_info(f"Deleted inactive LoRA adapters: {len(adapter_names)}")


def _load_missing_adapters(
    session: Flux2PipelineSession,
    desired_paths: list[str],
) -> None:
    runtime = session.lora_runtime
    for path in desired_paths:
        if path in runtime.loaded_adapters_by_path:
            continue
        adapter_name = _adapter_name_for_path(path)
        session.pipeline.load_lora_weights(path, adapter_name=adapter_name)
        _move_transformer_lora_layers_to_session_device(session)
        runtime.loaded_adapters_by_path[path] = adapter_name
        log_info(f"Loaded LoRA adapter: {Path(path).name}")


def sync_pipeline_loras(session: Flux2PipelineSession) -> None:
    runtime = session.lora_runtime
    if not session.desired_loras and not runtime.loaded_adapters_by_path:
        return

    _ensure_lora_backend(session)

    desired_by_path: dict[str, float] = {}
    for request in session.desired_loras.values():
        desired_by_path[request.path] = request.strength

    desired_paths = list(desired_by_path.keys())
    desired_path_set = set(desired_paths)

    if not desired_paths:
        if runtime.active_signature:
            session.pipeline.disable_lora()
            runtime.active_signature = ()
        _delete_inactive_adapters(session, desired_path_set)
        return

    _delete_inactive_adapters(session, desired_path_set)
    _load_missing_adapters(session, desired_paths)

    adapter_signature = tuple(
        (runtime.loaded_adapters_by_path[path], desired_by_path[path])
        for path in desired_paths
    )
    if adapter_signature == runtime.active_signature:
        return

    adapter_names = [name for name, _weight in adapter_signature]
    adapter_weights = [weight for _name, weight in adapter_signature]
    session.pipeline.set_adapters(adapter_names, adapter_weights=adapter_weights)
    if hasattr(session.pipeline, "enable_lora"):
        session.pipeline.enable_lora()
    runtime.active_signature = adapter_signature
    log_info(
        "Activated LoRA adapters: "
        + ", ".join(
            f"{Path(path).name}@{desired_by_path[path]:.2f}" for path in desired_paths
        )
    )
