"""Adapter orchestration for FLUX.2 pipeline sessions."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import re
from pathlib import Path

from ..catalog.loras import resolve_lora_path
from ..diagnostics import log_info
from .lokr import sync_custom_lokr_adapters
from .models import LoRARequest, Flux2PipelineSession, clone_with_desired_loras

_NATIVE_ADAPTER_FORMAT = "lora"
_UNSUPPORTED_LORA_FORMAT_NAMES = {
    "loha": "LoHa",
}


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


def _format_cache_key(path: str) -> tuple[str, int, int] | None:
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return (path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=256)
def _detect_lora_format_cached(cache_key: tuple[str, int, int]) -> str | None:
    path, _mtime_ns, _size = cache_key
    lora_path = Path(path)
    if lora_path.suffix.lower() != ".safetensors":
        return None

    try:
        from safetensors import safe_open
    except ImportError:
        return None

    try:
        with safe_open(lora_path, framework="pt", device="cpu") as handle:
            keys = [key.lower() for key in handle.keys()]
    except Exception:
        return None

    if any(".lokr_" in key for key in keys):
        return "lokr"
    if any(".hada_" in key for key in keys):
        return "loha"
    if any(".lora_" in key for key in keys):
        return _NATIVE_ADAPTER_FORMAT
    return None


def _detect_lora_format(path: str) -> str | None:
    cache_key = _format_cache_key(path)
    if cache_key is None:
        return None
    return _detect_lora_format_cached(cache_key)


def _unsupported_lora_error(path: str, detected_format: str) -> RuntimeError:
    format_name = _UNSUPPORTED_LORA_FORMAT_NAMES.get(
        detected_format, detected_format.upper()
    )
    return RuntimeError(
        f"Unsupported FLUX.2 adapter format for {Path(path).name}: {format_name}. "
        "This node currently supports standard LoRA and LoKr adapter weights only."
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
        for path in runtime.native_loaded_adapters_by_path.keys()
        if path not in desired_paths
    ]
    if not stale_paths:
        return

    adapter_names = [
        runtime.native_loaded_adapters_by_path[path] for path in stale_paths
    ]
    session.pipeline.delete_adapters(adapter_names)
    for path in stale_paths:
        runtime.native_loaded_adapters_by_path.pop(path, None)
    runtime.native_active_signature = ()
    log_info(f"Deleted inactive LoRA adapters: {len(adapter_names)}")


def _load_missing_adapters(
    session: Flux2PipelineSession,
    desired_paths: list[str],
) -> None:
    runtime = session.lora_runtime
    for path in desired_paths:
        if path in runtime.native_loaded_adapters_by_path:
            continue
        adapter_name = _adapter_name_for_path(path)
        session.pipeline.load_lora_weights(path, adapter_name=adapter_name)
        _move_transformer_lora_layers_to_session_device(session)
        runtime.native_loaded_adapters_by_path[path] = adapter_name
        log_info(f"Loaded LoRA adapter: {Path(path).name}")


def _sync_native_loras(
    session: Flux2PipelineSession,
    desired_requests: list[tuple[str, float]],
) -> None:
    runtime = session.lora_runtime
    if not desired_requests and not runtime.native_loaded_adapters_by_path:
        return

    _ensure_lora_backend(session)

    desired_paths = [path for path, _strength in desired_requests]
    desired_path_set = set(desired_paths)

    if not desired_paths:
        if runtime.native_active_signature:
            session.pipeline.disable_lora()
            runtime.native_active_signature = ()
        _delete_inactive_adapters(session, desired_path_set)
        return

    desired_by_path = {path: strength for path, strength in desired_requests}
    _delete_inactive_adapters(session, desired_path_set)
    _load_missing_adapters(session, desired_paths)

    adapter_signature = tuple(
        (runtime.native_loaded_adapters_by_path[path], desired_by_path[path])
        for path in desired_paths
    )
    if adapter_signature == runtime.native_active_signature:
        return

    adapter_names = [name for name, _weight in adapter_signature]
    adapter_weights = [weight for _name, weight in adapter_signature]
    session.pipeline.set_adapters(adapter_names, adapter_weights=adapter_weights)
    if hasattr(session.pipeline, "enable_lora"):
        session.pipeline.enable_lora()
    runtime.native_active_signature = adapter_signature
    log_info(
        "Activated LoRA adapters: "
        + ", ".join(
            f"{Path(path).name}@{desired_by_path[path]:.2f}" for path in desired_paths
        )
    )


def sync_pipeline_loras(session: Flux2PipelineSession) -> None:
    runtime = session.lora_runtime
    if (
        not session.desired_loras
        and not runtime.native_loaded_adapters_by_path
        and not runtime.custom_loaded_bundles_by_path
    ):
        return

    desired_by_path: dict[str, float] = {}
    detected_formats: dict[str, str | None] = {}
    for request in session.desired_loras.values():
        desired_by_path[request.path] = request.strength
        detected_format = _detect_lora_format(request.path)
        if detected_format in _UNSUPPORTED_LORA_FORMAT_NAMES:
            raise _unsupported_lora_error(request.path, detected_format)
        detected_formats[request.path] = detected_format

    native_requests: list[tuple[str, float]] = []
    lokr_requests: list[tuple[str, float]] = []
    for path, strength in desired_by_path.items():
        if detected_formats.get(path) == "lokr":
            lokr_requests.append((path, strength))
        else:
            native_requests.append((path, strength))

    _sync_native_loras(session, native_requests)
    sync_custom_lokr_adapters(session, lokr_requests)
