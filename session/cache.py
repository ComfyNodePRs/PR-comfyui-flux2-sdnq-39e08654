"""Session cache and residency helpers."""

from __future__ import annotations

import gc
import threading
import weakref

import torch

from .models import Flux2PipelineSession

_SESSION_CACHE: dict[str, object] = {"key": None, "session": None}
_LIVE_SESSIONS: weakref.WeakValueDictionary[int, Flux2PipelineSession] = (
    weakref.WeakValueDictionary()
)
_SESSION_LOCK = threading.RLock()


def get_cached_session(cache_key: tuple[object, ...]) -> Flux2PipelineSession | None:
    with _SESSION_LOCK:
        if _SESSION_CACHE["key"] == cache_key:
            return _SESSION_CACHE["session"]  # type: ignore[return-value]
    return None


def store_session(cache_key: tuple[object, ...], session: Flux2PipelineSession) -> None:
    with _SESSION_LOCK:
        _SESSION_CACHE["key"] = cache_key
        _SESSION_CACHE["session"] = session
        _LIVE_SESSIONS[id(session)] = session


def clear_torch_memory() -> None:
    gc.collect()
    try:
        import comfy.model_management

        comfy.model_management.soft_empty_cache()
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def clear_session_cache() -> None:
    release_all_sessions()
    discard_session_cache()
    clear_torch_memory()


def discard_session_cache() -> bool:
    with _SESSION_LOCK:
        had_cache = (
            _SESSION_CACHE["key"] is not None
            or _SESSION_CACHE["session"] is not None
        )
        _SESSION_CACHE["key"] = None
        _SESSION_CACHE["session"] = None
    return had_cache


def release_all_sessions() -> int:
    sessions = _live_sessions()
    for session in sessions:
        _release_session_residency(session)
    if sessions:
        clear_torch_memory()
    return len(sessions)


def _live_sessions() -> list[Flux2PipelineSession]:
    with _SESSION_LOCK:
        return list(_LIVE_SESSIONS.values())


def _release_session_residency(session: Flux2PipelineSession) -> None:
    pipeline = session.pipeline
    _move_module_to_cpu(pipeline, "transformer")
    _move_module_to_cpu(pipeline, "vae")

    text_encoder = getattr(pipeline, "text_encoder", None)
    if text_encoder is not None:
        session.parked_text_encoder = text_encoder.to("cpu")
        pipeline.text_encoder = None
    elif session.parked_text_encoder is not None:
        session.parked_text_encoder = session.parked_text_encoder.to("cpu")

    session.prompt_cache.clear()


def _move_module_to_cpu(pipeline, module_name: str) -> None:
    module = getattr(pipeline, module_name, None)
    if module is None:
        return
    if _module_device(module) == torch.device("cpu"):
        return
    setattr(pipeline, module_name, module.to("cpu"))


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
