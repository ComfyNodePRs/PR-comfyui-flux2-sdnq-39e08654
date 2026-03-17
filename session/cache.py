"""Single active pipeline session cache."""

from __future__ import annotations

import gc

import torch

from .models import Flux2PipelineSession

_SESSION_CACHE: dict[str, object] = {"key": None, "session": None}


def get_cached_session(cache_key: tuple[object, ...]) -> Flux2PipelineSession | None:
    if _SESSION_CACHE["key"] == cache_key:
        return _SESSION_CACHE["session"]  # type: ignore[return-value]
    return None


def store_session(cache_key: tuple[object, ...], session: Flux2PipelineSession) -> None:
    _SESSION_CACHE["key"] = cache_key
    _SESSION_CACHE["session"] = session


def clear_torch_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def clear_session_cache() -> None:
    _SESSION_CACHE["key"] = None
    _SESSION_CACHE["session"] = None
    clear_torch_memory()
