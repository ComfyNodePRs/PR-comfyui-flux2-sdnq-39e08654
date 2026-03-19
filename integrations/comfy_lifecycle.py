"""Integrate the extension's private caches with ComfyUI lifecycle actions."""

from __future__ import annotations

import functools
import threading

import comfy.model_management

from ..diagnostics import log_info
from ..session.cache import discard_session_cache, release_all_sessions

_HOOK_LOCK = threading.RLock()
_ORIGINAL_UNLOAD_ATTR = "_flux2_sdnq_original_unload_all_models"
_ORIGINAL_RESET_ATTR = "_flux2_sdnq_original_prompt_executor_reset"


def install_comfy_lifecycle_hooks() -> None:
    with _HOOK_LOCK:
        _install_unload_hook()
        _install_prompt_reset_hook()


def _install_unload_hook() -> None:
    if hasattr(comfy.model_management, _ORIGINAL_UNLOAD_ATTR):
        return

    original_unload_all_models = comfy.model_management.unload_all_models

    @functools.wraps(original_unload_all_models)
    def _wrapped_unload_all_models(*args, **kwargs):
        result = original_unload_all_models(*args, **kwargs)
        released = release_all_sessions()
        if released:
            log_info(
                "Released FLUX.2 session residency after unload_all_models: "
                f"{released}"
            )
        return result

    setattr(
        comfy.model_management,
        _ORIGINAL_UNLOAD_ATTR,
        original_unload_all_models,
    )
    comfy.model_management.unload_all_models = _wrapped_unload_all_models


def _install_prompt_reset_hook() -> None:
    import execution

    prompt_executor = execution.PromptExecutor
    if hasattr(prompt_executor, _ORIGINAL_RESET_ATTR):
        return

    original_reset = prompt_executor.reset

    @functools.wraps(original_reset)
    def _wrapped_reset(self, *args, **kwargs):
        result = original_reset(self, *args, **kwargs)
        if discard_session_cache():
            log_info("Cleared FLUX.2 session cache after PromptExecutor.reset")
        return result

    setattr(prompt_executor, _ORIGINAL_RESET_ATTR, original_reset)
    prompt_executor.reset = _wrapped_reset
