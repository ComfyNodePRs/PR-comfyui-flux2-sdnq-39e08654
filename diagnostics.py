"""Small logging helpers with a consistent extension prefix."""

from __future__ import annotations

import logging

_LOGGER = logging.getLogger("comfyui.flux2_sdnq")
_PREFIX = "[comfyui-flux2-sdnq]"


def log_info(message: str) -> None:
    _LOGGER.info("%s %s", _PREFIX, message)


def log_warning(message: str) -> None:
    _LOGGER.warning("%s %s", _PREFIX, message)
