"""Seed and generator helpers."""

from __future__ import annotations

import random
from typing import Any

import torch

MAX_SEED = 0xFFFFFFFFFFFFFFFF


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    try:
        generator = torch.Generator(device=device)
    except Exception:
        generator = torch.Generator()
    return generator.manual_seed(seed)


def resolve_seed(seed: int) -> int:
    if seed < 0:
        return random.randint(0, MAX_SEED)
    return seed


def images_from_result(result: Any) -> list:
    images = result.images
    if not isinstance(images, list):
        raise RuntimeError("Pipeline did not return a list of PIL images.")
    return images
