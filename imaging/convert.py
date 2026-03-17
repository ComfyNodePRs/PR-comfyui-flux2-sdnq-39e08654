"""Conversions between ComfyUI image tensors and PIL images."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Sequence

import numpy as np
import torch
from PIL import Image


def _ensure_batch(images: torch.Tensor) -> torch.Tensor:
    if images.dim() == 3:
        images = images.unsqueeze(0)
    elif images.dim() != 4:
        raise ValueError(f"Expected image tensor with 3 or 4 dims, got {images.shape}")
    if images.shape[0] < 1:
        raise ValueError("Expected at least one image in the input tensor.")
    return images


def comfy_to_pil(images: torch.Tensor) -> list[Image.Image]:
    images = _ensure_batch(images).detach().cpu().clamp(0, 1)
    np_images = (images * 255.0).round().to(torch.uint8).numpy()
    pil_images: list[Image.Image] = []
    for image in np_images:
        pil_images.append(Image.fromarray(image[:, :, :3], mode="RGB"))
    return pil_images


def _reference_sort_key(name: str) -> tuple[int, str]:
    suffix = name.removeprefix("reference")
    if suffix.isdigit():
        return (int(suffix), name)
    return (10_000, name)


def comfy_references_to_pil(references: Mapping[str, torch.Tensor]) -> list[Image.Image]:
    if not references:
        raise ValueError("Expected at least one reference image.")
    pil_images: list[Image.Image] = []
    for _name, images in sorted(references.items(), key=lambda item: _reference_sort_key(item[0])):
        pil_images.extend(comfy_to_pil(images))
    if not pil_images:
        raise ValueError("Expected at least one reference image.")
    return pil_images


def pil_to_comfy(images: Sequence[Image.Image]) -> torch.Tensor:
    if not images:
        raise ValueError("Expected at least one image.")
    np_images = []
    for image in images:
        if image.mode != "RGB":
            image = image.convert("RGB")
        np_images.append(np.asarray(image, dtype=np.float32) / 255.0)
    return torch.from_numpy(np.stack(np_images, axis=0))
