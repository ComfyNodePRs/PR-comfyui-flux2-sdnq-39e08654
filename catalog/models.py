"""Model discovery helpers for FLUX.2 Klein diffusers checkpoints."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..integrations.comfy_paths import get_folder_paths
from . import MANUAL_ENTRY

_TARGET_CLASSES = {
    "Flux2KleinPipeline",
    "Flux2KleinKVPipeline",
}
_TARGET_TRANSFORMER_CLASS = "Flux2Transformer2DModel"


def read_model_index(model_root: str) -> dict[str, object] | None:
    model_index = Path(model_root) / "model_index.json"
    if not model_index.is_file():
        return None
    try:
        return json.loads(model_index.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_transformer_config(model_root: str) -> dict[str, object] | None:
    config_path = Path(model_root) / "transformer" / "config.json"
    if not config_path.is_file():
        return None
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_readme_text(model_root: str) -> str | None:
    readme_path = Path(model_root) / "README.md"
    if not readme_path.is_file():
        return None
    try:
        return readme_path.read_text(encoding="utf-8")
    except Exception:
        return None


def _index_looks_like_flux2_klein(index: dict[str, object]) -> bool:
    if index.get("_class_name") in _TARGET_CLASSES:
        return True
    transformer = index.get("transformer")
    if (
        isinstance(transformer, list)
        and len(transformer) >= 2
        and transformer[1] == _TARGET_TRANSFORMER_CLASS
    ):
        return True
    return False


def is_flux2_klein_checkpoint(model_root: str) -> bool:
    if infer_flux2_klein_variant(model_root) is not None:
        return True
    index = read_model_index(model_root)
    if index is None:
        return False
    return _index_looks_like_flux2_klein(index)


def _sort_key(name: str) -> tuple[int, int, str]:
    lower_name = name.lower()
    prefers_sdnq = 0 if "sdnq" in lower_name else 1
    prefers_target = 0 if ("flux" in lower_name and "klein" in lower_name) else 1
    return (prefers_sdnq, prefers_target, lower_name)


def list_flux2_klein_models() -> list[str]:
    discovered: list[str] = []
    for search_path in get_folder_paths("diffusers"):
        root_path = Path(search_path)
        if not root_path.exists():
            continue
        for root, _dirs, files in os.walk(root_path, followlinks=True):
            if "model_index.json" not in files:
                continue
            if not is_flux2_klein_checkpoint(root):
                continue
            discovered.append(os.path.relpath(root, start=root_path))
    if not discovered:
        return [MANUAL_ENTRY]
    return [MANUAL_ENTRY] + sorted(set(discovered), key=_sort_key)


def default_model_source() -> str:
    options = list_flux2_klein_models()
    if len(options) <= 1:
        return MANUAL_ENTRY
    return options[1]


def resolve_diffusers_path(model_name: str) -> str:
    candidate_name = os.path.expanduser(model_name.strip())
    for search_path in get_folder_paths("diffusers"):
        candidate = Path(search_path) / candidate_name
        if candidate.exists():
            return str(candidate)
    return candidate_name


def resolve_model_source_selection(
    model_source: str, model_source_custom: str | None
) -> str:
    custom = (model_source_custom or "").strip()
    if custom:
        return resolve_diffusers_path(custom)
    selected = (model_source or "").strip()
    if selected and selected != MANUAL_ENTRY:
        return resolve_diffusers_path(selected)
    return ""


def infer_flux2_klein_variant(model_source: str) -> str | None:
    source = model_source.strip()
    if not source:
        return None

    lower_source = source.lower()
    if "klein-4b" in lower_source:
        return "klein-4b"
    if "klein-9b" in lower_source:
        return "klein-9b"

    config = read_transformer_config(source)
    if not config:
        return None

    num_layers = int(config.get("num_layers", 0) or 0)
    num_single_layers = int(config.get("num_single_layers", 0) or 0)
    joint_attention_dim = int(config.get("joint_attention_dim", 0) or 0)

    if num_layers == 5 and num_single_layers == 20 and joint_attention_dim == 7680:
        return "klein-4b"
    if num_layers == 8 and num_single_layers == 24 and joint_attention_dim == 12288:
        return "klein-9b"
    return None
