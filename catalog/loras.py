"""LoRA discovery and path resolution."""

from __future__ import annotations

from pathlib import Path

from ..integrations.comfy_paths import get_folder_paths
from . import MANUAL_ENTRY

_SUPPORTED_LORA_SUFFIXES = {
    ".bin",
    ".ckpt",
    ".pt",
    ".pth",
    ".safetensors",
}
_DISCOVERY_SUBDIRS = ("k4b", "k9b")


def _is_supported_lora_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _SUPPORTED_LORA_SUFFIXES


def _discovery_directories(root_path: Path) -> list[Path]:
    directories = [root_path]
    directories.extend(root_path / subdir for subdir in _DISCOVERY_SUBDIRS)
    return directories


def _discover_lora_relative_paths() -> list[str]:
    discovered: set[str] = set()
    for search_path in get_folder_paths("loras"):
        root_path = Path(search_path)
        if not root_path.exists():
            continue
        for directory in _discovery_directories(root_path):
            if not directory.is_dir():
                continue
            for candidate in sorted(directory.iterdir(), key=lambda path: path.name.lower()):
                if not _is_supported_lora_file(candidate):
                    continue
                discovered.add(str(candidate.relative_to(root_path)))
    return sorted(discovered, key=str.lower)


def list_loras() -> list[str]:
    entries = _discover_lora_relative_paths()
    if not entries:
        return [MANUAL_ENTRY]
    return [MANUAL_ENTRY] + entries


def resolve_lora_path(lora_source: str) -> str:
    lora_source = (lora_source or "").strip()
    if not lora_source:
        return ""

    candidate = Path(lora_source)
    if candidate.exists():
        return str(candidate)

    for search_path in get_folder_paths("loras"):
        resolved = Path(search_path) / lora_source
        if resolved.exists():
            return str(resolved)

    return lora_source


def resolve_lora_selection(lora_name: str, lora_source_custom: str | None) -> str:
    custom = (lora_source_custom or "").strip()
    if custom:
        return resolve_lora_path(custom)
    if lora_name and lora_name != MANUAL_ENTRY:
        return resolve_lora_path(lora_name)
    return ""
