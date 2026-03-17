"""ComfyUI folder path helpers."""

from __future__ import annotations


def get_folder_paths(name: str) -> list[str]:
    import folder_paths

    return list(folder_paths.get_folder_paths(name))
