"""Runtime classification and capability resolution for FLUX.2 Klein pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from .catalog.models import read_model_index, read_readme_text


class PipelineKind(str, Enum):
    KLEIN = "klein"
    KLEIN_KV = "klein_kv"


PIPELINE_VARIANT_OPTIONS = ("auto",) + tuple(kind.value for kind in PipelineKind)


@dataclass(frozen=True)
class Flux2RuntimeSpec:
    kind: PipelineKind
    pipeline_class_name: str
    resolution_reason: str
    accepts_guidance_scale: bool
    supports_edit_attention_chunking: bool
    uses_kv_cache: bool

    @property
    def kind_name(self) -> str:
        return self.kind.value

    @property
    def display_name(self) -> str:
        if self.kind is PipelineKind.KLEIN_KV:
            return "Flux2KleinKVPipeline"
        return "Flux2KleinPipeline"


def normalize_pipeline_variant(requested: str | None) -> str:
    variant = (requested or "auto").strip().lower()
    if variant not in PIPELINE_VARIANT_OPTIONS:
        raise ValueError(f"Unsupported pipeline_variant: {requested}")
    return variant


def _runtime_spec_for_kind(
    kind: PipelineKind,
    resolution_reason: str,
) -> Flux2RuntimeSpec:
    if kind is PipelineKind.KLEIN_KV:
        return Flux2RuntimeSpec(
            kind=kind,
            pipeline_class_name="Flux2KleinKVPipeline",
            resolution_reason=resolution_reason,
            accepts_guidance_scale=False,
            supports_edit_attention_chunking=False,
            uses_kv_cache=True,
        )
    return Flux2RuntimeSpec(
        kind=kind,
        pipeline_class_name="Flux2KleinPipeline",
        resolution_reason=resolution_reason,
        accepts_guidance_scale=True,
        supports_edit_attention_chunking=True,
        uses_kv_cache=False,
    )


def _source_name_indicates_kv(model_source: str) -> bool:
    lower_source = model_source.strip().lower()
    if not lower_source:
        return False
    kv_markers = (
        "flux.2-klein-4b-kv",
        "flux.2-klein-9b-kv",
        "klein-4b-kv",
        "klein-9b-kv",
    )
    return any(marker in lower_source for marker in kv_markers)


def _readme_indicates_kv(model_source: str) -> bool:
    readme_text = read_readme_text(model_source)
    if not readme_text:
        return False

    lower_text = readme_text.lower()
    compact_text = "".join(ch for ch in lower_text if ch.isalnum())
    if "flux2kleinkvpipeline" in compact_text:
        return True

    kv_markers = (
        "kv-cache support",
        "kv-cache optimization",
        "how kv-caching works",
        "cached kv pairs",
        "key-value pairs into a cache",
    )
    return any(marker in lower_text for marker in kv_markers)


def _model_index_indicates_kv(model_source: str) -> bool:
    index = read_model_index(model_source)
    if not index:
        return False
    return index.get("_class_name") == "Flux2KleinKVPipeline"


def resolve_runtime_spec(
    model_source: str,
    pipeline_variant: str | None = "auto",
) -> Flux2RuntimeSpec:
    variant = normalize_pipeline_variant(pipeline_variant)
    if variant == PipelineKind.KLEIN.value:
        return _runtime_spec_for_kind(
            PipelineKind.KLEIN,
            "explicit_override:klein",
        )
    if variant == PipelineKind.KLEIN_KV.value:
        return _runtime_spec_for_kind(
            PipelineKind.KLEIN_KV,
            "explicit_override:klein_kv",
        )

    if _source_name_indicates_kv(model_source):
        return _runtime_spec_for_kind(
            PipelineKind.KLEIN_KV,
            "source_name_kv_marker",
        )
    if _readme_indicates_kv(model_source):
        return _runtime_spec_for_kind(
            PipelineKind.KLEIN_KV,
            "readme_kv_marker",
        )
    if _model_index_indicates_kv(model_source):
        return _runtime_spec_for_kind(
            PipelineKind.KLEIN_KV,
            "model_index_kv_class",
        )
    return _runtime_spec_for_kind(
        PipelineKind.KLEIN,
        "fallback_plain_klein",
    )


def pipeline_class_for_runtime(runtime_spec: Flux2RuntimeSpec) -> Any:
    from diffusers import Flux2KleinKVPipeline, Flux2KleinPipeline

    if runtime_spec.kind is PipelineKind.KLEIN_KV:
        return Flux2KleinKVPipeline
    return Flux2KleinPipeline
