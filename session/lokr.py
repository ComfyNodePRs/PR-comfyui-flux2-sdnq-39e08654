"""Custom LoKr runtime for FLUX.2 diffusers transformers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import torch

from ..diagnostics import log_info
from .models import Flux2PipelineSession


@dataclass(frozen=True)
class DirectLinearTarget:
    module_key: str


@dataclass(frozen=True)
class PackedDoubleQKVTarget:
    attention_key: str
    stream: str


AdapterTarget = DirectLinearTarget | PackedDoubleQKVTarget


@dataclass
class CustomAdapterBinding:
    target: AdapterTarget
    adapter: Any


@dataclass
class CustomAdapterBundle:
    bindings: list[CustomAdapterBinding]


@dataclass(frozen=True)
class ActiveCustomAdapterBinding:
    adapter: Any
    strength: float


@dataclass
class PackedBindingGroup:
    target: PackedDoubleQKVTarget
    bindings: list[ActiveCustomAdapterBinding]


_LOKR_SUFFIXES = (
    ".lokr_w1",
    ".lokr_w2",
    ".lokr_w1_a",
    ".lokr_w1_b",
    ".lokr_w2_a",
    ".lokr_w2_b",
    ".lokr_t2",
    ".alpha",
    ".dora_scale",
)
_DOUBLE_QKV_RE = re.compile(
    r"^diffusion_model\.double_blocks\.(\d+)\.(img|txt)_attn\.qkv$"
)


def _lookup_module(root: Any, key: str) -> Any | None:
    module = root
    try:
        for part in key.split("."):
            module = module[int(part)] if part.isdigit() else getattr(module, part)
    except (AttributeError, IndexError, KeyError, TypeError):
        return None
    return module


def _weight_module_key(weight_key: str) -> str | None:
    if not weight_key.endswith(".weight"):
        return None
    return weight_key[: -len(".weight")]


def _is_supported_direct_target_module(root: Any, module_key: str) -> bool:
    module = _lookup_module(root, module_key)
    if module is None or not callable(getattr(module, "forward", None)):
        return False
    unsupported_fragments = (
        ".norm_q",
        ".norm_k",
        ".norm_added_q",
        ".norm_added_k",
        ".query_norm",
        ".key_norm",
    )
    return not any(fragment in module_key for fragment in unsupported_fragments)


def _move_adapter_weights_to_device(adapter: Any, device: torch.device) -> None:
    weights = getattr(adapter, "weights", None)
    if weights is None:
        return
    if isinstance(weights, torch.Tensor):
        adapter.weights = weights.to(device=device)
        return
    if isinstance(weights, (list, tuple)):
        moved = [
            value.to(device=device) if isinstance(value, torch.Tensor) else value
            for value in weights
        ]
        adapter.weights = tuple(moved) if isinstance(weights, tuple) else moved


def _extract_lokr_prefixes(state_dict: dict[str, torch.Tensor]) -> set[str]:
    prefixes: set[str] = set()
    for key in state_dict.keys():
        for suffix in _LOKR_SUFFIXES:
            if key.endswith(suffix):
                prefixes.add(key[: -len(suffix)])
                break
    return prefixes


def _flux2_hidden_size(transformer: Any) -> int:
    config = transformer.config
    return int(config.attention_head_dim * config.num_attention_heads)


def _build_lokr_target_map(transformer: Any) -> dict[str, AdapterTarget]:
    import comfy.utils

    mmdit_config = {
        "depth": int(transformer.config.num_layers),
        "depth_single_blocks": int(transformer.config.num_single_layers),
        "hidden_size": _flux2_hidden_size(transformer),
    }
    original_map = comfy.utils.flux_to_diffusers(
        mmdit_config, output_prefix="diffusion_model."
    )

    targets: dict[str, AdapterTarget] = {}
    packed_sources: set[str] = set()
    for diffusers_key, original_key in original_map.items():
        module_key = _weight_module_key(diffusers_key)
        if module_key is None:
            continue
        if not _is_supported_direct_target_module(transformer, module_key):
            continue

        direct_target = DirectLinearTarget(module_key)
        underscored = module_key.replace(".", "_")
        targets.setdefault(module_key, direct_target)
        targets.setdefault(f"transformer.{module_key}", direct_target)
        targets.setdefault(f"lycoris_{underscored}", direct_target)
        targets.setdefault(f"lora_transformer_{underscored}", direct_target)

        if isinstance(original_key, str):
            if not original_key.endswith(".weight"):
                continue
            targets.setdefault(original_key[: -len(".weight")], direct_target)
            continue

        source_weight_key = original_key[0]
        if not isinstance(source_weight_key, str) or not source_weight_key.endswith(
            ".weight"
        ):
            continue
        packed_sources.add(source_weight_key[: -len(".weight")])

    for source_prefix in packed_sources:
        if source_prefix in targets:
            continue
        match = _DOUBLE_QKV_RE.match(source_prefix)
        if not match:
            continue
        block_index, stream = match.groups()
        targets[source_prefix] = PackedDoubleQKVTarget(
            attention_key=f"transformer_blocks.{block_index}.attn",
            stream=stream,
        )

    return targets


def _packed_group_key(target: PackedDoubleQKVTarget) -> str:
    return f"{target.attention_key}:{target.stream}"


def _load_lokr_bundle(session: Flux2PipelineSession, path: str) -> CustomAdapterBundle:
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils
    import comfy.weight_adapter

    transformer = getattr(session.pipeline, "transformer", None)
    if transformer is None:
        raise RuntimeError("The active FLUX.2 pipeline has no transformer module.")

    state_dict = comfy.utils.load_torch_file(
        path, safe_load=True, device=torch.device("cpu")
    )
    state_dict = comfy.lora_convert.convert_lora(state_dict)
    prefixes = _extract_lokr_prefixes(state_dict)

    target_map = _build_lokr_target_map(transformer)
    unsupported = sorted(prefix for prefix in prefixes if prefix not in target_map)
    if unsupported:
        details = ", ".join(unsupported[:6])
        if len(unsupported) > 6:
            details += ", ..."
        raise RuntimeError(
            f"Unsupported FLUX.2 LoKr targets in {Path(path).name}: {details}"
        )

    loaded = comfy.lora.load_lora(state_dict, target_map, log_missing=False)
    bindings: list[CustomAdapterBinding] = []
    for target, adapter in loaded.items():
        if not isinstance(adapter, comfy.weight_adapter.WeightAdapterBase):
            raise RuntimeError(
                f"Unsupported FLUX.2 LoKr patch type for {Path(path).name}: {type(adapter).__name__}"
            )
        _move_adapter_weights_to_device(adapter, session.device)
        bindings.append(CustomAdapterBinding(target=target, adapter=adapter))

    if not bindings:
        raise RuntimeError(
            f"No FLUX.2 LoKr adapters were loaded from {Path(path).name}."
        )

    return CustomAdapterBundle(bindings=bindings)


class LinearModuleAdapterHook:
    def __init__(self, module: Any):
        self.module = module
        self.bindings: list[ActiveCustomAdapterBinding] = []
        self._original_forward = None

    @property
    def is_injected(self) -> bool:
        return self._original_forward is not None

    def set_bindings(self, bindings: list[ActiveCustomAdapterBinding]) -> None:
        self.bindings = bindings

    def inject(self) -> None:
        if self.is_injected:
            return
        self._original_forward = self.module.forward

        def _wrapped(x, *args, **kwargs):
            base = self._original_forward(x, *args, **kwargs)
            delta = None
            for binding in self.bindings:
                contribution = binding.adapter.h(x, base)
                if binding.strength != 1.0:
                    contribution = contribution * binding.strength
                delta = contribution if delta is None else delta + contribution
            if delta is None:
                return base
            return base + delta.to(device=base.device, dtype=base.dtype)

        self.module.forward = _wrapped

    def eject(self) -> None:
        if not self.is_injected:
            return
        self.module.forward = self._original_forward
        self._original_forward = None


class PackedDoubleQKVAdapterHook:
    def __init__(self, attention_module: Any, stream: str):
        if stream == "img":
            self.modules = {
                "q": attention_module.to_q,
                "k": attention_module.to_k,
                "v": attention_module.to_v,
            }
        else:
            self.modules = {
                "q": attention_module.add_q_proj,
                "k": attention_module.add_k_proj,
                "v": attention_module.add_v_proj,
            }

        self.bindings: list[ActiveCustomAdapterBinding] = []
        self._original_forwards: dict[str, Any] = {}
        self._cached_input_obj: Any | None = None
        self._cached_slices: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (
            None
        )

    @property
    def is_injected(self) -> bool:
        return bool(self._original_forwards)

    def set_bindings(self, bindings: list[ActiveCustomAdapterBinding]) -> None:
        self.bindings = bindings
        self._cached_input_obj = None
        self._cached_slices = None

    def _split_delta(self, x) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        # The packed delta is shared by q/k/v for the same input tensor object.
        # Cache by object identity instead of id(x) so we cannot accidentally reuse
        # stale slices if Python later reuses an integer object id.
        if x is self._cached_input_obj:
            return self._cached_slices

        packed = None
        for binding in self.bindings:
            contribution = binding.adapter.h(x, x)
            if binding.strength != 1.0:
                contribution = contribution * binding.strength
            packed = contribution if packed is None else packed + contribution

        self._cached_input_obj = x
        self._cached_slices = None if packed is None else tuple(packed.chunk(3, dim=-1))
        return self._cached_slices

    def inject(self) -> None:
        if self.is_injected:
            return

        for index, name in enumerate(("q", "k", "v")):
            module = self.modules[name]
            original_forward = module.forward
            self._original_forwards[name] = original_forward

            def _wrapped(x, *args, _index=index, _name=name, **kwargs):
                base = self._original_forwards[_name](x, *args, **kwargs)
                delta_slices = self._split_delta(x)
                if delta_slices is None:
                    return base
                delta = delta_slices[_index]
                return base + delta.to(device=base.device, dtype=base.dtype)

            module.forward = _wrapped

    def eject(self) -> None:
        if not self.is_injected:
            return
        for name, module in self.modules.items():
            module.forward = self._original_forwards[name]
        self._original_forwards.clear()
        self._cached_input_obj = None
        self._cached_slices = None


def _sync_direct_hooks(
    session: Flux2PipelineSession,
    direct_bindings: dict[str, list[ActiveCustomAdapterBinding]],
) -> None:
    runtime = session.lora_runtime
    transformer = session.pipeline.transformer

    stale = [
        module_key
        for module_key in runtime.custom_direct_hooks.keys()
        if module_key not in direct_bindings
    ]
    for module_key in stale:
        runtime.custom_direct_hooks[module_key].eject()
        del runtime.custom_direct_hooks[module_key]

    for module_key, bindings in direct_bindings.items():
        hook = runtime.custom_direct_hooks.get(module_key)
        if hook is None:
            module = _lookup_module(transformer, module_key)
            if module is None:
                raise RuntimeError(
                    f"Unable to find FLUX.2 module for adapter target: {module_key}"
                )
            hook = LinearModuleAdapterHook(module)
            runtime.custom_direct_hooks[module_key] = hook
        hook.set_bindings(bindings)
        if not hook.is_injected:
            hook.inject()


def _sync_packed_qkv_hooks(
    session: Flux2PipelineSession,
    packed_bindings: dict[str, PackedBindingGroup],
) -> None:
    runtime = session.lora_runtime
    transformer = session.pipeline.transformer

    stale = [
        group_key
        for group_key in runtime.custom_packed_qkv_hooks.keys()
        if group_key not in packed_bindings
    ]
    for group_key in stale:
        runtime.custom_packed_qkv_hooks[group_key].eject()
        del runtime.custom_packed_qkv_hooks[group_key]

    for group_key, group in packed_bindings.items():
        hook = runtime.custom_packed_qkv_hooks.get(group_key)
        if hook is None:
            attention_module = _lookup_module(transformer, group.target.attention_key)
            if attention_module is None:
                raise RuntimeError(
                    f"Unable to find FLUX.2 attention module for adapter target: {group.target.attention_key}"
                )
            hook = PackedDoubleQKVAdapterHook(attention_module, group.target.stream)
            runtime.custom_packed_qkv_hooks[group_key] = hook
        hook.set_bindings(group.bindings)
        if not hook.is_injected:
            hook.inject()


def _clear_custom_hooks(session: Flux2PipelineSession) -> None:
    runtime = session.lora_runtime
    for hook in runtime.custom_direct_hooks.values():
        hook.eject()
    runtime.custom_direct_hooks.clear()

    for hook in runtime.custom_packed_qkv_hooks.values():
        hook.eject()
    runtime.custom_packed_qkv_hooks.clear()

    runtime.custom_active_signature = ()


def sync_custom_lokr_adapters(
    session: Flux2PipelineSession,
    desired_requests: list[tuple[str, float]],
) -> None:
    runtime = session.lora_runtime
    desired_signature = tuple(desired_requests)
    desired_paths = [path for path, _strength in desired_requests]
    desired_path_set = set(desired_paths)

    stale_paths = [
        path
        for path in runtime.custom_loaded_bundles_by_path.keys()
        if path not in desired_path_set
    ]
    for path in stale_paths:
        runtime.custom_loaded_bundles_by_path.pop(path, None)

    if not desired_requests:
        _clear_custom_hooks(session)
        return

    for path in desired_paths:
        if path not in runtime.custom_loaded_bundles_by_path:
            runtime.custom_loaded_bundles_by_path[path] = _load_lokr_bundle(
                session, path
            )
            log_info(f"Loaded LoKr adapter: {Path(path).name}")

    if desired_signature == runtime.custom_active_signature:
        return

    direct_bindings: dict[str, list[ActiveCustomAdapterBinding]] = defaultdict(list)
    packed_bindings: dict[str, PackedBindingGroup] = {}

    for path, strength in desired_requests:
        bundle = runtime.custom_loaded_bundles_by_path[path]
        for binding in bundle.bindings:
            active = ActiveCustomAdapterBinding(binding.adapter, strength)
            if isinstance(binding.target, DirectLinearTarget):
                direct_bindings[binding.target.module_key].append(active)
                continue

            group_key = _packed_group_key(binding.target)
            group = packed_bindings.get(group_key)
            if group is None:
                group = PackedBindingGroup(binding.target, [])
                packed_bindings[group_key] = group
            group.bindings.append(active)

    _sync_direct_hooks(session, direct_bindings)
    _sync_packed_qkv_hooks(session, packed_bindings)
    runtime.custom_active_signature = desired_signature
    log_info(
        "Activated LoKr adapters: "
        + ", ".join(
            f"{Path(path).name}@{strength:.2f}" for path, strength in desired_requests
        )
    )
