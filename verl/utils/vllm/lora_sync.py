"""Qwen3.5 rollout LoRA configuration, adapter coverage and base-weight reload.

Imports of vLLM are lazy so configuration/coverage can also be checked on CPU.
"""
import copy


def load_base_weights_with_lora(model, weights):
    """Reload Qwen3.5 base weights into the SAME tensors beneath LoRA wrappers.

    Sleep level 2 discards the base weights. vLLM's Qwen visual/decoder loaders
    expect ordinary names (qkv.weight), whereas a live LoRA model exposes
    qkv.base_layer.weight. The visual loader raises; the decoder can silently
    skip these weights. Temporarily expose base modules to the native loader,
    preserving its HF mapping, packed QKV/GDN loading and TP shard handling.

    This is synchronous and only called during the weight-sync phase, with
    generation paused. No tensors are cloned, no adapters are merged or removed,
    and the EXACT wrappers/manager references are restored even on failure.
    The original iterator is consumed once, so FSDP can still stream tensors.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type not in ("qwen3_5", "qwen3_5_moe") or getattr(model, "lora_manager", None) is None:
        return model.load_weights(weights)

    from torch import nn
    from vllm.lora.layers import BaseLayerWithLoRA

    replaced = []
    visited = set()

    def expose_base_layers(parent):
        if id(parent) in visited:
            return
        visited.add(id(parent))
        for name, child in list(parent._modules.items()):
            if isinstance(child, BaseLayerWithLoRA):
                base = getattr(child, "base_layer", None)
                if not isinstance(base, nn.Module):
                    raise RuntimeError(f"Cannot reload base weights through {type(child).__name__}: no base_layer")
                replaced.append((parent, name, child))
                parent._modules[name] = base
            elif child is not None:
                expose_base_layers(child)

    try:
        # Walk the live tree, not just manager.modules: vLLM registers the
        # logits_processor wrapper under lm_head's name and can omit the actual
        # lm_head wrapper from that registry. Shared module aliases also count.
        expose_base_layers(model)
        if not replaced:
            return model.load_weights(weights)
        params = dict(model.named_parameters(remove_duplicate=False))
        loaded = model.load_weights(weights)
        if loaded is None:
            raise RuntimeError("Cannot verify Qwen3.5 base reload: native loader returned no loaded parameter names")
        loaded = set(loaded)
        loaded_ids = {id(params[name]) for name in loaded if name in params}
        # Count tied/shared parameters by identity, rather than requiring both
        # aliases in the source checkpoint. Buffers are not checkpoint params.
        missing = [name for name, param in params.items() if id(param) not in loaded_ids]
        if missing:
            raise RuntimeError(f"Qwen3.5 base weight reload incomplete: {missing[:12]}; refusing rollout")
    finally:
        for parent, name, wrapper in reversed(replaced):
            parent._modules[name] = wrapper

    if not getattr(model, "_verl_base_reload_reported", False):
        print(f"PASS Qwen3.5 LoRA base reload: {len(loaded_ids)} base parameters loaded; "
              f"{len(replaced)} LoRA wrappers restored", flush=True)
        model._verl_base_reload_reported = True
    return loaded


def rollout_lora_settings(model_config, max_rank):
    if getattr(model_config, "lora_rank", 0) <= 0:
        return {}
    settings = {"max_loras": 1, "max_lora_rank": max_rank}
    model_type = getattr(getattr(model_config, "hf_config", None), "model_type", None)
    if model_type in ("qwen3_5", "qwen3_5_moe"):
        # all-linear PEFT includes the vision tower and connector. Language-only
        # adapters remain valid with these wrappers enabled; unused slots are zero.
        settings["enable_tower_connector_lora"] = True
    return settings


def worker_lora_config(existing, settings, dtype, config_cls):
    # Preserve the engine config (including target_modules, sharding and MM
    # flags). Reconstructing it from only rank/count silently disables vision.
    config = copy.deepcopy(existing) if existing is not None else config_cls()
    for key, value in {**settings, "lora_dtype": dtype}.items():
        if not hasattr(config, key):
            raise RuntimeError(f"Installed vLLM LoRAConfig lacks {key}; cannot safely run Qwen3.5 visual LoRA")
        setattr(config, key, value)
    return config


def validate_adapter_coverage(manager, lora, expected_targets=None):
    """Check mapped, unpacked LoRA pairs BEFORE vLLM packs/registers the adapter.

    manager.modules contains only modules actually replaced with LoRA wrappers.
    packed_modules maps fused wrappers (QKV/GDN/etc.) to their HF component names.
    Counting input tensors alone would miss visual weights silently ignored by
    vLLM. Inspecting this mapping also catches unsupported GDN LoRA projections.
    """
    registered = getattr(manager, "modules", None)
    packed = getattr(manager, "packed_modules", None)
    layers = getattr(lora, "loras", None)
    if registered is None or packed is None or not layers:
        raise RuntimeError("Cannot validate live vLLM LoRA module coverage (missing module map or empty adapter)")
    accepted = set(registered)
    for name, components in packed.items():
        if name in registered:
            accepted.update(components)
    unsupported = sorted(set(layers) - accepted)
    if unsupported:
        raise RuntimeError(
            "Student LoRA modules would be ignored during rollout: " + ", ".join(unsupported[:12])
            + ". Require enable_tower_connector_lora=True and working wrappers for every trained module."
        )
    incomplete = [name for name, layer in layers.items()
                  if getattr(layer, "lora_a", None) is None or getattr(layer, "lora_b", None) is None]
    if incomplete:
        raise RuntimeError(f"Student LoRA contains incomplete A/B pairs: {incomplete[:12]}")
    if isinstance(expected_targets, (list, tuple, set)):
        # Also catch complete omission from the upload (e.g. old layered
        # collection skipped vision). Expand only registered packed wrappers.
        # PEFT resolves all-linear to a concrete suffix set during model setup.
        required = {name for name in accepted
                    if any(name == suffix or name.endswith("." + suffix) for suffix in expected_targets)}
        missing = sorted(required - set(layers))
        if missing:
            raise RuntimeError(f"Student synchronization is missing trained LoRA modules: {missing[:12]}")
    visual = sum(name.startswith("visual.") for name in layers)
    return {"adapter_modules": len(layers), "visual_modules": visual, "language_modules": len(layers) - visual}
