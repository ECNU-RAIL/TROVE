"""Precision and recomputation boundaries for the unwrapped MATE student.

No FSDP/Ray imports: these operations can be checked using real tiny models on CPU.
Master/fast parameters stay in their optimizer dtype. Frozen weights are stored
in compute precision at initialization. Forward casts remain differentiable.
"""
from contextlib import nullcontext
import copy
import importlib
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint as torch_checkpoint



if __package__:
    from .meta_attention import install_meta_text_attention
    from .meta_gdn import install_gdn_state_recompute
    from .meta_recompute import install_meta_layer_recompute, install_meta_vision_layer_recompute
    from .meta_offload import meta_activation_offload, meta_activation_offload_active, resolve_offload_budget
else:
    # Offline CPU checks bypass verl's distributed package initialization.
    def _load_sibling(name):
        qualified = "_mate_" + name
        if qualified not in sys.modules:
            spec = importlib.util.spec_from_file_location(qualified, Path(__file__).with_name(name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[qualified] = module
            spec.loader.exec_module(module)
        return sys.modules[qualified]
    install_meta_text_attention = _load_sibling("meta_attention").install_meta_text_attention
    install_gdn_state_recompute = _load_sibling("meta_gdn").install_gdn_state_recompute
    install_meta_layer_recompute = _load_sibling("meta_recompute").install_meta_layer_recompute
    install_meta_vision_layer_recompute = _load_sibling("meta_recompute").install_meta_vision_layer_recompute
    _offload = _load_sibling("meta_offload")
    meta_activation_offload = _offload.meta_activation_offload
    meta_activation_offload_active = _offload.meta_activation_offload_active
    resolve_offload_budget = _offload.resolve_offload_budget


@torch.no_grad()
def prepare_meta_storage(model: nn.Module, *, device, frozen_dtype=torch.bfloat16):
    """Set storage policy BEFORE building any forward or optimizer graph.

    Used on the fresh unwrapped replica, never on FSDP flat parameters or fast
    tensors. Preserve Parameter identity (and tied aliases). LoRA masters stay
    FP32; frozen weights use the same dtype as functional_meta_call's compute
    views, avoiding an additional full FP32 base and repeated BF16 casts.
    """
    tensors = list(model.parameters()) + list(model.buffers())
    if any(tensor.is_meta for tensor in tensors):
        raise RuntimeError("Cannot prepare unmaterialized meta-student tensors")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Prepare meta storage before accumulating gradients")
    for parameter in model.parameters():
        dtype = torch.float32 if parameter.requires_grad else frozen_dtype
        # Initialization-only storage change; no live autograd graph exists.
        parameter.data = parameter.detach().to(device=device, dtype=dtype)
    # Keep floating buffers at their original precision (e.g. rotary inv_freq).
    # functional_meta_call applies the existing compute-view cast on forward.
    for module in model.modules():
        for name, buffer in module._buffers.items():
            if buffer is not None:
                module._buffers[name] = buffer.to(device=device)
    return {
        "frozen_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters() if not p.requires_grad),
        "trainable_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad),
    }


class _MetaAttentionChunk(torch.autograd.Function):
    """Exact, noncausal attention with a recomputable differentiable backward.

    Checkpointing the forward alone is insufficient: create_graph=True would
    retain every chunk's score matrix in the backward graph. Checkpoint the
    analytic backward as well, keeping only Q/K/V and the upstream gradient.
    No module weights are read during replay, so this is safe outside the
    functional_call parameter-substitution context.
    """

    @staticmethod
    def forward(ctx, query, key, value, scale):
        ctx.save_for_backward(query, key, value)
        ctx.scale = scale
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        with torch.autocast(query.device.type, enabled=False):
            q, k, v = (x.to(dtype) for x in (query, key, value))
            probs = ((q * scale) @ k.transpose(-2, -1)).softmax(dim=-1)
            return (probs @ v).to(query.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        query, key, value = ctx.saved_tensors
        scale = ctx.scale

        def derivatives(q, k, v, grad):
            dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            with torch.autocast(q.device.type, enabled=False):
                qf, kf, vf, gf = (x.to(dtype) for x in (q, k, v, grad))
                probs = ((qf * scale) @ kf.transpose(-2, -1)).softmax(dim=-1)
                grad_probs = gf @ vf.transpose(-2, -1)
                grad_scores = probs * (grad_probs - (grad_probs * probs).sum(dim=-1, keepdim=True))
                dq = (grad_scores @ kf) * scale
                dk = (grad_scores.transpose(-2, -1) @ qf) * scale
                dv = probs.transpose(-2, -1) @ gf
                return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)

        if torch.is_grad_enabled():
            grads = torch_checkpoint(derivatives, query, key, value, grad_output,
                                     use_reentrant=False)
        else:
            grads = derivatives(query, key, value, grad_output)
        return *grads, None


def chunked_meta_attention(query, key, value, *, scale=None, chunk_size=256):
    """Attend each query to ALL keys; bound score workspace by chunk_size * N.

    Specialized to Qwen vision: same number of Q/K/V heads, no mask or dropout.
    Qwen itself splits images using cu_seqlens before calling this function.
    """
    if chunk_size < 1:
        raise ValueError("meta attention chunk_size must be positive")
    if (query.ndim != 4 or key.ndim != 4 or value.ndim != 4
            or query.shape[:2] != key.shape[:2] or key.shape[:3] != value.shape[:3]
            or query.shape[-1] != key.shape[-1]):
        raise ValueError("meta vision attention expects matching [B,H,N,D] Q/K/V")
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError("meta vision Q/K/V must have matching dtypes")
    scaling = query.shape[-1] ** -0.5 if scale is None else float(scale)
    return torch.cat([
        _MetaAttentionChunk.apply(q, key, value, scaling)
        for q in query.split(chunk_size, dim=-2)
    ], dim=-2)


def _meta_vision_attention_forward(module, query, key, value, attention_mask=None,
                                   dropout=0.0, scaling=None, is_causal=False, **kwargs):
    if attention_mask is not None or dropout != 0.0 or is_causal:
        raise ValueError("MATE chunked vision attention supports only unmasked noncausal attention without dropout")
    output = chunked_meta_attention(query, key, value, scale=scaling,
                                    chunk_size=module._mate_attention_chunk_size)
    return output.transpose(1, 2).contiguous(), None


def _prepare_meta_vision_attention(model, chunk_size):
    layers = [layer for layer in model.modules()
              if layer.__class__.__name__ in ("Qwen3_5VisionAttention", "Qwen3_5MoeVisionAttention")]
    if not layers:
        return 0
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register("mate_chunked_vision", _meta_vision_attention_forward)
    for layer in layers:
        # Attention configs can be shared with the original actor/teacher or
        # text tower. This replica's vision attention is the only consumer.
        layer.config = copy.deepcopy(layer.config)
        layer.config._attn_implementation = "mate_chunked_vision"
        layer._mate_attention_chunk_size = chunk_size
    return len(layers)


def _move_nested(value, device):
    """Move tensor leaves in multimodal kwargs without changing their dtype."""
    if torch.is_tensor(value):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move_nested(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_nested(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_nested(item, device) for item in value)
    return value


def prepare_meta_student(model: nn.Module, *, vision_chunk_size=256, text_chunk_size=256,
                         gdn_recompute=True, gdn_block_size=256, layer_recompute=True) -> dict[str, int]:
    """Use native Qwen operators and replay layers with explicit functional weights.

    Disable HF's bound-module checkpoint: it can replay after parameter
    substitution ends. Our layer boundary instead captures the effective
    weights as Tensor inputs and replays both forward and higher-order VJP.
    Each layer's temporary workspace is recomputed instead of retained for
    all layers by the CPU offload context.
    """
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    count = 0
    for layer in model.modules():
        if layer.__class__.__name__ not in ("Qwen3_5GatedDeltaNet", "Qwen3_5MoeGatedDeltaNet"):
            continue
        implementation = importlib.import_module(type(layer).__module__)
        required = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "torch_causal_conv1d_update")
        if not all(hasattr(implementation, name) for name in required):
            raise RuntimeError(f"Qwen meta update requires native high-order operators in {implementation.__name__}")
        layer.causal_conv1d_fn = None
        layer.causal_conv1d_update = implementation.torch_causal_conv1d_update
        layer.chunk_gated_delta_rule = implementation.torch_chunk_gated_delta_rule
        layer.recurrent_gated_delta_rule = implementation.torch_recurrent_gated_delta_rule
        # FLA's fused gated RMSNorm has a different backward implementation.
        # Replace only its forward; preserve the exact Parameter and state keys.
        norm_cls = getattr(implementation, "Qwen3_5RMSNormGated", None)
        if norm_cls is None:
            norm_cls = getattr(implementation, "Qwen3_5MoeRMSNormGated", None)
        if norm_cls is None:
            raise RuntimeError("Qwen meta update cannot locate native gated RMSNorm")
        if not hasattr(layer.norm, "variance_epsilon"):
            layer.norm.variance_epsilon = layer.layer_norm_epsilon
        layer.norm.forward = norm_cls.forward.__get__(layer.norm, type(layer.norm))
        count += 1
    gdn_recompute_count = install_gdn_state_recompute(model, enabled=gdn_recompute, block_size=gdn_block_size)
    vision_count = _prepare_meta_vision_attention(model, vision_chunk_size)
    text_count = install_meta_text_attention(model, chunk_size=text_chunk_size)
    layer_count = install_meta_layer_recompute(model, enabled=layer_recompute)
    vision_layer_count = install_meta_vision_layer_recompute(model, enabled=layer_recompute)
    return {"native_gdn_layers": count, "chunked_vision_layers": vision_count,
            "vision_chunk_size": vision_chunk_size, "chunked_text_layers": text_count,
            "text_chunk_size": text_chunk_size, "gdn_recompute_layers": gdn_recompute_count,
            "gdn_recompute": bool(gdn_recompute), "gdn_block_size": gdn_block_size,
            "recomputed_decoder_layers": layer_count, "recomputed_vision_layers": vision_layer_count}


def functional_meta_call(model, fast_params, args, kwargs, *, compute_dtype, checkpoint=False):
    """Run base or adapted weights through an identical, differentiable dtype path."""
    base = dict(model.named_parameters())
    supplied = {} if fast_params is None else fast_params
    unknown = set(supplied) - set(base)
    if unknown:
        raise ValueError(f"Unknown meta parameter keys: {sorted(unknown)[:3]}")
    names = tuple(base)
    values = tuple(supplied.get(name, base[name]) for name in names)
    if not values:
        raise ValueError("Meta student has no parameters")
    if any(value.is_meta for value in values):
        raise RuntimeError("Meta student still has unmaterialized parameters")
    device_type = values[0].device.type

    def call_with_weights(*weights):
        # Cast weight AND bias, including frozen parameters. Qwen's visual
        # patch embed casts pixels to weight.dtype; matching bias here removes
        # the FP32-input/BF16-bias failure without changing master precision.
        target_device = weights[0].device
        params = {name: value.to(device=target_device, dtype=compute_dtype)
                  if value.is_floating_point() else value.to(device=target_device)
                  for name, value in zip(names, weights)}
        buffers = {name: value.to(device=target_device, dtype=compute_dtype)
                   if value.is_floating_point() else value.to(device=target_device)
                   for name, value in model.named_buffers()}
        moved_args = _move_nested(args, target_device)
        moved_kwargs = _move_nested(kwargs, target_device)
        # Fail at the boundary with the offending field instead of allowing a
        # deep Conv3d error to hide that an input stayed on CPU.
        for name, item in list(model.named_parameters()) + list(model.named_buffers()):
            if item.device != target_device:
                raise RuntimeError(f"Meta model tensor {name} is on {item.device}, expected {target_device}")
        def check_inputs(value, path="input"):
            if torch.is_tensor(value) and value.device != target_device:
                raise RuntimeError(f"Meta input {path} is on {value.device}, expected {target_device}")
            if isinstance(value, dict):
                for key, child in value.items(): check_inputs(child, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                for index, child in enumerate(value): check_inputs(child, f"{path}[{index}]")
        check_inputs(moved_args, "args")
        check_inputs(moved_kwargs, "kwargs")
        from torch.nn.attention import SDPBackend, sdpa_kernel
        amp = torch.autocast(device_type, dtype=compute_dtype, enabled=compute_dtype in (torch.float16, torch.bfloat16),
                             cache_enabled=False) if device_type in ("cpu", "cuda", "xpu", "npu") else nullcontext()
        with amp, sdpa_kernel(SDPBackend.MATH):
            return functional_call(model, (params, buffers), args=moved_args, kwargs=moved_kwargs, strict=True)

    # A checkpoint around the WHOLE model reconstructs all its saved tensors
    # at the first unpack under PyTorch's private recomputation hook. That hook
    # holds device tensors and hides them from outer saved-tensor CPU offload.
    # With offload active, record the direct functional forward instead; the
    # explicit-weight decoder/GDN/attention replay boundaries remain bounded.
    if checkpoint and torch.is_grad_enabled() and not meta_activation_offload_active():
        return torch_checkpoint(call_with_weights, *values, use_reentrant=False)
    return call_with_weights(*values)
