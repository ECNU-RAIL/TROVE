"""Decoder-layer replay for exact higher-order MATE gradients.

Whole-model checkpoint replay hides all layers' tensors from CPU offload and
can exhaust GPU memory. This boundary replays one decoder layer at a time,
including an explicit double-backward VJP. Replay takes explicit functional weights;
it never reads stale base weights after the outer functional_call has exited.
"""

from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn
from torch.func import functional_call
from torch.utils._pytree import tree_flatten, tree_unflatten


class _OriginalForward(nn.Module):
    """Use functional_call's public parameter substitution without recursion."""

    def __init__(self, layer, forward):
        super().__init__()
        self.layer = layer
        self.original_forward = forward

    def forward(self, *args, **kwargs):
        return self.original_forward(*args, **kwargs)


class _Replay:
    def __init__(self, layer, original_forward, args, kwargs):
        self.proxy = _OriginalForward(layer, original_forward)
        leaves, self.spec = tree_flatten((args, kwargs))
        self.positions = tuple(i for i, value in enumerate(leaves) if torch.is_tensor(value))
        # Do not capture activation tensors in the callable: saved_tensors must
        # be their only owner so outer offload can release the CUDA payloads.
        self.template = [None if torch.is_tensor(value) else value for value in leaves]
        self.names, weights = zip(*layer.named_parameters(), strict=True)
        self.buffers = {"layer." + name: value for name, value in layer.named_buffers()}
        self.inputs = tuple(leaves[i] for i in self.positions) + tuple(weights)

    def release_inputs(self):
        self.inputs = None

    def __call__(self, *values):
        flat = self.template.copy()
        for position, value in zip(self.positions, values[:len(self.positions)], strict=True):
            flat[position] = value
        args, kwargs = tree_unflatten(flat, self.spec)
        params = {"layer." + name: value
                  for name, value in zip(self.names, values[len(self.positions):], strict=True)}
        output = functional_call(self.proxy, (params, self.buffers), args, kwargs, strict=True)
        if not torch.is_tensor(output):
            raise ValueError("MATE decoder layer replay requires a single Tensor output")
        return output


@contextmanager
def _replay_rng(ctx):
    devices = [ctx.device.index] if ctx.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(ctx.cpu_rng)
        if devices:
            torch.cuda.set_rng_state(ctx.device_rng, ctx.device)
        yield


def _copy_replay_state(target, source):
    for name in ("replay", "device", "cpu_rng", "device_rng", "amp_enabled", "amp_dtype"):
        setattr(target, name, getattr(source, name))


def _local_vjp(ctx, values, upstream, needed, *, create_graph):
    """Partial derivatives on independent leaves, never outer-module ancestors."""
    with torch.enable_grad(), _replay_rng(ctx), torch.autocast(
        ctx.device.type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled, cache_enabled=False,
    ):
        local = tuple(v.detach().requires_grad_(i in needed) for i, v in enumerate(values))
        output = ctx.replay(*local)
        gradients = torch.autograd.grad(output, tuple(local[i] for i in needed), upstream,
                                        create_graph=create_graph, allow_unused=True)
    return local, gradients


class _LayerVJP(torch.autograd.Function):
    """Replay a VJP as an explicit second-order node, not a parent checkpoint.

    A PyTorch checkpoint around a function that itself calls autograd.grad
    causes child GDN checkpoints to replay the whole layer per GraphTask.
    Their private recomputation hooks hide those tensors from CPU offload.
    This forward computes the first derivative WITHOUT a derivative graph;
    backward builds and consumes the one-layer double derivative on demand.
    """

    @staticmethod
    def forward(ctx, replay_state, needed, *inputs):
        ctx.set_materialize_grads(False)
        _copy_replay_state(ctx, replay_state)
        ctx.needed = needed
        ctx.save_for_backward(*inputs)
        _, gradients = _local_vjp(ctx, inputs[:-1], inputs[-1], needed, create_graph=False)
        return gradients

    @staticmethod
    def backward(ctx, *vectors):
        inputs = ctx.saved_tensors
        needed = tuple(i for i, need in enumerate(ctx.needs_input_grad[2:]) if need)
        if not needed:
            return (None,) * len(ctx.needs_input_grad)
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad(), _replay_rng(ctx), torch.autocast(
            ctx.device.type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled, cache_enabled=False,
        ):
            # The upstream first-order vector is a separate input as well:
            # mixed derivatives through it are the Teacher -> Router signal.
            local = tuple(value.detach().requires_grad_(i in needed) for i, value in enumerate(inputs))
            output = ctx.replay(*local[:-1])
            first = torch.autograd.grad(output, tuple(local[i] for i in ctx.needed), local[-1],
                                        create_graph=True, allow_unused=True)
            terms, directions = [], []
            for gradient, vector in zip(first, vectors, strict=True):
                if gradient is not None and gradient.requires_grad and vector is not None:
                    terms.append(gradient)
                    directions.append(vector)
            second = (
                torch.autograd.grad(terms, tuple(local[i] for i in needed), directions,
                                    create_graph=create_graph, allow_unused=True)
                if terms else (None,) * len(needed)
            )
        result = [None] * len(inputs)
        for index, gradient in zip(needed, second, strict=True):
            result[index] = gradient
        return None, None, *result


class _DecoderLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, replay, *values):
        ctx.set_materialize_grads(False)
        ctx.replay = replay
        ctx.save_for_backward(*values)
        ctx.device = values[0].device
        ctx.cpu_rng = torch.get_rng_state()
        ctx.device_rng = torch.cuda.get_rng_state(ctx.device) if ctx.device.type == "cuda" else None
        ctx.amp_enabled = torch.is_autocast_enabled(ctx.device.type)
        ctx.amp_dtype = torch.get_autocast_dtype(ctx.device.type)
        return replay(*values)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return (None,) * len(ctx.needs_input_grad)
        saved = ctx.saved_tensors
        needed = tuple(i for i, need in enumerate(ctx.needs_input_grad[1:]) if need)
        create_graph = torch.is_grad_enabled()

        if create_graph:
            gradients = _LayerVJP.apply(ctx, needed, *saved, grad_output)
        else:
            _, gradients = _local_vjp(ctx, saved, grad_output, needed, create_graph=False)
        result = [None] * len(saved)
        for index, gradient in zip(needed, gradients, strict=True):
            result[index] = gradient
        return None, *result


def _recomputed_forward(layer, *args, **kwargs):
    if kwargs.get("past_key_values") is not None or kwargs.get("cache_params") is not None:
        raise ValueError("MATE layer recomputation does not support a mutable KV cache")
    original = layer._mate_original_forward
    if not torch.is_grad_enabled():
        return original(*args, **kwargs)
    replay = _Replay(layer, original, args, kwargs)
    values = replay.inputs
    # The autograd context owns saved inputs through pack hooks, not this
    # callable; retaining them here would bypass CPU offload.
    replay.release_inputs()
    if not any(value.requires_grad for value in values):
        return original(*args, **kwargs)
    return _DecoderLayer.apply(replay, *values)


def install_meta_layer_recompute(model, *, enabled=True):
    """Patch only unwrapped Qwen decoder instances; keep state keys unchanged."""
    return _install_named_layer_recompute(
        model, ("Qwen3_5DecoderLayer", "Qwen3_5MoeDecoderLayer"), enabled=enabled,
    )


def install_meta_vision_layer_recompute(model, *, enabled=True):
    """Replay vision blocks with the effective functional weights, like decoders.

    Replaying their first VJP without retaining its graph avoids preserving
    all layers' visual MLP and repeated attention-chunk inputs until outer CE.
    Ordinary bound-module checkpointing could read stale base parameters after
    the fast-weight functional_call ends; this boundary saves explicit weights.
    """
    return _install_named_layer_recompute(
        model, ("Qwen3_5VisionBlock", "Qwen3_5MoeVisionBlock"), enabled=enabled,
    )


def _install_named_layer_recompute(model, class_names, *, enabled):
    count = 0
    for layer in model.modules():
        if layer.__class__.__name__ not in class_names:
            continue
        if not hasattr(layer, "_mate_original_forward"):
            layer._mate_original_forward = layer.forward
        layer.forward = MethodType(_recomputed_forward, layer) if enabled else layer._mate_original_forward
        count += int(enabled)
    return count
