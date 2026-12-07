"""GDN core rematerialization on explicit tensors, safe for functional weights.

Each time block carries its recurrent state to the next without detaching it.
The native HF arithmetic is retained, including kernel chunk size and precision.
Custom backward recomputes only the current block and checkpoints its VJP when
building higher derivatives. No bound module/LoRA weights are read in replay.
"""
from functools import partial
import importlib

import torch
from torch.utils.checkpoint import checkpoint



class _GDNBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, g, beta, state, native_rule, chunk_size, normalize):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(query, key, value, g, beta, state)
        ctx.native_rule, ctx.chunk_size, ctx.normalize = native_rule, chunk_size, normalize
        ctx.device_type = query.device.type
        ctx.amp_enabled = torch.is_autocast_enabled(ctx.device_type)
        ctx.amp_dtype = torch.get_autocast_dtype(ctx.device_type)
        return native_rule(query, key, value, g, beta, initial_state=state, output_final_state=True,
                           chunk_size=chunk_size, use_qk_l2norm_in_kernel=normalize)

    @staticmethod
    def backward(ctx, grad_output, grad_state):
        saved = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()

        def block_vjp(*inputs):
            values, upstream = inputs[:6], inputs[6:]
            with torch.enable_grad(), torch.autocast(ctx.device_type, dtype=ctx.amp_dtype,
                                                     enabled=ctx.amp_enabled, cache_enabled=False):
                # Views make separate partial-derivative boundaries even when
                # input tensors alias/share ancestors. Only originally fixed
                # inputs need independent temporary leaves for the local VJP.
                local = tuple(v.view_as(v) if v.requires_grad else v.detach().requires_grad_() for v in values)
                out, last = ctx.native_rule(*local[:5], initial_state=local[5], output_final_state=True,
                    chunk_size=ctx.chunk_size, use_qk_l2norm_in_kernel=ctx.normalize)
                targets, vectors = [], []
                if upstream[0] is not None:
                    targets.append(out)
                    vectors.append(upstream[0])
                if upstream[1] is not None:
                    targets.append(last)
                    vectors.append(upstream[1])
                grads = torch.autograd.grad(targets, local, grad_outputs=vectors,
                                            create_graph=create_graph, allow_unused=True)
                return tuple(torch.zeros_like(v) if grad is None else grad for v, grad in zip(local, grads))

        args = (*saved, grad_output, grad_state)
        if create_graph:
            grads = checkpoint(block_vjp, *args, use_reentrant=False)
        else:
            grads = block_vjp(*args)
        return *grads, None, None, None


def recomputed_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None,
                                output_final_state=False, use_qk_l2norm_in_kernel=False,
                                *, native_rule, block_size=256, **kwargs):
    if chunk_size < 1 or block_size < 1 or block_size % chunk_size:
        raise ValueError("GDN block_size must be a positive multiple of kernel chunk_size")
    if kwargs.get("cu_seqlens") is not None or kwargs.get("cu_seq_lens_q") is not None:
        raise ValueError("MATE GDN recomputation does not support packed sequences")
    if (query.ndim != 4 or query.shape != key.shape or value.ndim != 4
            or value.shape[:3] != query.shape[:3] or beta.shape != query.shape[:3]
            or g.shape != query.shape[:3] or query.shape[1] < 1):
        raise ValueError("GDN requires Q/K/V [B,T,H,D] and gates [B,T,H]")
    shape = (query.shape[0], query.shape[2], query.shape[3], value.shape[3])
    state = initial_state
    if state is None:
        state = torch.zeros(shape, device=query.device, dtype=torch.float32)
    if state.shape != shape:
        raise ValueError(f"Incorrect recurrent state shape {state.shape}; expected {shape}")
    outputs = []
    for start in range(0, query.shape[1], block_size):
        block_inputs = tuple(x[:, start:start + block_size] for x in (query, key, value, g, beta))
        if torch.is_grad_enabled() and any(x.requires_grad for x in (*block_inputs, state)):
            out, state = _GDNBlock.apply(*block_inputs, state, native_rule, chunk_size, use_qk_l2norm_in_kernel)
        else:
            out, state = native_rule(*block_inputs, initial_state=state, output_final_state=True,
                chunk_size=chunk_size, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        outputs.append(out)
    return torch.cat(outputs, dim=1), state if output_final_state else None


def install_gdn_state_recompute(model, *, enabled=True, block_size=256):
    if block_size < 64 or block_size % 64:
        raise ValueError("Qwen GDN recompute block size must be a positive multiple of 64")
    count = 0
    for layer in model.modules():
        if layer.__class__.__name__ not in ("Qwen3_5GatedDeltaNet", "Qwen3_5MoeGatedDeltaNet"):
            continue
        implementation = importlib.import_module(type(layer).__module__)
        native = implementation.torch_chunk_gated_delta_rule
        layer.chunk_gated_delta_rule = (
            partial(recomputed_gated_delta_rule, native_rule=native, block_size=block_size) if enabled else native
        )
        layer._mate_gdn_recompute_enabled = bool(enabled)
        layer._mate_gdn_block_size = block_size
        count += int(enabled)
    return count
