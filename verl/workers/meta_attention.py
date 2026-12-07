"""Exact text attention with bounded workspace for differentiable meta updates.

Only the attention calculation is replaced. Qwen still performs its projections,
RoPE, gating, and SDPA mask construction; every query attends all permitted keys.
"""
import copy
import math

import torch
from torch.utils.checkpoint import checkpoint


def _probabilities(query, key, mask, scale, query_offset, is_causal):
    """Grouped heads avoid materializing repeated K/V for GQA."""
    batch, heads, queries, head_dim = query.shape
    kv_heads, keys = key.shape[1:3]
    grouped_query = query.reshape(batch, kv_heads, heads // kv_heads, queries, head_dim)
    scores = (grouped_query * scale) @ key.unsqueeze(2).transpose(-2, -1)
    if mask is not None:
        # Masks use SDPA broadcasting [B,H,L,S]. The GQA group dimension is
        # inserted for a shared-head mask or split from the query-head dimension.
        if mask.shape[1] == 1:
            grouped_mask = mask.unsqueeze(2)
        else:
            grouped_mask = mask.reshape(mask.shape[0], kv_heads, heads // kv_heads, *mask.shape[2:])
        scores = scores.masked_fill(~grouped_mask, -torch.inf) if mask.dtype == torch.bool else scores + grouped_mask
    if is_causal:
        # The chunk starts at query_offset in the full sequence. Starting a new
        # triangular mask at zero per chunk would incorrectly hide earlier keys.
        allowed = torch.arange(keys, device=query.device)[None, :] <= (
            query_offset + torch.arange(queries, device=query.device)[:, None]
        )
        scores = scores.masked_fill(~allowed, -torch.inf)
    # Boolean / -inf masks can hide an entire row (e.g. left-padding queries).
    # Avoid softmax(-inf, ..., -inf) and match SDPA's zero result and derivatives.
    # A finite additive value, including finfo.min, retains SDPA's literal bias
    # semantics: it is not silently interpreted as -inf.
    valid = ~torch.isneginf(scores).all(dim=-1, keepdim=True)
    scores = torch.where(valid, scores, 0.0)
    return scores.softmax(dim=-1) * valid


class _TextAttentionChunk(torch.autograd.Function):
    """Recompute scores in both forward and differentiable first backward."""

    @staticmethod
    def forward(ctx, query, key, value, mask, scale, query_offset, is_causal):
        ctx.save_for_backward(query, key, value, mask)
        ctx.scale, ctx.query_offset, ctx.is_causal = scale, query_offset, is_causal
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        with torch.autocast(query.device.type, enabled=False):
            q, k, v = (x.to(dtype) for x in (query, key, value))
            bias = mask.to(dtype) if mask is not None and mask.is_floating_point() else mask
            probs = _probabilities(q, k, bias, scale, query_offset, is_causal)
            output = probs @ v.unsqueeze(2)
            return output.reshape(query.shape[0], query.shape[1], query.shape[2], value.shape[-1]).to(query.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        query, key, value, mask = ctx.saved_tensors
        scale, query_offset, is_causal = ctx.scale, ctx.query_offset, ctx.is_causal

        def derivatives(q, k, v, grad, bias):
            dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            with torch.autocast(q.device.type, enabled=False):
                qf, kf, vf, gf = (x.to(dtype) for x in (q, k, v, grad))
                if bias is not None and bias.is_floating_point():
                    bias = bias.to(dtype)
                batch, heads, queries, head_dim = q.shape
                kv_heads = k.shape[1]
                groups = heads // kv_heads
                q_group = qf.reshape(batch, kv_heads, groups, queries, head_dim)
                grad_group = gf.reshape(batch, kv_heads, groups, queries, v.shape[-1])
                probs = _probabilities(qf, kf, bias, scale, query_offset, is_causal)
                grad_probs = grad_group @ vf.unsqueeze(2).transpose(-2, -1)
                grad_scores = probs * (grad_probs - (grad_probs * probs).sum(dim=-1, keepdim=True))
                dq = ((grad_scores @ kf.unsqueeze(2)) * scale).reshape_as(qf)
                dk = ((grad_scores.transpose(-2, -1) @ q_group) * scale).sum(dim=2)
                dv = (probs.transpose(-2, -1) @ grad_group).sum(dim=2)
                return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)

        # A forward checkpoint alone would save each chunk's C*S intermediates
        # during create_graph=True, accumulating O(L*S) memory. Checkpoint the
        # analytic derivatives too. Replay reads explicit tensors, never model
        # parameters that functional_call may already have restored.
        if torch.is_grad_enabled():
            grads = checkpoint(derivatives, query, key, value, grad_output, mask, use_reentrant=False)
        else:
            grads = derivatives(query, key, value, grad_output, mask)
        return *grads, None, None, None, None


def chunked_text_attention(query, key, value, attention_mask=None, *, is_causal=False,
                           scale=None, chunk_size=256):
    """Full SDPA attention, chunked only along queries, returning [B,H,L,Dv].

    Supports GQA, SDPA-broadcastable boolean or additive masks, and upper-left
    causal alignment (the same as torch SDPA). A padding-only mask can be shaped
    [B,1,1,S]. Boolean True means allowed. Masks are fixed data, not parameters.
    Existing masks are sliced as views; no dense causal mask is constructed here.
    """
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError("meta text attention chunk_size must be a positive integer")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("meta text attention expects Q/K/V shaped [B,H,N,D]")
    batch, heads, queries, dim = query.shape
    if (key.shape[0] != batch or value.shape[:3] != key.shape[:3] or key.shape[-1] != dim
            or heads < 1 or key.shape[1] < 1 or heads % key.shape[1]
            or queries < 1 or key.shape[2] < 1 or dim < 1):
        raise ValueError("meta text attention requires matching dimensions and an integer GQA head ratio")
    if any(x.dtype != query.dtype or x.device != query.device for x in (key, value)):
        raise ValueError("meta text Q/K/V must have matching dtypes and devices")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("meta text Q/K/V must have a supported floating dtype")
    scaling = dim ** -0.5 if scale is None else float(scale)
    if not math.isfinite(scaling):
        raise ValueError("meta text attention scale must be finite")
    mask = attention_mask
    if mask is not None:
        if mask.requires_grad:
            raise ValueError("meta text attention does not support gradients for attention masks")
        if mask.ndim > 4 or mask.ndim < 1 or (mask.dtype != torch.bool and not mask.is_floating_point()):
            raise ValueError("meta text attention masks must be boolean or floating and broadcastable to [B,H,L,S]")
        if mask.device != query.device:
            raise ValueError("meta text attention mask must be on the same device as Q/K/V")
        mask = mask.reshape((1,) * (4 - mask.ndim) + tuple(mask.shape))
        target = (batch, heads, queries, key.shape[2])
        if any(size not in (1, expected) for size, expected in zip(mask.shape, target, strict=True)):
            raise ValueError(f"attention mask shape {tuple(mask.shape)} cannot broadcast to {target}")
    outputs = []
    for start in range(0, queries, chunk_size):
        end = min(start + chunk_size, queries)
        chunk_mask = mask[..., start:end, :] if mask is not None and mask.shape[-2] != 1 else mask
        outputs.append(_TextAttentionChunk.apply(query[:, :, start:end], key, value, chunk_mask,
                                                scaling, start, bool(is_causal)))
    return torch.cat(outputs, dim=-2)


def _meta_text_attention_forward(module, query, key, value, attention_mask=None,
                                 dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """HF attention-interface adapter; preserve HF SDPA causal-mask semantics."""
    if dropout != 0.0:
        raise ValueError("MATE chunked text attention supports only dropout=0")
    if kwargs.get("output_attentions", False):
        raise ValueError("MATE chunked text attention does not materialize attention weights")
    causal = getattr(module, "is_causal", True) if is_causal is None else is_causal
    # HF supplies its complete mask if padding/cache requires one. Without a
    # mask, SDPA uses causal attention except in single-token decoding.
    causal = query.shape[-2] > 1 and attention_mask is None and causal
    result = chunked_text_attention(
        query, key, value, attention_mask, is_causal=causal, scale=scaling,
        chunk_size=module._mate_text_attention_chunk_size,
    )
    return result.transpose(1, 2).contiguous(), None


def install_meta_text_attention(model, chunk_size=256):
    """Patch only Qwen full-attention instances; keep model mask builder as SDPA."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError("meta text attention chunk_size must be a positive integer")
    layers = [layer for layer in model.modules()
              if layer.__class__.__name__ in ("Qwen3_5Attention", "Qwen3_5MoeAttention")]
    if not layers:
        return 0
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register("mate_chunked_text", _meta_text_attention_forward)
    for layer in layers:
        # Root/language_model.config stays 'sdpa': changing it would bypass or
        # break Transformers' causal mask factory. Qwen attention only reads
        # this private copy to choose its calculation interface.
        layer.config = copy.deepcopy(layer.config)
        layer.config._attn_implementation = "mate_chunked_text"
        layer._mate_text_attention_chunk_size = chunk_size
    return len(layers)
