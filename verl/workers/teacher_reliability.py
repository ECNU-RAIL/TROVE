"""Detached GT-prefix support weights for full-vocabulary on-policy distillation.

Teacher parameters stay frozen. Only the reliability probe is detached: the
normal Teacher distribution used in OPD must retain its Router dependency.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_teacher_reliability(
    logits: torch.Tensor,
    gold_ids: torch.Tensor,
    answer_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample ``(c, 2*c**2)`` from aligned GT-prefix scores.

    ``logits`` (or normalized log-probabilities) has shape [B, T, V].
    ``gold_ids`` and the binary ``answer_mask`` have shape [B, T]. Scores at
    position t must predict gold_ids[t]; callers perform causal shifting.
    Masked labels may contain -100 or other padding IDs. Every sample must
    contain at least one valid GT answer token; empty GT is an explicit error.

    Per token, c = p(gold)/(p(gold)+max_wrong p). Softmax normalization cancels,
    so log(c) = logsigmoid(gold_logit - strongest_wrong_logit). The sample c
    is the geometric mean over valid answer tokens. Only gathered/top-two
    scores are promoted to FP32; no full-vocabulary FP32 copy, in-place
    mutation or CPU transfer is needed. Returned [B] tensors are detached
    FP32 on the input device.
    """
    if logits.ndim != 3 or gold_ids.shape != logits.shape[:2] or answer_mask.shape != logits.shape[:2]:
        raise ValueError("logits, gold_ids and answer_mask must have shapes [B,T,V], [B,T], [B,T]")
    if logits.shape[-1] < 2:
        raise ValueError("Teacher vocabulary must contain at least two tokens")
    if not logits.is_floating_point():
        raise ValueError("Teacher scores must use a floating-point dtype")
    if gold_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("gold_ids must contain integer token IDs")
    if gold_ids.device != logits.device or answer_mask.device != logits.device:
        raise ValueError("Teacher scores, GT IDs and mask must be on the same device")
    if not ((answer_mask == 0) | (answer_mask == 1)).all():
        raise ValueError("answer_mask must be binary")

    valid = answer_mask.bool()
    counts = valid.sum(dim=-1)
    if (counts == 0).any():
        raise ValueError("Each sample must contain at least one valid GT token")
    if (((gold_ids < 0) | (gold_ids >= logits.shape[-1])) & valid).any():
        raise ValueError("Every valid GT token ID must be inside the Teacher vocabulary")

    safe_ids = gold_ids.masked_fill(~valid, 0).long()
    gold = logits.gather(-1, safe_ids.unsqueeze(-1)).squeeze(-1).float()
    top_values, top_ids = logits.topk(2, dim=-1)
    wrong = torch.where(top_ids[..., 0] == safe_ids, top_values[..., 1], top_values[..., 0]).float()
    undefined = torch.isnan(gold) | torch.isnan(wrong) | torch.isposinf(gold) | torch.isposinf(wrong)
    undefined |= torch.isneginf(gold) & torch.isneginf(wrong)
    if (undefined & valid).any():
        raise ValueError("Valid GT positions must have defined Teacher gold and alternative scores")

    # Mask before subtracting so NaN/inf padding cannot affect the reduction.
    gold = gold.masked_fill(~valid, 0.0)
    wrong = wrong.masked_fill(~valid, 0.0)
    token_log_support = F.logsigmoid(gold - wrong).masked_fill(~valid, 0.0)
    sample_log_support = token_log_support.sum(dim=-1) / counts.float()
    reliability = sample_log_support.exp()
    return reliability, 2.0 * reliability.square()


def weight_token_opd_losses(token_losses: torch.Tensor, sample_weights: torch.Tensor) -> torch.Tensor:
    """Weight [B,T] OPD losses without detaching their Student/Router graph.

    Only weights are detached. Apply the original valid-token mask and
    denominator after this operation; normalizing by weighted counts would
    cancel the desired attenuation/amplification of supervision.
    """
    if token_losses.ndim != 2 or sample_weights.shape != token_losses.shape[:1]:
        raise ValueError("OPD losses and weights must have shapes [B,T] and [B]")
    if not torch.isfinite(sample_weights).all() or ((sample_weights < 0) | (sample_weights > 2)).any():
        raise ValueError("Reliability weights must be finite and in [0,2]")
    weights = sample_weights.detach().to(device=token_losses.device, dtype=torch.float32)
    return token_losses * weights.unsqueeze(-1)
