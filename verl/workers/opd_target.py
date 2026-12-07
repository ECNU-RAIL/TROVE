"""Label-calibrated first-answer target for full-vocabulary reverse-KL OPD.

Only the Student-derived mixing coefficient is detached. Teacher log-probs
retain their input/Router graph during the differentiable virtual update.
"""

import math

import torch


def calibrate_answer_log_probs(student_log_probs, teacher_log_probs, gold_ids):
    """Return normalized log(S), log(q), log(a) for a single answer slot.

    Inputs are [B,V] log-probabilities and [B] integer GT ids.
    a = (1 - stopgrad(S[gold])) / 2; q = a*T + (1-a)*one_hot(gold).
    All computations are FP32 (FP64 preserved for numerical verification).

    Compute 1-S[gold] as the summed OTHER probability mass in log space.
    exp(log_S_gold) can round to 1 in floating point even when other tokens
    have positive mass. Subtracting it from 1 would produce log(a)=-inf.
    No clipping/epsilon hyperparameter or detached Teacher target is used.
    """
    if student_log_probs.ndim != 2 or teacher_log_probs.shape != student_log_probs.shape:
        raise ValueError("Answer calibration expects matching [B,V] Student and Teacher log-probs")
    batch, vocab = student_log_probs.shape
    if vocab < 2 or gold_ids.shape != (batch,):
        raise ValueError("Answer calibration requires V>=2 and per-sample ground_truth_token_ids")
    if not student_log_probs.is_floating_point() or not teacher_log_probs.is_floating_point():
        raise ValueError("Answer calibration log-probs must be floating point")
    if student_log_probs.device != teacher_log_probs.device:
        raise ValueError("Answer calibration distributions must be on the same device")
    if gold_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("ground_truth_token_ids must be integer token ids")
    ids = gold_ids.to(device=student_log_probs.device, dtype=torch.long)
    if ((ids < 0) | (ids >= vocab)).any():
        raise ValueError("ground_truth_token_ids must be inside the full vocabulary")
    if not torch.isfinite(student_log_probs).all() or not torch.isfinite(teacher_log_probs).all():
        raise ValueError("Answer calibration needs finite, unconstrained full-vocabulary log-probs")
    dtype = (torch.float64 if torch.float64 in (student_log_probs.dtype, teacher_log_probs.dtype)
             else torch.float32)
    # Normalize only the first slot, preserving gradients. BF16 log_softmax
    # roundoff can otherwise make the represented probabilities sum above 1.
    log_s = student_log_probs.to(dtype).log_softmax(-1)
    log_t = teacher_log_probs.to(dtype).log_softmax(-1)
    with torch.no_grad():
        other = log_s.detach().scatter(1, ids[:, None], -torch.inf)
        log_a = other.logsumexp(-1) - math.log(2.)
        log_label_share = torch.log1p(-log_a.exp())
    log_q = log_t + log_a[:, None]
    # The label share is >= 1/2 and a*T_gold <= 1/2, so this exponent is <= 0.
    # Unlike logaddexp's exp-ratio double backward on some Torch versions,
    # it stays finite even when the teacher share is extremely small.
    ratio_log = log_q.gather(1, ids[:, None]).squeeze(1) - log_label_share
    gold_log_q = log_label_share + torch.log1p(ratio_log.exp())
    log_q = log_q.scatter(1, ids[:, None], gold_log_q[:, None])
    return log_s, log_q, log_a
