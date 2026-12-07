"""TROVE cross-view teacher inputs and the shared outer objective."""
import torch


def evidence_slots(common, evidence, vision_end_id, max_prompt_len):
    """Insert one projected evidence embedding per crop token after the original image.

    Ordinary image placeholders still belong exclusively to the original image.
    Reserve separate continuous-prefix positions for evidence from the crop.
    """
    ids = common["input_ids"]
    attn = common["attention_mask"]
    starts = common["response_start_idx"]
    pos = common["position_ids"]
    b, n, _ = evidence.shape
    if ids.shape != attn.shape or ids.shape[0] != b or n == 0:
        raise ValueError("Invalid teacher/crop evidence batch")
    is_prompt = torch.arange(ids.size(1), device=ids.device)[None, :] < starts[:, None]
    cuts = (ids == vision_end_id) & attn.bool() & is_prompt
    if not (cuts.sum(-1) == 1).all():
        raise ValueError("TROVE expects one original image per prompt")
    cuts = cuts.long().argmax(-1) + 1
    if ((is_prompt & attn.bool()).sum(-1) + n > max_prompt_len).any():
        raise ValueError("Original prompt and crop evidence exceed the teacher prompt limit")
    new_ids, new_attn, new_pos, slots = [], [], [], []
    for i, offset in enumerate(cuts.tolist()):
        new_ids.append(torch.cat((ids[i, :offset], ids.new_zeros(n), ids[i, offset:])))
        new_attn.append(torch.cat((attn[i, :offset], attn.new_ones(n), attn[i, offset:])))
        indices = torch.arange(ids.size(1) + n, device=ids.device)
        slots.append((indices >= offset) & (indices < offset + n))
        row = pos[:, i] if pos.ndim == 3 else pos[i]
        middle = row[..., offset-1:offset] + torch.arange(1, n+1, device=pos.device)
        new_pos.append(torch.cat((row[..., :offset], middle, row[..., offset:] + n), dim=-1))
    return {**common, "input_ids": torch.stack(new_ids), "attention_mask": torch.stack(new_attn),
            "position_ids": torch.stack(new_pos, dim=1 if pos.ndim == 3 else 0),
            "response_start_idx": starts + n, "trove_slot_mask": torch.stack(slots),
            "trove_evidence": evidence}


def attach_evidence(embeddings, slot_mask, evidence):
    if slot_mask.shape != embeddings.shape[:2] or evidence.shape[0] != embeddings.shape[0]:
        raise ValueError("Evidence and teacher batch disagree")
    if evidence.size(-1) != embeddings.size(-1) or not (slot_mask.sum(1) == evidence.size(1)).all():
        raise ValueError("Evidence slots must exactly match projected crop features")
    return embeddings.masked_scatter(slot_mask.unsqueeze(-1), evidence.to(embeddings))


def global_outer_mean(values, valid):
    """Sample-weighted global mean before the nonlinear contrast (equations 7-8)."""
    total = (values * valid).sum()
    count = valid.sum().detach().clone()
    if torch.distributed.is_initialized():
        if total.requires_grad:
            from torch.distributed.nn.functional import all_reduce
            total = all_reduce(total)
        else:
            torch.distributed.all_reduce(total)
        torch.distributed.all_reduce(count)
    return total / count.clamp_min(1)
