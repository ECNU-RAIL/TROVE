"""Ground-truth inputs and question-level splitting for after-only MATE CE.

This module deliberately has no Ray/verl imports so the data contract is testable
without a distributed training runtime. Validation here checks representation and
consistency, not whether a human-provided answer is factually correct.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence

import torch


def validated_answer(reward_model=None, extra_info=None) -> str:
    """Read the existing training label, rejecting missing or contradictory labels."""
    values = []
    for record, key in ((reward_model, "ground_truth"), (extra_info, "answer")):
        value = record.get(key) if isinstance(record, Mapping) else None
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ValueError(f"MATE ground truth must be a single text/number answer, got {type(value).__name__}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("MATE ground truth must not be NaN/Inf")
        value = str(value).strip()
        if value.lower() in {"none", "null", "nan", "n/a", "[missing]"}:
            raise ValueError(f"MATE ground truth is a missing-answer placeholder: {value!r}")
        if any(marker in value for marker in ("<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|video_pad|>")):
            raise ValueError("MATE ground truth contains chat/visual control tokens")
        values.append(value)
    if not values:
        raise ValueError("MATE after-CE requires non-empty reward_model.ground_truth or extra_info.answer")
    if len(set(values)) != 1:
        raise ValueError("MATE reward_model.ground_truth and extra_info.answer disagree")
    return values[0]


def question_identity(raw_prompt, data_source="") -> str:
    """Stable identity for repeated questions, independent of the generated answer.

    Training records use image paths. PIL/array inputs are supported by hashing
    their content; object reprs must not make duplicate identities process-dependent.
    """
    def canonical(value):
        if getattr(getattr(value, "dtype", None), "kind", None) == "O":
            return canonical(value.tolist())
        if isinstance(value, Mapping):
            return {str(k): canonical(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
        if isinstance(value, (list, tuple)):
            return [canonical(v) for v in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, bytes):
            return {"bytes_sha256": hashlib.sha256(value).hexdigest()}
        if hasattr(value, "tobytes"):
            return {"type": type(value).__name__, "shape": str(getattr(value, "shape", getattr(value, "size", None))),
                    "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
        raise TypeError(f"Cannot construct stable MATE question identity from {type(value).__name__}")

    encoded = json.dumps(canonical([data_source, raw_prompt]), ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def trove_dispatch_order(question_ids: Sequence[str], dp_size: int) -> list[int]:
    """Keep duplicate image/question pairs on one side of the global 8+8 split."""
    size = len(question_ids)
    if dp_size < 1 or not size or size % (2 * dp_size):
        raise ValueError("TROVE requires equal non-empty inner and outer shards on each rank")
    if len(set(question_ids)) == size:
        return list(range(size))
    groups = {}
    for index, key in enumerate(question_ids):
        groups.setdefault(key, []).append(index)
    half = size // 2
    selections = {0: ()}
    for key, indices in groups.items():
        for subtotal, selected in list(selections.items()):
            total = subtotal + len(indices)
            if total <= half and total not in selections:
                selections[total] = (*selected, key)
        if half in selections:
            break
    if half not in selections:
        raise ValueError("Cannot form equally sized, disjoint question batches; check duplicate training records")
    inner_groups = set(selections[half])
    inner = [i for i, key in enumerate(question_ids) if key in inner_groups]
    outer = [i for i, key in enumerate(question_ids) if key not in inner_groups]
    width = half // dp_size
    order = []
    for start in range(0, half, width):
        order.extend(inner[start:start + width])
        order.extend(outer[start:start + width])
    return order


def question_outer_mask(question_ids: Sequence[str], outer_fraction: float, seed: int) -> torch.Tensor:
    """Split original question IDs globally, before rollout replication/DP dispatch."""
    if not 0 < outer_fraction < 1:
        raise ValueError("MATE outer_fraction must be between zero and one")
    unique_ids = sorted(set(question_ids))
    if len(unique_ids) < 2:
        raise ValueError("MATE requires at least two different original questions for disjoint inner/outer sets")
    order = sorted(unique_ids, key=lambda uid: hashlib.sha256(f"{seed}:{uid}".encode()).digest())
    outer_count = min(len(order) - 1, max(1, int(len(order) * outer_fraction)))
    outer_ids = set(order[:outer_count])
    return torch.tensor([uid in outer_ids for uid in question_ids], dtype=torch.bool)


def unique_outer_weights(question_ids: Sequence[str], outer_mask: torch.Tensor) -> torch.Tensor:
    """Select one CE observation per original outer question before DP balancing."""
    if len(question_ids) != len(outer_mask):
        raise ValueError("MATE question IDs and role mask have different lengths")
    seen = set()
    weights = torch.zeros(len(question_ids), dtype=torch.float32)
    for index, (uid, is_outer) in enumerate(zip(question_ids, outer_mask.tolist(), strict=True)):
        if is_outer and uid not in seen:
            weights[index] = 1.0
            seen.add(uid)
    return weights


def extend_prompt_positions(prompt_positions: torch.Tensor, prompt_mask: torch.Tensor, count: int) -> torch.Tensor:
    """Append text positions, including Qwen's [text, temporal, height, width] layout."""
    if prompt_positions.shape[-1] != prompt_mask.shape[-1] or not bool(prompt_mask.any()):
        raise ValueError("Invalid or empty MATE prompt positions")
    valid = prompt_mask.bool()
    offsets = torch.arange(count, device=prompt_positions.device, dtype=prompt_positions.dtype)
    if prompt_positions.ndim == 1:
        appended = offsets + prompt_positions[valid].max() + 1
    elif prompt_positions.ndim == 2 and prompt_positions.shape[0] in (3, 4):
        if prompt_positions.shape[0] == 4:
            text_start = prompt_positions[0, valid].max() + 1
            vision_start = prompt_positions[1:, valid].max() + 1
            starts = torch.stack([text_start, vision_start, vision_start, vision_start])
        else:
            starts = prompt_positions[:, valid].max().expand(3) + 1
        appended = starts[:, None] + offsets[None, :]
    else:
        raise ValueError(f"Unsupported MATE prompt position shape: {tuple(prompt_positions.shape)}")
    return torch.cat((prompt_positions, appended), dim=-1)


def build_ground_truth_tensors(
    *, input_ids: torch.Tensor, attention_mask: torch.Tensor, position_ids: torch.Tensor,
    rollout_response_length: int, answers: Sequence[str], tokenizer, max_answer_tokens: int,
) -> dict[str, torch.Tensor]:
    """Reuse the exact question/image prefix and append only the existing correct answer.

    The returned response mask covers answer tokens plus EOS, never question/image
    tokens. Long targets fail rather than silently training on a partial answer.
    Multimodal pixel/grid tensors are unchanged and remain in multi_modal_inputs.
    """
    prompt_length = input_ids.shape[-1] - rollout_response_length
    if prompt_length <= 0 or len(answers) != input_ids.shape[0]:
        raise ValueError("Invalid MATE ground-truth batch or prompt length")
    if max_answer_tokens < 1:
        raise ValueError("MATE max_answer_tokens must be positive")
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    if eos is None or pad is None:
        raise ValueError("MATE ground-truth CE requires tokenizer EOS/pad IDs")
    answer_ids = []
    for index, answer in enumerate(answers):
        ids = list(tokenizer.encode(answer, add_special_tokens=False))
        if not ids:
            raise ValueError(f"MATE ground truth {index} tokenizes to an empty answer")
        if ids[-1] != eos:
            ids.append(eos)
        if len(ids) > max_answer_tokens:
            raise ValueError(f"MATE ground truth {index} has {len(ids)} tokens including EOS, limit {max_answer_tokens}; "
                             "increase data.max_response_length or repair the answer; truncation is not allowed")
        # A thinking-enabled prompt would measure the label as reasoning text.
        # Fail explicitly so users select the no-thinking chat template for this objective.
        prefix_text = tokenizer.decode(input_ids[index, :prompt_length][attention_mask[index, :prompt_length].bool()].tolist(),
                                       skip_special_tokens=False)
        if prefix_text.rfind("<think>") > prefix_text.rfind("</think>"):
            raise ValueError("MATE GT CE found an open <think> in the generation prefix. Set "
                             "data.apply_chat_template_kwargs.enable_thinking=false for answer-only CE.")
        answer_ids.append(ids)
    width = max(map(len, answer_ids))
    target = input_ids.new_full((len(answers), width), pad)
    mask = attention_mask.new_zeros((len(answers), width))
    for index, ids in enumerate(answer_ids):
        target[index, :len(ids)] = input_ids.new_tensor(ids)
        mask[index, :len(ids)] = 1
    prefix_mask = attention_mask[:, :prompt_length]
    positions = torch.stack([
        extend_prompt_positions(position_ids[index, ..., :prompt_length], prefix_mask[index], width)
        for index in range(len(answers))
    ])
    return {
        "gt_input_ids": torch.cat((input_ids[:, :prompt_length], target), dim=-1),
        "gt_attention_mask": torch.cat((prefix_mask, mask), dim=-1),
        "gt_position_ids": positions,
        "gt_responses": target,
        "gt_response_mask": mask,
    }
