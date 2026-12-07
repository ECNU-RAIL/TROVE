"""Crop/text Teacher inputs, separate from Student and clean Router context.

No Ray imports or generation API calls. References must already be cached in the
parquet. The outer GT batch continues to use the original Student prompt/images.
"""
from copy import deepcopy
import re

import torch

ROUTER_CONTEXT_KEYS = ("router_context_input_ids", "router_context_attention_mask",
                       "router_context_position_ids", "router_context_response_start_idx")
REFERENCE_FIELDS = ("privileged_visual_evidence", "privileged_solution", "privileged_answer")


def input_protocol(cfg):
    if config_value(cfg, "trove_enabled", False):
        return {"view": "trove_per_token_evidence_v2",
                "source": config_value(cfg, "trove_evidence_source", "crop"),
                "gate": config_value(cfg, "trove_gate", "learned"),
                "outer": config_value(cfg, "trove_outer", "full"),
                "alpha": config_value(cfg, "alpha"),
                "shared_questions": config_value(cfg, "trove_shared_questions", False)}
    if not config_value(cfg, "privileged_teacher_enabled", False):
        return {"view": "original_v1"}
    return {"view": "crop_text_v1", "router_context": "crop_question_only",
            "include_answer": bool(config_value(cfg, "privileged_include_answer", True)),
            "dataset_fingerprint": config_value(cfg, "privileged_dataset_fingerprint")}


def validate_checkpoint_protocol(saved, cfg):
    if (saved or {"view": "original_v1"}) != input_protocol(cfg):
        raise ValueError("Checkpoint input protocol/data differs from this run; start a separate experiment")


def config_value(cfg, name, default=None):
    return cfg.get(name, default) if hasattr(cfg, "get") else getattr(cfg, name, default)


def reference_suffix(evidence, solution, answer, gold, include_answer=True):
    for key, value in (("privileged_visual_evidence", evidence), ("privileged_solution", solution)):
        if not isinstance(value, str) or not value.strip() or len(value) > 4000:
            raise ValueError(f"Missing/overlong {key}")
        if re.search(r"<\|[^>]+\|>|</?(?:image|video|think|tool_call)>", value):
            raise ValueError(f"Unexpected control tokens in {key}")
    if not isinstance(answer, str) or answer.strip().upper() not in ("A", "B", "C", "D"):
        raise ValueError("Invalid privileged_answer")
    if answer.strip().upper() != str(gold).strip().upper():
        raise ValueError("privileged_answer differs from the training label")
    text = "\n\nReference visual evidence:\n" + evidence.strip() + "\nReference explanation:\n" + solution.strip()
    if include_answer:
        text += "\nReference answer: " + answer.strip().upper()
    return text + ("\n\nUse the crop and reference to answer the original question. "
                   "Output exactly one uppercase option letter A, B, C, or D, then stop.")


def append_reference(messages, suffix):
    messages = deepcopy(messages)
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = content + suffix
            elif isinstance(content, list):
                message["content"] = content + [{"type": "text", "text": suffix}]
            else:
                raise ValueError("Unsupported Teacher prompt content")
            return messages
    raise ValueError("Teacher prompt has no user question")


def pack_prompt_inputs(rows, prefix, pad_id, device):
    ids, masks, positions, starts, mm = zip(*rows)
    tensors = {prefix + "input_ids": torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad_id).to(device),
               prefix + "attention_mask": torch.nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=0).to(device),
               prefix + "response_start_idx": torch.stack(starts).to(device)}
    if positions[0].ndim == 1:
        pos = torch.nn.utils.rnn.pad_sequence(positions, batch_first=True, padding_value=0)
    else:
        if any(p.ndim != 2 or p.shape[0] != positions[0].shape[0] for p in positions):
            raise ValueError("Inconsistent multimodal position axes")
        pos = torch.nn.utils.rnn.pad_sequence([p.T for p in positions], batch_first=True, padding_value=0).transpose(1, 2)
    tensors[prefix + "position_ids"] = pos.to(device)
    return tensors, list(mm)


def build_privileged_teacher_batch(trainer, batch):
    cfg = trainer.config.actor_rollout_ref.actor.self_distillation
    image_key = config_value(cfg, "teacher_image_key") or "bbox_images"
    columns = batch.non_tensor_batch
    for key in ("raw_prompt", image_key, *REFERENCE_FIELDS):
        if key not in columns:
            raise KeyError(f"Crop/text training requires dataset column {key}")
    responses, masks = batch.batch["responses"], batch.batch["response_mask"]
    size = responses.shape[0]
    if any(len(columns[key]) != size for key in ("raw_prompt", image_key, *REFERENCE_FIELDS)):
        raise ValueError("Crop/text columns do not match batch size")
    teacher_rows, router_rows = [], []
    for i in range(size):
        images = columns[image_key][i]
        if images is None or len(images) != 1:
            raise ValueError(f"{image_key}: exactly one paired crop is required per sample")
        gold = (columns.get("reward_model", [{}] * size)[i] or {}).get("ground_truth")
        if gold is None:
            gold = (columns.get("extra_info", [{}] * size)[i] or {}).get("answer")
        suffix = reference_suffix(*(columns[key][i] for key in REFERENCE_FIELDS), gold,
                                  include_answer=config_value(cfg, "privileged_include_answer", True))
        # Derive clean context from the Student question, never from teacher_prompt
        # or a serialized hint-containing router_prompt supplied by the dataset.
        clean = trainer._swap_images_in_messages(list(columns["raw_prompt"][i]), list(images))
        teacher = append_reference(clean, suffix)
        teacher_row = trainer._build_teacher_prompt_inputs(
            teacher, responses[i], masks[i], max_prompt_len=cfg.max_reprompt_len)
        router_row = trainer._build_teacher_prompt_inputs(
            clean, responses[i][:0], masks[i][:0], max_prompt_len=trainer.config.data.max_prompt_length)
        start = int(teacher_row[3])
        if not torch.equal(teacher_row[0][start:], responses[i].cpu()):
            raise ValueError("Teacher response tokens differ from the Student rollout")
        if not torch.equal(teacher_row[1][start:], masks[i].cpu()):
            raise ValueError("Teacher response mask differs from the Student rollout")
        if teacher_row[4] is None or router_row[4] is None:
            raise ValueError("Crop/text training requires multimodal processor outputs")
        for key in ("image_grid_thw", "pixel_values"):
            if key not in teacher_row[4] or key not in router_row[4] or not torch.equal(teacher_row[4][key], router_row[4][key]):
                raise ValueError(f"Teacher/Router crop preprocessing differs: {key}")
        teacher_rows.append(teacher_row)
        router_rows.append(router_row)
    pad = trainer.tokenizer.pad_token_id
    if pad is None:
        pad = trainer.tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer requires a padding or EOS token")
    tensors, multimodal = pack_prompt_inputs(teacher_rows, "teacher_", pad, responses.device)
    context, _ = pack_prompt_inputs(router_rows, "router_context_", pad, responses.device)
    tensors.update(context)
    return tensors, {"teacher_multi_modal_inputs": multimodal}
