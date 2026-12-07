"""Build crop+question inputs used only by the TROVE Router."""
from copy import deepcopy

import torch
from PIL import Image

from .mate_privileged import pack_prompt_inputs


def fits_teacher_budget(processor, row, prompt, student_inputs, source, limit, student_limit):
    """Account for both the rollout processor and the native-image GT/Router pass."""
    with Image.open(row["images"][0]["path"]) as im:
        original = processor(text=[prompt], images=[im.convert("RGB")])
    if len(original["input_ids"][0]) > student_limit:
        return False
    slots = 0
    if source in {"original", "both"}:
        slots += int(torch.as_tensor(original["image_grid_thw"]).prod())
    if source in {"crop", "both"}:
        with Image.open(row["bbox_images"][0]["path"]) as im:
            crop = processor(text=[prompt], images=[im.convert("RGB")])
        if len(crop["input_ids"][0]) > limit:
            return False
        slots += int(torch.as_tensor(crop["image_grid_thw"]).prod())
    return len(student_inputs["input_ids"][0]) + slots <= limit


def question_token_mask(ids, tokenizer):
    """Select visual tokens and user content of a Qwen chat, excluding role delimiters."""
    header = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    specials = set(tokenizer.all_special_ids)
    specials.discard(tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    tokens = ids.tolist()
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i in range(len(tokens) - len(header) + 1):
        if tokens[i:i + len(header)] == header:
            start = i + len(header)
            stop = tokens.index(end, start)
            mask[start:stop] = torch.tensor([x not in specials for x in tokens[start:stop]])
    if not mask.any():
        raise ValueError("Cannot locate user question and image in the Router prompt")
    return mask


def build_trove_batch(trainer, batch):
    cfg = trainer.config.actor_rollout_ref.actor.self_distillation
    sources = {"original": ["original"], "crop": ["crop"], "both": ["original", "crop"]}[cfg.trove_evidence_source]
    responses = batch.batch["responses"]
    empty = responses.new_empty(0, device="cpu")
    tensors, non_tensors = {}, {}
    for source in sources:
        rows, masks = [], []
        for i, raw in enumerate(batch.non_tensor_batch["raw_prompt"]):
            messages = deepcopy(list(raw))
            if source == "crop":
                images = batch.non_tensor_batch[cfg.teacher_image_key][i]
                if images is None or len(images) != 1:
                    raise ValueError("TROVE needs exactly one paired local crop")
                messages = trainer._swap_images_in_messages(messages, list(images))
            row = trainer._build_teacher_prompt_inputs(messages, empty, empty, max_prompt_len=cfg.max_reprompt_len)
            if row[4] is None:
                raise ValueError("Missing visual features in TROVE source")
            rows.append(row)
            masks.append(question_token_mask(row[0], trainer.tokenizer))
        prefix = "trove_" + source + "_"
        inputs, mm = pack_prompt_inputs(rows, prefix, trainer.tokenizer.pad_token_id, responses.device)
        tensors.update(inputs)
        tensors[prefix + "question_mask"] = torch.nn.utils.rnn.pad_sequence(
            masks, batch_first=True, padding_value=False).to(responses.device)
        non_tensors[prefix + "multi_modal_inputs"] = mm
    return tensors, non_tensors
