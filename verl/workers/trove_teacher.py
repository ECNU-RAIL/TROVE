"""Original-image teacher with a separate learned evidence sequence from local crops."""
import torch
from torch.nn import functional as F

from verl.models.trove import evidence_slots


def teacher_forward(actor, inputs, teacher_inputs, temperature, return_all_logps,
                   router_requires_grad, evidence_enabled):
    from verl.utils.model import extract_multi_modal_inputs

    cfg = actor.config.self_distillation
    teacher = actor.teacher_module
    base = getattr(teacher, "module", teacher)
    model_cfg = base.config
    original = extract_multi_modal_inputs(inputs["multi_modal_inputs"])
    position_ids = teacher_inputs["position_ids"]
    common = dict(input_ids=teacher_inputs["input_ids"], attention_mask=teacher_inputs["attention_mask"],
                  position_ids=position_ids.transpose(0, 1).contiguous() if position_ids.ndim == 3 else position_ids,
                  pixel_values=original["pixel_values"], image_grid_thw=original["image_grid_thw"],
                  response_length=inputs["responses"].size(1), response_mask=inputs["response_mask"],
                  response_start_idx=teacher_inputs["response_start_idx"], return_dict=True, use_cache=False)
    metrics = {}
    with torch.set_grad_enabled(router_requires_grad), torch.autocast(device_type=actor.device_name, dtype=actor.param_dtype):
        if evidence_enabled:
            parts = []
            sources = ("original", "crop") if cfg.trove_evidence_source == "both" else (cfg.trove_evidence_source,)
            for source in sources:
                prefix = "trove_" + source + "_"
                mm = extract_multi_modal_inputs(inputs[prefix + "multi_modal_inputs"])
                pos = inputs[prefix + "position_ids"]
                with torch.no_grad():
                    features = teacher(input_ids=inputs[prefix + "input_ids"],
                        attention_mask=inputs[prefix + "attention_mask"],
                        position_ids=pos.transpose(0, 1).contiguous() if pos.ndim == 3 else pos,
                        pixel_values=mm["pixel_values"], image_grid_thw=mm["image_grid_thw"],
                        return_visual_features=True, skip_lm_head=True, use_cache=False, return_dict=True)
                    mask = inputs[prefix + "question_mask"]
                    hidden = features.final_hidden_state
                    question = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                    counts = mm["image_grid_thw"].prod(-1)
                    if counts.numel() != mask.size(0) or not (counts == counts[0]).all():
                        raise ValueError("Use one equally sized source image per row of a TROVE microbatch")
                    tokens = features.visual_pre_merge.reshape(mask.size(0), int(counts[0]), -1).detach()
                del features, hidden
                # P maps vision channels into LM embedding channels. Weighting P(u)
                # equals P(M*u) because this trainable projection has no bias.
                projected = actor.router_evidence_proj(tokens.to(actor.router_evidence_proj.weight))
                if cfg.trove_gate == "equal":
                    gates = torch.ones_like(projected[..., 0])
                elif cfg.trove_gate == "similarity":
                    gates = (F.cosine_similarity(projected.float(), question[:, None].float(), dim=-1) + 1) / 2
                else:
                    if cfg.trove_gate == "no_query":
                        # An image-only gate still receives the global visual key;
                        # replacing q by zero would also disable the entire bilinear score.
                        question = torch.ones_like(question)
                    gates = actor.router(tokens, question, image_grid_thw=mm["image_grid_thw"],
                                         spatial_merge_size=model_cfg.vision_config.spatial_merge_size)
                evidence = projected * gates.unsqueeze(-1).to(projected.dtype)
                parts.append(evidence)  # One teacher evidence position per gated crop token (Eq. 15).
                weights = gates.detach().float()
                mean, spread = torch.stack((weights.mean(), weights.std(dim=1, unbiased=False).mean())).tolist()
                metrics[f"trove/{source}_gate_mean"] = mean
                metrics[f"trove/{source}_gate_std"] = spread
            common = evidence_slots(common, torch.cat(parts, 1), model_cfg.vision_end_token_id, cfg.max_reprompt_len)
        if router_requires_grad:
            for module in teacher.modules():
                if getattr(module, "gradient_checkpointing", False):
                    module.training = True
        output = teacher(**common)
        logits = output.logits
        logps = F.log_softmax(logits.float() / temperature, dim=-1)
        result = {"log_probs": logps.gather(-1, inputs["responses"].unsqueeze(-1)).squeeze(-1)}
        if return_all_logps:
            result["all_logps"] = logps
        return result, metrics
