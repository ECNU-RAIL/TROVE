# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5CausalLMOutputWithPast,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5ModelOutputWithPast,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass
class Qwen3_5ModelOutputForPPO(Qwen3_5ModelOutputWithPast):
    """Qwen3.5 base-model output with optional visual/router features."""

    visual_pre_merge: Optional[torch.FloatTensor] = None
    visual_post_merge: Optional[torch.FloatTensor] = None
    final_hidden_state: Optional[torch.FloatTensor] = None


def fast_pos_embed_interpolate(self, grid_thw):
    grid_thw_list = grid_thw.tolist()
    grid_ts = [row[0] for row in grid_thw_list]
    grid_hs = [row[1] for row in grid_thw_list]
    grid_ws = [row[2] for row in grid_thw_list]
    device = grid_thw.device

    idx_list = [[] for _ in range(4)]
    weight_list = [[] for _ in range(4)]

    for t, h, w in grid_thw_list:
        h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h, device=device)
        w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w, device=device)

        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)

        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor

        base_h = h_idxs_floor * self.num_grid_per_side
        base_h_ceil = h_idxs_ceil * self.num_grid_per_side

        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]

        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]

        for i in range(4):
            idx_list[i].extend(indices[i].tolist())
            weight_list[i].extend(weights[i].tolist())

    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
    weight_tensor = torch.tensor(weight_list, dtype=self.pos_embed.weight.dtype, device=device)
    pos_embeds = self.pos_embed(idx_tensor).to(device) * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws, strict=False)])

    patch_pos_embeds_permute = []
    merge_size = self.config.spatial_merge_size
    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws, strict=False):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = (
            pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        patch_pos_embeds_permute.append(pos_embed)
    patch_pos_embeds = torch.cat(patch_pos_embeds_permute)
    return patch_pos_embeds


def _get_input_embeds(
    model: "Qwen3_5CausalLMOutputWithPast",
    input_ids: Optional[torch.LongTensor],
    attention_mask: Optional[torch.Tensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    return_visual_features: bool = False,
    router_evidence: Optional[torch.FloatTensor] = None,
):
    """
    Get input embeddings for Qwen3.5, optionally returning pre-merge and post-merge visual features.

    Args:
        return_visual_features: If True, return pre/post merge visual features.
        router_evidence: Optional Router evidence [B,C,d_text]. It is pooled into
            the existing image placeholders, preserving sequence length and causal
            response positions while retaining all fine-grained Router weights.

    Returns:
        Dict with 'inputs_embeds', 'attention_mask', and optionally visual feature tensors.
    """
    if inputs_embeds is None:
        if input_ids is None:
            raise ValueError("Qwen3.5 requires input_ids or inputs_embeds")
        inputs_embeds = model.get_input_embeddings()(input_ids)
    elif input_ids is None:
        if pixel_values is not None or pixel_values_videos is not None:
            raise ValueError("Qwen3.5 visual inputs require input_ids when inputs_embeds is supplied")
        input_ids = torch.empty(
            inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device
        )
    result = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}

    visual_pre_merge = None
    visual_post_merge = None

    if pixel_values is not None:
        pixel_values = pixel_values.type(model.visual.dtype)

        # Run visual encoder and capture both pre-merge and post-merge features
        visual_output = model.visual(pixel_values, grid_thw=image_grid_thw)
        visual_pre_merge = visual_output.last_hidden_state  # U: pre-merge tokens
        visual_post_merge = visual_output.pooler_output      # V: merged tokens

        image_embeds = visual_post_merge
        n_image_tokens = (input_ids == model.config.image_token_id).sum().item()
        n_image_features = image_embeds.shape[0]
        if n_image_tokens != n_image_features:
            raise ValueError(
                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
            )

        mask = input_ids == model.config.image_token_id
        mask_unsqueezed = mask.unsqueeze(-1)
        mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
        image_mask = mask_expanded.to(inputs_embeds.device)

        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)

        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        # Router evidence is pooled into each existing merged image token. This keeps
        # the sequence length and response positions unchanged, while the Router still
        # computes and preserves one weight for every pre-merge token.
        if router_evidence is not None:
            if input_ids is None:
                raise ValueError("Router evidence requires input_ids to locate image placeholders")
            if router_evidence.dim() != 3 or router_evidence.shape[-1] != inputs_embeds.shape[-1]:
                raise ValueError(
                    "router_evidence must have shape [B,C,text_hidden_size] and match LM embedding width"
                )
            if image_grid_thw is None or image_grid_thw.dim() != 2:
                raise ValueError("router_evidence requires image_grid_thw with shape [B,3]")
            if router_evidence.shape[0] != input_ids.shape[0] or image_grid_thw.shape[0] != input_ids.shape[0]:
                raise ValueError("router_evidence currently requires one image per batch item")
            vision_config = getattr(model.config, "vision_config", None)
            visual_config = getattr(getattr(model, "visual", None), "config", None)
            merge_size = getattr(vision_config, "spatial_merge_size", None)
            if merge_size is None:
                merge_size = getattr(visual_config, "spatial_merge_size", None)
            if merge_size is None:
                raise ValueError("Qwen3.5 vision config must define spatial_merge_size for Router evidence")
            merge_size = int(merge_size)
            merge_area = merge_size**2
            evidence_counts = image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]
            if not torch.all(evidence_counts == router_evidence.shape[1]):
                raise ValueError(
                    "router_evidence token count must equal T*H*W for every image in image_grid_thw"
                )
            if torch.any(evidence_counts % merge_area != 0):
                raise ValueError("router_evidence token count must be divisible by spatial_merge_size squared")
            merged_evidence = router_evidence.reshape(
                input_ids.shape[0], router_evidence.shape[1] // merge_area, merge_area, router_evidence.shape[-1]
            ).mean(dim=2)
            image_token_mask = input_ids == model.config.image_token_id
            if image_token_mask.sum(dim=1).unique().numel() != 1 or image_token_mask.sum(dim=1)[0] != merged_evidence.shape[1]:
                raise ValueError("Router evidence merged count must match image placeholder count per sample")
            route_full = torch.zeros_like(inputs_embeds)
            route_full = route_full.masked_scatter(
                image_token_mask.unsqueeze(-1).expand_as(route_full),
                merged_evidence.to(device=route_full.device, dtype=route_full.dtype),
            )
            inputs_embeds = inputs_embeds + route_full

    if pixel_values_videos is not None:
        pixel_values_videos = pixel_values_videos.type(model.visual.dtype)
        video_output = model.visual(pixel_values_videos, grid_thw=video_grid_thw)
        video_embeds = video_output.pooler_output
        n_video_tokens = (input_ids == model.config.video_token_id).sum().item()
        n_video_features = video_embeds.shape[0]
        if n_video_tokens != n_video_features:
            raise ValueError(
                f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
            )

        mask = input_ids == model.config.video_token_id
        mask_unsqueezed = mask.unsqueeze(-1)
        mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
        video_mask = mask_expanded.to(inputs_embeds.device)

        video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    if pixel_values is None and pixel_values_videos is None:
        # Text-only calls must not execute the vision tower.  The native HF
        # implementation permits this path, and the embedding tensor is already
        # complete when callers provide inputs_embeds directly.
        pass

    if attention_mask is not None:
        attention_mask = attention_mask.to(inputs_embeds.device)
        result["attention_mask"] = attention_mask

    # Return the final embedding tensor after image/video replacement and any
    # Router evidence injection.  ``inputs_embeds`` is rebound by each of those
    # operations, so the reference captured near the start of this function is
    # stale and would disconnect the teacher logits from Router parameters.
    result["inputs_embeds"] = inputs_embeds

    if return_visual_features and visual_pre_merge is not None:
        result["visual_pre_merge"] = visual_pre_merge
        result["visual_post_merge"] = visual_post_merge
        result["image_grid_thw"] = image_grid_thw

    return result


def build_qwen3_5_visual_inputs(
    model,
    input_ids: torch.LongTensor,
    pixel_values: torch.FloatTensor,
    image_grid_thw: torch.LongTensor,
    router_evidence: Optional[torch.Tensor] = None,
):
    """Build Qwen3.5 inputs with Router evidence at image placeholders.

    This helper keeps sequence length unchanged; Router evidence is pooled only for
    the model's merged image slots, while the Router itself retains all C weights.
    """
    return _get_input_embeds(
        model,
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        return_visual_features=True,
        router_evidence=router_evidence,
    )


def qwen3_5_base_forward(
    self: "Qwen3_5ForConditionalGeneration",
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values=None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    mm_token_type_ids: Optional[torch.Tensor] = None,
    **kwargs,
):
    return_visual_features = kwargs.pop("return_visual_features", False)
    router_evidence = kwargs.pop("router_evidence", None)
    input_kwargs = _get_input_embeds(
        self,
        input_ids,
        attention_mask,
        pixel_values,
        pixel_values_videos,
        image_grid_thw,
        video_grid_thw,
        inputs_embeds=inputs_embeds,
        return_visual_features=return_visual_features,
        router_evidence=router_evidence,
    )
    kwargs.update(input_kwargs)
    trove_evidence = kwargs.pop("trove_evidence", None)
    if trove_evidence is not None:
        from verl.models.trove import attach_evidence
        kwargs["inputs_embeds"] = attach_evidence(
            input_kwargs["inputs_embeds"], kwargs.pop("trove_slot_mask"), trove_evidence)
    if position_ids is None:
        # The patched wrapper receives M-RoPE from the rollout/training data in
        # the normal actor path.  Preserve native text-only behavior when it is
        # omitted, while allowing multimodal callers to supply mm token types.
        if input_ids is not None and mm_token_type_ids is not None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=input_kwargs["inputs_embeds"],
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )
        elif input_ids is not None:
            if position_ids is None:
                position_ids = torch.arange(
                    input_kwargs["inputs_embeds"].shape[1],
                    device=input_kwargs["inputs_embeds"].device,
                ).view(1, 1, -1).expand(4, input_kwargs["inputs_embeds"].shape[0], -1)
    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        past_key_values=past_key_values,
        **kwargs,
    )
    if return_visual_features:
        return Qwen3_5ModelOutputForPPO(
            last_hidden_state=outputs.last_hidden_state,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
            rope_deltas=outputs.rope_deltas,
            visual_pre_merge=input_kwargs.get("visual_pre_merge"),
            visual_post_merge=input_kwargs.get("visual_post_merge"),
            final_hidden_state=outputs.last_hidden_state,
        )
    return outputs


@dataclass
class Qwen3_5CausalLMOutputForPPO(Qwen3_5CausalLMOutputWithPast):
    """Qwen3.5 causal-LM output with PPO and Router feature fields."""

    log_probs: Optional[torch.FloatTensor] = None
    entropy: Optional[torch.FloatTensor] = None
    visual_pre_merge: Optional[torch.FloatTensor] = None
    visual_post_merge: Optional[torch.FloatTensor] = None
    final_hidden_state: Optional[torch.FloatTensor] = None


def select_response_hidden_states(hidden_states, response_length, response_start_idx=None, response_mask=None):
    """Keep full context in the decoder; project only response prediction slots.

    The hidden state at start-1 predicts the first answer token. Per-row starts
    support variable GT prompts, while omitted starts retain the legacy padded
    rollout suffix. This changes positions, never the vocabulary distribution.
    """
    if hidden_states.ndim != 3:
        raise ValueError("Response head requires [batch,sequence,hidden] states")
    batch, seqlen, width = hidden_states.shape
    if not isinstance(response_length, int) or isinstance(response_length, bool) or not 0 < response_length < seqlen:
        raise ValueError("response_length must be positive and smaller than sequence length")
    if response_start_idx is None:
        return hidden_states[:, -response_length - 1:-1]
    if response_start_idx.shape != (batch,) or response_start_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("response_start_idx must be an integer tensor of shape [batch]")
    starts = response_start_idx.to(device=hidden_states.device, dtype=torch.long)
    positions = starts[:, None] - 1 + torch.arange(response_length, device=hidden_states.device)[None, :]
    if response_mask is not None:
        if response_mask.shape != (batch, response_length):
            raise ValueError("response_mask must match [batch,response_length]")
        # GT answers and full sequences are padded independently. Positions
        # beyond a short answer need not exist in that row's full sequence;
        # the caller already excludes them from OPD/CE using the same mask.
        positions = positions.masked_fill(~response_mask.to(device=positions.device, dtype=torch.bool), 0)
    if bool((positions < 0).any()) or bool((positions >= seqlen).any()):
        raise ValueError("Response prediction positions are outside the sequence")
    return hidden_states.gather(1, positions[..., None].expand(batch, response_length, width))


def forward_with_normal_backend(
    self: "Qwen3_5ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    response_length: Optional[int] = None,
    response_start_idx: Optional[torch.Tensor] = None,
    response_mask: Optional[torch.Tensor] = None,
    skip_lm_head: bool = False,
    **kwargs,
) -> "Qwen3_5CausalLMOutputForPPO":
    outputs = self.model(input_ids, **kwargs)
    hidden_states = outputs[0]
    if skip_lm_head:
        logits = None  # Router feature probe needs hidden states, not a vocabulary tensor.
    else:
        if response_length is not None:
            hidden_states = select_response_hidden_states(hidden_states, response_length, response_start_idx, response_mask)
        elif response_start_idx is not None:
            raise ValueError("response_start_idx requires response_length")
        logits = self.lm_head(hidden_states)
    return Qwen3_5CausalLMOutputForPPO(
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        rope_deltas=outputs.rope_deltas,
        visual_pre_merge=getattr(outputs, "visual_pre_merge", None),
        visual_post_merge=getattr(outputs, "visual_post_merge", None),
        final_hidden_state=getattr(outputs, "final_hidden_state", None),
    )


def forward_with_torch_backend(
    self: "Qwen3_5ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> "Qwen3_5CausalLMOutputForPPO":
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    outputs = self.model(input_ids, **kwargs)
    hidden_states = outputs[0]

    if labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError("To use forward_with_torch_backend, either labels or input_ids must be provided.")

    fused_linear_for_ppo = FusedLinearForPPO()
    log_probs, entropy = fused_linear_for_ppo.forward(
        hidden_states=hidden_states,
        vocab_weights=self.lm_head.weight,
        input_ids=rolled_labels,
        temperature=temperature,
    )
    return Qwen3_5CausalLMOutputForPPO(
        log_probs=log_probs,
        entropy=entropy,
        hidden_states=outputs.hidden_states,
    )


def forward_with_triton_backend(
    self: "Qwen3_5ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> "Qwen3_5CausalLMOutputForPPO":
    from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

    outputs = self.model(input_ids, **kwargs)
    hidden_states = outputs[0]

    if labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError("To use forward_with_triton_backend, either labels or input_ids must be provided.")

    log_probs, entropy = linear_cross_entropy(
        hidden_states,
        self.lm_head.weight,
        rolled_labels,
        temperature,
        "none",
    )
    return Qwen3_5CausalLMOutputForPPO(
        log_probs=log_probs,
        entropy=entropy,
        hidden_states=outputs.hidden_states,
    )
