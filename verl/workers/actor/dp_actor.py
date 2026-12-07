# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
Single Process Actor
"""

import logging
import os
import time
from types import SimpleNamespace
from typing import Optional

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_self_distillation_loss, get_policy_loss_fn, kl_penalty
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.metric import AggregationType, Metric, reduce_metrics
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_dtypes import PrecisionType
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, slice_input_tensor, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig
from verl.workers.meta_update import (
    clip_grad_global_norm,
    functional_adamw_step,
    sample_nll,
)
from verl.workers.teacher_reliability import compute_teacher_reliability
from verl.workers.meta_model import functional_meta_call, meta_activation_offload, resolve_offload_budget
from verl.workers.lora_utils import update_lora_teacher

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class TrustRegionTeacher(nn.Module):
    def __init__(self, ref_module: nn.Module, student_module: nn.Module, mix_coef: float) -> None:
        super().__init__()
        self.ref_module = ref_module
        self.student_module = student_module
        self.mix_coef = float(mix_coef)

    def forward(self, *args, **kwargs):
        ref_out = self.ref_module(*args, **kwargs)
        student_out = self.student_module(*args, **kwargs)
        ref_logits = ref_out.logits if hasattr(ref_out, "logits") else ref_out[0]
        student_logits = student_out.logits if hasattr(student_out, "logits") else student_out[0]
        logits = torch.lerp(ref_logits, student_logits, self.mix_coef)
        return SimpleNamespace(logits=logits)


class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.teacher_module: Optional[nn.Module] = None
        self.router: Optional[nn.Module] = None
        self.router_evidence_proj: Optional[nn.Module] = None
        self.router_optimizer: Optional[torch.optim.Optimizer] = None
        self.meta_student_module: Optional[nn.Module] = None
        self._meta_base_optimizer_state = None
        self._meta_base_param_groups = None
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.use_dynamic_bsz = self.config.get("use_dynamic_bsz", False)

        self.use_prefix_grouper = self.config.get("use_prefix_grouper", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_prefix_grouper={self.use_prefix_grouper}")

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  # use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()
        self.param_dtype = PrecisionType.to_dtype(self.config.fsdp_config.get("dtype", "bfloat16"))
        if self.param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

        # Sum of squared probabilities computation (for optimal_token_baseline)
        # Only initialize if calculate_sum_pi_squared config is enabled
        if self.config.get("calculate_sum_pi_squared", False):
            self.calculate_sum_pi_squared_from_logits = (
                torch.compile(verl_F.calculate_sum_pi_squared_from_logits, dynamic=True)
                if self.config.get("use_torch_compile", True)
                else verl_F.calculate_sum_pi_squared_from_logits
            )
            assert not (self.use_fused_kernels or self.use_prefix_grouper), (
                "calculate_sum_pi_squared is not supported with "
                f"{self.use_fused_kernels=} or {self.use_prefix_grouper=} for now."
            )

    def _update_teacher(self) -> None:
        self_distillation_cfg = getattr(self.config, "self_distillation", None)
        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
        if not self_distillation_cfg or loss_mode not in ("vopd", "mate_opd"):
            return
        teacher_model_source = getattr(self_distillation_cfg, "teacher_model_source", "legacy")
        if teacher_model_source != "legacy":
            return
        teacher_regularization = getattr(self_distillation_cfg, "teacher_regularization", "ema")
        if self.teacher_module is None or self.teacher_module is self.actor_module:
            raise ValueError("Teacher updates require a separate teacher_module in the actor worker.")
        with torch.no_grad():
            if teacher_regularization == "ema":
                update_rate = getattr(self_distillation_cfg, "teacher_update_rate", 0.0)
                if update_rate == 0.0:
                    return
                if update_lora_teacher(self.actor_module, self.teacher_module, update_rate):
                    return
                else:
                    # Preserve the legacy full-parameter EMA path when LoRA is
                    # disabled. LoRA runs must never average frozen base weights.
                    for teacher_param, student_param in zip(
                        self.teacher_module.parameters(), self.actor_module.parameters(), strict=True
                    ):
                        student_data = student_param.data.to(device=teacher_param.device, dtype=teacher_param.dtype)
                        teacher_param.data.mul_(1.0 - update_rate).add_(student_data, alpha=update_rate)
                return

            if teacher_regularization == "progressive":
                teacher_update_interval = getattr(self_distillation_cfg, "teacher_update_interval", None)
                if teacher_update_interval is None:
                    raise ValueError("Progressive teacher requires self_distillation.teacher_update_interval.")
                global_steps = getattr(self, "_current_global_steps", None)
                if global_steps is None or global_steps % teacher_update_interval != 0:
                    return
                if not update_lora_teacher(self.actor_module, self.teacher_module, 1.0):
                    for teacher_param, student_param in zip(
                        self.teacher_module.parameters(), self.actor_module.parameters(), strict=True
                    ):
                        teacher_param.data.copy_(student_param.data.to(
                            device=teacher_param.device, dtype=teacher_param.dtype
                        ))
                for teacher_buffer, student_buffer in zip(
                    self.teacher_module.buffers(),
                    self.actor_module.buffers(),
                ):
                    teacher_buffer.data.copy_(student_buffer.data.to(device=teacher_buffer.device))
                return

            return

    @staticmethod
    def _has_non_empty_multi_modal_inputs(multi_modal_inputs) -> bool:
        if multi_modal_inputs is None:
            return False
        for inputs in multi_modal_inputs:
            if inputs is None:
                continue
            inputs = getattr(inputs, "data", inputs)
            if isinstance(inputs, dict):
                if not inputs:
                    continue
                for value in inputs.values():
                    if value is None:
                        continue
                    if isinstance(value, torch.Tensor) and value.numel() == 0:
                        continue
                    return True
            else:
                return True
        return False

    @staticmethod
    def _add_tail_bucket(log_probs: torch.Tensor) -> torch.Tensor:
        log_s = torch.logsumexp(log_probs, dim=-1, keepdim=True)
        log_s = torch.clamp(log_s, max=-1e-7)
        tail_log = torch.log(-torch.expm1(log_s))
        return torch.cat([log_probs, tail_log], dim=-1)

    @staticmethod
    def _build_response_positions(
        response_start_idx: torch.Tensor,
        response_length: int,
        seqlen: int,
    ) -> torch.Tensor:
        if response_start_idx.dim() != 1:
            raise ValueError(f"response_start_idx must be rank-1, got shape {tuple(response_start_idx.shape)}")
        if (response_start_idx < 1).any():
            raise ValueError("response_start_idx must be >= 1 so response logits have a preceding context token.")

        offsets = torch.arange(response_length, device=response_start_idx.device, dtype=response_start_idx.dtype)
        response_positions = response_start_idx.unsqueeze(1) - 1 + offsets.unsqueeze(0)
        if response_positions.numel() > 0:
            if response_positions.min().item() < 0 or response_positions.max().item() >= seqlen:
                raise ValueError(
                    f"Response positions out of bounds for seqlen={seqlen}: "
                    f"min={response_positions.min().item()}, max={response_positions.max().item()}"
                )
        return response_positions.to(dtype=torch.long)

    @staticmethod
    def _select_response_positions(
        hidden_states: torch.Tensor,
        response_length: int,
        response_start_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if response_start_idx is None:
            return hidden_states[:, -response_length - 1 : -1, ...]

        response_positions = DataParallelPPOActor._build_response_positions(
            response_start_idx=response_start_idx,
            response_length=response_length,
            seqlen=hidden_states.size(1),
        )
        if hidden_states.dim() == 2:
            return torch.gather(hidden_states, dim=1, index=response_positions)

        gather_index = response_positions.view(
            response_positions.size(0),
            response_positions.size(1),
            *([1] * (hidden_states.dim() - 2)),
        ).expand(response_positions.size(0), response_positions.size(1), *hidden_states.shape[2:])
        return torch.gather(hidden_states, dim=1, index=gather_index)

    def _dump_self_distillation_log_probs(
        self,
        *,
        meta_info: dict,
        self_distillation_cfg,
        dump_chunks: list[dict[str, torch.Tensor]],
    ) -> None:
        dump_root = self_distillation_cfg.get("log_prob_dump_dir", None)
        if not dump_root or not dump_chunks:
            return

        global_step = meta_info.get("global_steps")
        if global_step is None:
            return

        experiment_name = os.environ.get("EXPERIMENT", "unknown_experiment")
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        else:
            rank = 0

        normalized_root = os.path.normpath(dump_root)
        if os.path.basename(normalized_root) == experiment_name:
            save_dir = normalized_root
        else:
            save_dir = os.path.join(normalized_root, experiment_name)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{int(global_step)}.rank{rank}.pt")

        student_log_probs = torch.cat([chunk["student_log_probs"] for chunk in dump_chunks], dim=0)
        teacher_log_probs = torch.cat([chunk["teacher_log_probs"] for chunk in dump_chunks], dim=0)

        torch.save(
            {
                "student_log_probs": student_log_probs,
                "teacher_log_probs": teacher_log_probs,
                "global_step": int(global_step),
                "rank": rank,
                "experiment_name": experiment_name,
                "distribution_size": int(student_log_probs.shape[-1]),
                "num_valid_tokens": int(student_log_probs.shape[0]),
                "distillation_topk": self_distillation_cfg.get("distillation_topk", None),
                "distillation_add_tail": bool(self_distillation_cfg.get("distillation_add_tail", False)),
            },
            save_path,
        )

    def _router_parameters(self):
        if self.router is None or self.router_evidence_proj is None:
            return []
        return list(self.router.parameters()) + list(self.router_evidence_proj.parameters())

    def _router_process_group(self):
        """Return the replicated Router data-parallel group.

        The actor worker has no separate data-parallel group accessor.  MATE-OPD
        disables Ulysses, so the FSDP layout replicates the Router over the
        default process group (``None`` means ``WORLD`` to torch.distributed).
        Keep this choice explicit and consistent on every rank.
        """
        if self.use_ulysses_sp:
            raise ValueError("MATE-OPD currently requires ulysses_sequence_parallel_size=1")
        return None

    def _step_router_optimizer(self, max_norm: float) -> Optional[torch.Tensor]:
        """Average replicated Router gradients, clip them, then update the Router."""
        params = self._router_parameters()
        if not params or self.router_optimizer is None:
            return None
        if not getattr(self, "_mate_router_has_trusted_sample", True):
            # A zero gradient still advances Adam momentum/weight decay. When
            # every rank trains by CE only, skip the optimizer step entirely.
            self.router_optimizer.zero_grad(set_to_none=True)
            return None
        group = self._router_process_group()
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        world_size = torch.distributed.get_world_size(group=group) if distributed else 1
        for parameter in params:
            # Every rank must participate in the same all-reduce sequence.  A
            # rank can have no local grad when its Router evidence was unused;
            # materialize a zero grad so it still enters the collective.
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            if distributed and world_size > 1:
                torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM, group=group)
                parameter.grad.div_(world_size)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        if getattr(self, "router", None) is not None and getattr(self, "router_evidence_proj", None) is not None:
            def module_grad_norm(module):
                values = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
                return torch.stack(values).norm().item() if values else 0.0
            self._mate_router_gradient_metrics = {
                "mate_opd/router_scoring_grad_norm": module_grad_norm(self.router),
                "mate_opd/evidence_projection_grad_norm": module_grad_norm(self.router_evidence_proj),
            }
        if torch.isfinite(grad_norm):
            self.router_optimizer.step()
        self.router_optimizer.zero_grad(set_to_none=True)
        return grad_norm.detach()

    def _call_model(
        self,
        model: nn.Module,
        functional_params: Optional[dict[str, torch.Tensor]],
        *args,
        **kwargs,
    ):
        """Call a model normally or with a stateless parameter mapping.

        ``torch.func.functional_call`` is used only by the unwrapped higher-order
        bilevel path.  FSDP modules must be called normally because their flat
        parameters cannot be safely replaced by a functional parameter mapping.
        """
        if model is self.meta_student_module:
            return functional_meta_call(
                model, functional_params, args, kwargs, compute_dtype=self.param_dtype,
                checkpoint=getattr(model, "_mate_checkpoint_full_call", False),
            )
        if functional_params is None:
            return model(*args, **kwargs)
        from torch.func import functional_call

        return functional_call(
            model,
            (functional_params, {}),
            args=args,
            kwargs=kwargs,
            strict=False,
        )

    def _sync_meta_student(self) -> None:
        """Copy the current full FSDP student weights into the unwrapped meta copy."""
        if self.meta_student_module is None:
            raise RuntimeError("MATE meta_student_enabled requires an initialized unwrapped meta student")
        actor = self.actor_module
        if isinstance(actor, FSDP):
            context = FSDP.summon_full_params(actor, writeback=False, rank0_only=False)
        else:
            from contextlib import nullcontext
            context = nullcontext()
        def canonical_name(name: str) -> str:
            """Remove FSDP nesting prefixes while preserving model parameter names."""
            while name.startswith("module."):
                name = name[len("module."):]
            name = name.replace("._fsdp_wrapped_module.", ".")
            name = name.replace("_fsdp_wrapped_module.", "")
            return name

        def canonical_map(values: dict[str, torch.Tensor], label: str) -> dict[str, torch.Tensor]:
            result = {}
            for name, value in values.items():
                key = canonical_name(name)
                if key in result:
                    raise RuntimeError(f"Duplicate canonical {label} name after FSDP normalization: {key}")
                result[key] = value
            return result

        with context, torch.no_grad():
            # Use FSDP's named-parameter view inside summon_full_params. Reading
            # actor.module directly exposes nested `_fsdp_wrapped_module` names,
            # while the deepcopy-based meta student retains the original names.
            source = actor if isinstance(actor, FSDP) else actor
            source_params = canonical_map(dict(source.named_parameters()), "parameter")
            target_params = canonical_map(dict(self.meta_student_module.named_parameters()), "meta-student parameter")
            if set(source_params) != set(target_params):
                missing = sorted(set(target_params) - set(source_params))
                extra = sorted(set(source_params) - set(target_params))
                raise RuntimeError(
                    "FSDP and meta-student parameter names differ after wrapper normalization; "
                    f"missing={missing[:3]}, extra={extra[:3]}"
                )
            for name, target in target_params.items():
                target.copy_(source_params[name].detach().to(device=target.device, dtype=target.dtype))
            source_buffers = canonical_map(dict(source.named_buffers()), "buffer")
            for name, target in canonical_map(dict(self.meta_student_module.named_buffers()), "meta-student buffer").items():
                if name in source_buffers:
                    target.copy_(source_buffers[name].detach().to(device=target.device, dtype=target.dtype))

    def _meta_optimizer_snapshot(self, params: dict[str, torch.Tensor]):
        """Return named AdamW state/groups, with a conservative config fallback."""
        optimizer = self.actor_optimizer
        if optimizer is None:
            raise RuntimeError("Meta update requires the actor AdamW optimizer")
        if isinstance(self.actor_module, FSDP):
            from torch.distributed.fsdp import FullOptimStateDictConfig, FullStateDictConfig, StateDictType

            # summon_full_params only unshards MODEL weights; optim_state_dict
            # still follows the active (normally SHARDED) export mode. From
            # step two, populated Adam moments would therefore remain DTensors.
            # Export full named optimizer history on every rank, restoring the
            # original checkpoint/rollout mode on exit. This does not summon
            # the frozen 9B model weights; only optimizer state is gathered.
            previous_settings = FSDP.set_state_dict_type(
                self.actor_module,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
                FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False),
            )
            try:
                full_osd = FSDP.optim_state_dict(self.actor_module, optimizer)
            finally:
                # Some supported PyTorch versions' state_dict_type context
                # does not restore settings if the export raises an exception.
                FSDP.set_state_dict_type(
                    self.actor_module, previous_settings.state_dict_type,
                    previous_settings.state_dict_config, previous_settings.optim_state_dict_config,
                )
            full_state = full_osd.get("state", {})
            full_groups = full_osd.get("param_groups", [])
            if not full_groups or not all(isinstance(name, str) for group in full_groups for name in group.get("params", [])):
                raise RuntimeError("FSDP optimizer state did not return named parameter groups for meta update")
            state = {}
            for name, values in full_state.items():
                if name not in params:
                    continue
                copied = {}
                for key, value in values.items():
                    if isinstance(value, DTensor):
                        raise RuntimeError(f"Full meta optimizer export still contains DTensor: {name}/{key}")
                    if key in {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"} and (
                        not torch.is_tensor(value) or value.shape != params[name].shape
                    ):
                        raise RuntimeError(f"Full meta optimizer state shape mismatch: {name}/{key}")
                    if torch.is_tensor(value):
                        # Preserve the counter's precision; bf16/fp16 rounding
                        # would otherwise corrupt long-running Adam step counts.
                        dtype = value.dtype if key == "step" else params[name].dtype
                        copied[key] = value.detach().to(device=params[name].device, dtype=dtype).clone()
                    else:
                        copied[key] = value
                state[name] = copied
            groups = []
            covered = set()
            for group in full_groups:
                names = [name for name in group["params"] if name in params]
                if names:
                    covered.update(names)
                    groups.append({key: value for key, value in group.items() if key != "params"} | {"params": names})
            if covered != set(params):
                raise RuntimeError("FSDP optimizer state does not cover every meta-student parameter")
            return state, groups
        source = self.actor_module.module if isinstance(self.actor_module, FSDP) else self.actor_module
        source_params = dict(source.named_parameters())
        id_to_name = {id(value): name for name, value in source_params.items()}
        state = {}
        groups = []
        all_names = set()
        for group in optimizer.param_groups:
            names = [id_to_name[id(parameter)] for parameter in group["params"] if id(parameter) in id_to_name]
            if not names:
                continue
            all_names.update(names)
            groups.append({key: value for key, value in group.items() if key != "params"} | {"params": names})
            for name in names:
                parameter = source_params[name]
                old = optimizer.state.get(parameter, {})
                copied = {}
                for key in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if key in old:
                        value = old[key]
                        if torch.is_tensor(value):
                            dtype = value.dtype if key == "step" else params[name].dtype
                            copied[key] = value.detach().to(device=params[name].device, dtype=dtype).clone()
                        else:
                            copied[key] = value
                state[name] = copied
        if all_names != set(params):
            missing = sorted(set(params) - all_names)
            raise RuntimeError(
                "Could not map the real AdamW parameter groups to the meta student; "
                f"missing {len(missing)} names (first: {missing[:3]}). "
                "Use FSDP use_orig_params=True."
            )
        return state, groups

    def _gt_ce_inputs(self, inputs: dict) -> dict:
        required = {"gt_input_ids", "gt_attention_mask", "gt_position_ids", "gt_responses",
                    "gt_response_mask", "gt_response_start_idx"}
        missing = required - set(inputs)
        if missing:
            raise RuntimeError(f"MATE GT scoring batch is missing fields: {sorted(missing)}")
        return {
            "input_ids": inputs["gt_input_ids"], "attention_mask": inputs["gt_attention_mask"],
            "position_ids": inputs["gt_position_ids"], "responses": inputs["gt_responses"],
            "response_mask": inputs["gt_response_mask"], "response_start_idx": inputs["gt_response_start_idx"],
            "multi_modal_inputs": inputs.get("gt_multi_modal_inputs", inputs.get("multi_modal_inputs")),
            **({"answer_mask": inputs["gt_answer_mask"]} if "gt_answer_mask" in inputs else {}),
        }

    @staticmethod
    def _mate_answer_probability(log_probs, answer_mask, response_mask):
        """Per-sample probability of GT answer content, excluding EOS/padding.

        log_probs already gathers the GT token from the full vocabulary at each
        teacher-forced position. A one-token label uses exp(log p(label)); a
        multi-token answer uses the product of its conditional probabilities.
        Never exponentiate a batch-averaged or EOS-inclusive CE here.
        """
        if (answer_mask is None or log_probs.ndim != 2 or answer_mask.shape != log_probs.shape
                or response_mask.shape != log_probs.shape):
            raise ValueError("Causal answer probability requires gt_answer_mask matching GT log_probs and response_mask")
        if ((answer_mask != 0) & (answer_mask != 1)).any() or (answer_mask > response_mask).any():
            raise ValueError("Causal answer mask must be binary and exclude padded GT positions")
        valid = answer_mask.bool().any(dim=-1)
        if (response_mask.bool().any(dim=-1) & ~valid).any():
            raise ValueError("Causal answer probability requires nonempty answer content in every valid GT row")
        log_probs = log_probs if log_probs.dtype == torch.float64 else log_probs.float()
        # where avoids 0 * -inf at masked EOS/padding positions.
        answer_log_prob = torch.where(answer_mask.bool(), log_probs, torch.zeros_like(log_probs)).sum(dim=-1)
        probability = torch.where(valid, answer_log_prob.exp(), torch.zeros_like(answer_log_prob))
        return probability, valid.to(dtype=probability.dtype)

    @staticmethod
    @torch.no_grad()
    def _mate_question_summary(hidden_states, attention_mask, response_start_idx):
        """Pool real prompt positions only, excluding padding and answer tokens."""
        if hidden_states.ndim != 3 or attention_mask.shape != hidden_states.shape[:2]:
            raise ValueError("MATE prompt hidden states and attention mask must agree on [B,S]")
        if response_start_idx.shape != hidden_states.shape[:1]:
            raise ValueError("MATE response starts must have shape [B]")
        summaries = []
        for row in range(hidden_states.shape[0]):
            end = int(response_start_idx[row].item())
            if end <= 0 or end > hidden_states.shape[1]:
                raise ValueError("MATE response start must follow a nonempty prompt")
            valid = attention_mask[row, :end].to(device=hidden_states.device, dtype=torch.bool)
            if not valid.any():
                raise ValueError("MATE prompt must contain at least one unmasked token")
            summaries.append(hidden_states[row, :end][valid].mean(dim=0))
        return torch.stack(summaries).detach()

    def _validate_mate_one_step_inner(self, inner_data):
        if len(inner_data) > self.config.ppo_mini_batch_size:
            raise ValueError(
                "MATE one-step meta-update requires the inner split to fit one PPO minibatch; "
                "increase actor.ppo_mini_batch_size or reduce the training batch size"
            )

    @torch.no_grad()
    def _probe_mate_teacher_reliability(self, model_inputs: dict, temperature: float):
        """Score answer tokens only (not EOS) with frozen Teacher/Router."""
        gt_inputs = self._gt_ce_inputs(model_inputs)
        answer_mask = model_inputs.get("gt_answer_mask")
        if answer_mask is None:
            raise RuntimeError("MATE Teacher reliability requires gt_answer_mask from the GT batch builder")
        if answer_mask.shape != gt_inputs["response_mask"].shape:
            raise ValueError("gt_answer_mask must have the same shape as gt_response_mask")
        if ((answer_mask != 0) & (answer_mask != 1)).any() or (answer_mask > gt_inputs["response_mask"]).any():
            raise ValueError("gt_answer_mask must be binary and exclude padded GT positions")
        # GT and rollout lengths can differ. Both the model inputs (including
        # the response mask/image) and the teacher prefix must be the GT batch.
        outputs, _ = self._forward_mate_opd_teacher(
            model_inputs=gt_inputs, teacher_inputs=gt_inputs, temperature=temperature,
            return_all_logps=True, router_requires_grad=False,
        )
        scores, weights = compute_teacher_reliability(
            outputs["all_logps"], gt_inputs["responses"], answer_mask,
        )
        del outputs
        return scores, weights

    @torch.no_grad()
    def _cache_mate_teacher_reliability(self, data, temperature: float, micro_batch_size: int) -> dict:
        """Probe before Student graphs and reuse identical weights in virtual OPD."""
        start = time.perf_counter()
        storage_device = data.batch["responses"].device
        score_parts, weight_parts = [], []
        for micro_batch in data.split(micro_batch_size):
            micro_batch = micro_batch.to(get_device_id())
            inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            scores, weights = self._probe_mate_teacher_reliability(inputs, temperature)
            score_parts.append(scores.to(storage_device))
            weight_parts.append(weights.to(storage_device))
        scores = torch.cat(score_parts).detach()
        weights = torch.cat(weight_parts).detach()
        data.batch["teacher_reliability_scores"] = scores
        data.batch["teacher_reliability_weights"] = weights
        fallback_enabled = bool(getattr(
            getattr(getattr(self, "config", None), "self_distillation", None), "teacher_ce_fallback_enabled", False,
        ))
        self._mate_router_has_trusted_sample = True
        if fallback_enabled:
            self._mate_router_has_trusted_sample = self._mate_any_trusted_teacher(scores)
        return {
            "mate_opd/teacher_support_mean": scores.mean().item(),
            "mate_opd/teacher_support_min": scores.min().item(),
            "mate_opd/teacher_support_max": scores.max().item(),
            "mate_opd/teacher_reliability_weight_mean": weights.mean().item(),
            "mate_opd/teacher_reliability_weight_min": weights.min().item(),
            "mate_opd/teacher_reliability_weight_max": weights.max().item(),
            "timing_s/update_actor/teacher_gt_probe": time.perf_counter() - start,
            "mate_opd/router_update_skipped_all_ce": float(not self._mate_router_has_trusted_sample),
        }

    @staticmethod
    def _mate_any_trusted_teacher(scores):
        # Every rank must make the SAME decision before any Teacher/FSDP/meta
        # collectives. A rank with only CE can still have peers doing OPD.
        active = (scores > 0.5).any().to(device=get_device_id(), dtype=torch.int32)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(active, op=torch.distributed.ReduceOp.MAX)
        return bool(active.item())

    @staticmethod
    def _mate_first_answer_targets(inputs):
        answers, mask = inputs.get("gt_responses"), inputs.get("gt_answer_mask")
        if answers is None or mask is None or answers.shape != mask.shape:
            raise ValueError("Answer supervision requires matching gt_responses and gt_answer_mask")
        if mask.shape[1] == 0 or not (mask[:, 0] == 1).all() or not (mask.sum(-1) == 1).all():
            raise ValueError("Answer supervision requires exactly one first-position answer letter per sample")
        return answers[:, 0]

    def _update_mate_opd_outer_meta(
        self, inner_inputs: dict, outer_inputs: dict, temperature: float, self_distillation_cfg,
        micro_batch_size: Optional[int] = None,
    ) -> dict[str, float]:
        """Exact functional-AdamW Router hypergradient with optional E=0 control."""
        if self.meta_student_module is None:
            raise RuntimeError("Meta update requires an initialized meta student")
        router_cfg = getattr(self.config, "router", None)
        offload_enabled = bool(getattr(router_cfg, "meta_activation_cpu_offload", True))
        offload_pin_memory = bool(getattr(router_cfg, "meta_activation_pin_memory", False))
        # Share available node/cgroup RAM across ranks; payload budget is
        # capped separately from other Python/Ray/model allocations.
        world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        local_ranks = max(1, int(os.environ.get("RAY_LOCAL_WORLD_SIZE", world)))
        requested_host_gib = float(getattr(router_cfg, "meta_activation_max_host_gib", 196.0))
        host_fraction = float(getattr(router_cfg, "meta_activation_host_fraction", 0.95))
        host_budget = resolve_offload_budget(
            requested_host_gib, local_ranks, available_fraction=host_fraction,
        ) if offload_enabled else 0
        excluded = tuple(self.meta_student_module.parameters()) + tuple(self.meta_student_module.buffers())
        # Router and teacher persistent tensors should not be copied on every
        # use either. FSDP temporary all-gather views are weakly tracked.
        for module in (self.router, self.router_evidence_proj, self.teacher_module):
            if module is not None:
                excluded += tuple(module.parameters()) + tuple(module.buffers())
        offload = meta_activation_offload(enabled=offload_enabled, pin_memory=offload_pin_memory,
                                         exclude_tensors=excluded, max_host_bytes=host_budget)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if rank == 0 or (offload_enabled and host_budget < int(requested_host_gib * 2**30)):
            print(f"MATE offload [rank={rank}]: enabled={offload_enabled}, pin_memory={offload_pin_memory}, "
                  f"host_budget_GiB={host_budget / 2**30:.2f}, "
                  f"requested_host_GiB={requested_host_gib:.2f}, host_fraction={host_fraction}, "
                  f"local_ranks={local_ranks}, "
                  f"budget_policy=error (no GPU fallback)", flush=True)
        meta_failed = False
        try:
            with offload:
                metrics = self._update_mate_opd_outer_meta_impl(
                    inner_inputs, outer_inputs, temperature, self_distillation_cfg, micro_batch_size
                )
        except Exception:
            meta_failed = True
            raise
        finally:
            if rank == 0 or meta_failed:
                stats = offload.stats
                print(f"MATE offload traffic [rank={rank}, failed={meta_failed}]: sent_GiB={stats.offloaded_bytes / 2**30:.3f}, "
                      f"restored_GiB={stats.restored_bytes / 2**30:.3f}, "
                      f"host_peak_GiB={stats.peak_host_bytes / 2**30:.3f}, "
                      f"duplicate_copies_avoided_GiB={stats.deduplicated_bytes / 2**30:.3f}, "
                      f"restore_copies_avoided_GiB={stats.restore_reused_bytes / 2**30:.3f}, "
                      f"budget_skipped_GiB={stats.capacity_skipped_bytes / 2**30:.3f}", flush=True)
        metrics.update({"mate_opd/offload_host_peak_gib": offload.stats.peak_host_bytes / 2**30,
                        "mate_opd/offload_sent_gib": offload.stats.offloaded_bytes / 2**30,
                        "mate_opd/offload_budget_skipped_gib": offload.stats.capacity_skipped_bytes / 2**30})
        return metrics

    @staticmethod
    def _log_mate_meta_memory(stage):
        if torch.cuda.is_available() and (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        ):
            free, total = torch.cuda.mem_get_info()
            print(f"MATE memory [{stage}]: free_GiB={free / 2**30:.3f}, "
                  f"device_total_GiB={total / 2**30:.3f}, "
                  f"torch_allocated_GiB={torch.cuda.memory_allocated() / 2**30:.3f}", flush=True)

    @staticmethod
    def _validate_mate_causal_config(self_distillation_cfg):
        if any(getattr(self_distillation_cfg, name, False) for name in (
            "teacher_reliability_enabled", "teacher_ce_fallback_enabled", "answer_target_calibration_enabled",
        )):
            raise ValueError("Causal outer requires ordinary OPD: disable reliability weighting, CE fallback and answer calibration")
        allowed_alpha = (0.0, 0.5, 1.0) if getattr(self_distillation_cfg, "trove_enabled", False) else (1.0,)
        if (not getattr(self_distillation_cfg, "full_logit_distillation", False)
                or getattr(self_distillation_cfg, "distillation_topk", None) is not None
                or getattr(self_distillation_cfg, "alpha", None) not in allowed_alpha
                or getattr(self_distillation_cfg, "gamma", 1.0) != 1.0):
            raise ValueError(f"Causal outer requires ordinary OPD: full vocabulary, alpha in {allowed_alpha} and gamma=1")

    def _update_mate_opd_outer_meta_impl(
        self, inner_inputs: dict, outer_inputs: dict, temperature: float, self_distillation_cfg,
        micro_batch_size: Optional[int] = None,
    ) -> dict[str, float]:
        if self.meta_student_module is None:
            raise RuntimeError("meta_student_enabled is true but no meta-student copy is attached")
        if self._meta_base_optimizer_state is None or self._meta_base_param_groups is None:
            raise RuntimeError("Meta optimizer baseline was not captured before the actor update")
        params = {name: parameter for name, parameter in self.meta_student_module.named_parameters() if parameter.requires_grad}
        meta_device = next(iter(params.values())).device
        if meta_device.type != "cuda":
            raise RuntimeError(f"Meta student parameters are on {meta_device}; expected CUDA before inner forward")
        state, groups = self._meta_base_optimizer_state, self._meta_base_param_groups
        causal_enabled = bool(getattr(getattr(self.config, "router", None), "causal_outer_enabled", False))
        paper = getattr(self_distillation_cfg, "trove_enabled", False)
        objective = getattr(self_distillation_cfg, "trove_outer", "full") if paper else "full"
        if causal_enabled:
            self._validate_mate_causal_config(self_distillation_cfg)
            if "gt_answer_mask" not in outer_inputs:
                raise ValueError("Causal probability contrast requires gt_answer_mask from the GT batch builder")
            # Compute and release the control FIRST. Restoring RNG state also
            # matches stochastic masks between branches without a new model copy.
            devices = [meta_device.index] if meta_device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                off_ce, off_prob, off_metrics = self._mate_virtual_opd_branch(
                    params, state, groups, inner_inputs, outer_inputs, temperature,
                    self_distillation_cfg, micro_batch_size, evidence_enabled=False,
                )
            if off_ce.requires_grad or off_prob.requires_grad:
                raise RuntimeError("Zero-evidence control must not retain an outer autograd graph")
        on_ce, on_prob, metrics = self._mate_virtual_opd_branch(
            params, state, groups, inner_inputs, outer_inputs, temperature,
            self_distillation_cfg, micro_batch_size, evidence_enabled=True,
        )
        outer_loss = on_ce
        if causal_enabled:
            # Stable log(1 + exp(p_off - p_on)): a larger GT probability is
            # better. E_off=0 makes d p_off / d Router exactly zero; p_on
            # remains connected through the virtual OPD/AdamW update.
            contrast = torch.nn.functional.softplus(off_prob - on_prob)
            if objective == "contrast_only":
                outer_loss = contrast
            elif objective == "ce_only":
                outer_loss = on_ce
            else:
                outer_loss = on_ce + contrast
            metrics.update({
                "mate_opd/outer_on_ce": on_ce.detach().item(),
                "mate_opd/outer_off_ce": off_ce.item(),
                "mate_opd/outer_on_prob": on_prob.detach().item(),
                "mate_opd/outer_off_prob": off_prob.item(),
                "mate_opd/causal_effect": (on_prob.detach() - off_prob).item(),
                "mate_opd/causal_ce_effect": (off_ce - on_ce.detach()).item(),
                "mate_opd/causal_loss": contrast.detach().item(),
                "mate_opd/causal_probability_slope": torch.sigmoid(off_prob - on_prob.detach()).item(),
                "mate_opd/control_inner_opd_loss": off_metrics["mate_opd/inner_opd_loss"],
                "mate_opd/control_retains_second_order_graph": 0.0,
            })
            if "mate_opd/teacher_gt_first_prob" in metrics and "mate_opd/teacher_gt_first_prob" in off_metrics:
                teacher_on = metrics["mate_opd/teacher_gt_first_prob"]
                teacher_off = off_metrics["mate_opd/teacher_gt_first_prob"]
                metrics.update({"mate_opd/teacher_on_gt_first_prob": teacher_on,
                                "mate_opd/teacher_off_gt_first_prob": teacher_off,
                                "mate_opd/teacher_evidence_gt_delta": teacher_on - teacher_off})
        self._log_mate_meta_memory("before outer backward")
        outer_loss.backward()
        self._log_mate_meta_memory("after outer backward")
        metrics.update({"mate_opd/after_gt_ce": on_ce.detach().item(),
                        "mate_opd/outer_loss": outer_loss.detach().item(), "mate_opd/meta_mode": 1.0})
        return metrics

    def _mate_virtual_opd_branch(
        self, params: dict, state: dict, groups: list, inner_inputs: dict, outer_inputs: dict,
        temperature: float, self_distillation_cfg, micro_batch_size: Optional[int], *, evidence_enabled: bool,
    ):
        """One virtual update followed by held-out CE and GT answer probability.

        Only the on branch retains the mixed Student/Router derivatives. The
        off branch frees its first-order inner graph before its no-grad CE.
        """
        grad_map = {name: None for name in params}
        branch = "on" if evidence_enabled else "off"
        self._log_mate_meta_memory(f"{branch}: start")
        inner_loss_value = 0.0
        inner_metrics = {}
        router_metrics = {}
        global_batch_info = getattr(self.config, "global_batch_info", {}) or {}
        inner_parts = list(self._split_model_inputs(inner_inputs, micro_batch_size))
        reliability_enabled = bool(getattr(self_distillation_cfg, "teacher_reliability_enabled", False))
        for inner_part in inner_parts:
            reliability_weights = None
            if reliability_enabled:
                reliability_weights = inner_part.get("teacher_reliability_weights")
                if reliability_weights is None:
                    # Direct callers may not have run the actual-update cache.
                    # Probe before retaining the Student/Teacher training graph.
                    _, reliability_weights = self._probe_mate_teacher_reliability(inner_part, temperature)
            teacher_inputs = {"responses": inner_part["responses"], "input_ids": inner_part["teacher_input_ids"],
                              "attention_mask": inner_part["teacher_attention_mask"], "position_ids": inner_part["teacher_position_ids"],
                              "response_start_idx": inner_part["teacher_response_start_idx"],
                              "multi_modal_inputs": inner_part.get("teacher_multi_modal_inputs", inner_part.get("multi_modal_inputs"))}
            student_outputs = self._forward_micro_batch(inner_part, temperature=temperature, return_all_logps=True,
                                                        module=self.meta_student_module)
            teacher_kwargs = {} if evidence_enabled else {"evidence_enabled": False}
            teacher_outputs, part_router_metrics = self._forward_mate_opd_teacher(
                model_inputs=inner_part, teacher_inputs=teacher_inputs, temperature=temperature,
                return_all_logps=True, router_requires_grad=evidence_enabled, **teacher_kwargs)
            inner_loss, part_metrics = compute_self_distillation_loss(
                student_log_probs=student_outputs["log_probs"], teacher_log_probs=teacher_outputs["log_probs"],
                response_mask=inner_part["response_mask"], self_distillation_config=self_distillation_cfg,
                student_all_log_probs=student_outputs["all_logps"], teacher_all_log_probs=teacher_outputs["all_logps"],
                # One inner minibatch and one PPO epoch match the true
                # update's on-policy branch, whose IS reference is current S.
                old_log_probs=student_outputs["log_probs"].detach(),
                rollout_is_weights=inner_part.get("rollout_is_weights"),
                self_distillation_mask=inner_part.get("self_distillation_mask"), loss_agg_mode=self.config.loss_agg_mode,
                batch_num_tokens=global_batch_info.get("batch_num_tokens"),
                global_batch_size=global_batch_info.get("global_batch_size"),
                loss_scale_factor=global_batch_info.get("loss_scale_factor"),
                teacher_reliability_weights=reliability_weights,
                teacher_reliability_scores=inner_part.get("teacher_reliability_scores"),
                ground_truth_token_ids=(self._mate_first_answer_targets(inner_part)
                                        if (getattr(self_distillation_cfg, "teacher_ce_fallback_enabled", False)
                                            or getattr(self_distillation_cfg, "answer_target_calibration_enabled", False))
                                        else None))
            inner_loss = inner_loss * self_distillation_cfg.gamma
            self._log_mate_meta_memory(f"{branch}: before inner grad")
            gradients = torch.autograd.grad(inner_loss, tuple(params.values()), create_graph=evidence_enabled, allow_unused=True)
            self._log_mate_meta_memory(f"{branch}: after inner grad")
            for name, gradient in zip(params, gradients):
                if gradient is not None:
                    grad_map[name] = gradient if grad_map[name] is None else grad_map[name] + gradient
            inner_loss_value += inner_loss.detach().item()
            inner_metrics.update(part_metrics)
            router_metrics.update(part_router_metrics)
            del student_outputs, teacher_outputs, inner_loss, gradients
        if len(inner_parts) > 1:
            grad_map = {name: None if gradient is None else gradient / len(inner_parts)
                        for name, gradient in grad_map.items()}
        inner_loss = torch.tensor(inner_loss_value / max(len(inner_parts), 1), device=next(iter(params.values())).device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            if evidence_enabled:
                from torch.distributed.nn.functional import all_reduce as differentiable_all_reduce
                grad_map = {
                    name: None if gradient is None else differentiable_all_reduce(
                        gradient, op=torch.distributed.ReduceOp.SUM) / world_size
                    for name, gradient in grad_map.items()
                }
            else:
                # The control is independent of Router: only ordinary first-order
                # gradients are needed. Match the same data-parallel averaging.
                for gradient in grad_map.values():
                    if gradient is not None:
                        torch.distributed.all_reduce(gradient, op=torch.distributed.ReduceOp.SUM)
                        gradient.div_(world_size)
        with torch.set_grad_enabled(evidence_enabled):
            clipped, inner_grad_norm = clip_grad_global_norm(grad_map, self.config.grad_clip)
            if not evidence_enabled and getattr(self_distillation_cfg, "trove_outer", "full") == "pre_update":
                fast_params = params
            else:
                fast_params, _ = functional_adamw_step(params, clipped, state, groups)
            gt_inputs = self._gt_ce_inputs(outer_inputs)
            after_parts = list(self._split_model_inputs(gt_inputs, micro_batch_size))
            full_sample_losses = []
            answer_probabilities = []
            score_probability = bool(getattr(getattr(self.config, "router", None), "causal_outer_enabled", False))
            for gt_part in after_parts:
                after_outputs = self._forward_micro_batch(
                    gt_part, temperature=temperature, module=self.meta_student_module,
                    functional_params=fast_params,
                )
                ce_mask = gt_part["answer_mask"] if getattr(self_distillation_cfg, "trove_enabled", False) else gt_part["response_mask"]
                full_sample_losses.append(sample_nll(after_outputs["log_probs"], ce_mask))
                if score_probability:
                    answer_probabilities.append(self._mate_answer_probability(
                        after_outputs["log_probs"], gt_part.get("answer_mask"), gt_part["response_mask"],
                    ))
            full_values = torch.cat([value for value, _ in full_sample_losses], dim=0)
            full_valid = torch.cat([valid for _, valid in full_sample_losses], dim=0)
            after_ce = (full_values * full_valid).sum() / full_valid.sum().clamp_min(1.0)
            after_probability = None
            if score_probability:
                probability_values = torch.cat([value for value, _ in answer_probabilities], dim=0)
                probability_valid = torch.cat([valid for _, valid in answer_probabilities], dim=0)
                after_probability = (probability_values * probability_valid).sum() / probability_valid.sum().clamp_min(1.0)
                if getattr(self_distillation_cfg, "trove_enabled", False):
                    from verl.models.trove import global_outer_mean
                    after_probability = global_outer_mean(probability_values, probability_valid)
                    after_ce = global_outer_mean(full_values, full_valid)

        metrics = {"mate_opd/inner_opd_loss": inner_loss.detach().item(),
                   "mate_opd/meta_inner_grad_norm": inner_grad_norm.detach().item()}
        metrics.update(router_metrics)
        metrics.update({f"mate_opd/inner_{key}": value for key, value in inner_metrics.items()})
        return after_ce, after_probability, metrics

    def _forward_mate_opd_teacher(
        self,
        model_inputs: dict,
        teacher_inputs: dict,
        temperature: float,
        return_all_logps: bool,
        router_requires_grad: bool = True,
        evidence_enabled: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """Run a top-level Qwen3.5 teacher forward with Router evidence.

        ``router_requires_grad=False`` is used by the inner student update so the
        OPD objective cannot update the Router directly.  The outer update enables
        it and is the only path that calls the Router optimizer in bilevel mode.
        """
        if not evidence_enabled and router_requires_grad:
            raise ValueError("Zero Router evidence cannot request a Router gradient")
        if getattr(getattr(self.config, "self_distillation", None), "trove_enabled", False):
            from verl.workers.trove_teacher import teacher_forward
            return teacher_forward(self, model_inputs, teacher_inputs, temperature, return_all_logps,
                                   router_requires_grad, evidence_enabled)
        from verl.models.vision_router import build_router_evidence, evidence_strength_metrics
        from verl.utils.model import extract_multi_modal_inputs

        teacher_model = self.teacher_module
        if teacher_model is None or teacher_model is self.actor_module:
            raise ValueError("MATE-OPD requires a separate frozen EMA/fixed teacher module")
        model_type = getattr(getattr(getattr(teacher_model, "module", teacher_model), "config", None), "model_type", None)
        if model_type not in ("qwen3_5", "qwen3_5_moe"):
            raise ValueError(f"MATE-OPD only supports Qwen3.5 models, got {model_type}")
        privileged = bool(getattr(getattr(self.config, "self_distillation", None), "privileged_teacher_enabled", False))
        if privileged:
            context_keys = ("input_ids", "attention_mask", "position_ids", "response_start_idx")
            if any("router_context_" + key not in model_inputs for key in context_keys):
                raise ValueError("Crop/text Teacher is missing clean Router context tensors")
            if teacher_inputs.get("multi_modal_inputs") is None:
                raise ValueError("Crop/text Teacher requires its own crop multimodal inputs")
            mm = extract_multi_modal_inputs(teacher_inputs["multi_modal_inputs"])
        else:
            mm = extract_multi_modal_inputs(model_inputs.get("multi_modal_inputs"))
        pixel_values = mm.get("pixel_values")
        image_grid_thw = mm.get("image_grid_thw")
        if pixel_values is None or image_grid_thw is None:
            raise ValueError("MATE-OPD requires complete-image pixel_values and image_grid_thw")

        batch_size = teacher_inputs["input_ids"].shape[0]
        position_ids = teacher_inputs["position_ids"]
        if position_ids.dim() == 3:
            if position_ids.shape[0] == batch_size and position_ids.shape[1] in (3, 4):
                # DataProto stores M-RoPE as [B, axes, S], while the HF
                # Qwen3.5 text model consumes [axes, B, S].
                position_ids = position_ids.transpose(0, 1).contiguous()
            elif not (
                position_ids.shape[0] in (3, 4)
                and position_ids.shape[1] == batch_size
            ):
                raise ValueError(
                    "MATE teacher position_ids must have shape [B,3/4,S] or [3/4,B,S], "
                    f"got {tuple(position_ids.shape)} for batch size {batch_size}"
                )

        common = {
            "input_ids": teacher_inputs["input_ids"],
            "attention_mask": teacher_inputs["attention_mask"],
            "position_ids": position_ids,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "use_cache": False,
            "return_dict": True,
        }
        feature_common = dict(common)
        if privileged:
            for key in ("input_ids", "attention_mask", "position_ids"):
                feature_common[key] = model_inputs["router_context_" + key]
            feature_pos = feature_common["position_ids"]
            if feature_pos.dim() == 3:
                if feature_pos.shape[0] == batch_size and feature_pos.shape[1] in (3, 4):
                    feature_pos = feature_pos.transpose(0, 1).contiguous()
                elif not (feature_pos.shape[0] in (3, 4) and feature_pos.shape[1] == batch_size):
                    raise ValueError("Invalid Router context position_ids")
            feature_common["position_ids"] = feature_pos
        # The visual encoder and teacher LM are frozen, but the first forward must
        # expose U and the question-conditioned hidden state for Router computation.
        # The ordinary actor path wraps its forward in BF16 autocast. This
        # dedicated Router/Teacher path must do the same after PEFT wrapping;
        # otherwise Qwen vision features are FP32 while LoRA qkv weights are
        # BF16, producing mat1=float/mat2=BF16 in the injected Linear.
        teacher_autocast = torch.autocast(device_type=self.device_name, dtype=self.param_dtype)
        with torch.no_grad(), teacher_autocast:
            feature_output = teacher_model(**feature_common, return_visual_features=True, skip_lm_head=True)
        U_flat = getattr(feature_output, "visual_pre_merge", None)
        if U_flat is None:
            raise RuntimeError("Qwen3.5 feature capture did not return visual_pre_merge")
        final_hidden = getattr(feature_output, "final_hidden_state", None)
        if final_hidden is None:
            final_hidden = getattr(feature_output, "last_hidden_state", None)
        if final_hidden is None:
            raise RuntimeError("Qwen3.5 feature capture did not return final hidden states")

        if image_grid_thw.shape[0] != batch_size:
            raise ValueError("MATE-OPD currently requires one complete image per sample")
        u_counts = image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]
        if u_counts.unique().numel() != 1 or int(u_counts[0]) * batch_size != U_flat.shape[0]:
            raise ValueError("MATE-OPD currently requires equal image layouts in a microbatch")
        U = U_flat.detach().reshape(batch_size, int(u_counts[0]), -1)
        visual_post_merge = getattr(feature_output, "visual_post_merge", None)
        if visual_post_merge is None:
            raise RuntimeError("Qwen3.5 feature capture did not return visual_post_merge for evidence monitoring")
        # Keep only a detached per-image scalar, not another full feature tensor
        # across the differentiable Teacher pass. This anchors the ungated
        # projection scale to the original Teacher visual representation.
        with torch.no_grad():
            visual_values = visual_post_merge.detach().reshape(batch_size, -1, visual_post_merge.shape[-1])
            if U.shape[1] % visual_values.shape[1]:
                raise ValueError("Pre/post-merge visual token counts do not match for evidence monitoring")
            merge_area = U.shape[1] // visual_values.shape[1]
            visual_rms = torch.linalg.vector_norm(visual_values, dim=(1, 2),
                dtype=torch.float64 if visual_values.dtype == torch.float64 else torch.float32)
            visual_rms = visual_rms / (visual_values.shape[1] * visual_values.shape[2]) ** 0.5
        del visual_values, visual_post_merge
        prompt_end = (model_inputs["router_context_response_start_idx"] if privileged
                      else teacher_inputs["response_start_idx"]).to(final_hidden.device)
        h_q = self._mate_question_summary(
            final_hidden, feature_common["attention_mask"], prompt_end,
        )
        # The shared legacy ref/teacher may have been put back into eval mode by
        # a preceding ref-log-probability pass. Transformers gates activation
        # checkpointing on both ``gradient_checkpointing`` and the layer's
        # training flag, so re-enable only those checkpoint-capable layers here
        # without changing dropout-bearing submodules or teacher parameters.
        if router_requires_grad:
            for module in teacher_model.modules():
                if getattr(module, "gradient_checkpointing", False):
                    module.training = True
        # The feature pass is under no_grad and its outputs are detached above;
        # release its full-sequence tensors before the differentiable pass.
        del feature_output, final_hidden, U_flat, feature_common
        # Response alignment is applied BEFORE the vocabulary projection. The
        # decoder still sees the full image, prompt, and student response.
        common["response_length"] = int(teacher_inputs["responses"].shape[-1])
        common["response_start_idx"] = teacher_inputs["response_start_idx"]
        common["response_mask"] = model_inputs.get("response_mask")
        if router_requires_grad:
            # The outer Router update must work even when this helper is called
            # from a surrounding no-grad/inference context.  The teacher weights
            # remain frozen, but autograd must record the path from E through the
            # teacher logits back to the standalone Router parameters.
            with torch.enable_grad(), torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
                M = self.router(U, h_q, image_grid_thw=image_grid_thw)
                E = build_router_evidence(
                    M,
                    U,
                    self.router_evidence_proj,
                    evidence_scale=getattr(getattr(self.config, "router", None), "evidence_scale", 1.0),
                    visual_rms=visual_rms,
                )
                output = teacher_model(**common, router_evidence=E)
            if not output.logits.requires_grad:
                raise RuntimeError(
                    "MATE-OPD Router teacher forward produced logits without grad; "
                    "the Router evidence path must run with gradients enabled"
                )
        else:
            with torch.no_grad(), torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
                M = self.router(U, h_q, image_grid_thw=image_grid_thw)
                E = build_router_evidence(
                    M,
                    U,
                    self.router_evidence_proj,
                    evidence_scale=getattr(getattr(self.config, "router", None), "evidence_scale", 1.0),
                    visual_rms=visual_rms,
                )
                if not evidence_enabled:
                    # Intervene AFTER projection: even projection biases must be
                    # removed. Original image, prompt and response stay intact.
                    E = torch.zeros_like(E)
                output = teacher_model(**common, router_evidence=E)
        # Cast BEFORE temperature scaling/log_softmax. Casting rounded BF16
        # log-probs afterwards cannot recover the lost normalization precision.
        selected = output.logits if output.logits.dtype == torch.float64 else output.logits.float()
        all_logps = torch.log_softmax(selected / temperature, dim=-1)
        result = {"log_probs": all_logps.gather(-1, teacher_inputs["responses"].unsqueeze(-1)).squeeze(-1)}
        if return_all_logps:
            result["all_logps"] = all_logps
        metrics = {
            "mate_opd/router_weight_mean": M.detach().mean().item(),
            "mate_opd/router_weight_std": M.detach().std().item(),
            "mate_opd/router_weight_min": M.detach().min().item(),
            "mate_opd/router_weight_max": M.detach().max().item(),
            "mate_opd/evidence_tokens": float(E.shape[0] * E.shape[1]),
            "mate_opd/evidence_alignment_enabled": 1.0,
        }
        metrics.update({f"mate_opd/{key}": value for key, value in self.router.last_diagnostics.items()})
        metrics.update({f"mate_opd/{key}": value for key, value in
                        evidence_strength_metrics(E, visual_rms, merge_area).items()})
        if privileged:
            metrics.update({"mate_opd/teacher_crop_text_enabled": 1.0,
                            "mate_opd/teacher_prompt_tokens": teacher_inputs["response_start_idx"].float().mean().item(),
                            "mate_opd/router_context_tokens": prompt_end.float().mean().item()})
            # Probe the FIRST answer position from the same forward; no GT label
            # is inserted into the Router context or Student rollout.
            if "gt_responses" in model_inputs and "gt_answer_mask" in model_inputs:
                targets = model_inputs["gt_responses"][:, 0].long()
                valid = model_inputs["gt_answer_mask"][:, 0].float()
                p = all_logps[:, 0, :].detach().gather(1, targets[:, None]).squeeze(1).exp()
                metrics["mate_opd/teacher_gt_first_prob"] = ((p * valid).sum() / valid.sum().clamp_min(1)).item()
        return result, metrics

    @staticmethod
    def _split_model_inputs(model_inputs: dict, micro_batch_size: Optional[int]):
        """Yield memory-bounded row slices from a model-input dictionary."""
        batch_size = int(model_inputs["input_ids"].shape[0])
        if micro_batch_size is None or micro_batch_size <= 0 or micro_batch_size >= batch_size:
            yield model_inputs
            return

        for start in range(0, batch_size, micro_batch_size):
            end = min(start + micro_batch_size, batch_size)
            micro_inputs = {}
            for key, value in model_inputs.items():
                if isinstance(value, torch.Tensor) or (
                    hasattr(value, "shape") and getattr(value, "ndim", 0) > 0 and value.shape[0] == batch_size
                ):
                    micro_inputs[key] = value[start:end]
                elif isinstance(value, (list, tuple)) and len(value) == batch_size:
                    micro_inputs[key] = value[start:end]
                else:
                    micro_inputs[key] = value
            yield micro_inputs

    @staticmethod
    def _split_bilevel_batch(batch: DataProto, outer_fraction: float) -> tuple[DataProto, DataProto]:
        """Split whole question UIDs so rollout siblings cannot leak across sides."""
        size = len(batch)
        uid_values = batch.non_tensor_batch.get("uid") if batch.non_tensor_batch else None
        if uid_values is None:
            outer_size = max(1, min(size - 1, int(round(size * outer_fraction))))
            return batch.slice(0, size - outer_size), batch.slice(size - outer_size, size)
        groups = {}
        order = []
        for index, uid in enumerate(uid_values.tolist()):
            key = str(uid)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(index)
        target = max(1, min(size - 1, int(round(size * outer_fraction))))
        outer_indices = []
        for key in reversed(order):
            if outer_indices and len(outer_indices) + len(groups[key]) > target:
                continue
            outer_indices.extend(groups[key])
            if len(outer_indices) >= target:
                break
        if not outer_indices or len(outer_indices) == size:
            raise ValueError("Could not form non-empty UID-disjoint MATE inner/outer split")
        outer_set = set(outer_indices)
        inner_indices = [index for index in range(size) if index not in outer_set]
        def take(indices):
            tensors = {key: value[indices] for key, value in batch.batch.items()}
            non_tensors = {key: value[indices] for key, value in batch.non_tensor_batch.items()}
            return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors, meta_info=batch.meta_info.copy())
        return take(inner_indices), take(outer_indices)

    def _mate_opd_task_loss(
        self,
        model_inputs: dict,
        temperature: float,
        micro_batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute task loss on a disjoint outer batch in bounded microbatches."""
        total_loss = None
        total_tokens = None
        total_sequences = None
        total_sequence_mean_loss = None
        with torch.no_grad():
            for micro_inputs in self._split_model_inputs(model_inputs, micro_batch_size):
                outputs = self._forward_micro_batch(
                    micro_inputs,
                    temperature=temperature,
                    calculate_entropy=False,
                    return_all_logps=False,
                    module=self.actor_module,
                )
                log_prob = outputs["log_probs"]
                response_mask = micro_inputs["response_mask"]
                advantages = micro_inputs.get("advantages")
                task_losses = -log_prob if advantages is None else -log_prob * advantages
                token_losses = task_losses * response_mask
                total_loss = token_losses.sum() if total_loss is None else total_loss + token_losses.sum()
                token_count = response_mask.sum()
                total_tokens = token_count if total_tokens is None else total_tokens + token_count

                if self.config.loss_agg_mode in ("seq-mean-token-sum", "seq-mean-token-mean"):
                    sequence_losses = token_losses.sum(dim=-1)
                    sequence_token_counts = response_mask.sum(dim=-1)
                    valid_sequences = sequence_token_counts > 0
                    sequence_count = valid_sequences.float().sum()
                    total_sequences = sequence_count if total_sequences is None else total_sequences + sequence_count
                    if self.config.loss_agg_mode == "seq-mean-token-mean":
                        sequence_mean_losses = sequence_losses / (sequence_token_counts + 1e-8)
                        sequence_mean_losses = sequence_mean_losses * valid_sequences
                        total_sequence_mean_loss = (
                            sequence_mean_losses.sum()
                            if total_sequence_mean_loss is None
                            else total_sequence_mean_loss + sequence_mean_losses.sum()
                        )

        global_batch_info = self.config.global_batch_info
        dp_size = global_batch_info.get("dp_size", 1)
        if self.config.loss_agg_mode == "token-mean":
            denominator = global_batch_info.get("batch_num_tokens")
            if denominator is None:
                denominator = total_tokens.clamp(min=1.0)
            return total_loss / denominator * dp_size
        if self.config.loss_agg_mode == "seq-mean-token-sum":
            denominator = global_batch_info.get("global_batch_size")
            if denominator is None:
                denominator = total_sequences.clamp(min=1.0)
            return total_loss / denominator * dp_size
        if self.config.loss_agg_mode == "seq-mean-token-mean":
            denominator = global_batch_info.get("global_batch_size")
            if denominator is None:
                denominator = total_sequences.clamp(min=1.0)
            return total_sequence_mean_loss / denominator * dp_size
        if self.config.loss_agg_mode == "seq-mean-token-sum-norm":
            denominator = global_batch_info.get("loss_scale_factor")
            if denominator is None:
                denominator = model_inputs["response_mask"].shape[-1]
            return total_loss / denominator
        raise ValueError(f"Invalid loss_agg_mode: {self.config.loss_agg_mode}")

    def _forward_micro_batch(
        self,
        micro_batch: dict[str, torch.Tensor],
        temperature: float,
        calculate_entropy: bool = False,
        return_all_logps: bool = False,
        distill_topk: Optional[int] = None,
        topk_indices: Optional[torch.Tensor] = None,
        module: Optional[nn.Module] = None,
        functional_params: Optional[dict[str, torch.Tensor]] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Returns:
            dict[str, torch.Tensor]:
                log_probs: (bs, response_len)
                if calculate_entropy is True:
                    entropys: (bs, response_len)
                if calculate_sum_pi_squared is False:
                    sum_pi_squared: (bs, response_len)
                if distill_topk or topk_indices is set:
                    topk_logps: (bs, response_len, k)
                    topk_indices: (bs, response_len, k)
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)
        sum_pi_squared_checkpointing = self.config.get("sum_pi_squared_checkpointing", False)
        use_topk = distill_topk is not None or topk_indices is not None
        compute_all_logps = return_all_logps and not use_topk
        return_topk_indices = use_topk and topk_indices is None
        if (return_all_logps or use_topk) and self.use_fused_kernels:
            raise ValueError("Logit distillation requires disabling fused kernels.")

        model = module or self.actor_module

        # PrefixGrouper path for shared-prefix optimization
        if self.use_prefix_grouper:
            can_use_pg = (
                not self.use_remove_padding
                and not self.use_ulysses_sp
                and not self.use_fused_kernels
                and not self.use_dynamic_bsz
                and not return_all_logps
                and not use_topk
            )
            if can_use_pg and "response_mask" in micro_batch and "uid" in micro_batch:
                from verl.trainer.ppo.prefix_grouper_utils import forward_micro_batch_with_prefix_grouper

                return forward_micro_batch_with_prefix_grouper(
                    micro_batch=micro_batch,
                    model=model,
                    temperature=temperature,
                    calculate_entropy=calculate_entropy,
                    device_name=self.device_name,
                    param_dtype=self.param_dtype,
                    use_chunking_entropy=self.config.get("entropy_from_logits_with_chunking", False),
                )

        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])
        visual_intervention = micro_batch.get("visual_intervention")

        with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            response_start_idx = micro_batch.get("response_start_idx")
            if response_start_idx is not None:
                response_start_idx = response_start_idx.to(device=input_ids.device, dtype=torch.long)
                if response_start_idx.shape != (batch_size,):
                    raise ValueError(
                        f"response_start_idx shape must be ({batch_size},), got {tuple(response_start_idx.shape)}"
                    )
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                is_mask_all_zero = attention_mask.sum() == 0
                if is_mask_all_zero:
                    input_ids_rmpad = torch.zeros(
                        (1, self.ulysses_sequence_parallel_size),
                        device=input_ids.device,
                        dtype=input_ids.dtype,
                    )
                    if position_ids.dim() == 3:
                        position_ids_rmpad = torch.zeros(
                            (position_ids.shape[0], 1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )
                    else:
                        position_ids_rmpad = torch.zeros(
                            (1, self.ulysses_sequence_parallel_size),
                            device=position_ids.device,
                            dtype=position_ids.dtype,
                        )

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(model, "module", model).config,
                        "vision_config",
                    )
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = model(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    **({"visual_intervention": visual_intervention} if visual_intervention is not None else {}),
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)
                    all_logps_rmpad = torch.log_softmax(logits_rmpad, dim=-1) if compute_all_logps else None

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        # ((total_nnz / sp) + pad)
                        entropy_rmpad = (
                            self.compute_entropy_from_logits(logits_rmpad)
                            if not self.config.entropy_checkpointing
                            else torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits_rmpad)
                        )

                    if use_topk:
                        if topk_indices is None:
                            topk = min(distill_topk, logits_rmpad.shape[-1])
                            topk_logits_rmpad, topk_indices_rmpad = torch.topk(logits_rmpad, topk, dim=-1)
                        else:
                            topk = topk_indices.size(-1)
                            full_topk_indices = torch.zeros(
                                batch_size,
                                seqlen,
                                topk,
                                device=topk_indices.device,
                                dtype=topk_indices.dtype,
                            )
                            if response_start_idx is None:
                                full_topk_indices[:, -response_length - 1 : -1, :] = topk_indices
                            else:
                                response_positions = self._build_response_positions(
                                    response_start_idx=response_start_idx.to(device=topk_indices.device),
                                    response_length=response_length,
                                    seqlen=seqlen,
                                )
                                batch_indices = torch.arange(batch_size, device=topk_indices.device).unsqueeze(1)
                                full_topk_indices[batch_indices, response_positions, :] = topk_indices
                            topk_indices_rmpad = index_first_axis(
                                rearrange(full_topk_indices, "b s k -> (b s) k"), indices
                            )
                            if self.use_ulysses_sp:
                                topk_indices_rmpad = slice_input_tensor(
                                    topk_indices_rmpad.unsqueeze(0), dim=1, padding=True
                                ).squeeze(0)
                            topk_logits_rmpad = torch.gather(logits_rmpad, dim=-1, index=topk_indices_rmpad)
                        logsumexp_rmpad = torch.logsumexp(logits_rmpad, dim=-1, keepdim=True)
                        topk_logps_rmpad = topk_logits_rmpad - logsumexp_rmpad

                    # Compute sum_pi_squared if requested (for optimal_token_baseline)
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = (
                            self.calculate_sum_pi_squared_from_logits(logits_rmpad)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(
                                self.calculate_sum_pi_squared_from_logits, logits_rmpad
                            )
                        )

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                    if use_topk:
                        topk_logps_rmpad = gather_outputs_and_unpad(
                            topk_logps_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                        if return_topk_indices:
                            topk_indices_rmpad = gather_outputs_and_unpad(
                                topk_indices_rmpad,
                                gather_dim=0,
                                unpad_dim=0,
                                padding_size=pad_size,
                            )
                    if calculate_sum_pi_squared:
                        sum_pi_squared_rmpad = gather_outputs_and_unpad(
                            sum_pi_squared_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )

                if is_mask_all_zero:
                    log_probs = log_probs[:0]
                    if calculate_entropy:
                        entropy_rmpad = entropy_rmpad[:0]
                    if compute_all_logps:
                        all_logps_rmpad = all_logps_rmpad[:0]
                    if use_topk:
                        topk_logps_rmpad = topk_logps_rmpad[:0]
                        if return_topk_indices:
                            topk_indices_rmpad = topk_indices_rmpad[:0]

                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if calculate_sum_pi_squared:
                    full_sum_pi_squared = pad_input(
                        hidden_states=sum_pi_squared_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if compute_all_logps:
                    full_all_logps = pad_input(
                        hidden_states=all_logps_rmpad,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                if use_topk:
                    full_topk_logps = pad_input(
                        hidden_states=topk_logps_rmpad,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    if return_topk_indices:
                        full_topk_indices = pad_input(
                            hidden_states=topk_indices_rmpad,
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = self._select_response_positions(
                        full_entropy.squeeze(-1),
                        response_length=response_length,
                        response_start_idx=response_start_idx,
                    )
                if calculate_sum_pi_squared:
                    # (bsz, response_length)
                    sum_pi_squared = self._select_response_positions(
                        full_sum_pi_squared.squeeze(-1),
                        response_length=response_length,
                        response_start_idx=response_start_idx,
                    )
                log_probs = self._select_response_positions(
                    full_log_probs.squeeze(-1),
                    response_length=response_length,
                    response_start_idx=response_start_idx,
                )
                if compute_all_logps:
                    all_logps = self._select_response_positions(
                        full_all_logps,
                        response_length=response_length,
                        response_start_idx=response_start_idx,
                    )
                if use_topk:
                    topk_logps = self._select_response_positions(
                        full_topk_logps,
                        response_length=response_length,
                        response_start_idx=response_start_idx,
                    )
                    if return_topk_indices:
                        topk_indices = self._select_response_positions(
                            full_topk_indices,
                            response_length=response_length,
                            response_start_idx=response_start_idx,
                        )

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                response_only = (
                    not self.use_fused_kernels
                    and getattr(getattr(self.config, "policy_loss", None), "loss_mode", None) == "mate_opd"
                    and getattr(getattr(model, "config", None), "model_type", None) in ("qwen3_5", "qwen3_5_moe")
                )
                if response_only:
                    extra_args["response_length"] = int(response_length)
                    extra_args["response_start_idx"] = response_start_idx
                    extra_args["response_mask"] = micro_batch.get("response_mask")
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self._call_model(model, functional_params,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    **({"visual_intervention": visual_intervention} if visual_intervention is not None else {}),
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits
                    mate_precision = (model is self.meta_student_module or
                                      getattr(getattr(self.config, "policy_loss", None), "loss_mode", None) == "mate_opd")
                    if mate_precision and logits.dtype != torch.float64:
                        logits = logits.float()
                    logits = logits / temperature
                    if not response_only:
                        logits = self._select_response_positions(
                            logits,
                            response_length=response_length,
                            response_start_idx=response_start_idx,
                        )
                    if mate_precision:
                        # Flash-attn's custom CE backward is not the same as a
                        # native differentiable log-softmax for double backward.
                        # The real and virtual Student use the SAME probability
                        # arithmetic as the Router-conditioned Teacher.
                        meta_logps = torch.log_softmax(logits, dim=-1)
                        log_probs = meta_logps.gather(-1, micro_batch["responses"].unsqueeze(-1)).squeeze(-1)
                        if compute_all_logps:
                            all_logps = meta_logps
                    else:
                        log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                        if compute_all_logps:
                            all_logps = torch.log_softmax(logits, dim=-1)
                    if use_topk:
                        if topk_indices is None:
                            topk = min(distill_topk, logits.size(-1))
                            topk_logits, topk_indices = torch.topk(logits, topk, dim=-1)
                        else:
                            topk_logits = torch.gather(logits, dim=-1, index=topk_indices)
                        logsumexp = torch.logsumexp(logits, dim=-1, keepdim=True)
                        topk_logps = topk_logits - logsumexp
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)
                    # Compute sum_pi_squared if requested (for optimal_token_baseline)
                    if calculate_sum_pi_squared:
                        sum_pi_squared = (
                            self.calculate_sum_pi_squared_from_logits(logits)
                            if not sum_pi_squared_checkpointing
                            else torch.utils.checkpoint.checkpoint(self.calculate_sum_pi_squared_from_logits, logits)
                        )

            outputs = {"log_probs": log_probs}
            if calculate_entropy:
                outputs["entropys"] = entropy
            if calculate_sum_pi_squared:
                outputs["sum_pi_squared"] = sum_pi_squared
            if compute_all_logps:
                outputs["all_logps"] = all_logps
            if use_topk:
                outputs["topk_logps"] = topk_logps
                if return_topk_indices:
                    outputs["topk_indices"] = topk_indices
            return outputs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None
        if self.scaler is not None:
            self.scaler.unscale_(self.actor_optimizer)
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
            return grad_norm

        if self.scaler is not None:
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy: bool = False) -> dict[str, torch.Tensor]:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            dict[str, torch.Tensor]: a dict containing keys
                - ``log_probs``: tensor of shape [batch_size, response_length]. torch.float32.
                - ``entropys``: tensor of shape [batch_size, response_length]. torch.float32.
                - ``sum_pi_squared``: tensor of shape [batch_size, response_length]. torch.float32.
        """
        calculate_sum_pi_squared = self.config.get("calculate_sum_pi_squared", False)

        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        pad_token_id = data.meta_info.get("pad_token_id", 0)
        has_multi_modal_inputs = self._has_non_empty_multi_modal_inputs(
            data.non_tensor_batch.get("multi_modal_inputs")
        )

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        if self.use_prefix_grouper:
            select_keys += [k for k in ["prompts", "response_mask"] if k in data.batch]
            if "uid" in data.non_tensor_batch:
                non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        sum_pi_squared_lst = []
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
            with torch.no_grad():
                outputs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(outputs["log_probs"])
            if calculate_entropy:
                entropy_lst.append(outputs["entropys"])
            if calculate_sum_pi_squared:
                sum_pi_squared_lst.append(outputs["sum_pi_squared"])

        log_probs = torch.concat(log_probs_lst, dim=0)
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if calculate_sum_pi_squared:
            sum_pi_squared = torch.concat(sum_pi_squared_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)
            if calculate_sum_pi_squared:
                sum_pi_squared = restore_dynamic_batch(sum_pi_squared, batch_idx_list)

        outputs = {"log_probs": log_probs}
        if calculate_entropy:
            outputs["entropys"] = entropys
        if calculate_sum_pi_squared:
            outputs["sum_pi_squared"] = sum_pi_squared
        return outputs

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        self._current_global_steps = data.meta_info.get("global_steps")
        if self._current_global_steps is None:
            self._current_global_steps = 0
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        pad_token_id = data.meta_info.get("pad_token_id", 0)
        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")

        # MATE-OPD uses the existing full-logit OPD path while enabling Router evidence.
        # Bilevel Router updates are run after the regular student update when configured.
        mate_opd_enabled = loss_mode == "mate_opd"
        self_distillation_enabled = loss_mode in ("vopd", "mate_opd")
        self_distillation_cfg = getattr(self.config, "self_distillation", None)
        router_cfg = getattr(self.config, "router", None)
        if bool(getattr(router_cfg, "causal_outer_enabled", False)):
            if (not mate_opd_enabled or not getattr(router_cfg, "bilevel_enabled", False)
                    or not getattr(router_cfg, "meta_student_enabled", False)):
                raise ValueError("Causal outer requires MATE bilevel mode with a meta student")
            self._validate_mate_causal_config(self_distillation_cfg)
            self._mate_router_has_trusted_sample = True
        reliability_enabled = mate_opd_enabled and bool(
            getattr(self_distillation_cfg, "teacher_reliability_enabled", False)
        )
        ce_fallback_enabled = bool(getattr(self_distillation_cfg, "teacher_ce_fallback_enabled", False))
        target_calibration_enabled = bool(getattr(self_distillation_cfg, "answer_target_calibration_enabled", False))
        if target_calibration_enabled:
            if reliability_enabled or ce_fallback_enabled:
                raise ValueError("Answer calibration cannot combine reliability weights or CE fallback")
            if not mate_opd_enabled or self_distillation_cfg.alpha != 1.0:
                raise ValueError("Answer calibration requires MATE full-vocabulary reverse KL")
            # No confidence gate in this mode: all samples participate in the
            # differentiable Teacher -> target -> inner update -> Router path.
            self._mate_router_has_trusted_sample = True
        if ce_fallback_enabled and (not reliability_enabled or self.config.ppo_micro_batch_size_per_gpu != 1):
            raise ValueError("MATE CE fallback requires reliability weighting and micro_batch_size_per_gpu=1")
        if ce_fallback_enabled and self.config.loss_agg_mode != "token-mean":
            raise ValueError("MATE CE fallback requires loss_agg_mode=token-mean")
        router_params = self._router_parameters()
        if mate_opd_enabled and (self.router is None or self.router_optimizer is None):
            raise ValueError("policy_loss.loss_mode='mate_opd' requires actor.router.enabled=True")
        if mate_opd_enabled:
            if self_distillation_cfg is None:
                raise ValueError("MATE-OPD requires actor.self_distillation config")
            teacher_model_source = self_distillation_cfg.get("teacher_model_source", "legacy")
            teacher_regularization = self_distillation_cfg.get("teacher_regularization", "ema")
            if teacher_model_source not in ("legacy", "fixed"):
                raise ValueError(
                    "MATE-OPD requires teacher_model_source='legacy' or 'fixed'; "
                    f"current teachers are not supported (got {teacher_model_source!r})"
                )
            if teacher_model_source == "legacy" and teacher_regularization not in ("ema", "progressive"):
                raise ValueError(
                    "MATE-OPD legacy teachers require teacher_regularization='ema' or 'progressive'; "
                    f"got {teacher_regularization!r}"
                )
            if teacher_model_source == "fixed" and teacher_regularization != "ema":
                raise ValueError(
                    "MATE-OPD fixed teachers require teacher_regularization='ema'; "
                    f"got {teacher_regularization!r}"
                )
            teacher_model = self.teacher_module
            if teacher_model is None or teacher_model is self.actor_module:
                raise ValueError("MATE-OPD requires a distinct frozen Qwen3.5 teacher module")
            teacher_base = getattr(teacher_model, "module", teacher_model)
            teacher_model_type = getattr(getattr(teacher_base, "config", None), "model_type", None)
            if teacher_model_type not in ("qwen3_5", "qwen3_5_moe"):
                raise ValueError(
                    "MATE-OPD requires a distinct Qwen3.5 teacher; "
                    f"got model_type={teacher_model_type!r}"
                )
            if not all(not parameter.requires_grad for parameter in teacher_model.parameters()):
                raise ValueError("MATE-OPD teacher must be frozen")
            if not self_distillation_cfg.full_logit_distillation or self_distillation_cfg.distillation_topk is not None:
                raise ValueError("MATE-OPD requires full-logit distillation with distillation_topk=null")
            if self.use_remove_padding or self.use_ulysses_sp or self.use_dynamic_bsz or self.use_fused_kernels:
                raise ValueError(
                    "MATE-OPD currently requires remove_padding=False, ulysses_sequence_parallel_size=1, "
                    "use_dynamic_bsz=False, and use_fused_kernels=False"
                )
        if self_distillation_enabled:
            if self_distillation_cfg is None:
                raise ValueError(f"loss_mode={loss_mode} requires actor.self_distillation config.")
            self_distillation_required_keys = {
                "teacher_input_ids",
                "teacher_attention_mask",
                "teacher_position_ids",
                "teacher_response_start_idx",
                "self_distillation_mask",
            }
            assert self_distillation_required_keys.issubset(set(data.batch.keys())), f"Missing required keys: {self_distillation_required_keys - set(data.batch.keys())}"

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
        ]
        if not self_distillation_enabled or "advantages" in data.batch.keys():
            select_keys.append("advantages")
        if self.use_prefix_grouper and "prompts" in data.batch.keys():
            select_keys.append("prompts")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if self_distillation_enabled:
            select_keys.extend(list(self_distillation_required_keys))
        if mate_opd_enabled and bool(self.config.get("self_distillation", {}).get("privileged_teacher_enabled", False)):
            required_context = ["router_context_" + key for key in
                                ("input_ids", "attention_mask", "position_ids", "response_start_idx")]
            if any(key not in data.batch for key in required_context):
                raise ValueError("Crop/text batch is missing Router context")
            select_keys.extend(required_context)
        if mate_opd_enabled and (reliability_enabled or target_calibration_enabled
                                 or bool(getattr(router_cfg, "meta_student_enabled", False))):
            select_keys.extend(["gt_input_ids", "gt_attention_mask", "gt_position_ids", "gt_responses",
                                "gt_response_mask", "gt_response_start_idx"])
        if reliability_enabled or target_calibration_enabled or bool(getattr(router_cfg, "causal_outer_enabled", False)):
            select_keys.append("gt_answer_mask")
        # Include pre-computed IS weights if present in batch
        # Weights are computed centrally in trainer and added to batch when algorithm.rollout_is=True
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")
        # Include rollout_log_probs for computing rollout_corr metrics in bypass mode
        if "rollout_log_probs" in data.batch.keys():
            select_keys.append("rollout_log_probs")

        has_multi_modal_inputs = self._has_non_empty_multi_modal_inputs(
            data.non_tensor_batch.get("multi_modal_inputs")
        )
        has_teacher_multi_modal_inputs = self._has_non_empty_multi_modal_inputs(
            data.non_tensor_batch.get("teacher_multi_modal_inputs")
        )
        if mate_opd_enabled and bool(self.config.get("self_distillation", {}).get("privileged_teacher_enabled", False)) and not has_teacher_multi_modal_inputs:
            raise ValueError("Crop/text batch is missing teacher_multi_modal_inputs")
        non_tensor_select_keys = []
        if mate_opd_enabled and self.config.get("self_distillation", {}).get("trove_enabled", False):
            sources = (("original", "crop") if self_distillation_cfg.trove_evidence_source == "both"
                       else (self_distillation_cfg.trove_evidence_source,))
            for source in sources:
                prefix = "trove_" + source + "_"
                select_keys.extend(prefix + key for key in ("input_ids", "attention_mask", "position_ids", "question_mask"))
                non_tensor_select_keys.append(prefix + "multi_modal_inputs")
        if has_multi_modal_inputs:
            non_tensor_select_keys.append("multi_modal_inputs")
        if has_teacher_multi_modal_inputs:
            non_tensor_select_keys.append("teacher_multi_modal_inputs")
        if mate_opd_enabled and (reliability_enabled or target_calibration_enabled
                                 or bool(getattr(router_cfg, "meta_student_enabled", False))):
            if "gt_multi_modal_inputs" in data.non_tensor_batch:
                non_tensor_select_keys.append("gt_multi_modal_inputs")
        if "uid" in data.non_tensor_batch.keys():
            non_tensor_select_keys.append("uid")

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        bilevel_enabled = mate_opd_enabled and bool(getattr(router_cfg, "bilevel_enabled", False))
        reliability_metrics = {}
        if reliability_enabled and not bilevel_enabled:
            reliability_metrics = self._cache_mate_teacher_reliability(
                data, temperature, self.config.ppo_micro_batch_size_per_gpu,
            )
        mini_batches = data.split(self.config.ppo_mini_batch_size)
        outer_batches = {}
        inner_batches_by_idx = {}
        if bilevel_enabled:
            bilevel_mode = getattr(router_cfg, "bilevel_mode", "first_order")
            if self.config.ppo_epochs != 1:
                raise ValueError("MATE-OPD bilevel mode currently requires actor.ppo_epochs=1")
            meta_student_enabled = bool(getattr(router_cfg, "meta_student_enabled", False))
            if bilevel_mode == "higher_order" and not meta_student_enabled:
                raise ValueError(
                    "router.bilevel_mode=higher_order requires router.meta_student_enabled=True."
                )
            if meta_student_enabled and self.meta_student_module is None:
                raise ValueError("router.meta_student_enabled=True but no meta-student copy is attached")
            self._sync_meta_student()
            base_params = {name: parameter for name, parameter in self.meta_student_module.named_parameters() if parameter.requires_grad}
            self._meta_base_optimizer_state, self._meta_base_param_groups = self._meta_optimizer_snapshot(base_params)
            outer_fraction = float(getattr(router_cfg, "outer_batch_fraction", 0.5))
            if len(data) < 2:
                raise ValueError("MATE after-only outer objective requires at least two samples")
            inner_data, outer_data = self._split_bilevel_batch(data, outer_fraction)
            if getattr(self_distillation_cfg, "trove_shared_questions", False):
                outer_data = inner_data
            self._validate_mate_one_step_inner(inner_data)
            inner_batches_by_idx[0] = inner_data
            outer_batches[0] = outer_data
            if reliability_enabled:
                reliability_metrics = self._cache_mate_teacher_reliability(
                    inner_data, temperature, self.config.ppo_micro_batch_size_per_gpu,
                )
            mini_batches = inner_data.split(self.config.ppo_mini_batch_size)

        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

        metrics = {
            "actor/pg_loss": 0.0,
            "actor/kl_loss": 0.0,
        }
        if self_distillation_enabled:
            metrics["actor/grpo_loss"] = 0.0
            metrics["actor/vopd_loss"] = 0.0
            metrics["actor/vopd_loss_weighted"] = 0.0
            if ce_fallback_enabled:
                metrics["actor/gated_opd_ce_loss"] = 0.0
            if target_calibration_enabled:
                metrics["actor/calibrated_opd_loss"] = 0.0
        metrics.update(reliability_metrics)
        distill_dump_chunks = []
        stage_wall_time_totals = None
        if self_distillation_enabled:
            stage_wall_time_totals = {
                "timing_s/update_actor/student_forward": 0.0,
                "timing_s/update_actor/teacher_forward": 0.0,
                "timing_s/update_actor/loss_compute": 0.0,
                "timing_s/update_actor/backward": 0.0,
                "timing_s/update_actor/optimizer_step": 0.0,
                "timing_s/update_actor/teacher_ema_update": 0.0,
            }
        did_update = False
        mate_outer_metrics = {}
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)
                # Bilevel splitting changes the inner batch size; scale by the
                # actual number of inner microbatches, not the unsplit global
                # PPO minibatch size.
                self.gradient_accumulation = max(len(micro_batches), 1)

                self.actor_optimizer.zero_grad()

                for micro_batch in micro_batches:
                    micro_batch = micro_batch.to(get_device_id())
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch, "pad_token_id": pad_token_id}
                    response_mask = model_inputs["response_mask"]
                    teacher_reliability_weights = (
                        model_inputs.get("teacher_reliability_weights") if reliability_enabled else None
                    )
                    if reliability_enabled and teacher_reliability_weights is None:
                        raise RuntimeError("MATE OPD is missing its precomputed Teacher reliability weights")
                    old_log_prob = model_inputs["old_log_probs"]
                    advantages = model_inputs.get("advantages")

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    calculate_entropy = self.config.calculate_entropy or (entropy_coeff != 0)
                    self_distillation_mask = model_inputs.get("self_distillation_mask") if self_distillation_enabled else None
                    policy_fallback_mask = None
                    if self_distillation_enabled and self_distillation_mask is not None:
                        policy_fallback_mask = (self_distillation_mask <= 0.5).to(response_mask.dtype)
                        micro_batch_metrics["actor/policy_fallback_fraction"] = (
                            policy_fallback_mask.float().mean().detach().item()
                        )

                    if self.config.use_dynamic_bsz:
                        loss_scale_factor = response_mask.shape[0] / self.config.ppo_mini_batch_size
                    else:
                        loss_scale_factor = 1 / self.gradient_accumulation

                    teacher_regularization = self_distillation_cfg.get("teacher_regularization", "ema")
                    teacher_model_source = self_distillation_cfg.get("teacher_model_source", "legacy")
                    use_trust_region_teacher = teacher_model_source == "legacy" and teacher_regularization == "trust-region"
                    if use_trust_region_teacher and self.use_fused_kernels:
                        raise ValueError("trust-region teacher requires disabling fused kernels to access logits.")
                    # all return: (bsz, response_length)
                    return_all_logps = self_distillation_cfg.full_logit_distillation and not self_distillation_cfg.distillation_topk
                    distill_topk = self_distillation_cfg.distillation_topk if self_distillation_cfg.full_logit_distillation else None
                    student_forward_start = time.perf_counter()
                    outputs = self._forward_micro_batch(
                        model_inputs,
                        temperature=temperature,
                        calculate_entropy=calculate_entropy,
                        return_all_logps=return_all_logps,
                        distill_topk=distill_topk,
                    )
                    if self_distillation_enabled:
                        student_forward_time = time.perf_counter() - student_forward_start
                        stage_wall_time_totals["timing_s/update_actor/student_forward"] += student_forward_time
                    log_prob = outputs["log_probs"]
                    entropy = outputs["entropys"] if calculate_entropy else None
                    student_all_logps = outputs.get("all_logps") if return_all_logps else None
                    student_topk_logps = outputs.get("topk_logps") if distill_topk else None
                    student_topk_indices = outputs.get("topk_indices") if distill_topk else None

                    # for fully_async_policy
                    if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                        old_log_prob = model_inputs["old_log_probs"]
                    else:
                        if on_policy:
                            old_log_prob = log_prob.detach()
                        else:
                            old_log_prob = model_inputs["old_log_probs"]

                    # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla

                    # Extract pre-computed rollout correction weights if present
                    # Weights are computed centrally in trainer and added when algorithm.rollout_is=True
                    rollout_is_weights = model_inputs.get("rollout_is_weights", None)

                    # Router evidence is computed by the dedicated MATE-OPD path below.
                    # Student forward remains the standard complete-image forward.
                    if mate_opd_enabled:
                        teacher_forward_start = time.perf_counter()
                        mate_teacher_outputs, mate_router_metrics = self._forward_mate_opd_teacher(
                            model_inputs=model_inputs,
                            teacher_inputs={
                                "responses": model_inputs["responses"],
                                "input_ids": model_inputs["teacher_input_ids"],
                                "attention_mask": model_inputs["teacher_attention_mask"],
                                "position_ids": model_inputs["teacher_position_ids"],
                                "response_start_idx": model_inputs["teacher_response_start_idx"],
                                "multi_modal_inputs": model_inputs.get("teacher_multi_modal_inputs", model_inputs.get("multi_modal_inputs")),
                            },
                            temperature=temperature,
                            return_all_logps=return_all_logps,
                            router_requires_grad=not bilevel_enabled,
                        )
                        teacher_forward_time = time.perf_counter() - teacher_forward_start
                        micro_batch_metrics.update(mate_router_metrics)
                    else:
                        mate_teacher_outputs = None

                    if self_distillation_enabled:
                        teacher_inputs = {
                            "responses": model_inputs["responses"],
                            "input_ids": model_inputs["teacher_input_ids"],
                            "attention_mask": model_inputs["teacher_attention_mask"],
                            "position_ids": model_inputs["teacher_position_ids"],
                            "response_start_idx": model_inputs["teacher_response_start_idx"],
                        }
                        if "teacher_multi_modal_inputs" in model_inputs:
                            teacher_inputs["multi_modal_inputs"] = model_inputs["teacher_multi_modal_inputs"]
                        if mate_teacher_outputs is not None:
                            teacher_outputs = mate_teacher_outputs
                        else:
                            teacher_model = self.teacher_module or self.actor_module
                            if use_trust_region_teacher and (
                                self.teacher_module is None or self.teacher_module is self.actor_module
                            ):
                                raise ValueError("trust-region teacher requires a separate teacher_module in the actor worker.")
                            teacher_context = torch.no_grad() if not mate_opd_enabled else torch.enable_grad()
                            with teacher_context:
                                teacher_forward_start = time.perf_counter()
                                teacher_outputs = self._forward_micro_batch(
                                    teacher_inputs,
                                    temperature=temperature,
                                    calculate_entropy=False,
                                    return_all_logps=return_all_logps,
                                    distill_topk=distill_topk,
                                    topk_indices=student_topk_indices,
                                    module=teacher_model,
                                )
                            teacher_forward_time = time.perf_counter() - teacher_forward_start
                        stage_wall_time_totals["timing_s/update_actor/teacher_forward"] += teacher_forward_time
                        teacher_log_prob = teacher_outputs["log_probs"]
                        teacher_all_logps = teacher_outputs.get("all_logps") if return_all_logps else None
                        teacher_topk_logps = teacher_outputs.get("topk_logps") if distill_topk else None
                        if self_distillation_cfg.get("log_prob_dump_dir", None):
                            if distill_topk:
                                student_distill_log_probs = student_topk_logps
                                teacher_distill_log_probs = teacher_topk_logps
                                if self_distillation_cfg.distillation_add_tail:
                                    student_distill_log_probs = self._add_tail_bucket(student_distill_log_probs)
                                    teacher_distill_log_probs = self._add_tail_bucket(teacher_distill_log_probs)
                            else:
                                student_distill_log_probs = student_all_logps
                                teacher_distill_log_probs = teacher_all_logps

                            if student_distill_log_probs is None or teacher_distill_log_probs is None:
                                raise ValueError("Missing distillation log_probs for dump.")

                            loss_mask = response_mask
                            if self_distillation_mask is not None:
                                loss_mask = loss_mask * self_distillation_mask.unsqueeze(1)
                            valid_rows = loss_mask > 0
                            if valid_rows.any():
                                distill_dump_chunks.append(
                                    {
                                        "student_log_probs": student_distill_log_probs[valid_rows].detach().cpu().to(torch.float32),
                                        "teacher_log_probs": teacher_distill_log_probs[valid_rows].detach().cpu().to(torch.float32),
                                    }
                                )
                        loss_compute_start = time.perf_counter()
                        vopd_loss, vopd_metrics = compute_self_distillation_loss(
                            student_log_probs=log_prob,
                            teacher_log_probs=teacher_log_prob,
                            response_mask=response_mask,
                            self_distillation_config=self_distillation_cfg,
                            old_log_probs=old_log_prob,
                            student_all_log_probs=student_all_logps,
                            teacher_all_log_probs=teacher_all_logps,
                            student_topk_log_probs=student_topk_logps,
                            teacher_topk_log_probs=teacher_topk_logps,
                            self_distillation_mask=self_distillation_mask,
                            teacher_reliability_weights=teacher_reliability_weights,
                            teacher_reliability_scores=model_inputs.get("teacher_reliability_scores"),
                            ground_truth_token_ids=(self._mate_first_answer_targets(model_inputs)
                                                    if (ce_fallback_enabled or target_calibration_enabled) else None),
                            loss_agg_mode=loss_agg_mode,
                            rollout_is_weights=rollout_is_weights,
                            batch_num_tokens=self.config.global_batch_info.get("batch_num_tokens"),
                            global_batch_size=self.config.global_batch_info.get("global_batch_size"),
                            loss_scale_factor=self.config.global_batch_info.get("loss_scale_factor"),
                        )
                        loss_compute_time = time.perf_counter() - loss_compute_start
                        stage_wall_time_totals["timing_s/update_actor/loss_compute"] += loss_compute_time

                        vopd_metrics["self_distillation/empty_target_batch"] = self_distillation_mask.sum().item() == 0
                        micro_batch_metrics.update(vopd_metrics)

                        if policy_fallback_mask is not None and policy_fallback_mask.any().item():
                            if advantages is None:
                                raise ValueError(
                                    "Mixed SDPO/GRPO fallback requires advantages for samples without teacher images."
                                )
                            policy_loss_fn = get_policy_loss_fn("vanilla")
                            grpo_loss, grpo_metrics = policy_loss_fn(
                                old_log_prob=old_log_prob,
                                log_prob=log_prob,
                                advantages=advantages,
                                response_mask=response_mask * policy_fallback_mask.unsqueeze(1),
                                loss_agg_mode=loss_agg_mode,
                                config=self.config,
                                rollout_is_weights=rollout_is_weights,
                            )
                            pg_loss = vopd_loss + grpo_loss
                            micro_batch_metrics.update(
                                {f"actor/policy_fallback/{key.split('/', 1)[1]}": value for key, value in grpo_metrics.items()}
                            )
                        else:
                            grpo_loss = None
                            pg_loss = vopd_loss
                    else:
                        # gpg -> verl.trainer.ppo.core_algos.compute_policy_loss_gpg
                        # clip_cov -> verl.trainer.ppo.core_algos.compute_policy_loss_clip_cov
                        policy_loss_fn = get_policy_loss_fn(loss_mode)

                        # Compute policy loss (any function is expected to return 2 values)
                        pg_loss, pg_metrics = policy_loss_fn(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            loss_agg_mode=loss_agg_mode,
                            config=self.config,
                            rollout_is_weights=rollout_is_weights,
                        )
                        micro_batch_metrics.update(pg_metrics)

                    # Skip if using bypass_mode loss (metrics already computed in pg_metrics)
                    rollout_log_prob = model_inputs.get("rollout_log_probs", None)
                    if loss_mode != "bypass_mode" and rollout_log_prob is not None:
                        # Compute metrics using CURRENT policy π_θ vs π_rollout
                        # Tracks evolving off-policy gap as π_θ updates during mini-batch training
                        from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs

                        rollout_corr_metrics = compute_rollout_corr_metrics_from_logprobs(
                            log_prob=log_prob,
                            rollout_log_prob=rollout_log_prob,
                            response_mask=response_mask,
                        )
                        micro_batch_metrics.update(rollout_corr_metrics)

                    policy_loss = pg_loss
                    # MATE's distillation coefficient applies to both the actor
                    # update and the Router gradient graph.
                    if mate_opd_enabled:
                        policy_loss = policy_loss * self_distillation_cfg.gamma
                    if calculate_entropy and entropy is not None:
                        entropy_agg = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        micro_batch_metrics["actor/entropy"] = entropy_agg.detach().item()
                        if entropy_coeff != 0:
                            policy_loss -= entropy_agg * entropy_coeff

                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] += kl_loss.detach().item() * loss_scale_factor
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * loss_scale_factor
                    else:
                        loss = policy_loss * loss_scale_factor
                    backward_start = time.perf_counter()
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if self_distillation_enabled:
                        backward_time = time.perf_counter() - backward_start
                        stage_wall_time_totals["timing_s/update_actor/backward"] += backward_time

                    metrics["actor/pg_loss"] += pg_loss.detach().item() * loss_scale_factor
                    if self_distillation_enabled:
                        metrics["actor/vopd_loss"] += vopd_loss.detach().item() * loss_scale_factor
                        metrics["actor/vopd_loss_weighted"] += vopd_loss.detach().item() * loss_scale_factor
                        if ce_fallback_enabled:
                            metrics["actor/gated_opd_ce_loss"] += vopd_loss.detach().item() * loss_scale_factor
                        if target_calibration_enabled:
                            metrics["actor/calibrated_opd_loss"] += vopd_loss.detach().item() * loss_scale_factor
                        if grpo_loss is not None:
                            metrics["actor/grpo_loss"] += grpo_loss.detach().item() * loss_scale_factor
                    append_to_dict(metrics, micro_batch_metrics)

                optimizer_step_start = time.perf_counter()
                grad_norm = self._optimizer_step()
                if self_distillation_enabled:
                    optimizer_step_time = time.perf_counter() - optimizer_step_start
                if torch.isfinite(grad_norm).item():
                    did_update = True
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                if self_distillation_enabled:
                    stage_wall_time_totals["timing_s/update_actor/optimizer_step"] += optimizer_step_time
                append_to_dict(metrics, mini_batch_metrics)
        if mate_opd_enabled:
            router_cfg = getattr(self.config, "router", None)
            outer_enabled = bool(getattr(router_cfg, "bilevel_enabled", False))
            router_interval = max(int(getattr(router_cfg, "outer_interval", 1)), 1)
            should_run_outer = (
                outer_enabled
                and self.router_optimizer is not None
                and self._current_global_steps is not None
                and self._current_global_steps % router_interval == 0
                and getattr(self, "_mate_router_has_trusted_sample", True)
            )
            if should_run_outer:
                for batch_idx, outer_batch in outer_batches.items():
                    outer_batch = outer_batch.to(get_device_id())
                    outer_inputs = {
                        **outer_batch.batch,
                        **outer_batch.non_tensor_batch,
                        "pad_token_id": pad_token_id,
                    }
                    if bool(getattr(router_cfg, "meta_student_enabled", False)):
                        # Teacher evidence affects the student only through the
                        # differentiable inner OPD update. The outer objective is
                        # the updated student's CE on the fixed answer tokens.
                        inner_batch = inner_batches_by_idx[batch_idx].to(get_device_id())
                        inner_inputs = {**inner_batch.batch, **inner_batch.non_tensor_batch, "pad_token_id": pad_token_id}
                        mate_outer_metrics.update(self._update_mate_opd_outer_meta(
                            inner_inputs=inner_inputs,
                            outer_inputs=outer_inputs,
                            temperature=temperature,
                            self_distillation_cfg=self_distillation_cfg,
                            micro_batch_size=self.config.ppo_micro_batch_size_per_gpu,
                        ))
                    else:
                        raise RuntimeError("MATE bilevel mode requires meta_student_enabled; detached outer surrogate is disabled")
                metrics.update(mate_outer_metrics)
                router_grad_norm = self._step_router_optimizer(max_norm=self.config.grad_clip)
                metrics.update(getattr(self, "_mate_router_gradient_metrics", {}))
                if router_grad_norm is not None:
                    metrics["mate_opd/router_outer_grad_norm"] = router_grad_norm.item()
        self.actor_optimizer.zero_grad()
        if self_distillation_enabled and distill_dump_chunks:
            self._dump_self_distillation_log_probs(
                meta_info=data.meta_info,
                self_distillation_cfg=self_distillation_cfg,
                dump_chunks=distill_dump_chunks,
            )
        if did_update:
            teacher_update_start = time.perf_counter()
            self._update_teacher()
            if self_distillation_enabled:
                # A MATE-OPD integration supplies Router evidence through a dedicated
                # embedding-level path; the baseline VOPD EMA update remains unchanged.
                if mate_opd_enabled and not bool(getattr(router_cfg, "bilevel_enabled", False)):
                    router_interval = max(int(getattr(router_cfg, "outer_interval", 1)), 1)
                    if self.router_optimizer is not None and self._current_global_steps is not None:
                        if self._current_global_steps % router_interval == 0:
                            router_grad_norm = self._step_router_optimizer(max_norm=self.config.grad_clip)
                            if router_grad_norm is not None:
                                metrics["mate_opd/router_grad_norm"] = router_grad_norm.item()
                metrics.update(mate_outer_metrics)
                stage_wall_time_totals["timing_s/update_actor/teacher_ema_update"] += (
                    time.perf_counter() - teacher_update_start
                )
        if self_distillation_enabled:
            for key, total_time in stage_wall_time_totals.items():
                metrics[key] = Metric(aggregation=AggregationType.MAX, value=total_time)
        metric_keys_to_keep_unreduced = set(stage_wall_time_totals.keys()) if stage_wall_time_totals is not None else set()
        local_metrics_to_reduce = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, list) or (isinstance(value, Metric) and key not in metric_keys_to_keep_unreduced)
        }
        if local_metrics_to_reduce:
            reduced_local_metrics = reduce_metrics(local_metrics_to_reduce)
            metrics.update(reduced_local_metrics)
        return metrics
