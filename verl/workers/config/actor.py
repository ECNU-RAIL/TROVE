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

from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING

from verl.base_config import BaseConfig
from verl.trainer.config import CheckpointConfig
from verl.utils.profiler.config import ProfilerConfig

from .engine import FSDPEngineConfig, McoreEngineConfig
from .model import HFModelConfig
from .optimizer import OptimizerConfig

__all__ = [
    "RouterConfig",
    "SelfDistillationConfig",
    "PolicyLossConfig",
    "RouterReplayConfig",
    "ActorConfig",
    "FSDPActorConfig",
    "McoreActorConfig",
]


@dataclass
class RouterConfig(BaseConfig):
    """Configuration for the trainable Router in MATE-OPD.

    Args:
        enabled (bool): Whether to enable the Router.
        hidden_dim (int): Common projection dimension for Router.
        router_temperature (float): Temperature for sigmoid normalization.
        relational_lambda (float): Weight for 2-D relational offset bias.
        outer_lr (float): Learning rate for Router outer update.
        inner_lr (float): Learning rate for virtual student inner update.
        outer_interval (int): Perform outer Router update every N actor updates.
        evidence_scale (float): Scaling factor for Router evidence magnitude.
        max_relative_distance (int): Maximum relative distance for 2-D position embeddings.
        use_gradient_checkpointing (bool): Whether to use gradient checkpointing for Router.
        bilevel_enabled (bool): Whether to run the bilevel Router update.
        bilevel_mode (str): ``higher_order`` uses the unwrapped functional meta-student; ``first_order`` is disabled for MATE.
        outer_batch_fraction (float): Fraction of each minibatch reserved for the outer split.
    """

    enabled: bool = False
    hidden_dim: int = 512
    router_temperature: float = 1.0
    relational_lambda: float = 0.1
    outer_lr: float = 1e-4
    inner_lr: float = 1e-3
    outer_interval: int = 1
    evidence_scale: float = 1.0
    max_relative_distance: int = 32
    use_gradient_checkpointing: bool = False
    bilevel_enabled: bool = False
    bilevel_mode: str = "first_order"
    outer_batch_fraction: float = 0.5
    meta_student_enabled: bool = False
    # Compare matched virtual OPD updates with Router evidence on versus E=0.
    causal_outer_enabled: bool = False
    meta_update_mode: str = "functional_adamw"
    meta_sync_every: int = 1
    meta_gdn_recompute: bool = True
    meta_gdn_block_size: int = 256
    meta_activation_cpu_offload: bool = True
    meta_activation_pin_memory: bool = False
    meta_activation_max_host_gib: float = 196.0
    meta_activation_host_fraction: float = 0.95

    def __post_init__(self):
        import math
        if self.meta_gdn_block_size < 64 or self.meta_gdn_block_size % 64:
            raise ValueError("router.meta_gdn_block_size must be a positive multiple of 64")
        if not math.isfinite(self.meta_activation_max_host_gib) or self.meta_activation_max_host_gib < 0:
            raise ValueError("router.meta_activation_max_host_gib must be finite and nonnegative")
        if not math.isfinite(self.meta_activation_host_fraction) or not 0 < self.meta_activation_host_fraction < 1:
            raise ValueError("router.meta_activation_host_fraction must be between 0 and 1")
        if self.hidden_dim <= 0:
            raise ValueError(f"router.hidden_dim must be positive, got {self.hidden_dim}")
        if self.router_temperature <= 0:
            raise ValueError(f"router.router_temperature must be positive, got {self.router_temperature}")
        if self.relational_lambda < 0:
            raise ValueError(f"router.relational_lambda must be non-negative, got {self.relational_lambda}")
        if self.outer_lr <= 0:
            raise ValueError(f"router.outer_lr must be positive, got {self.outer_lr}")
        if self.inner_lr <= 0:
            raise ValueError(f"router.inner_lr must be positive, got {self.inner_lr}")
        if self.outer_interval <= 0:
            raise ValueError(f"router.outer_interval must be positive, got {self.outer_interval}")
        if self.max_relative_distance <= 0:
            raise ValueError(f"router.max_relative_distance must be positive, got {self.max_relative_distance}")
        if self.bilevel_mode not in ("first_order", "higher_order", "auto"):
            raise ValueError(
                "router.bilevel_mode must be one of ['first_order', 'higher_order', 'auto'], "
                f"got {self.bilevel_mode}"
            )
        if self.meta_update_mode not in ("functional_adamw",):
            raise ValueError(f"router.meta_update_mode must be 'functional_adamw', got {self.meta_update_mode}")
        if self.meta_student_enabled and not self.bilevel_enabled:
            raise ValueError("router.meta_student_enabled requires router.bilevel_enabled=True")
        if self.causal_outer_enabled and not (self.bilevel_enabled and self.meta_student_enabled):
            raise ValueError("router.causal_outer_enabled requires bilevel_enabled and meta_student_enabled")
        if not 0.0 < self.outer_batch_fraction < 1.0:
            raise ValueError(
                f"router.outer_batch_fraction must be in (0,1), got {self.outer_batch_fraction}"
            )


@dataclass
class SelfDistillationConfig(BaseConfig):
    """Configuration for self-distillation loss.

    Args:
        Distillation is enabled when policy_loss.loss_mode is "vopd".
        full_logit_distillation (bool): Whether to use full-logit KL distillation.
        teacher_reliability_enabled (bool): Weight OPD by detached GT-prefix Teacher support using fixed 2*c^2.
        teacher_ce_fallback_enabled (bool): Use first-answer-token CE instead of OPD when Teacher support <= 0.5.
        answer_target_calibration_enabled (bool): Calibrate the first-answer Teacher target using detached Student support.
        alpha (float): KL interpolation coefficient. 0.0=forward KL, 1.0=reverse KL, in-between=JSD.
        gamma (float): Weight applied to the SDPO loss.
        success_reward_threshold (float): Minimum sequence reward to be considered successful.
        teacher_regularization (str): Teacher regularization mode. Options: "ema", "trust-region", "progressive".
        teacher_update_rate (float): EMA update rate for teacher weights, or trust-region mixing coefficient.
        teacher_update_interval (Optional[int]): Hard-sync the teacher to the current student every N actor updates
            when teacher_regularization="progressive".
        distillation_topk (Optional[int]): If set, use top-k logits for distillation.
        distillation_add_tail (bool): Whether to add a tail bucket for top-k distillation.
        max_reprompt_len (int): Maximum length of the reprompted prompt.
        reprompt_truncation (str): Truncation method for the reprompted prompt (recommended to use "right" or "error").
        dont_reprompt_on_self_success (bool): Whether to not reprompt on self-success.
        remove_thinking_from_demonstration (bool): Whether to remove <think>...</think> tags from successful demonstrations before reprompting.
        is_clip (Optional[float]): Clip value for distillation IS ratio; None disables IS weighting.
        reprompt_template (str): Template for reprompting. Uses {prompt}, {solution}, {feedback} placeholders.
        solution_template (str): Template for formatting solution section. Uses {successful_previous_attempt} placeholder.
        feedback_template (str): Template for formatting feedback section. Uses {feedback_raw} placeholder.
        include_environment_feedback (bool): Whether to include environment feedback in reprompting for wrong attempts.
        environment_feedback_only_without_solution (bool): If True, only use feedback when no solution is available (ignore feedback when solution exists).
        reprompt_template_feedback (str): Template for reprompting with feedback but no solution.
        reprompt_template_feedback_solution (str): Template for reprompting with both feedback and solution.
        teacher_always_on (bool): Whether to distill every sample directly from a teacher input instead of selecting successful samples by reward.
        teacher_model_source (str): Teacher source. Options: "legacy", "current" or "fixed".
        teacher_model_path (Optional[str]): Fixed teacher model path when teacher_model_source="fixed".
        teacher_image_key (Optional[str]): Dataset column holding teacher-side images for multimodal distillation.
        fallback_to_policy_loss_on_missing_teacher (bool): When teacher_always_on=True, fall back to vanilla
            policy loss for samples whose teacher_image_key column is empty.
        log_prob_dump_dir (Optional[str]): Optional directory used to dump student/teacher log-prob tensors for each step.
    """

    full_logit_distillation: bool = True
    teacher_reliability_enabled: bool = False
    teacher_ce_fallback_enabled: bool = False
    answer_target_calibration_enabled: bool = False
    alpha: float = 0.0
    gamma: float = 1.0
    success_reward_threshold: float = 1.0
    teacher_regularization: str = "ema"
    teacher_update_rate: float = 0.05
    teacher_update_interval: Optional[int] = None
    distillation_topk: Optional[int] = None
    distillation_add_tail: bool = True
    max_reprompt_len: int = 10240
    reprompt_truncation: str = "right"
    dont_reprompt_on_self_success: bool = False
    remove_thinking_from_demonstration: bool = False
    is_clip: Optional[float] = None
    reprompt_template: str = (
        "{prompt}{solution}{feedback}\n\n"
        "Correctly solve the original question.\n"
    )
    solution_template: str = (
        "\n"
        "Correct solution:\n\n"
        "{successful_previous_attempt}\n\n"
    )
    feedback_template: str = (
        "\n"
        "The following is feedback from your unsuccessful earlier attempt:\n\n"
        "{feedback_raw}\n\n"
    )
    include_environment_feedback: bool = False
    environment_feedback_only_without_solution: bool = False
    teacher_always_on: bool = False
    teacher_model_source: str = "legacy"
    teacher_model_path: Optional[str] = None
    teacher_image_key: Optional[str] = None
    teacher_prompt_mode: Optional[str] = None
    privileged_teacher_enabled: bool = False
    trove_enabled: bool = False
    trove_evidence_source: str = "crop"
    trove_gate: str = "learned"
    trove_outer: str = "full"
    trove_shared_questions: bool = False
    privileged_include_answer: bool = True
    privileged_dataset_fingerprint: Optional[str] = None
    answer_hint_template: str = (
        "\n\nHere is a reference solution to this problem:\n"
        "{answer}\n\n"
        "After understanding the reference solution, please try to solve this problem using your own approach below:\n"
    )
    fallback_to_policy_loss_on_missing_teacher: bool = False
    log_prob_dump_dir: Optional[str] = None

    def __post_init__(self):
        if self.trove_enabled:
            if self.privileged_teacher_enabled or self.teacher_prompt_mode is not None:
                raise ValueError("TROVE teacher prompts cannot include privileged text")
            if self.trove_evidence_source not in {"crop", "original", "both"}:
                raise ValueError("Invalid TROVE evidence source")
            if self.trove_gate not in {"learned", "equal", "similarity", "no_query"}:
                raise ValueError("Invalid TROVE token weighting")
            if self.trove_outer not in {"full", "ce_only", "contrast_only", "pre_update", "joint"}:
                raise ValueError("Invalid TROVE outer objective")
        if self.privileged_teacher_enabled:
            if not self.teacher_image_key:
                raise ValueError("Crop/text Teacher requires teacher_image_key=bbox_images")
            if self.teacher_prompt_mode is not None or self.teacher_reliability_enabled or self.teacher_ce_fallback_enabled or self.answer_target_calibration_enabled:
                raise ValueError("Crop/text Teacher requires ordinary OPD without legacy answer-hint/calibration branches")
        if self.answer_target_calibration_enabled:
            if self.teacher_reliability_enabled or self.teacher_ce_fallback_enabled:
                raise ValueError("Answer calibration replaces reliability weighting and CE fallback")
            if not self.full_logit_distillation or self.distillation_topk is not None or self.alpha != 1.0:
                raise ValueError("Answer calibration requires full-vocabulary reverse KL (alpha=1)")
        if self.teacher_ce_fallback_enabled and (
            not self.teacher_reliability_enabled or not self.full_logit_distillation or self.distillation_topk is not None
        ):
            raise ValueError("Teacher CE fallback requires reliability weighting and full-vocabulary OPD")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"self_distillation.alpha must be in [0,1], got {self.alpha}")
        if self.gamma < 0.0:
            raise ValueError(f"self_distillation.gamma must be non-negative, got {self.gamma}")
        valid_teacher_regularization = ["ema", "trust-region", "progressive"]
        if self.teacher_regularization not in valid_teacher_regularization:
            raise ValueError(
                "self_distillation.teacher_regularization must be one of "
                f"{valid_teacher_regularization}, got {self.teacher_regularization}"
            )
        if not 0.0 <= self.teacher_update_rate <= 1.0:
            raise ValueError(
                f"self_distillation.teacher_update_rate must be in [0,1], got {self.teacher_update_rate}"
            )
        if self.teacher_update_interval is not None and self.teacher_update_interval <= 0:
            raise ValueError(
                "self_distillation.teacher_update_interval must be a positive integer "
                f"when set, got {self.teacher_update_interval}"
            )
        if self.distillation_topk is not None and self.distillation_topk <= 0:
            raise ValueError(
                f"self_distillation.distillation_topk must be a positive integer, got {self.distillation_topk}"
            )
        if self.is_clip is not None and self.is_clip <= 0:
            raise ValueError(f"self_distillation.is_clip must be positive, got {self.is_clip}")
        if self.teacher_prompt_mode is not None and self.teacher_prompt_mode != "answer_hint":
            raise ValueError(
                f"self_distillation.teacher_prompt_mode must be None or 'answer_hint', got {self.teacher_prompt_mode}"
            )
        if self.teacher_always_on and not self.teacher_image_key and self.teacher_prompt_mode != "answer_hint":
            raise ValueError(
                "self_distillation.teacher_image_key is required when teacher_always_on=True "
                "(unless teacher_prompt_mode='answer_hint')"
            )
        valid_teacher_model_source = ["legacy", "current", "fixed"]
        if self.teacher_model_source not in valid_teacher_model_source:
            raise ValueError(
                "self_distillation.teacher_model_source must be one of "
                f"{valid_teacher_model_source}, got {self.teacher_model_source}"
            )
        if self.teacher_model_source == "fixed" and not self.teacher_model_path:
            raise ValueError("self_distillation.teacher_model_path is required when teacher_model_source='fixed'")
        if self.teacher_regularization == "progressive":
            if self.teacher_model_source != "legacy":
                raise ValueError(
                    "self_distillation.teacher_regularization='progressive' requires "
                    "teacher_model_source='legacy'"
                )
            if self.teacher_update_interval is None:
                raise ValueError(
                    "self_distillation.teacher_update_interval is required when "
                    "teacher_regularization='progressive'"
                )


@dataclass
class RouterReplayConfig(BaseConfig):
    """Configuration for router replay in MoE models.

    This configuration controls the routing behavior for Mixture of Experts (MoE) models,
    allowing for deterministic training through route recording and replay.

    Args:
        mode (str): Router replay mode. Options: 'disabled', 'R2', 'R3'.
            - 'disabled': No router replay functionality
            - 'R2': Use Router Replay routing strategy
            - 'R3': Use Rollout Router Replay routing strategy
        record_file (Optional[str]): File path to save recorded routing decisions.
            Required when mode is 'record', 'R2', or 'R3'.
        replay_file (Optional[str]): File path to load recorded routing decisions for replay.
            Required when mode is 'replay'.
    """

    mode: str = "disabled"
    record_file: Optional[str] = None
    replay_file: Optional[str] = None

    def __post_init__(self):
        """Validate router replay configuration."""
        valid_modes = ["disabled", "R2", "R3"]
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid router_replay mode: {self.mode}. Must be one of {valid_modes}")


@dataclass
class PolicyLossConfig(BaseConfig):
    """Configuration for policy loss computation.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        loss_mode (str): Loss function mode. Options: 'vanilla', 'clip-cov', 'kl-cov', 'gpg', 'vopd'.
        clip_cov_ratio (float): Ratio of tokens to be clipped for clip-cov loss.
        clip_cov_lb (float): Lower bound for clip-cov loss.
        clip_cov_ub (float): Upper bound for clip-cov loss.
        kl_cov_ratio (float): Ratio of tokens to be applied KL penalty for kl-cov loss.
        ppo_kl_coef (float): KL divergence penalty coefficient.
    """

    loss_mode: str = "vanilla"
    clip_cov_ratio: float = 0.0002
    clip_cov_lb: float = 1.0
    clip_cov_ub: float = 5.0
    kl_cov_ratio: float = 0.0002
    ppo_kl_coef: float = 0.1


@dataclass
class ActorConfig(BaseConfig):
    """Configuration for actor model training.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy. Must be specified.
        ppo_mini_batch_size (int): Mini-batch size for PPO training.
        ppo_micro_batch_size (Optional[int]): Micro-batch size for PPO training.
            If None, uses ppo_micro_batch_size_per_gpu.
        ppo_micro_batch_size_per_gpu (Optional[int]): Micro-batch size per GPU for PPO training.
        use_dynamic_bsz (bool): Whether to use dynamic batch sizing.
        ppo_max_token_len_per_gpu (int): Maximum token length per GPU for PPO training.
        clip_ratio (float): PPO clipping ratio for policy loss.
        clip_ratio_low (float): Lower bound for PPO clipping ratio.
        clip_ratio_high (float): Upper bound for PPO clipping ratio.
        policy_loss (PolicyLossConfig): Configuration for policy loss computation.
        clip_ratio_c (float): Clipping ratio for critic loss.
        loss_agg_mode (str): Loss aggregation mode. Options: 'token-mean', 'sample-mean'.
        loss_scale_factor (Optional[int]): Scale factor for 'seq-mean-token-sum-norm' loss aggregation mode.
            If None, uses response_length. Set to a constant to ensure consistent normalization.
        entropy_coeff (float): Entropy coefficient for regularization.
        tau_pos (float): Positive tau for SAPO smoothing (>= 1.0 keeps rewards stable).
        tau_neg (float): Negative tau for SAPO smoothing (> tau_pos for asymmetry).
        use_kl_loss (bool): Whether to use KL divergence loss.
        use_torch_compile (bool): Whether to use torch.compile for optimization.
        kl_loss_coef (float): KL divergence loss coefficient.
        kl_loss_type (str): Type of KL loss to use.
        ppo_epochs (int): Number of PPO epochs per training step.
        shuffle (bool): Whether to shuffle data during training.
        checkpoint (CheckpointConfig): Configuration for checkpointing.
        optim (OptimizerConfig): Configuration for optimizer.
        use_fused_kernels (bool): Whether to use custom fused kernels (e.g., FlashAttention, fused MLP).
        data_loader_seed (int): Seed for data loader. If None, uses global seed.
        router_replay (RouterReplayConfig): Configuration for router replay in MoE models.
    """

    _mutable_fields = BaseConfig._mutable_fields | {
        "ppo_mini_batch_size",
        "ppo_micro_batch_size",
        "ppo_micro_batch_size_per_gpu",
        "ppo_infer_micro_batch_size_per_gpu",
        "engine",
        "model_config",
    }

    strategy: str = MISSING
    ppo_mini_batch_size: int = 256
    ppo_micro_batch_size: Optional[int] = None  # deprecate
    ppo_micro_batch_size_per_gpu: Optional[int] = None
    ppo_infer_micro_batch_size_per_gpu: Optional[int] = None
    use_dynamic_bsz: bool = False
    ppo_max_token_len_per_gpu: int = 16384
    ppo_infer_max_token_len_per_gpu: int = 16384
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    freeze_vision_tower: bool = False
    policy_loss: PolicyLossConfig = field(default_factory=PolicyLossConfig)
    clip_ratio_c: float = 3.0
    loss_agg_mode: str = "token-mean"
    loss_scale_factor: Optional[int] = None
    entropy_coeff: float = 0
    tau_pos: float = 1.0
    tau_neg: float = 1.05
    calculate_entropy: bool = False
    use_kl_loss: bool = False
    # Whether to enable PrefixGrouper-based shared-prefix forward
    use_prefix_grouper: bool = False
    use_torch_compile: bool = True
    kl_loss_coef: float = 0.001
    kl_loss_type: str = "low_var_kl"
    ppo_epochs: int = 1
    shuffle: bool = False
    data_loader_seed: int = 1
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    use_fused_kernels: bool = False
    profiler: ProfilerConfig = field(default_factory=ProfilerConfig)
    engine: BaseConfig = field(default_factory=BaseConfig)
    rollout_n: int = MISSING  # must be override by sampling config
    model_config: HFModelConfig = field(default_factory=BaseConfig)
    router_replay: RouterReplayConfig = field(default_factory=RouterReplayConfig)
    self_distillation: SelfDistillationConfig = field(default_factory=SelfDistillationConfig)
    router: RouterConfig = field(default_factory=RouterConfig)

    # Store global batch info for loss aggregation:
    # dp_size: data parallel size
    # batch_num_tokens: number of valid tokens in global batch
    # global_batch_size: global batch size
    global_batch_info: dict = field(default_factory=dict)

    def __post_init__(self):
        """Validate actor configuration parameters."""
        assert self.strategy != MISSING
        assert self.rollout_n != MISSING
        if not self.use_dynamic_bsz:
            if self.ppo_micro_batch_size is not None and self.ppo_micro_batch_size_per_gpu is not None:
                raise ValueError(
                    "[actor] You have set both 'actor.ppo_micro_batch_size' AND 'actor.ppo_micro_batch_size_per_gpu'. "
                    "Please remove 'actor.ppo_micro_batch_size' because only '*_ppo_micro_batch_size_per_gpu' is "
                    "supported (the former is deprecated)."
                )
            else:
                assert not (self.ppo_micro_batch_size is None and self.ppo_micro_batch_size_per_gpu is None), (
                    "[actor] Please set at least one of 'actor.ppo_micro_batch_size' or "
                    "'actor.ppo_micro_batch_size_per_gpu' if use_dynamic_bsz is not enabled."
                )

        valid_loss_agg_modes = [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ]
        if self.loss_agg_mode not in valid_loss_agg_modes:
            raise ValueError(f"Invalid loss_agg_mode: {self.loss_agg_mode}")

    def validate(self, n_gpus: int, train_batch_size: int, model_config: dict = None):
        """Validate actor configuration with runtime parameters."""
        if not self.use_dynamic_bsz:
            if train_batch_size < self.ppo_mini_batch_size:
                raise ValueError(
                    f"train_batch_size ({train_batch_size}) must be >= "
                    f"actor.ppo_mini_batch_size ({self.ppo_mini_batch_size})"
                )

        if self.router.enabled:
            model_type = None
            if model_config is not None:
                model_type = getattr(model_config, "model_type", None)
                if model_type is None and isinstance(model_config, dict):
                    model_type = model_config.get("model_type")
            if model_type is not None and model_type not in ["qwen3_5", "qwen3_5_moe"]:
                raise ValueError(
                    f"Router is only supported for qwen3_5/qwen3_5_moe models, got {model_type}."
                )
            if self.policy_loss.loss_mode not in ["mate_opd", "vopd"]:
                raise ValueError(
                    f"Router requires policy_loss.loss_mode='mate_opd' or 'vopd', got {self.policy_loss.loss_mode}"
                )

        if not self.use_dynamic_bsz:
            sp_size = getattr(self, "ulysses_sequence_parallel_size", 1)
            if self.ppo_micro_batch_size is not None:
                if self.ppo_mini_batch_size % self.ppo_micro_batch_size != 0:
                    raise ValueError(
                        f"ppo_mini_batch_size ({self.ppo_mini_batch_size}) must be divisible by "
                        f"ppo_micro_batch_size ({self.ppo_micro_batch_size})"
                    )
                if self.ppo_micro_batch_size * sp_size < n_gpus:
                    raise ValueError(
                        f"ppo_micro_batch_size ({self.ppo_micro_batch_size}) * "
                        f"ulysses_sequence_parallel_size ({sp_size}) must be >= n_gpus ({n_gpus})"
                    )

    @staticmethod
    def _check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        """Validate mutually exclusive micro batch size configuration options."""
        param = "ppo_micro_batch_size"
        param_per_gpu = f"{param}_per_gpu"

        if mbs is None and mbs_per_gpu is None:
            raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

        if mbs is not None and mbs_per_gpu is not None:
            raise ValueError(
                f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
            )


@dataclass
class McoreActorConfig(ActorConfig):
    """Configuration for Megatron actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'megatron' for Megatron parallelism.
        load_weight (bool): Whether to load model weights from checkpoint.
        megatron (dict[str, Any]): Configuration for Megatron parallelism settings.
        profile (dict[str, Any]): Configuration for profiling settings.
    """

    strategy: str = "megatron"
    load_weight: bool = True
    megatron: McoreEngineConfig = field(default_factory=McoreEngineConfig)
    profile: dict[str, Any] = field(default_factory=dict)
    use_rollout_log_probs: bool = False

    def __post_init__(self):
        """Validate FSDP actor configuration parameters."""
        super().__post_init__()
        self.engine = self.megatron


@dataclass
class FSDPActorConfig(ActorConfig):
    """Configuration for FSDP actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'fsdp' for Fully Sharded Data Parallel.
        grad_clip (float): Gradient clipping threshold.
        ulysses_sequence_parallel_size (int): [DEPRECATED] Ulysses sequence parallel size for long sequences.
        entropy_from_logits_with_chunking (bool): Whether to compute entropy from logits
            with chunking for memory efficiency.
        entropy_checkpointing (bool): Whether to use gradient checkpointing for entropy computation.
        fsdp_config (dict[str, Any]): Configuration for FSDP settings.
        use_remove_padding (bool): Whether to remove padding tokens in inputs during training
    """

    strategy: str = "fsdp"
    grad_clip: float = 1.0
    ulysses_sequence_parallel_size: int = 1
    entropy_from_logits_with_chunking: bool = False
    entropy_checkpointing: bool = False
    fsdp_config: FSDPEngineConfig = field(default_factory=FSDPEngineConfig)
    use_remove_padding: bool = False
    use_rollout_log_probs: bool = False
    calculate_sum_pi_squared: bool = False
    sum_pi_squared_checkpointing: bool = False

    def __post_init__(self):
        """Validate FSDP actor configuration parameters."""
        super().__post_init__()
        self.engine = self.fsdp_config

        # backward compatibility
        if self.ulysses_sequence_parallel_size > 1:
            self.fsdp_config.ulysses_sequence_parallel_size = self.ulysses_sequence_parallel_size

    def validate(self, n_gpus: int, train_batch_size: int, model_config: dict = None):
        """Validate FSDP actor configuration with runtime parameters."""
        super().validate(n_gpus, train_batch_size, model_config)

        if self.strategy in {"fsdp", "fsdp2"} and self.ulysses_sequence_parallel_size > 1:
            if model_config and not model_config.get("use_remove_padding", False):
                raise ValueError(
                    "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
                )
