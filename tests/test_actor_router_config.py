"""Regression tests for recursive Router configuration instantiation."""

from pathlib import Path

import pytest

hydra = pytest.importorskip("hydra")
from hydra import compose, initialize_config_dir
from hydra.errors import InstantiationException

from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import FSDPActorConfig, RouterConfig


_CONFIG_DIR = Path(__file__).parents[1] / "verl" / "trainer" / "config"


def _compose(name: str, *overrides: str):
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def test_trove_recursively_instantiates_router_config():
    config = _compose("trove")
    assert config.actor_rollout_ref.model.override_config.attn_implementation == "sdpa"
    assert config.actor_rollout_ref.rollout.enable_prefix_caching is False
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.disable_hybrid_kv_cache_manager is False
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.gdn_prefill_backend == "triton"
    actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)

    assert isinstance(actor_config, FSDPActorConfig)
    assert isinstance(actor_config.router, RouterConfig)
    assert actor_config.router.enabled is True
    assert actor_config.router.bilevel_enabled is True
    assert actor_config.router.bilevel_mode == "higher_order"
    assert actor_config.router.relational_lambda == 0.5
    assert actor_config.policy_loss.loss_mode == "mate_opd"

    actor_config.validate(8, 16, {"model_type": "qwen3_5"})


def test_vopd_uses_disabled_typed_router_config():
    config = _compose("vopd", "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1")
    actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)

    assert isinstance(actor_config, FSDPActorConfig)
    assert isinstance(actor_config.router, RouterConfig)
    assert actor_config.router.enabled is False


def test_router_config_validation_is_applied_during_instantiation():
    config = _compose("mate_opd", "actor_rollout_ref.actor.router.router_temperature=0")

    with pytest.raises(InstantiationException, match="router.router_temperature must be positive"):
        omega_conf_to_dataclass(config.actor_rollout_ref.actor)


def test_mate_ref_teacher_build_receives_gradient_checkpointing_setting():
    source = (_CONFIG_DIR.parent.parent / "workers" / "fsdp_workers.py").read_text(encoding="utf-8")
    ref_call_start = source.index("self.ref_module_fsdp = self._build_model_optimizer(")
    ref_call_end = source.index("\n            )[0]", ref_call_start)
    ref_call = source[ref_call_start:ref_call_end]
    assert "enable_gradient_checkpointing=self.config.model.get(\"enable_gradient_checkpointing\", False)" in ref_call


def test_mate_teacher_enables_checkpoint_layers_after_eval_freeze():
    source = (_CONFIG_DIR.parent.parent / "workers" / "fsdp_workers.py").read_text(encoding="utf-8")
    freeze_start = source.index("self.actor.teacher_module.eval()")
    freeze_end = source.index("\n\n        if self._is_actor:", freeze_start)
    freeze_block = source[freeze_start:freeze_end]
    assert "if self._mate_enabled and self.config.model.get(\"enable_gradient_checkpointing\", False):" in freeze_block
    assert "if getattr(module, \"gradient_checkpointing\", False):" in freeze_block
    assert "module.training = True" in freeze_block
