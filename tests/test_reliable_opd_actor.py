"""Run the production GT probe and virtual update with small CPU models."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
from torch import nn

ROOT = Path(__file__).parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def production_actor():
    reliability = load_file("reliable_actor_helpers", "verl/workers/teacher_reliability.py")
    updates = load_file("reliable_actor_updates", "verl/workers/meta_update.py")
    namespace = {
        "torch": torch, "nn": nn, "Optional": Optional, "time": __import__("time"),
        "compute_teacher_reliability": reliability.compute_teacher_reliability,
        "sample_nll": updates.sample_nll, "clip_grad_global_norm": updates.clip_grad_global_norm,
        "functional_adamw_step": updates.functional_adamw_step,
        "get_device_id": lambda: "cpu",
    }
    loss_tests = load_file("reliable_actor_loss_loader", "tests/test_reliable_opd_loss.py")
    namespace["compute_self_distillation_loss"] = loss_tests.load_production_loss()
    tree = ast.parse((ROOT / "verl/workers/actor/dp_actor.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DataParallelPPOActor")
    wanted = {"_gt_ce_inputs", "_split_model_inputs", "_probe_mate_teacher_reliability",
              "_cache_mate_teacher_reliability", "_mate_question_summary",
              "_mate_first_answer_targets", "_mate_any_trusted_teacher", "_step_router_optimizer",
              "_validate_mate_one_step_inner", "_update_mate_opd_outer_meta_impl",
              "_mate_virtual_opd_branch", "_validate_mate_causal_config", "_mate_answer_probability"}
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    for method in cls.body:
        # Only bypass the CUDA placement guard. Run the rest of the real meta
        # algorithm, loss, clipping and functional AdamW unchanged on CPU.
        if method.name == "_update_mate_opd_outer_meta_impl":
            method.body = [n for n in method.body if not (
                isinstance(n, ast.If) and ast.unparse(n.test) == "meta_device.type != 'cuda'"
            )]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "production_reliable_actor", "exec"), namespace)
    return namespace["DataParallelPPOActor"]


def gt_batch():
    return {
        "input_ids": torch.ones(1, 7, dtype=torch.long),
        "responses": torch.ones(1, 4, dtype=torch.long),
        "response_mask": torch.ones(1, 4),
        "gt_input_ids": torch.tensor([[9, 8, 0, 0, 0]]),
        "gt_attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
        "gt_position_ids": torch.arange(5).reshape(1, 5),
        "gt_responses": torch.tensor([[0, 0, 0]]),
        "gt_response_mask": torch.tensor([[1, 1, 0]]),
        "gt_answer_mask": torch.tensor([[1, 1, 0]]),
        "gt_response_start_idx": torch.tensor([2]),
        "gt_multi_modal_inputs": ["GT image"],
        "multi_modal_inputs": ["rollout image"],
    }


def test_gt_probe_uses_gt_response_mask_image_and_prefix_without_grad():
    actor = production_actor()()
    batch = gt_batch()
    def teacher_forward(**kwargs):
        assert kwargs["router_requires_grad"] is False
        assert not torch.is_grad_enabled()
        model_inputs, teacher_inputs = kwargs["model_inputs"], kwargs["teacher_inputs"]
        assert model_inputs["multi_modal_inputs"] == ["GT image"]
        assert teacher_inputs["input_ids"].shape[1] == 5
        assert model_inputs["response_mask"].shape == teacher_inputs["responses"].shape
        return {"all_logps": torch.tensor([[[.8, .2], [.2, .8], [.001, .999]]]).log()}, {}
    actor._forward_mate_opd_teacher = teacher_forward
    score, weight = actor._probe_mate_teacher_reliability(batch, temperature=1.0)
    torch.testing.assert_close(score, torch.tensor([.4]))
    torch.testing.assert_close(weight, torch.tensor([.32]))
    assert not weight.requires_grad
    assert "gt_input_ids" in batch  # No mutation of the original rollout inputs.


def test_missing_gt_fails_explicitly_instead_of_silently_using_weight_one():
    actor = production_actor()()
    with pytest.raises(RuntimeError, match="missing fields"):
        actor._probe_mate_teacher_reliability({"responses": torch.ones(1, 2)}, temperature=1.0)


@pytest.mark.parametrize("eos_probability", [0.001, 0.999])
@pytest.mark.parametrize("answer_probabilities,expected_c", [
    ([.05, .6, .2, .05, .1], .75),
    ([.05, .2, .6, .05, .1], .25),
    # The strongest competitor can be outside the A/B/C/D options.
    ([.05, .2, .1, .05, .6], .25),
])
def test_choice_reliability_reads_answer_distribution_and_ignores_eos(
    eos_probability, answer_probabilities, expected_c,
):
    actor = production_actor()()
    batch = gt_batch()
    batch["gt_responses"] = torch.tensor([[1, 4, 0]])  # B, EOS, padding
    batch["gt_answer_mask"] = torch.tensor([[1, 0, 0]])
    original_mask = batch["gt_response_mask"].clone()

    def teacher_forward(**kwargs):
        assert kwargs["router_requires_grad"] is False
        assert not torch.is_grad_enabled()
        torch.testing.assert_close(kwargs["model_inputs"]["response_mask"], original_mask)
        return {"all_logps": torch.tensor([[
            answer_probabilities,
            [1 - eos_probability, 0., 0., 0., eos_probability],
            [float("nan")] * 5,
        ]]).log()}, {}

    actor._forward_mate_opd_teacher = teacher_forward
    score, weight = actor._probe_mate_teacher_reliability(batch, temperature=1.)
    torch.testing.assert_close(score, torch.tensor([expected_c]))
    torch.testing.assert_close(weight, torch.tensor([2 * expected_c ** 2]))
    assert not score.requires_grad and not weight.requires_grad
    # The separate outer CE continues to train both the answer and EOS.
    torch.testing.assert_close(actor._gt_ce_inputs(batch)["response_mask"], original_mask)


def test_reliability_rejects_missing_answer_mask_before_teacher_forward():
    actor = production_actor()()
    batch = gt_batch()
    del batch["gt_answer_mask"]
    actor._forward_mate_opd_teacher = lambda **kwargs: pytest.fail("must fail before Teacher forward")
    with pytest.raises(RuntimeError, match="gt_answer_mask"):
        actor._probe_mate_teacher_reliability(batch, temperature=1.)


class Batch:
    """Minimal transport boundary for cache tests, not a replacement loss/model."""
    def __init__(self, tensors, non_tensors=None):
        self.batch = tensors
        self.non_tensor_batch = non_tensors or {}
    def split(self, size):
        count = self.batch["responses"].shape[0]
        return [Batch({k: v[start:start+size] for k, v in self.batch.items()})
                for start in range(0, count, size)]
    def to(self, device):
        return self


def test_cached_weights_follow_sample_order_and_can_amplify_above_one():
    actor = production_actor()()
    probs = torch.tensor([.8, .2, 1.0])
    def probe(part, temperature):
        c = probs[part["responses"][:, 0].long()]
        return c, 2 * c.square()
    actor._probe_mate_teacher_reliability = probe
    batch = Batch({"responses": torch.tensor([[0], [1], [2]])})
    actor._cache_mate_teacher_reliability(batch, 1.0, micro_batch_size=2)
    torch.testing.assert_close(batch.batch["teacher_reliability_scores"], torch.tensor([.8, .2, 1.0]))
    torch.testing.assert_close(batch.batch["teacher_reliability_weights"], torch.tensor([1.28, .08, 2.0]))


@pytest.mark.parametrize("weight", [0.08, 1.28])
@pytest.mark.parametrize("is_clip,global_token_count", [(None, None), (2.0, None), (None, 2)])
@pytest.mark.parametrize("mode", ["weighted", "gated", "calibrated"])
def test_actual_meta_update_is_ce_only_and_keeps_frozen_teacher_router_path(
    weight, is_clip, global_token_count, mode,
):
    ce_fallback = mode == "gated"
    calibration = mode == "calibrated"
    actor = production_actor()()
    student = nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        student.weight.copy_(torch.tensor([[.2], [-.1]], dtype=torch.float64))
    actor.meta_student_module = student
    actor._meta_base_optimizer_state = {}
    actor._meta_base_param_groups = [{"params": ["weight"], "lr": .02,
                                     "betas": (.9, .999), "eps": .1, "weight_decay": 0.0}]
    actor.config = SimpleNamespace(grad_clip=1., loss_agg_mode="token-mean",
                                  router=SimpleNamespace(outer_intervention_enabled=True),
                                  global_batch_info={"batch_num_tokens": global_token_count})
    router = nn.Parameter(torch.tensor(.3, dtype=torch.float64))
    teacher = nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        teacher.weight.copy_(torch.tensor([[-1.], [1.]], dtype=torch.float64))
    teacher.requires_grad_(False)
    actor._router_parameters = lambda: [router]
    actor._log_mate_meta_memory = lambda stage: None
    actor._probe_mate_teacher_reliability = lambda *args, **kwargs: pytest.fail("cached weights must be reused")
    def student_forward(inputs, module=None, functional_params=None, **kwargs):
        x = torch.ones(inputs["responses"].shape[0], 1, dtype=torch.float64)
        logits = (torch.func.functional_call(student, functional_params, (x,))
                  if functional_params is not None else student(x))
        all_logps = logits.log_softmax(-1).unsqueeze(1)
        return {"all_logps": all_logps,
                "log_probs": all_logps.gather(-1, inputs["responses"][..., None]).squeeze(-1)}
    def teacher_forward(model_inputs, **kwargs):
        all_logps = teacher(router.reshape(1, 1)).log_softmax(-1).unsqueeze(1)
        return {"all_logps": all_logps,
                "log_probs": all_logps.gather(-1, model_inputs["responses"][..., None]).squeeze(-1)}, {}
    actor._forward_micro_batch = student_forward
    actor._forward_mate_opd_teacher = teacher_forward
    sd = SimpleNamespace(full_logit_distillation=True, distillation_topk=None, alpha=1.0,
                         is_clip=is_clip, gamma=1., teacher_reliability_enabled=not calibration,
                         teacher_ce_fallback_enabled=ce_fallback, answer_target_calibration_enabled=calibration)
    inner = {"input_ids": torch.tensor([[0, 0]]), "responses": torch.tensor([[0]]),
             "response_mask": torch.ones(1, 1), "old_log_probs": torch.full((1, 1), -10.),
             "teacher_input_ids": torch.tensor([[0, 0]]),
             "teacher_attention_mask": torch.ones(1, 2), "teacher_position_ids": torch.arange(2)[None],
             "teacher_response_start_idx": torch.tensor([1]),
             "teacher_reliability_scores": torch.tensor([(weight / 2) ** .5]),
             "gt_responses": torch.tensor([[1, 0]]), "gt_answer_mask": torch.tensor([[1, 0]]),
             "teacher_reliability_weights": torch.tensor([weight])}
    outer = {"gt_input_ids": torch.tensor([[0, 1]]), "gt_attention_mask": torch.ones(1, 2),
             "gt_position_ids": torch.arange(2)[None], "gt_responses": torch.tensor([[1]]),
             "gt_response_mask": torch.ones(1, 1), "gt_response_start_idx": torch.tensor([1])}
    before = student.weight.detach().clone()
    metrics = actor._update_mate_opd_outer_meta_impl(inner, outer, 1.0, sd, micro_batch_size=1)
    assert metrics["mate_opd/outer_loss"] == pytest.approx(metrics["mate_opd/after_gt_ce"])
    uses_ce = ce_fallback and weight <= .5
    expected = (torch.nn.functional.cross_entropy(student.weight[:, 0][None], torch.tensor([1])).item()
                if uses_ce else 0.10013097114785169 * weight) / (global_token_count or 1)
    if calibration:
        ps = student.weight[:, 0].detach().softmax(-1)
        pt = teacher(router.detach().reshape(1, 1)).detach().softmax(-1)[0]
        a = (1 - ps[1]) / 2
        q = a * pt + (1 - a) * torch.tensor([0., 1.], dtype=torch.float64)
        expected = (ps * (ps.log() - q.log())).sum().item() / (global_token_count or 1)
    assert metrics["mate_opd/inner_opd_loss"] == pytest.approx(expected, rel=1e-5)
    assert torch.isfinite(router.grad).all()
    if uses_ce:
        assert router.grad == 0
    else:
        assert router.grad.abs() > 1e-6
    assert teacher.weight.grad is None
    torch.testing.assert_close(student.weight, before)


def test_all_ce_router_skip_preserves_existing_adam_momentum_and_weights():
    actor = production_actor()()
    parameter = nn.Parameter(torch.tensor(.3))
    optimizer = torch.optim.AdamW([parameter], lr=.02, weight_decay=.1)
    parameter.square().backward()
    optimizer.step()
    before = parameter.detach().clone()
    moment = optimizer.state[parameter]["exp_avg"].clone()
    step = optimizer.state[parameter]["step"].clone()
    actor._router_parameters = lambda: [parameter]
    actor.router_optimizer = optimizer
    actor._mate_router_has_trusted_sample = False
    assert actor._step_router_optimizer(1.) is None
    torch.testing.assert_close(parameter, before)
    torch.testing.assert_close(optimizer.state[parameter]["exp_avg"], moment)
    torch.testing.assert_close(optimizer.state[parameter]["step"], step)
    assert parameter.grad is None


def test_local_ce_rank_participates_if_any_peer_has_trusted_teacher(monkeypatch):
    actor = production_actor()()
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    called = []
    def all_reduce(value, op):
        called.append(op)
        assert value.item() == 0
        value.fill_(1)  # Other rank has a trusted sample.
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    assert actor._mate_any_trusted_teacher(torch.tensor([.1, .5])) is True
    assert called == [torch.distributed.ReduceOp.MAX]


def test_router_question_summary_excludes_left_padding_and_future_answers():
    actor = production_actor()()
    padded = torch.tensor([[[1000., 1000.], [2., 4.], [4., 8.], [900., 900.]]], requires_grad=True)
    plain = torch.tensor([[[2., 4.], [4., 8.], [700., 700.]]], requires_grad=True)
    a = actor._mate_question_summary(padded, torch.tensor([[0, 1, 1, 1]]), torch.tensor([3]))
    b = actor._mate_question_summary(plain, torch.ones(1, 3), torch.tensor([2]))
    torch.testing.assert_close(a, torch.tensor([[3., 6.]]))
    torch.testing.assert_close(a, b)
    assert not a.requires_grad


def test_one_step_meta_mode_rejects_multiple_actual_optimizer_steps():
    actor = production_actor()()
    actor.config = SimpleNamespace(ppo_mini_batch_size=2)
    actor._validate_mate_one_step_inner([0, 1])
    with pytest.raises(ValueError, match="one PPO minibatch"):
        actor._validate_mate_one_step_inner([0, 1, 2])
