"""Exercise probability contrast, answer masks and Router hypergradients."""
import copy
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from test_reliable_opd_actor import production_actor, load_file


def case(causal=True, router_value=.3, dropout=False):
    actor = production_actor()()
    student = nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        student.weight.copy_(torch.tensor([[.2], [-.1]], dtype=torch.float64))
    actor.meta_student_module = student
    actor._meta_base_optimizer_state = {"weight": {
        "step": torch.tensor(3.), "exp_avg": torch.full_like(student.weight, .02),
        "exp_avg_sq": torch.full_like(student.weight, .03),
    }}
    actor._meta_base_param_groups = [{"params": ["weight"], "lr": .02,
        "betas": (.9, .999), "eps": .1, "weight_decay": .01}]
    actor.config = SimpleNamespace(grad_clip=1., loss_agg_mode="token-mean",
        router=SimpleNamespace(causal_outer_enabled=causal), global_batch_info={})
    router = nn.Parameter(torch.tensor(router_value, dtype=torch.float64))
    teacher = nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        teacher.weight.copy_(torch.tensor([[-1.], [1.]], dtype=torch.float64))
    teacher.requires_grad_(False)
    actor._router_parameters = lambda: [router]
    actor._log_mate_meta_memory = lambda _: None
    calls = []
    student_calls = []

    def student_forward(inputs, functional_params=None, **kwargs):
        x = torch.ones(inputs["responses"].shape[0], 1, dtype=torch.float64)
        if dropout:
            x = torch.nn.functional.dropout(x, .2, training=True)
        student_calls.append((functional_params is not None, x.clone(), torch.is_grad_enabled()))
        logits = (torch.func.functional_call(student, functional_params, (x,))
                  if functional_params is not None else student(x))
        lp = logits.log_softmax(-1).unsqueeze(1)
        return {"all_logps": lp, "log_probs": lp.gather(-1, inputs["responses"][..., None]).squeeze(-1)}

    def teacher_forward(model_inputs, router_requires_grad=True, evidence_enabled=True, **kwargs):
        calls.append((evidence_enabled, router_requires_grad))
        with torch.set_grad_enabled(router_requires_grad):
            evidence = router.reshape(1, 1) if evidence_enabled else torch.zeros(1, 1, dtype=router.dtype)
            lp = teacher(evidence).log_softmax(-1).unsqueeze(1)
        return {"all_logps": lp, "log_probs": lp.gather(-1, model_inputs["responses"][..., None]).squeeze(-1)}, {}

    actor._forward_micro_batch = student_forward
    actor._forward_mate_opd_teacher = teacher_forward
    sd = SimpleNamespace(full_logit_distillation=True, distillation_topk=None, alpha=1.,
        is_clip=None, gamma=1., teacher_reliability_enabled=False,
        teacher_ce_fallback_enabled=False, answer_target_calibration_enabled=False)
    inner = {"input_ids": torch.tensor([[0, 0]]), "responses": torch.tensor([[0]]),
        "response_mask": torch.ones(1, 1), "teacher_input_ids": torch.tensor([[0, 0]]),
        "teacher_attention_mask": torch.ones(1, 2), "teacher_position_ids": torch.arange(2)[None],
        "teacher_response_start_idx": torch.tensor([1])}
    outer = {"gt_input_ids": torch.tensor([[0, 1]]), "gt_attention_mask": torch.ones(1, 2),
        "gt_position_ids": torch.arange(2)[None], "gt_responses": torch.tensor([[1]]),
        "gt_response_mask": torch.ones(1, 1), "gt_answer_mask": torch.ones(1, 1),
        "gt_response_start_idx": torch.tensor([1])}
    return actor, router, teacher, sd, inner, outer, calls, student_calls


def run_case(**kwargs):
    actor, router, teacher, sd, inner, outer, calls, student_calls = case(**kwargs)
    before = actor.meta_student_module.weight.detach().clone()
    state = copy.deepcopy(actor._meta_base_optimizer_state)
    metrics = actor._update_mate_opd_outer_meta_impl(inner, outer, 1., sd, 1)
    torch.testing.assert_close(actor.meta_student_module.weight, before)
    for key, value in state["weight"].items():
        torch.testing.assert_close(actor._meta_base_optimizer_state["weight"][key], value)
    assert teacher.weight.grad is None
    return metrics, router.grad, calls, student_calls


def test_two_branches_plain_opd_same_snapshot_and_exact_objective():
    metrics, grad, calls, forwards = run_case()
    assert calls == [(False, False), (True, True)]
    on, off = metrics["mate_opd/outer_on_ce"], metrics["mate_opd/outer_off_ce"]
    p_on, p_off = metrics["mate_opd/outer_on_prob"], metrics["mate_opd/outer_off_prob"]
    assert p_on == pytest.approx(math.exp(-on))  # one answer token in this fixture
    assert p_off == pytest.approx(math.exp(-off))
    assert metrics["mate_opd/outer_loss"] == pytest.approx(on + math.log1p(math.exp(p_off - p_on)))
    assert metrics["mate_opd/causal_effect"] == pytest.approx(p_on - p_off)
    assert metrics["mate_opd/causal_ce_effect"] == pytest.approx(off - on)
    assert "mate_opd/causal_grad_multiplier" not in metrics
    assert metrics["mate_opd/inner_opd_loss"] == pytest.approx(.10013097114785169)
    assert forwards[1][2] is False  # off outer evaluation builds no graph
    assert grad is not None and torch.isfinite(grad) and grad.abs() > 1e-6


def test_router_hypergradient_matches_finite_difference_and_ce_multiplier():
    metrics, gradient, _, _ = run_case()
    eps = 1e-5
    upper = run_case(router_value=.3+eps)[0]["mate_opd/outer_loss"]
    lower = run_case(router_value=.3-eps)[0]["mate_opd/outer_loss"]
    assert gradient.item() == pytest.approx((upper-lower)/(2*eps), rel=1e-6, abs=1e-9)
    _, ce_grad, _, _ = run_case(causal=False)
    p_on, p_off = metrics["mate_opd/outer_on_prob"], metrics["mate_opd/outer_off_prob"]
    weight = 1 + p_on * torch.sigmoid(torch.tensor(p_off - p_on))
    torch.testing.assert_close(gradient, ce_grad * weight.double(), rtol=1e-6, atol=1e-9)
    assert not torch.isclose(gradient, ce_grad, rtol=1e-3, atol=1e-9), "Probability contrast must backpropagate"


def test_off_branch_is_router_independent_and_randomness_is_matched():
    torch.manual_seed(10)
    one, _, _, calls = run_case(dropout=True)
    torch.testing.assert_close(calls[0][1], calls[2][1])
    torch.testing.assert_close(calls[1][1], calls[3][1])
    torch.manual_seed(10)
    two, _, _, _ = run_case(router_value=1.3, dropout=True)
    assert one["mate_opd/outer_off_ce"] == two["mate_opd/outer_off_ce"]
    assert one["mate_opd/outer_off_prob"] == two["mate_opd/outer_off_prob"]


def test_answer_probability_ignores_eos_padding_and_supports_multiple_tokens():
    # Correct letter A (.2), EOS (.9), masked padding (-inf); next row has
    # a two-token answer (.6 * .5), then EOS (.7).
    lp = torch.tensor([[math.log(.2), math.log(.9), -float("inf")],
                       [math.log(.6), math.log(.5), math.log(.7)]], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 0, 0], [1, 1, 0]])
    response_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    p, valid = production_actor()._mate_answer_probability(lp, mask, response_mask)
    torch.testing.assert_close(p, torch.tensor([.2, .3], dtype=torch.float64))
    assert valid.tolist() == [1, 1]
    gradient = torch.autograd.grad(p.sum(), lp)[0]
    torch.testing.assert_close(gradient, torch.tensor([[.2, 0, 0], [.3, .3, 0]], dtype=torch.float64))


@pytest.mark.parametrize("mask", [torch.tensor([[0, 0]]), torch.tensor([[1, 2]]), torch.tensor([[1, 1]])])
def test_answer_mask_is_required_and_cannot_include_padding(mask):
    with pytest.raises(ValueError, match="answer"):
        production_actor()._mate_answer_probability(torch.zeros(1, 2), mask, torch.tensor([[1, 0]]))


def test_missing_answer_mask_fails_before_virtual_forward():
    actor, _, _, sd, inner, outer, calls, _ = case()
    del outer["gt_answer_mask"]
    with pytest.raises(ValueError, match="gt_answer_mask"):
        actor._update_mate_opd_outer_meta_impl(inner, outer, 1., sd, 1)
    assert calls == []


def test_branch_averages_answer_probabilities_before_contrast_and_keeps_ce_mask():
    actor, _, _, sd, inner, outer, _, _ = case()
    outer = {key: value.repeat(2, 1) if value.ndim == 2 else value.repeat(2) for key, value in outer.items()}
    outer.update(gt_responses=torch.tensor([[1, 0], [1, 0]]),
                 gt_response_mask=torch.ones(2, 2), gt_answer_mask=torch.tensor([[1, 0], [1, 0]]))
    forward = actor._forward_micro_batch
    # Keep real inner loss/AdamW, provide known outer likelihoods at the forward boundary.
    def with_known_outer(inputs, functional_params=None, **kwargs):
        if functional_params is None:
            return forward(inputs, **kwargs)
        return {"log_probs": torch.tensor([[.2, .9], [.8, .1]], dtype=torch.float64).log()}
    actor._forward_micro_batch = with_known_outer
    params = dict(actor.meta_student_module.named_parameters())
    ce, probability, _ = actor._mate_virtual_opd_branch(params, actor._meta_base_optimizer_state,
        actor._meta_base_param_groups, inner, outer, 1., sd, 2, evidence_enabled=False)
    assert probability.item() == pytest.approx(.5)  # not geometric mean .4; not EOS-inclusive
    assert ce.item() == pytest.approx(-math.log(.2 * .9 * .8 * .1) / 4)
    assert not probability.requires_grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_probability_is_finite_with_extreme_logits_and_low_precision(dtype):
    logits = torch.tensor([[[-1000., 0.], [1., -1.]]], dtype=dtype, requires_grad=True)
    lp = logits.log_softmax(-1)[..., 0]
    p, _ = production_actor()._mate_answer_probability(lp, torch.tensor([[1, 0]]), torch.ones(1, 2))
    grad = torch.autograd.grad(p.sum(), logits)[0]
    assert p.dtype == torch.float32 and torch.isfinite(p).all() and torch.isfinite(grad).all()


@pytest.mark.parametrize("option", ["teacher_reliability_enabled", "teacher_ce_fallback_enabled", "answer_target_calibration_enabled"])
def test_causal_mode_rejects_old_inner_modifications(option):
    actor, _, _, sd, inner, outer, _, _ = case()
    setattr(sd, option, True)
    with pytest.raises(ValueError, match="ordinary OPD"):
        actor._update_mate_opd_outer_meta_impl(inner, outer, 1., sd, 1)


def test_default_launch_config_enables_zero_evidence_outer_and_plain_opd():
    from pathlib import Path
    import yaml
    root = Path(__file__).parents[1]
    cfg = yaml.safe_load((root / "verl/trainer/config/mate_opd.yaml").read_text())
    actor = cfg["actor_rollout_ref"]["actor"]
    assert actor["router"].get("causal_outer_enabled") is True
    for key in ("teacher_reliability_enabled", "teacher_ce_fallback_enabled", "answer_target_calibration_enabled"):
        assert actor["self_distillation"][key] is False
