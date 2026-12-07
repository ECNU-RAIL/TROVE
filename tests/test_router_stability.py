"""Real Router under correlated/large features and the production outer update."""
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from test_causal_outer_opd import case

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stable_router_test", ROOT / "verl/models/vision_router.py")
router_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(router_module)
Router = router_module.QuestionImageRelationalRouter


def test_uniform_row_bias_shifts_gate_logits_without_token_centering():
    torch.manual_seed(7)
    router = Router(4, 6, hidden_dim=8, relational_lambda=.5).double()
    visual = torch.randn(1, 8, 4, dtype=torch.float64)
    question = torch.randn(1, 6, dtype=torch.float64)
    grid = torch.tensor([[1, 2, 4]])
    before = router(visual, question, grid)
    with torch.no_grad():
        router.rel_row_embed.weight.add_(2.0)
    after = router(visual, question, grid)
    logit_shift = torch.logit(after) - torch.logit(before)
    torch.testing.assert_close(logit_shift, torch.full_like(logit_shift, 1.0), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("scale", [0.1, 1.0, 3.0, 100.0])
def test_512_dim_correlated_features_do_not_kill_gate_or_gradient(scale):
    torch.manual_seed(0)
    router = Router(1152, 4096, hidden_dim=512)
    visual = torch.randn(1, 1, 1152) + .1 * torch.randn(1, 512, 1152)
    question = torch.randn(1, 4096)
    grid = torch.tensor([[1, 16, 32]])
    baseline = router(visual * .1, question, grid).detach()
    mask = router(visual * scale, question, grid)
    assert (mask > .01).all() and (mask < .99).all()
    torch.testing.assert_close(mask, baseline, atol=1e-4, rtol=1e-4)
    mask.mean().backward()
    assert router.proj_u.weight.grad.double().norm() > 1e-5
    stats = router.last_diagnostics
    assert stats["router_zero_fraction"] == 0 and stats["router_one_fraction"] == 0
    assert stats["router_sigmoid_derivative_mean"] > .01
    assert all(isinstance(value, float) for value in stats.values())
    assert mask.std(dim=-1, unbiased=False).min().item() > 0.001


def test_full_router_through_production_opd_adamw_outer_has_nonzero_gradient():
    actor, _, teacher, sd, inner, outer, _, _ = case()
    torch.manual_seed(0)
    router = Router(1152, 4096, hidden_dim=512)
    visual = 3 * (torch.randn(1, 1, 1152) + .1 * torch.randn(1, 512, 1152))
    question = torch.randn(1, 4096)
    projection = nn.Linear(1152, 1, bias=False)

    def teacher_forward(model_inputs, router_requires_grad=True, evidence_enabled=True, **kwargs):
        with torch.set_grad_enabled(router_requires_grad):
            mask = router(visual, question, torch.tensor([[1, 16, 32]]))
            evidence = router_module.build_router_evidence(mask, visual, projection, visual_rms=torch.ones(1))
            if not evidence_enabled:
                evidence = torch.zeros_like(evidence)
            logits = teacher(evidence.mean(1).double())
            logps = logits.log_softmax(-1).unsqueeze(1)
        return {"all_logps": logps, "log_probs": logps.gather(-1, model_inputs["responses"][..., None]).squeeze(-1)}, {}

    actor._forward_mate_opd_teacher = teacher_forward
    metrics = actor._update_mate_opd_outer_meta_impl(inner, outer, 1., sd, 1)
    gradients = [p.grad for p in router.parameters()] + [projection.weight.grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert torch.stack([g.double().norm() for g in gradients]).norm() > 1e-5
    assert metrics["mate_opd/outer_on_prob"] != metrics["mate_opd/outer_off_prob"]
    assert teacher.weight.grad is None


def test_normalized_router_retains_second_derivatives():
    torch.manual_seed(18)
    router = Router(4, 5, hidden_dim=8, relational_lambda=0).double()
    inputs = (torch.randn(1, 3, 4, dtype=torch.float64, requires_grad=True),
              torch.randn(1, 5, dtype=torch.float64, requires_grad=True))
    assert torch.autograd.gradgradcheck(router, inputs, fast_mode=True)


def test_evidence_monitor_measures_actual_merged_residual_without_changing_it():
    evidence = torch.tensor([[[2., 2.], [0., 0.], [4., 4.], [2., 2.]]], requires_grad=True)
    before = evidence.detach().clone()
    reference_rms = torch.tensor([2.])
    stats = router_module.evidence_strength_metrics(evidence, reference_rms, merge_area=2)
    # Merged residual is [[1,1],[3,3]]; RMS=sqrt(5). Compare to original image RMS=2.
    assert stats["evidence_merged_rms"] == pytest.approx(5**.5)
    assert stats["evidence_to_visual_rms"] == pytest.approx(5**.5 / 2)
    half = router_module.evidence_strength_metrics(evidence / 2, reference_rms, merge_area=2)
    assert half["evidence_to_visual_rms"] == pytest.approx(stats["evidence_to_visual_rms"] / 2)
    zero = router_module.evidence_strength_metrics(evidence * 0, reference_rms, merge_area=2)
    assert zero["evidence_to_visual_rms"] == 0
    torch.testing.assert_close(evidence, before)
    assert evidence.grad is None and all(isinstance(v, float) for v in stats.values())


def test_gate_still_controls_overall_evidence_strength():
    torch.manual_seed(19)
    visual = torch.randn(1, 8, 4)
    projection = nn.Linear(4, 6, bias=False)
    mask = torch.full((1, 8), .2, requires_grad=True)
    original = router_module.build_router_evidence(mask, visual, projection, visual_rms=torch.ones(1))
    doubled = router_module.build_router_evidence(mask * 2, visual, projection, visual_rms=torch.ones(1))
    torch.testing.assert_close(doubled, original * 2)
    original.square().sum().backward()
    assert mask.grad.abs().sum() > 0
