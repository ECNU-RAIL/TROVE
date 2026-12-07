"""Bound evidence amplitude before gating, preserving true first/second derivatives."""
import pytest
import torch
from torch import nn

from test_router_stability import router_module
from test_mate_probability_precision import TinyTeacher, teacher_actor
from types import SimpleNamespace as NS


def build(mask, projected, reference, scale=1.):
    return router_module.build_router_evidence(mask, projected, nn.Identity(), evidence_scale=scale, visual_rms=reference)


def rms(value):
    return value.square().mean(dim=(1, 2)).sqrt()


def test_160x_residual_is_aligned_before_gate():
    projected = torch.full((1, 8, 6), 80.)
    reference = torch.tensor([.25])
    mask = torch.full((1, 8), .5, requires_grad=True)
    evidence = build(mask, projected, reference)
    torch.testing.assert_close(evidence, torch.full_like(evidence, .125))
    assert (rms(evidence) / reference).item() == pytest.approx(.5)
    evidence.sum().backward()
    assert mask.grad.abs().sum() > 0


def test_alignment_is_per_image_and_independent_of_other_batch_members():
    torch.manual_seed(40)
    projected = torch.randn(2, 8, 6) * torch.tensor([1., 1000.])[:, None, None]
    reference = torch.tensor([.25, .75])
    mask = torch.ones(2, 8)
    result = build(mask, projected, reference)
    torch.testing.assert_close(rms(result), reference, rtol=1e-5, atol=1e-6)
    for i in range(2):
        torch.testing.assert_close(result[i:i+1], build(mask[i:i+1], projected[i:i+1], reference[i:i+1]))


def test_gates_and_configured_scale_remain_linear_and_zero_is_exact():
    torch.manual_seed(41)
    projected = torch.randn(2, 8, 6) * 90
    reference = torch.tensor([.25, .4])
    mask = torch.rand(2, 8) * .4
    evidence = build(mask, projected, reference)
    torch.testing.assert_close(build(2 * mask, projected, reference), 2 * evidence)
    torch.testing.assert_close(build(mask, projected, reference, .1), .1 * evidence)
    assert torch.count_nonzero(build(torch.zeros_like(mask), projected, reference)) == 0
    torch.testing.assert_close(rms(build(torch.ones_like(mask), projected, reference)), reference)


def test_cancelled_ungated_tokens_cannot_hide_a_large_gated_residual():
    # Normalizing mean(P) would divide by a near-zero number BEFORE the mask
    # breaks cancellation. Normalize the pre-merge P instead.
    projected = torch.tensor([[[100., -50.], [-100., 50.], [100., -50.], [-100., 50.]]])
    reference = torch.tensor([.25])
    mask = torch.tensor([[1., 0., 1., 0.]])
    evidence = build(mask, projected, reference)
    merged = evidence.reshape(1, 2, 2, 2).mean(2)
    assert rms(merged).item() <= reference.item()
    assert rms(merged).item() == pytest.approx(.125)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_production_monitor_after_arbitrary_gating_respects_reference_scale(dtype):
    torch.manual_seed(42)
    projected = (torch.randn(2, 128, 32) * 100).to(dtype)
    reference = torch.tensor([.25, .5])
    mask = torch.rand(2, 128)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        evidence = build(mask, projected, reference)
    assert evidence.dtype == torch.float32
    metrics = router_module.evidence_strength_metrics(evidence, reference, merge_area=4)
    assert 0 < metrics["evidence_to_visual_rms_max"] <= 1.00001


def test_reference_is_detached_but_projection_denominator_has_exact_derivatives():
    torch.manual_seed(43)
    projected = torch.randn(1, 4, 3, dtype=torch.float64, requires_grad=True)
    mask = torch.rand(1, 4, dtype=torch.float64, requires_grad=True)
    reference = torch.tensor([.25], dtype=torch.float64, requires_grad=True)
    fn = lambda p, m: build(m, p, reference)
    assert torch.autograd.gradcheck(fn, (projected, mask), fast_mode=True)
    assert torch.autograd.gradgradcheck(fn, (projected, mask), fast_mode=True)
    result = fn(projected, mask)
    result[..., 0].sum().backward()
    assert reference.grad is None
    assert projected.grad.abs().sum() > 0 and mask.grad.abs().sum() > 0


def test_zero_projection_has_finite_second_derivatives():
    projected = torch.zeros(1, 4, 3, dtype=torch.float64, requires_grad=True)
    mask = torch.full((1, 4), .5, dtype=torch.float64, requires_grad=True)
    result = build(mask, projected, torch.tensor([.25], dtype=torch.float64))
    grads = torch.autograd.grad(result.sum(), (projected, mask), create_graph=True)
    second = torch.autograd.grad(sum(g.sum() for g in grads), (projected, mask))
    assert torch.count_nonzero(result) == 0
    assert all(torch.isfinite(g).all() for g in (*grads, *second))


def test_zero_reference_produces_zero_evidence_and_missing_reference_fails():
    projected = torch.ones(1, 4, 3)
    mask = torch.ones(1, 4)
    assert torch.count_nonzero(build(mask, projected, torch.zeros(1))) == 0
    with pytest.raises(TypeError, match="visual_rms"):
        router_module.build_router_evidence(mask, projected, nn.Identity())


def test_reference_shape_and_values_are_validated():
    projected = torch.ones(2, 4, 3)
    mask = torch.ones(2, 4)
    with pytest.raises(ValueError, match="per image"):
        build(mask, projected, torch.ones(1))
    with pytest.raises(ValueError, match="nonnegative"):
        build(mask, projected, torch.tensor([-.1, .25]))


@pytest.mark.parametrize("requires_grad,on", [(True, True), (False, True), (False, False)])
def test_actual_teacher_path_aligns_large_projection_and_keeps_off_zero(monkeypatch, requires_grad, on):
    actor = teacher_actor(monkeypatch)
    actor.teacher_module = TinyTeacher()
    actor.actor_module = None
    actor.router = router_module.QuestionImageRelationalRouter(4, 6, hidden_dim=8)
    actor.router_evidence_proj = nn.Linear(4, 6, bias=False)
    with torch.no_grad():
        actor.router_evidence_proj.weight.mul_(1000.)
    actor.config = NS(router=NS(evidence_scale=1.))
    actor.device_name, actor.param_dtype = "cpu", torch.bfloat16
    teacher_inputs = dict(input_ids=torch.ones(1, 5, dtype=torch.long), attention_mask=torch.ones(1, 5),
                          position_ids=torch.arange(5)[None], response_start_idx=torch.tensor([3]),
                          responses=torch.tensor([[0, 1]]))
    model_inputs = dict(response_mask=torch.ones(1, 2), multi_modal_inputs={
        "pixel_values": torch.ones(4, 2), "image_grid_thw": torch.tensor([[1, 2, 2]])})
    result, metrics = actor._forward_mate_opd_teacher(model_inputs, teacher_inputs, 1., True,
                                                     router_requires_grad=requires_grad, evidence_enabled=on)
    if on:
        assert 0 < metrics["mate_opd/evidence_to_visual_rms"] <= 1.00001
    else:
        assert metrics["mate_opd/evidence_to_visual_rms"] == 0
    if requires_grad:
        result["all_logps"][..., 0].sum().backward()
        assert actor.router.proj_u.weight.grad.abs().sum() > 0
        assert actor.router_evidence_proj.weight.grad.abs().sum() > 0
