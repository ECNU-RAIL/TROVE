"""Small tests for MATE-OPD bilevel bookkeeping."""

import importlib.util
from pathlib import Path

import torch

_ROUTER_PATH = Path(__file__).parents[1] / "verl" / "models" / "vision_router.py"
_ROUTER_SPEC = importlib.util.spec_from_file_location("vision_router_for_bilevel_test", _ROUTER_PATH)
_ROUTER_MODULE = importlib.util.module_from_spec(_ROUTER_SPEC)
assert _ROUTER_SPEC.loader is not None
_ROUTER_SPEC.loader.exec_module(_ROUTER_MODULE)


def test_router_outer_objective_requires_grad_when_teacher_is_frozen():
    """A frozen teacher must still expose a grad path through Router evidence."""
    teacher = torch.nn.Linear(3, 3, bias=False)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    router = torch.nn.Linear(3, 1, bias=False)
    evidence_proj = torch.nn.Linear(3, 3, bias=False)
    tokens = torch.randn(2, 4, 3)
    weights = torch.sigmoid(router(tokens)).squeeze(-1)
    evidence = _ROUTER_MODULE.build_router_evidence(weights, tokens, evidence_proj, visual_rms=torch.ones(tokens.shape[0]))
    objective = teacher(evidence).square().mean()
    assert objective.requires_grad
    objective.backward()
    assert any(parameter.grad is not None for parameter in router.parameters())
    assert any(parameter.grad is not None for parameter in evidence_proj.parameters())


def test_first_order_outer_objective_keeps_router_gradient_path():
    """The detached meta scalar must not detach the OPD Router objective."""
    torch.manual_seed(11)
    teacher = torch.nn.Linear(3, 3, bias=False)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    router = torch.nn.Linear(3, 1, bias=False)
    evidence_proj = torch.nn.Linear(3, 3, bias=False)
    tokens = torch.randn(2, 4, 3)
    weights = torch.sigmoid(router(tokens)).squeeze(-1)
    evidence = _ROUTER_MODULE.build_router_evidence(weights, tokens, evidence_proj, visual_rms=torch.ones(tokens.shape[0]))
    teacher_logits = teacher(evidence)
    targets = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]])
    outer_vopd_loss = torch.nn.functional.cross_entropy(
        teacher_logits.reshape(-1, teacher_logits.shape[-1]), targets.reshape(-1)
    )

    meta_loss = torch.tensor(0.75, requires_grad=True)
    router_objective = meta_loss.detach() * outer_vopd_loss
    assert not meta_loss.detach().requires_grad
    assert router_objective.requires_grad
    router_objective.backward()

    for module in (router, evidence_proj):
        gradients = [parameter.grad for parameter in module.parameters()]
        assert all(gradient is not None for gradient in gradients)
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(torch.linalg.vector_norm(gradient) > 0 for gradient in gradients)
    assert all(parameter.grad is None for parameter in teacher.parameters())


def test_virtual_parameter_call_supports_unwrapped_module():
    # Keep this test independent of the full verl import graph: it verifies the
    # same torch.func contract used by DataParallelPPOActor._call_model.
    module = torch.nn.Linear(3, 2)
    params = {name: parameter.detach().clone().requires_grad_(True) for name, parameter in module.named_parameters()}
    inputs = torch.randn(4, 3)
    from torch.func import functional_call

    output = functional_call(module, (params, {}), (inputs,))
    loss = output.square().mean()
    gradients = torch.autograd.grad(loss, tuple(params.values()), create_graph=True)
    virtual = {
        name: parameter - 0.1 * gradient
        for (name, parameter), gradient in zip(params.items(), gradients, strict=True)
    }
    after = functional_call(module, (virtual, {}), (inputs,)).square().mean()
    meta_gradient = torch.autograd.grad(after, tuple(params.values()))
    assert after.isfinite()
    assert all(gradient is not None for gradient in meta_gradient)


def test_bilevel_split_is_disjoint():
    batch = torch.arange(10)
    outer_fraction = 0.4
    outer_size = max(1, min(len(batch) - 1, int(round(len(batch) * outer_fraction))))
    inner = batch[: len(batch) - outer_size]
    outer = batch[len(batch) - outer_size :]
    assert set(inner.tolist()).isdisjoint(set(outer.tolist()))
    assert len(inner) + len(outer) == len(batch)
