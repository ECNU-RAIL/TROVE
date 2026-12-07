"""Tests for the differentiable GT-CE meta-update primitives."""

import torch
import copy
import pytest
import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "meta_update_for_test", Path(__file__).parents[1] / "verl" / "workers" / "meta_update.py"
)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
functional_adamw_update = _MODULE.functional_adamw_update
functional_sgd_update = _MODULE.functional_sgd_update
mean_sample_nll = _MODULE.mean_sample_nll
masked_token_nll = _MODULE.masked_token_nll


def test_after_gt_ce_gradient_reaches_router_through_functional_sgd():
    student = torch.nn.Parameter(torch.tensor(0.0))
    router = torch.nn.Parameter(torch.tensor(0.5))
    teacher_logit = router * 2.0
    inner = (student - teacher_logit).square()
    (student_grad,) = torch.autograd.grad(inner, (student,), create_graph=True)
    fast = functional_sgd_update({"weight": student}, {"weight": student_grad}, 0.2)
    logits = torch.stack([fast["weight"], torch.zeros_like(fast["weight"])])
    after_ce = torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([0]))
    (router_grad,) = torch.autograd.grad(after_ce, (router,))
    assert torch.isfinite(router_grad)
    assert router_grad.abs() > 0
    assert student.grad is None


def test_functional_adamw_preserves_graph_and_shapes():
    router = torch.tensor(0.5, requires_grad=True)
    parameter = torch.tensor(0.0, requires_grad=True)
    gradient = (parameter - router).square()
    (grad,) = torch.autograd.grad(gradient, (parameter,), create_graph=True)
    fast, avg, avg_sq = functional_adamw_update(
        {"weight": parameter}, {"weight": grad}, {"weight": torch.zeros_like(parameter)},
        {"weight": torch.zeros_like(parameter)}, 0, 0.1, 0.9, 0.999, 1e-8, 0.01,
    )
    loss = fast["weight"].square()
    (router_grad,) = torch.autograd.grad(loss, (router,))
    assert torch.isfinite(router_grad)
    assert set(avg) == {"weight"} and set(avg_sq) == {"weight"}


def test_gt_ce_aggregation_is_token_and_sample_masked():
    log_probs = torch.log(torch.tensor([[0.5, 0.25], [0.8, 0.2]]))
    mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    token = masked_token_nll(log_probs, mask)
    sample = mean_sample_nll(log_probs, mask)
    assert torch.allclose(token, -(torch.log(torch.tensor(0.5)) + torch.log(torch.tensor(0.25)) + torch.log(torch.tensor(0.8))) / 3)
    assert torch.allclose(sample, (-(torch.log(torch.tensor(0.5)) + torch.log(torch.tensor(0.25))) / 2 - torch.log(torch.tensor(0.8))) / 2)


def test_named_adamw_matches_torch_groups_state_steps_and_unused_parameters():
    torch.manual_seed(7)
    params = {name: torch.nn.Parameter(torch.randn(3, dtype=torch.float64)) for name in ("a", "b", "c")}
    groups = [
        {"params": ["a", "c"], "lr": 0.032, "betas": (0.81, 0.93), "eps": 1e-5, "weight_decay": 0.2},
        {"params": ["b"], "lr": 0.006, "betas": (0.0, 0.8), "eps": 1e-7, "weight_decay": 0.4,
         "amsgrad": True, "maximize": True},
    ]
    real_params = {name: torch.nn.Parameter(parameter.detach().clone()) for name, parameter in params.items()}
    optimizer = torch.optim.AdamW([
        {**group, "params": [real_params[name] for name in group["params"]]} for group in groups
    ], foreach=False, fused=False)
    state = {}
    for index, (name, parameter) in enumerate(params.items()):
        state[name] = {"step": torch.tensor(float(2 + index)),
                       "exp_avg": torch.randn_like(parameter) * 0.2,
                       "exp_avg_sq": torch.rand_like(parameter) + 0.3}
        if name == "b":
            state[name]["max_exp_avg_sq"] = state[name]["exp_avg_sq"] + 0.1
        optimizer.state[real_params[name]] = copy.deepcopy(state[name])
    original_params = {name: parameter.detach().clone() for name, parameter in params.items()}
    source_state = state
    original_state = copy.deepcopy(state)
    fast = params
    for iteration in range(3):
        grads = {name: torch.randn_like(parameter) for name, parameter in params.items()}
        grads["c"] = None
        if iteration == 1:
            grads["a"] = None
        for name, parameter in real_params.items():
            parameter.grad = grads[name]
        optimizer.step()
        fast, state = _MODULE.functional_adamw_step(fast, grads, state, groups)
        for name, parameter in real_params.items():
            torch.testing.assert_close(fast[name], parameter, rtol=1e-12, atol=1e-12)
            for key, value in optimizer.state[parameter].items():
                torch.testing.assert_close(state[name][key], value, rtol=1e-12, atol=1e-12)
    for name, parameter in params.items():
        torch.testing.assert_close(parameter, original_params[name], rtol=0, atol=0)
        assert parameter.grad is None
    torch.testing.assert_close(state["c"]["step"], original_state["c"]["step"])
    for name, values in source_state.items():
        for key, value in values.items():
            torch.testing.assert_close(value, original_state[name][key], rtol=0, atol=0)


def _router_objective(router, *, learning_rate=0.04, clip=0.05):
    """Only teacher evidence sees Router; only updated student sees GT labels."""
    theta = torch.tensor([0.25, -0.4, 0.1], dtype=torch.float64, requires_grad=True)
    teacher_weights = torch.tensor([[1.2, -0.1], [-0.3, 0.6], [0.2, -0.8]], dtype=torch.float64)
    teacher_probs = (teacher_weights @ router).softmax(-1)
    log_student = theta.log_softmax(-1)
    inner = (log_student.exp() * (log_student - teacher_probs.log())).sum()
    gradient, = torch.autograd.grad(inner, theta, create_graph=True)
    gradients, _ = _MODULE.clip_grad_global_norm({"theta": gradient}, clip)
    fast, _ = _MODULE.functional_adamw_step(
        {"theta": theta}, gradients,
        {"theta": {"step": 7, "exp_avg": torch.tensor([0.03, -0.01, 0.02], dtype=torch.float64),
                   "exp_avg_sq": torch.tensor([0.005, 0.02, 0.013], dtype=torch.float64)}},
        [{"params": ["theta"], "lr": learning_rate, "betas": (0.7, 0.92), "eps": 1e-6,
          "weight_decay": 0.1}],
    )
    outer = torch.nn.functional.cross_entropy(fast["theta"].unsqueeze(0), torch.tensor([1]))
    return outer, theta, teacher_weights


def test_after_gt_ce_router_hypergradient_matches_directional_difference():
    router = torch.tensor([0.7, -0.2], dtype=torch.float64, requires_grad=True)
    direction = torch.tensor([0.6, -0.8], dtype=torch.float64)
    loss, student, teacher = _router_objective(router)
    hypergradient, = torch.autograd.grad(loss, router)
    h = 1e-5
    plus, _, _ = _router_objective(router.detach() + h * direction)
    minus, _, _ = _router_objective(router.detach() - h * direction)
    numeric = (plus - minus) / (2 * h)
    torch.testing.assert_close(hypergradient @ direction, numeric, rtol=1e-6, atol=1e-10)
    assert hypergradient.norm() > 1e-5
    assert student.grad is None
    assert teacher.grad is None and not teacher.requires_grad


def test_zero_student_learning_rate_has_zero_router_hypergradient():
    router = torch.tensor([0.7, -0.2], dtype=torch.float64, requires_grad=True)
    loss, _, _ = _router_objective(router, learning_rate=0.0)
    hypergradient, = torch.autograd.grad(loss, router)
    torch.testing.assert_close(hypergradient, torch.zeros_like(router), atol=0, rtol=0)


def test_zero_gradients_and_zero_betas_have_finite_first_and_second_derivatives():
    router = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    params = {"w": torch.tensor([0.3, -0.2], dtype=torch.float64)}
    grads, norm = _MODULE.clip_grad_global_norm({"w": router, "unused": None}, 1.0)
    fast, state = _MODULE.functional_adamw_step(
        params, {"w": grads["w"]}, {},
        [{"params": ["w"], "lr": 0.02, "betas": (0.0, 0.0), "eps": 1e-4, "weight_decay": 0.0}],
    )
    derivative, = torch.autograd.grad(fast["w"].sum() + norm, router, create_graph=True)
    torch.testing.assert_close(derivative, torch.full_like(router, -200.0))
    second, = torch.autograd.grad(derivative.sum(), router)
    assert torch.isfinite(second).all()
    assert state["w"]["step"] == 1
    torch.testing.assert_close(fast["w"], params["w"], rtol=0, atol=0)


@pytest.mark.parametrize("max_norm", [0.0, 0.5, 20.0])
def test_global_clipping_matches_torch_and_preserves_input(max_norm):
    values = {"a": torch.tensor([3.0, -2.0], dtype=torch.float64, requires_grad=True),
              "b": torch.tensor([1.0], dtype=torch.float64, requires_grad=True), "c": None}
    real = []
    for value in values.values():
        if value is not None:
            parameter = torch.nn.Parameter(torch.zeros_like(value))
            parameter.grad = value.detach().clone()
            real.append(parameter)
    expected_norm = torch.nn.utils.clip_grad_norm_(real, max_norm, foreach=False)
    clipped, norm = _MODULE.clip_grad_global_norm(values, max_norm)
    torch.testing.assert_close(norm, expected_norm)
    for name, parameter in zip(("a", "b"), real):
        torch.testing.assert_close(clipped[name], parameter.grad)
    torch.testing.assert_close(values["a"], torch.tensor([3.0, -2.0], dtype=torch.float64))
    assert clipped["c"] is None


def test_adamw_rejects_missing_duplicate_names_and_sparse_gradients():
    params = {"w": torch.ones(2)}
    with pytest.raises(ValueError, match="more than one"):
        _MODULE.functional_adamw_step(params, {"w": torch.ones(2)}, {}, [{"params": ["w", "w"]}])
    with pytest.raises(ValueError, match="missing"):
        _MODULE.functional_adamw_step(params, {"w": torch.ones(2)}, {}, [{"params": []}])
    with pytest.raises(ValueError, match="sparse"):
        _MODULE.functional_adamw_step(params, {"w": torch.ones(2).to_sparse()}, {}, [{"params": ["w"]}])


def test_adamw_lazy_state_zero_learning_rate_and_legacy_zero_betas():
    params = {"w": torch.tensor([0.2, -0.8], dtype=torch.float64, requires_grad=True),
              "unused": torch.tensor([0.1], dtype=torch.float64, requires_grad=True)}
    router = torch.tensor([0.1, -0.2], dtype=torch.float64, requires_grad=True)
    fast, state = _MODULE.functional_adamw_step(
        params, {"w": router}, {},
        [{"params": ["w", "unused"], "lr": 0.0, "betas": (0.0, 0.0)}],
    )
    torch.testing.assert_close(fast["w"], params["w"], atol=0, rtol=0)
    assert fast["unused"] is params["unused"] and "unused" not in state
    assert state["w"]["step"] == 1
    gradient, = torch.autograd.grad(fast["w"].sum(), router)
    torch.testing.assert_close(gradient, torch.zeros_like(router), atol=0, rtol=0)
    fast, _, _ = _MODULE.functional_adamw_update(
        {"w": params["w"]}, {"w": router}, {"w": torch.zeros_like(router)},
        {"w": torch.zeros_like(router)}, 0, 0.0, 0.0, 0.0, 1e-8, 0.0,
    )
    torch.testing.assert_close(fast["w"], params["w"], atol=0, rtol=0)


def test_multistep_moment_graph_is_not_detached():
    def objective(router):
        theta = torch.tensor([0.25, -0.4], dtype=torch.float64, requires_grad=True)
        fast, state = {"w": theta}, {}
        for _ in range(3):
            inner = ((fast["w"] - router).square()).sum()
            grad, = torch.autograd.grad(inner, fast["w"], create_graph=True)
            fast, state = _MODULE.functional_adamw_step(
                fast, {"w": grad}, state,
                [{"params": ["w"], "lr": 0.04, "betas": (0.8, 0.95), "eps": 1e-4}],
            )
        return -fast["w"].log_softmax(-1)[0]

    router = torch.tensor([0.12, -0.63], dtype=torch.float64, requires_grad=True)
    direction = torch.tensor([0.8, 0.6], dtype=torch.float64)
    gradient, = torch.autograd.grad(objective(router), router)
    h = 1e-5
    numeric = (objective(router.detach() + h * direction) - objective(router.detach() - h * direction)) / (2 * h)
    torch.testing.assert_close(gradient @ direction, numeric, rtol=1e-5, atol=1e-10)
