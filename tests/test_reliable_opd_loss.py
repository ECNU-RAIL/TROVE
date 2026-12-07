"""Exercise production OPD weighting without optional distributed dependencies."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).parents[1]


def load_production_loss():
    spec = importlib.util.spec_from_file_location(
        "reliability_loss_helpers", ROOT / "verl/workers/teacher_reliability.py"
    )
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    namespace = {
        "torch": torch, "F": F, "Any": Any, "Optional": Optional,
        "weight_token_opd_losses": helpers.weight_token_opd_losses,
    }
    target_spec = importlib.util.spec_from_file_location("opd_target_loader", ROOT / "verl/workers/opd_target.py")
    target_helper = importlib.util.module_from_spec(target_spec)
    target_spec.loader.exec_module(target_helper)
    namespace["calibrate_answer_log_probs"] = target_helper.calibrate_answer_log_probs
    utility_tree = ast.parse((ROOT / "verl/utils/torch_functional.py").read_text(encoding="utf-8"))
    masked_sum = next(n for n in utility_tree.body if isinstance(n, ast.FunctionDef) and n.name == "masked_sum")
    exec(compile(ast.Module(body=[masked_sum], type_ignores=[]), "production_masked_sum", "exec"), namespace)
    namespace["verl_F"] = SimpleNamespace(masked_sum=namespace["masked_sum"])
    tree = ast.parse((ROOT / "verl/trainer/ppo/core_algos.py").read_text(encoding="utf-8"))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {
        "agg_loss", "compute_self_distillation_loss"
    }]
    exec(compile(ast.Module(body=functions, type_ignores=[]), "production_opd_loss", "exec"), namespace)
    return namespace["compute_self_distillation_loss"]


def inputs():
    student = torch.tensor([[[0.4, 0.6], [0.8, 0.2]], [[0.7, 0.3], [0.2, 0.8]]]).log()
    teacher = torch.tensor([[[0.8, 0.2], [0.3, 0.7]], [[0.2, 0.8], [0.4, 0.6]]]).log()
    return {
        "student_log_probs": student[..., 0], "teacher_log_probs": teacher[..., 0],
        "student_all_log_probs": student, "teacher_all_log_probs": teacher,
        "response_mask": torch.tensor([[1, 0], [1, 1]]),
        "self_distillation_config": SimpleNamespace(
            full_logit_distillation=True, distillation_topk=None, alpha=1.0, is_clip=None
        ),
    }


def test_sample_weights_keep_original_valid_token_denominator():
    loss_fn = load_production_loss()
    args = inputs()
    weights = torch.tensor([1.28, 0.08], requires_grad=True)
    loss, _ = loss_fn(**args, teacher_reliability_weights=weights)
    # Three valid KLs, hand-calculated from the probability pairs above.
    expected = (1.28 * 0.381908500977 + 0.08 * 0.582685302043 + 0.08 * 0.0915162218494) / 3
    torch.testing.assert_close(loss, torch.tensor(expected), atol=1e-6, rtol=1e-6)
    assert not loss.requires_grad  # Both distributions here are fixed; weight must be detached.


def test_uniform_weight_two_amplifies_loss_instead_of_canceling_it():
    loss_fn = load_production_loss()
    ordinary, _ = loss_fn(**inputs())
    weighted, _ = loss_fn(**inputs(), teacher_reliability_weights=torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(weighted, 2 * ordinary)


def test_weighted_opd_retains_router_hypergradient_through_real_virtual_adamw():
    loss_fn = load_production_loss()
    spec = importlib.util.spec_from_file_location("opd_virtual_adamw", ROOT / "verl/workers/meta_update.py")
    updates = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(updates)
    router = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    student = torch.nn.Parameter(torch.tensor([0.2, -0.1], dtype=torch.float64))
    weights = torch.tensor([1.28], requires_grad=True)
    log_s = student.log_softmax(-1).reshape(1, 1, 2)
    log_t = torch.stack([router, -router]).log_softmax(-1).reshape(1, 1, 2)
    inner, _ = loss_fn(
        student_log_probs=log_s[..., 0], teacher_log_probs=log_t[..., 0],
        student_all_log_probs=log_s, teacher_all_log_probs=log_t,
        response_mask=torch.ones(1, 1), teacher_reliability_weights=weights,
        self_distillation_config=SimpleNamespace(
            full_logit_distillation=True, distillation_topk=None, alpha=1.0, is_clip=None
        ),
    )
    gradient, = torch.autograd.grad(inner, student, create_graph=True)
    fast, _ = updates.functional_adamw_step(
        {"weight": student}, {"weight": gradient}, {},
        [{"params": ["weight"], "lr": 0.02, "betas": (0.9, 0.999), "eps": 0.1, "weight_decay": 0.0}],
    )
    outer = F.cross_entropy(fast["weight"].unsqueeze(0), torch.tensor([1]))
    router_grad, = torch.autograd.grad(outer, router)
    assert torch.isfinite(router_grad) and router_grad.abs() > 1e-6
    assert weights.grad is None
    assert student.grad is None


@pytest.mark.parametrize("bad_weights", [torch.tensor([1.0]), torch.tensor([float("nan"), 1.0])])
def test_invalid_per_sample_weights_fail_before_loss_aggregation(bad_weights):
    with pytest.raises(ValueError):
        load_production_loss()(**inputs(), teacher_reliability_weights=bad_weights)
