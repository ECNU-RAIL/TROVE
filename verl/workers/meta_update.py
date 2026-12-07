"""Differentiable one-step updates used by the MATE GT-CE outer objective.

These helpers are deliberately pure tensor functions.  They do not mutate an
optimizer or a module, so autograd can retain the dependency from the virtual
student update back to Router parameters.  The caller is responsible for
using an unwrapped meta-student module; FSDP flat parameters must not be passed
to ``functional_call``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch


def functional_sgd_update(
    params: Mapping[str, torch.Tensor],
    grads: Mapping[str, torch.Tensor | None],
    learning_rate: float,
) -> dict[str, torch.Tensor]:
    """Return differentiable fast parameters without mutating ``params``."""
    if learning_rate < 0:
        raise ValueError(f"learning_rate must be nonnegative, got {learning_rate}")
    if set(params) != set(grads):
        raise ValueError("params and grads must have identical keys")
    return {
        name: parameter if grads[name] is None else parameter - learning_rate * grads[name]
        for name, parameter in params.items()
    }


def _sqrt_with_finite_zero_derivative(value: torch.Tensor) -> torch.Tensor:
    """Exact sqrt values, choosing zero derivative at the nonsmooth origin.

    A bare ``sqrt(0)`` gives inf in backward; the chain through ``g.square()``
    then produces 0 * inf NaNs even though g / (abs(g) + eps) has a finite
    first derivative at zero. Mask *before* sqrt, so the unused branch itself
    also has finite derivatives. This does not add epsilon to Adam's moments.
    A second derivative at the absolute-value cusp is not mathematically
    unique; zero is the explicit convention used here.
    """
    positive = value > 0
    root = torch.where(positive, value, torch.ones_like(value)).sqrt()
    return torch.where(positive, root, torch.zeros_like(root))


def clip_grad_global_norm(
    grads: Mapping[str, torch.Tensor | None],
    max_norm: float,
    *,
    error_if_nonfinite: bool = True,
) -> tuple[dict[str, torch.Tensor | None], torch.Tensor]:
    """Differentiable L2 clipping with torch.clip_grad_norm_'s 1e-6 epsilon.

    Apply this to the *averaged, unscaled full gradients*, after accumulation
    and differentiable distributed reduction. No mutation or detach occurs.
    Sparse, complex, and mixed-device gradients are intentionally unsupported.
    """
    if max_norm < 0 or math.isnan(max_norm):
        raise ValueError("max_norm must be nonnegative")
    values = [gradient for gradient in grads.values() if gradient is not None]
    if not values:
        return dict(grads), torch.tensor(0.0)
    device = values[0].device
    norms = []
    for gradient in values:
        if gradient.is_sparse or gradient.is_complex():
            raise ValueError("Gradient clipping requires dense real tensors")
        if gradient.device != device:
            raise ValueError("Gradient clipping requires one device")
        norms.append(_sqrt_with_finite_zero_derivative(gradient.square().sum()))
    total_norm = _sqrt_with_finite_zero_derivative(torch.stack(norms).square().sum())
    if error_if_nonfinite and not bool(torch.isfinite(total_norm).item()):
        raise FloatingPointError("Non-finite global gradient norm in differentiable update")
    coefficient = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    return {
        name: None if gradient is None else gradient * coefficient.to(gradient.dtype)
        for name, gradient in grads.items()
    }, total_norm


def _scalar(value: Any, name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1 or value.requires_grad:
            raise ValueError(f"{name} must be a constant scalar")
        value = value.item()
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def functional_adamw_step(
    params: Mapping[str, torch.Tensor],
    grads: Mapping[str, torch.Tensor | None],
    state: Mapping[str, Mapping[str, Any]],
    param_groups: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """One pure AdamW update using named parameters and actual optimizer state.

    ``param_groups`` follows torch AdamW's format except ``params`` contains
    parameter names. Every parameter must belong to exactly one group. Supported
    mathematical options: lr, betas, eps, weight_decay, maximize, amsgrad. Torch
    execution-only options (foreach, fused, capturable, differentiable) have no
    effect on this ordinary tensor implementation. Gradient scaling, accumulation,
    distributed averaging and clipping must happen in the caller before this
    function. This is AdamW, not Adam with coupled L2 decay.

    ``state[name]`` uses torch's step/exp_avg/exp_avg_sq/max_exp_avg_sq keys. Empty
    state is initialized lazily. A missing or None gradient skips *all* updates,
    including weight decay and the parameter's step, just like torch AdamW.
    Existing state tensors and parameters are never mutated or detached. Callers
    should detach initial optimizer history at the start of a meta episode.
    """
    unknown = (set(grads) | set(state)) - set(params)
    if unknown:
        raise ValueError(f"Unknown parameter names: {sorted(unknown)}")
    seen = set()
    for group in param_groups:
        for name in group["params"]:
            if name not in params:
                raise ValueError(f"Unknown parameter name in group: {name}")
            if name in seen:
                raise ValueError(f"Parameter appears in more than one group: {name}")
            seen.add(name)
    missing = set(params) - seen
    if missing:
        raise ValueError(f"Parameter groups missing names: {sorted(missing)}")
    fast = dict(params)
    next_state = {name: dict(values) for name, values in state.items()}
    for group in param_groups:
        lr = _scalar(group.get("lr", 1e-3), "lr")
        beta1, beta2 = (_scalar(value, "beta") for value in group.get("betas", (0.9, 0.999)))
        eps = _scalar(group.get("eps", 1e-8), "eps")
        decay = _scalar(group.get("weight_decay", 0.01), "weight_decay")
        if lr < 0 or eps < 0 or decay < 0 or not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("AdamW requires nonnegative lr/eps/weight_decay and betas in [0, 1)")
        amsgrad = bool(group.get("amsgrad", False))
        for name in group["params"]:
            gradient = grads.get(name)
            if gradient is None:
                continue
            parameter = params[name]
            if gradient.is_sparse:
                raise ValueError("AdamW does not support sparse gradients")
            if parameter.is_complex() or gradient.is_complex():
                raise ValueError("This differentiable AdamW path supports real parameters only")
            if gradient.shape != parameter.shape or gradient.device != parameter.device:
                raise ValueError(f"Gradient shape/device mismatch for {name}")
            if gradient.dtype != parameter.dtype:
                raise ValueError(f"Gradient dtype mismatch for {name}; unscale/cast before AdamW")
            old = state.get(name, {})
            if old:
                required = {"step", "exp_avg", "exp_avg_sq"}
                if amsgrad:
                    required.add("max_exp_avg_sq")
                if not required.issubset(old):
                    raise ValueError(f"Incomplete AdamW optimizer state for {name}")
                for key in required - {"step"}:
                    if old[key].shape != parameter.shape or old[key].device != parameter.device:
                        raise ValueError(f"Optimizer state shape/device mismatch for {name}/{key}")
                    if old[key].dtype != parameter.dtype:
                        raise ValueError(f"Optimizer state dtype mismatch for {name}/{key}")
            old_step = old.get("step", 0)
            step_number = _scalar(old_step, "step")
            if step_number < 0 or not step_number.is_integer():
                raise ValueError(f"Invalid AdamW step for {name}: {step_number}")
            next_step = int(step_number) + 1
            gradient = -gradient if group.get("maximize", False) else gradient
            # Avoid constructing a full unused zero tensor for an existing 9B
            # optimizer moment: dict.get's default expression is eager.
            average = old["exp_avg"] if old else torch.zeros_like(parameter)
            square_average = old["exp_avg_sq"] if old else torch.zeros_like(parameter)
            average = torch.lerp(average, gradient, 1.0 - beta1)
            square_average = torch.addcmul(square_average * beta2, gradient, gradient, value=1.0 - beta2)
            updated_state = dict(old)
            updated_state.update(
                step=old_step + 1,
                exp_avg=average,
                exp_avg_sq=square_average,
            )
            denominator_moment = square_average
            if amsgrad:
                previous_maximum = old["max_exp_avg_sq"] if old else torch.zeros_like(parameter)
                denominator_moment = torch.maximum(previous_maximum, square_average)
                updated_state["max_exp_avg_sq"] = denominator_moment
            correction1 = 1.0 - beta1**next_step
            correction2_sqrt = math.sqrt(1.0 - beta2**next_step)
            denominator = _sqrt_with_finite_zero_derivative(denominator_moment) / correction2_sqrt + eps
            fast[name] = torch.addcdiv(
                parameter * (1.0 - lr * decay), average, denominator, value=-lr / correction1,
            )
            next_state[name] = updated_state
    return fast, next_state


def functional_adamw_update(
    params: Mapping[str, torch.Tensor],
    grads: Mapping[str, torch.Tensor | None],
    exp_avg: Mapping[str, torch.Tensor],
    exp_avg_sq: Mapping[str, torch.Tensor],
    step: int,
    learning_rate: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Apply one differentiable AdamW step and return updated optimizer state.

    ``step`` is the pre-update integer step.  The returned tensors stay in the
    autograd graph through ``grads``; the state updates are functional copies.
    This is the standard AdamW update without gradient scaling or clipping.
    """
    if set(params) != set(grads) or set(params) != set(exp_avg) or set(params) != set(exp_avg_sq):
        raise ValueError("AdamW parameter and state keys must match")
    state = {name: {"step": step, "exp_avg": exp_avg[name], "exp_avg_sq": exp_avg_sq[name]} for name in params}
    fast, updated_state = functional_adamw_step(
        params, grads, state,
        [{"params": list(params), "lr": learning_rate, "betas": (beta1, beta2), "eps": eps,
          "weight_decay": weight_decay}],
    )
    return fast, {name: values["exp_avg"] for name, values in updated_state.items()}, {
        name: values["exp_avg_sq"] for name, values in updated_state.items()
    }


def masked_token_nll(
    log_probs: torch.Tensor,
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean negative log likelihood over non-padding target tokens."""
    if log_probs.shape != token_mask.shape:
        raise ValueError(f"log_probs and token_mask must match, got {log_probs.shape} vs {token_mask.shape}")
    mask = token_mask.to(dtype=log_probs.dtype)
    return -(log_probs * mask).sum() / mask.sum().clamp_min(1.0)


def mean_sample_nll(log_probs: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
    """Mean of per-sample target NLLs, avoiding a long-answer weighting bias."""
    per_sample, valid = sample_nll(log_probs, token_mask)
    return (per_sample * valid).sum() / valid.sum().clamp_min(1.0)


def sample_nll(
    log_probs: torch.Tensor,
    token_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample target NLLs and a float validity mask."""
    if log_probs.shape != token_mask.shape:
        raise ValueError(f"log_probs and token_mask must match, got {log_probs.shape} vs {token_mask.shape}")
    mask = token_mask.to(dtype=log_probs.dtype)
    per_sample = -(log_probs * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
    valid = (mask.sum(dim=-1) > 0).to(dtype=log_probs.dtype)
    return per_sample, valid


