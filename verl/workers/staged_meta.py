"""Small pure staged meta-update helper used by unit tests.

The production actor owns model-specific batching and distributed reduction. This
module only makes the ordering of a differentiable inner update explicit:
compute the inner loss, retain its parameter graph, apply functional AdamW, and
differentiate the outer loss with respect to the supplied Router parameters.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

try:
    from .meta_update import clip_grad_global_norm, functional_adamw_step
except ImportError:  # direct file loading used by the dependency-free tests
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location("_mate_meta_update", Path(__file__).with_name("meta_update.py"))
    if _spec is None or _spec.loader is None:
        raise ImportError("could not load meta_update.py")
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    clip_grad_global_norm = _module.clip_grad_global_norm
    functional_adamw_step = _module.functional_adamw_step


def staged_meta_step(
    params: Mapping[str, torch.Tensor],
    optimizer_state: Mapping[str, Mapping[str, Any]],
    param_groups: Sequence[Mapping[str, Any]],
    inner_batch: Sequence[Any],
    outer_batch: Sequence[Any],
    inner_loss_fn: Callable[[Mapping[str, torch.Tensor], Any, bool], torch.Tensor],
    outer_loss_fn: Callable[[Mapping[str, torch.Tensor], Any], torch.Tensor],
    router_params: Sequence[torch.Tensor],
    *,
    max_grad_norm: float,
) -> dict[str, Any]:
    """Run one differentiable inner AdamW step and return Router hypergradients.

    ``inner_loss_fn`` receives ``route_grad=True`` so its teacher evidence stays
    connected to the Router. ``torch.autograd.grad`` is used for both gradient
    extractions, leaving the live Router ``.grad`` fields untouched; the caller
    can then reduce/clip/step them using its distributed optimizer policy.
    """
    if not inner_batch:
        raise ValueError("staged meta update requires a non-empty inner batch")
    if not outer_batch:
        raise ValueError("staged meta update requires a non-empty outer batch")
    names = tuple(params)
    # The supplied loss callback owns its reduction convention. Keeping the
    # exact sum here makes this helper an unrolled reference rather than an
    # extra averaging layer that would change the hypergradient.
    inner_loss = sum(inner_loss_fn(params, item, True) for item in inner_batch)
    gradients = torch.autograd.grad(
        inner_loss,
        tuple(params.values()),
        create_graph=True,
        allow_unused=True,
    )
    grad_map = dict(zip(names, gradients, strict=True))
    clipped, _ = clip_grad_global_norm(grad_map, max_grad_norm)
    fast_params, _ = functional_adamw_step(params, clipped, optimizer_state, param_groups)
    after_ce = sum(outer_loss_fn(fast_params, item) for item in outer_batch)
    router_grads = torch.autograd.grad(after_ce, tuple(router_params), allow_unused=True)
    return {
        "params": {name: value.detach() for name, value in fast_params.items()},
        "router_grads": router_grads,
        "after_ce": after_ce.detach(),
    }
