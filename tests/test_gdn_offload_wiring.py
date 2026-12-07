"""Production meta episode scope and typed default configuration."""
import ast
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Optional

import torch
import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("gdn_offload_wiring", ROOT / "verl/workers/meta_offload.py")
offload = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = offload
spec.loader.exec_module(offload)


def test_default_typed_config_enables_both_and_rejects_invalid_blocks():
    tree = ast.parse((ROOT / "verl/workers/config/actor.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RouterConfig")
    namespace = {"BaseConfig": object, "dataclass": dataclass}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "RouterConfig", "exec"), namespace)
    cls = namespace["RouterConfig"]
    config = cls()
    assert config.meta_gdn_recompute and config.meta_activation_cpu_offload
    assert not config.meta_activation_pin_memory
    with pytest.raises(ValueError, match="multiple"):
        cls(meta_gdn_block_size=65)


@pytest.mark.parametrize("enabled", [False, True])
def test_real_meta_wrapper_covers_first_backward_and_outer_backward(enabled, monkeypatch):
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", "8")
    tree = ast.parse((ROOT / "verl/workers/actor/dp_actor.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DataParallelPPOActor")
    function = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_update_mate_opd_outer_meta")
    captured = []
    def factory(**kwargs):
        scope = offload.meta_activation_offload(**kwargs)
        captured.append(scope)
        return scope
    namespace = {"Optional": Optional, "torch": torch, "os": os, "meta_activation_offload": factory,
                 "resolve_offload_budget": lambda max_gib, local_ranks, **kwargs: int(1024**2)}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "meta_wrapper", "exec"), namespace)
    module = torch.nn.Linear(2, 2)
    router = torch.nn.Linear(2, 2)
    def implementation(*args):
        w = module.weight
        target = router.weight.sin()
        loss = (w - target).square().sum()
        forward_saves = captured[-1].stats.saved_tensors
        g, = torch.autograd.grad(loss, w, create_graph=True)
        first_saves = captured[-1].stats.saved_tensors
        after = (w - 0.01 * g).sin().sum()
        after.backward()
        if enabled:
            assert first_saves > forward_saves > 0
        return {"mate_opd/after_gt_ce": float(after.detach())}
    actor = SimpleNamespace(meta_student_module=module, router=router, router_evidence_proj=None,
        teacher_module=None, config=SimpleNamespace(router=SimpleNamespace(meta_activation_cpu_offload=enabled)),
        _update_mate_opd_outer_meta_impl=implementation)
    metrics = namespace["_update_mate_opd_outer_meta"](actor, {}, {}, 1.0, None, 1)
    assert torch.isfinite(router.weight.grad).all() and router.weight.grad.abs().sum() > 0
    assert metrics["mate_opd/offload_sent_gib"] == 0  # CPU check must not pretend to offload.
