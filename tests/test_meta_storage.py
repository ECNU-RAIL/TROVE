"""Frozen storage can shrink without downcasting LoRA optimizer masters."""
import copy
import importlib.util
from pathlib import Path

import torch
from torch import nn

spec = importlib.util.spec_from_file_location("meta_storage", Path(__file__).parents[1] / "verl/workers/meta_model.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class Adapted(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(7, 7)
        self.base.requires_grad_(False)
        self.adapter = nn.Linear(7, 7, bias=False)
        self.alias = self.base
        self.register_buffer("positions", torch.arange(4))
        self.register_buffer("scale", torch.tensor([0.7]))

    def forward(self, x):
        return torch.tanh(self.base(x) + self.adapter(x)) * self.scale


def test_frozen_parameters_halve_storage_and_preserve_master_identity():
    model = Adapted()
    optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=0.01)
    model(torch.randn(2, 7)).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    master = model.adapter.weight
    moments = copy.deepcopy(optimizer.state[master])
    ids = {name: id(p) for name, p in model.named_parameters()}
    before = sum(p.numel() * p.element_size() for p in model.parameters())
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    result = runtime.prepare_meta_storage(model, device=torch.device("cpu"), frozen_dtype=torch.bfloat16)
    assert {name: id(p) for name, p in model.named_parameters()} == ids
    assert model.alias.weight is model.base.weight
    assert model.base.weight.dtype == model.base.bias.dtype == torch.bfloat16
    assert model.adapter.weight is master and master.dtype == torch.float32
    for key in moments:
        torch.testing.assert_close(optimizer.state[master][key], moments[key], rtol=0, atol=0)
    assert model.positions.dtype == torch.int64
    assert before - sum(p.numel() * p.element_size() for p in model.parameters()) == 2 * frozen
    assert result["frozen_parameter_bytes"] == 2 * frozen


def test_bf16_resident_base_matches_prior_bf16_compute_and_router_gradient():
    torch.manual_seed(11)
    original = Adapted()
    compact = copy.deepcopy(original)
    runtime.prepare_meta_storage(compact, device=torch.device("cpu"), frozen_dtype=torch.bfloat16)
    x = torch.randn(3, 7)

    def step(model):
        router = torch.randn(3, 7, generator=torch.Generator().manual_seed(83), requires_grad=True)
        logits = runtime.functional_meta_call(model, None, (x,), {}, compute_dtype=torch.bfloat16, checkpoint=True)
        loss = (logits.float() - router).square().mean()
        gradient, = torch.autograd.grad(loss, model.adapter.weight, create_graph=True)
        fast = {"adapter.weight": model.adapter.weight - 0.1 * gradient}
        after = runtime.functional_meta_call(model, fast, (x,), {}, compute_dtype=torch.bfloat16, checkpoint=True)
        hyper, = torch.autograd.grad(after.float().square().mean(), router)
        return logits, after, hyper

    for left, right in zip(step(original), step(compact)):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_unmaterialized_base_is_rejected_before_device_transfer():
    import pytest
    model = nn.Linear(4, 4, device="meta")
    with pytest.raises(RuntimeError, match="unmaterialized"):
        runtime.prepare_meta_storage(model, device=torch.device("cpu"))


def test_functional_forward_reuses_frozen_bf16_storage():
    model = Adapted()
    runtime.prepare_meta_storage(model, device="cpu")
    original_pointer = model.base.weight.data_ptr()
    seen = []
    handle = model.base.register_forward_pre_hook(lambda layer, args: seen.append(layer.weight.data_ptr()))
    runtime.functional_meta_call(model, None, (torch.randn(2, 7),), {}, compute_dtype=torch.bfloat16)
    handle.remove()
    assert seen == [original_pointer]
