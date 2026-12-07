"""Regression coverage for the unwrapped model used by the outer-CE graph."""
import copy
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mate_runtime_test", ROOT / "verl/workers/meta_model.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class PatchAndHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv3d(1, 2, 1)
        self.head = nn.Linear(2, 3)
        self.register_buffer("index", torch.tensor([0], dtype=torch.long))

    def forward(self, pixels):
        # Same weight-dependent input cast as Qwen3.5's patch embedding.
        x = self.patch(pixels.to(self.patch.weight.dtype)).flatten(2).mean(-1)
        return self.head(torch.tanh(x))


def test_mixed_patch_dtype_fails_before_and_succeeds_with_meta_runtime():
    torch.manual_seed(7)
    model = PatchAndHead()
    model.patch.bias.data = model.patch.bias.data.bfloat16()
    pixels = torch.randn(1, 1, 1, 2, 2)
    with pytest.raises(RuntimeError, match="bias type"):
        model(pixels)
    original_dtypes = {name: p.dtype for name, p in model.named_parameters()}
    seen = []
    handle = model.patch.register_forward_pre_hook(
        lambda layer, args: seen.append((args[0].dtype, layer.weight.dtype, layer.bias.dtype))
    )
    output = runtime.functional_meta_call(model, None, (pixels,), {}, compute_dtype=torch.bfloat16)
    handle.remove()
    assert seen == [(torch.bfloat16,) * 3]
    output.float().square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert {name: p.dtype for name, p in model.named_parameters()} == original_dtypes
    assert model.index.dtype == torch.long


def _hypergradient(checkpoint, dtype=torch.float32):
    torch.manual_seed(19)
    model = PatchAndHead()
    pixels = torch.randn(1, 1, 1, 2, 2)
    router = torch.tensor([.4, -.2, .1], requires_grad=True)
    params = dict(model.named_parameters())
    initial = {k: v.detach().clone() for k, v in params.items()}
    logits = runtime.functional_meta_call(model, None, (pixels,), {}, compute_dtype=dtype, checkpoint=checkpoint)
    logps = logits.float().log_softmax(-1)
    teacher = router.log_softmax(-1)
    inner = (logps.exp() * (logps - teacher)).sum()
    grads = torch.autograd.grad(inner, tuple(params.values()), create_graph=True)
    fast = {k: p - .2 * g for (k, p), g in zip(params.items(), grads)}
    output = runtime.functional_meta_call(model, fast, (pixels,), {}, compute_dtype=dtype, checkpoint=checkpoint)
    outer = -output.float().log_softmax(-1)[0, 2]
    gradient = torch.autograd.grad(outer, router)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    for k, p in params.items():
        torch.testing.assert_close(p, initial[k])
    return outer.detach(), gradient


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_reenters_fast_parameter_context_for_outer_backward(dtype):
    expected = _hypergradient(False, dtype)
    actual = _hypergradient(True, dtype)
    torch.testing.assert_close(actual, expected)


def test_meta_forward_does_not_reuse_amp_cache_between_fast_weights():
    torch.manual_seed(4)
    model = PatchAndHead()
    pixels = torch.randn(1, 1, 1, 2, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        base = runtime.functional_meta_call(model, None, (pixels,), {}, compute_dtype=torch.bfloat16)
        fast = {k: p + .7 for k, p in model.named_parameters()}
        changed = runtime.functional_meta_call(model, fast, (pixels,), {}, compute_dtype=torch.bfloat16)
    assert not torch.allclose(base.float(), changed.float())


def test_clone_storage_is_independent_of_source_precision_changes():
    source = PatchAndHead()
    target = copy.deepcopy(source)
    source.bfloat16()
    for left, right in zip(source.parameters(), target.parameters()):
        assert left.data_ptr() != right.data_ptr()
        assert right.dtype == torch.float32


def test_meta_call_recursively_moves_multimodal_kwargs_to_parameter_device():
    class DeviceEcho(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, *, pixel_values, nested):
            assert pixel_values.device == self.weight.device
            assert nested["grid"].device == self.weight.device
            return pixel_values.to(self.weight.dtype).sum() * self.weight + nested["grid"].sum()

    model = DeviceEcho()
    pixels = torch.ones(2, dtype=torch.float32)
    grid = torch.ones(2, dtype=torch.long)
    output = runtime.functional_meta_call(
        model, None, (), {"pixel_values": pixels, "nested": {"grid": grid}}, compute_dtype=torch.float32
    )
    assert torch.isfinite(output)


@pytest.mark.parametrize("offload_enabled", [False, True])
def test_offload_does_not_replay_entire_model_before_first_backward(offload_enabled):
    class Counted(PatchAndHead):
        def __init__(self):
            super().__init__()
            self.calls = 0
        def forward(self, pixels):
            self.calls += 1
            return super().forward(pixels)
    model = Counted()
    pixels = torch.randn(1, 1, 1, 2, 2)
    with runtime.meta_activation_offload(enabled=offload_enabled) as offload:
        out = runtime.functional_meta_call(model, None, (pixels,), {}, compute_dtype=torch.float32, checkpoint=True)
        grad = torch.autograd.grad(out.square().sum(), tuple(model.parameters()), create_graph=True)
    assert model.calls == (1 if offload_enabled else 2)
    if offload_enabled:
        assert offload.stats.saved_tensors > 0
    assert all(torch.isfinite(g).all() for g in grad)


def test_fast_weight_hypergradient_agrees_with_offload_without_full_model_replay():
    expected = _hypergradient(False, torch.bfloat16)
    with runtime.meta_activation_offload(enabled=True):
        actual = _hypergradient(True, torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
