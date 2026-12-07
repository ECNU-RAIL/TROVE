"""Full attention and hypergradient parity, including the create_graph memory boundary."""
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

spec = importlib.util.spec_from_file_location("meta_attention_runtime", Path(__file__).parents[1] / "verl/workers/meta_model.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def reference(q, k, v, scale=0.37):
    with sdpa_kernel(SDPBackend.MATH):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
def test_chunked_output_first_and_second_derivative_match_full_attention(dtype):
    torch.manual_seed(38)
    base = [torch.randn(1, 2, 9, 4, dtype=dtype) for _ in range(3)]
    vector = [torch.randn_like(x) for x in base]

    def run(chunked):
        q, k, v = [x.clone().requires_grad_() for x in base]
        out = (runtime.chunked_meta_attention(q, k, v, scale=0.37, chunk_size=4)
               if chunked else reference(q, k, v))
        grads = torch.autograd.grad(out.float().sin().sum(), (q, k, v), create_graph=True)
        directional = sum((g * d).sum() for g, d in zip(grads, vector))
        second = torch.autograd.grad(directional, (q, k, v))
        return [out, *grads, *second]

    expected, actual = run(False), run(True)
    tol = dict(atol=0.04, rtol=0.04) if dtype == torch.bfloat16 else dict(atol=2e-6, rtol=2e-5)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, **tol)


def test_chunked_attention_passes_gradcheck_and_gradgradcheck():
    torch.manual_seed(29)
    args = tuple(torch.randn(1, 1, 3, 2, dtype=torch.double, requires_grad=True) for _ in range(3))
    fn = lambda *xs: runtime.chunked_meta_attention(*xs, scale=0.37, chunk_size=2)
    assert torch.autograd.gradcheck(fn, args)
    assert torch.autograd.gradgradcheck(fn, args)


@pytest.mark.parametrize("outer_checkpoint", [False, True])
def test_inner_create_graph_retains_no_attention_score_matrices(outer_checkpoint):
    torch.manual_seed(29)
    args = tuple(torch.randn(1, 2, 29, 4, requires_grad=True) for _ in range(3))
    fn = lambda *xs: runtime.chunked_meta_attention(*xs, scale=0.37, chunk_size=7)
    out = checkpoint(fn, *args, use_reentrant=False) if outer_checkpoint else fn(*args)
    saved_shapes = []
    def pack(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        grads = torch.autograd.grad(out.square().sum(), args, create_graph=True)
    # Q/K/V and upstream gradients have head_dim=4; full or per-query-chunk
    # attention matrices have last_dim=29. They must be recomputed, never saved.
    assert not [s for s in saved_shapes if len(s) >= 3 and s[-1] == 29], saved_shapes
    second = torch.autograd.grad(sum(g.square().sum() for g in grads), args)
    assert all(torch.isfinite(g).all() for g in second)


def test_qwen_vision_keeps_images_separate_and_config_local():
    import copy
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionAttention

    torch.manual_seed(14)
    config = Qwen3_5VisionConfig(hidden_size=8, num_heads=2)
    config._attn_implementation = "sdpa"
    reference_layer = Qwen3_5VisionAttention(config)
    actual_layer = copy.deepcopy(reference_layer)
    shared_config = actual_layer.config
    assert runtime._prepare_meta_vision_attention(actual_layer, 3) == 1
    assert shared_config._attn_implementation == "sdpa"
    assert reference_layer.config._attn_implementation == "sdpa"
    x = torch.randn(20, 8, requires_grad=True)
    positions = (torch.ones(20, 4), torch.zeros(20, 4))
    offsets = torch.tensor([0, 4, 20], dtype=torch.int32)
    with sdpa_kernel(SDPBackend.MATH):
        expected = reference_layer(x, offsets, position_embeddings=positions)
        actual = actual_layer(x, offsets, position_embeddings=positions)
        altered = x.detach().clone()
        altered[4:] += 10
        second_image_changed = actual_layer(altered, offsets, position_embeddings=positions)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual[:4], second_image_changed[:4], rtol=0, atol=0)
    dref, = torch.autograd.grad(expected.square().sum(), x)
    dactual, = torch.autograd.grad(actual.square().sum(), x)
    torch.testing.assert_close(dactual, dref, rtol=1e-5, atol=1e-6)
