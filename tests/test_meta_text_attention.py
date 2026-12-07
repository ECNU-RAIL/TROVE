"""Exact full text attention, including mixed derivatives and the saved-tensor bound."""
import copy
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint


@pytest.fixture(scope="module")
def runtime():
    path = Path(__file__).parents[1] / "verl/workers/meta_attention.py"
    assert path.exists(), "The exact chunked text attention implementation is missing"
    spec = importlib.util.spec_from_file_location("meta_text_attention_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference(query, key, value, mask=None, causal=False, scale=0.37):
    groups = query.shape[1] // key.shape[1]
    key, value = (x.repeat_interleave(groups, dim=1) for x in (key, value))
    with sdpa_kernel(SDPBackend.MATH):
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=causal, scale=scale,
        )


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_kind", ["causal", "bool", "additive", "finite_min"])
def test_text_output_first_and_mixed_derivatives_match_math_sdpa(runtime, dtype, mask_kind):
    torch.manual_seed(192)
    base = [torch.randn(2, h, 7, d, dtype=dtype) for h, d in ((4, 3), (2, 3), (2, 5))]
    vectors = [torch.randn_like(x) for x in base]
    mask = None
    if mask_kind != "causal":
        # Causal + left padding includes two fully masked query rows.
        allowed = torch.ones(7, 7, dtype=torch.bool).tril()[None, None].repeat(2, 1, 1, 1)
        allowed[0, :, :, :2] = False
        mask = allowed
        if mask_kind in ("additive", "finite_min"):
            blocked = -torch.inf if mask_kind == "additive" else torch.finfo(dtype).min
            mask = torch.zeros(allowed.shape, dtype=dtype).masked_fill(~allowed, blocked)

    def run(chunked):
        q, k, v = [x.clone().requires_grad_() for x in base]
        result = (runtime.chunked_text_attention(q, k, v, attention_mask=mask,
                                                is_causal=mask_kind == "causal", scale=0.37, chunk_size=3)
                  if chunked else reference(q, k, v, mask, mask_kind == "causal"))
        grads = torch.autograd.grad(result.sin().sum(), (q, k, v), create_graph=True)
        mixed = torch.autograd.grad(sum((g * d).sum() for g, d in zip(grads, vectors, strict=True)), (q, k, v))
        return (result, *grads, *mixed)

    expected, actual = run(False), run(True)
    tol = {"atol": 0.12, "rtol": 0.07} if dtype == torch.bfloat16 else {"atol": 3e-6, "rtol": 3e-5}
    for a, b in zip(actual, expected, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, **tol)


def test_chunk_causal_offset_does_not_reset_or_hide_earlier_keys(runtime):
    q = torch.zeros(1, 1, 5, 2)
    k = torch.zeros(1, 1, 7, 2)
    v = torch.arange(7.0).reshape(1, 1, 7, 1)
    actual = runtime.chunked_text_attention(q, k, v, is_causal=True, chunk_size=2)
    torch.testing.assert_close(actual.flatten(), torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0]))


@pytest.mark.parametrize("mask_shape", [(5, 7), (1, 5, 7), (2, 1, 1, 7), (1, 4, 5, 7)])
def test_mask_broadcast_and_non_square_queries(runtime, mask_shape):
    torch.manual_seed(58)
    q, k, v = (torch.randn(2, h, n, 3, dtype=torch.double)
               for h, n in ((4, 5), (2, 7), (2, 7)))
    mask = torch.randn(mask_shape, dtype=torch.double)
    actual = runtime.chunked_text_attention(q, k, v, attention_mask=mask, chunk_size=2, scale=0.37)
    torch.testing.assert_close(actual, reference(q, k, v, mask), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("causal", [False, True])
def test_text_attention_gradcheck_and_gradgradcheck_with_gqa_and_mask(runtime, causal):
    torch.manual_seed(87)
    q, k, v = (torch.randn(1, h, 3, 2, dtype=torch.double, requires_grad=True) for h in (2, 1, 1))
    mask = None if causal else torch.tensor([[False, False, False], [True, False, True], [True, True, True]])
    call = lambda *xs: runtime.chunked_text_attention(*xs, attention_mask=mask, is_causal=causal,
                                                    chunk_size=2, scale=0.37)
    assert torch.autograd.gradcheck(call, (q, k, v))
    assert torch.autograd.gradgradcheck(call, (q, k, v))


@pytest.mark.parametrize("outer_checkpoint", [False, True])
def test_create_graph_does_not_retain_quadratic_scores(runtime, outer_checkpoint):
    torch.manual_seed(18)
    args = tuple(torch.randn(1, h, 29, 4, requires_grad=True) for h in (4, 2, 2))
    fn = lambda *xs: runtime.chunked_text_attention(*xs, is_causal=True, chunk_size=7)
    out = checkpoint(fn, *args, use_reentrant=False) if outer_checkpoint else fn(*args)
    saved_shapes = []

    def pack(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        grads = torch.autograd.grad(out.square().sum(), args, create_graph=True)
    # A dense or chunked attention score has last_dim=N=29, unlike Q/K/V/G.
    assert not [s for s in saved_shapes if len(s) >= 3 and s[-1] == 29], saved_shapes
    mixed = torch.autograd.grad(sum(x.square().sum() for x in grads), args)
    assert all(x.isfinite().all() for x in mixed)


def test_existing_padding_mask_is_referenced_without_retaining_score_matrices(runtime):
    torch.manual_seed(193)
    args = tuple(torch.randn(1, h, 29, 4, requires_grad=True) for h in (4, 2, 2))
    mask = torch.ones(1, 1, 29, 29, dtype=torch.bool).tril()
    mask[..., :2] = False
    output = runtime.chunked_text_attention(*args, attention_mask=mask, chunk_size=7)
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        gradients = torch.autograd.grad(output.square().sum(), args, create_graph=True)
    for tensor in saved:
        if tensor.ndim >= 3 and tensor.shape[-1] == 29:
            assert tensor.dtype == torch.bool
            assert tensor.untyped_storage().data_ptr() == mask.untyped_storage().data_ptr()
    second = torch.autograd.grad(sum(x.square().sum() for x in gradients), args)
    assert all(x.isfinite().all() for x in second)


def test_dropout_and_trainable_masks_fail_closed(runtime):
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 1, 3, 4)
    with pytest.raises(ValueError, match="dropout"):
        runtime._meta_text_attention_forward(None, q, k, k, dropout=0.1)
    with pytest.raises(ValueError, match="mask.*grad|grad.*mask"):
        runtime.chunked_text_attention(q, k, k, attention_mask=torch.zeros(3, 3, requires_grad=True))


@pytest.mark.parametrize("padding", [False, True])
def test_real_qwen_installer_preserves_mask_builder_and_full_attention_gradients(runtime, padding):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    torch.manual_seed(461)
    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        layer_types=["full_attention"], attention_dropout=0.0, use_cache=False,
        attn_implementation="sdpa", pad_token_id=0,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 1.0, "mrope_section": [2, 3, 3]},
    )
    original = Qwen3_5TextModel(config).to(device="cpu", dtype=torch.float32)
    actual = copy.deepcopy(original)
    original_keys = tuple(actual.state_dict())
    assert runtime.install_meta_text_attention(actual, chunk_size=2) == 1
    assert actual.config._attn_implementation == "sdpa"
    assert original.layers[0].self_attn.config._attn_implementation == "sdpa"
    assert actual.layers[0].self_attn.config is not actual.config
    assert tuple(actual.state_dict()) == original_keys
    data = torch.randn(2, 7, 32)
    padding_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]]) if padding else None

    def run(model):
        embeds = data.clone().requires_grad_()
        with sdpa_kernel(SDPBackend.MATH):
            output = model(inputs_embeds=embeds, attention_mask=padding_mask, use_cache=False).last_hidden_state
            gradient, = torch.autograd.grad(output.sin().sum(), embeds, create_graph=True)
            second, = torch.autograd.grad(gradient.square().sum(), embeds)
        return output, gradient, second

    for reference_value, value in zip(run(original), run(actual), strict=True):
        torch.testing.assert_close(value, reference_value, rtol=3e-5, atol=3e-6)


def test_fp32_computation_is_not_overridden_by_outer_bfloat16_autocast(runtime):
    torch.manual_seed(246)
    inputs = tuple(torch.randn(1, h, 5, 4, dtype=torch.bfloat16, requires_grad=True) for h in (2, 1, 1))
    fn = lambda: runtime.chunked_text_attention(*inputs, is_causal=True, chunk_size=2)
    expected = fn()
    expected_grads = torch.autograd.grad(expected.float().sin().sum(), inputs, create_graph=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = fn()
        actual_grads = torch.autograd.grad(actual.float().sin().sum(), inputs, create_graph=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
