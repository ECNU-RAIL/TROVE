import importlib.util
from pathlib import Path

import pytest
import torch

_ROUTER_PATH = Path(__file__).parents[1] / "verl" / "models" / "vision_router.py"
_SPEC = importlib.util.spec_from_file_location("vision_router", _ROUTER_PATH)
_ROUTER_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_ROUTER_MODULE)
QuestionImageRelationalRouter = _ROUTER_MODULE.QuestionImageRelationalRouter
build_router_evidence = _ROUTER_MODULE.build_router_evidence


def test_router_shape_range_and_all_tokens():
    torch.manual_seed(0)
    router = QuestionImageRelationalRouter(u_dim=8, q_dim=12, hidden_dim=16)
    tokens = torch.randn(2, 12, 8, requires_grad=True)
    question = torch.randn(2, 12)
    weights = router(tokens, question, image_grid_thw=torch.tensor([[1, 3, 4], [1, 3, 4]]))
    assert weights.shape == (2, 12)
    assert torch.all((weights >= 0) & (weights <= 1))
    assert weights.shape[1] == tokens.shape[1]
    weights.sum().backward()
    assert tokens.grad is not None
    assert all(parameter.grad is not None for parameter in router.parameters())


def test_router_multiplies_question_and_image_context():
    torch.manual_seed(1)
    router = QuestionImageRelationalRouter(u_dim=4, q_dim=4, hidden_dim=8)
    tokens = torch.randn(1, 4, 4)
    question_a = torch.randn(1, 4)
    question_b = question_a + 1.0
    weights_a = router(tokens, question_a, image_grid_thw=torch.tensor([[1, 2, 2]]))
    weights_b = router(tokens, question_b, image_grid_thw=torch.tensor([[1, 2, 2]]))
    assert not torch.allclose(weights_a, weights_b)


def test_router_deterministic_and_rejects_non_positive_distance():
    torch.manual_seed(3)
    router = QuestionImageRelationalRouter(u_dim=3, q_dim=5, hidden_dim=7)
    tokens = torch.randn(1, 12, 3)
    question = torch.randn(1, 5)
    grid = torch.tensor([[3, 2, 2]])
    first = router(tokens, question, grid)
    second = router(tokens, question, grid)
    assert torch.equal(first, second)
    with pytest.raises(ValueError, match="max_relative_distance must be positive"):
        QuestionImageRelationalRouter(u_dim=3, q_dim=5, max_relative_distance=0)


def test_router_repeats_coordinates_per_video_frame():
    torch.manual_seed(4)
    router = QuestionImageRelationalRouter(u_dim=3, q_dim=3, hidden_dim=6, relational_lambda=1.0)
    with torch.no_grad():
        router.rel_row_embed.weight[:, 0] = torch.arange(router.rel_row_embed.num_embeddings)
        router.rel_col_embed.weight[:, 0] = 0
    tokens = torch.zeros(1, 8, 3)
    bias = router._compute_2d_relative_bias_summary(8, 2, 2, 2, tokens.device)
    assert torch.equal(bias[:4], bias[4:])


def test_qwen_crop_bias_follows_the_blocks_in_the_visual_token_sequence():
    router = QuestionImageRelationalRouter(2, 2, hidden_dim=4, max_relative_distance=4).double()
    offsets = torch.arange(-4, 5, dtype=torch.float64)
    with torch.no_grad():
        router.rel_row_embed.weight[:, 0] = offsets
        router.rel_col_embed.weight[:, 0] = 2 * offsets
    tokens = torch.zeros(1, 8, 2, dtype=torch.float64)
    weights = router(tokens, tokens[:, 0], torch.tensor([[1, 2, 4]]), spatial_merge_size=2)
    # Each entry is mean_j [(row_j - row_c) + 2 * (col_j - col_c)].
    # Qwen visits the four patches of the left block, then the right block.
    bias = tokens.new_tensor([[3.5, 1.5, 2.5, .5, -.5, -2.5, -1.5, -3.5]])
    torch.testing.assert_close(weights, (.5 * bias).sigmoid())


def test_router_maps_flattened_multi_image_rows_per_sample():
    torch.manual_seed(5)
    router = QuestionImageRelationalRouter(u_dim=2, q_dim=2, hidden_dim=4)
    tokens = torch.randn(2, 6, 2)
    question = torch.randn(2, 2)
    weights = router(
        tokens,
        question,
        image_grid_thw=torch.tensor([[1, 1, 2], [1, 2, 2], [1, 1, 2], [1, 2, 2]]),
    )
    assert weights.shape == (2, 6)


def test_router_thousands_of_tokens_without_dense_helper_or_output(monkeypatch):
    torch.manual_seed(6)
    router = QuestionImageRelationalRouter(u_dim=4, q_dim=4, hidden_dim=8)
    def fail_dense_helper(*args, **kwargs):
        raise AssertionError("dense relative-bias helper must not be called")
    monkeypatch.setattr(router, "_compute_2d_relative_bias", fail_dense_helper, raising=False)
    tokens = torch.randn(1, 4096, 4, requires_grad=True)
    question = torch.randn(1, 4)
    weights = router(tokens, question, image_grid_thw=torch.tensor([[1, 64, 64]]))
    assert weights.shape == (1, 4096)
    assert weights.numel() == tokens.shape[1]
    weights.sum().backward()
    assert tokens.grad is not None


def test_router_casts_mixed_precision_inputs_to_parameter_dtype():
    torch.manual_seed(7)
    router = QuestionImageRelationalRouter(u_dim=4, q_dim=6, hidden_dim=8)
    tokens = torch.randn(1, 4, 4, dtype=torch.bfloat16, requires_grad=True)
    question = torch.randn(1, 6, dtype=torch.bfloat16, requires_grad=True)
    weights = router(tokens, question, image_grid_thw=torch.tensor([[1, 2, 2]]))
    assert weights.dtype == torch.float32
    weights.sum().backward()
    assert tokens.grad is not None
    assert question.grad is not None
    assert all(parameter.grad is not None for parameter in router.parameters())


def test_evidence_projection_casts_mixed_precision_tokens():
    torch.manual_seed(8)
    tokens = torch.randn(1, 4, 6, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.rand(1, 4, dtype=torch.float32, requires_grad=True)
    projection = torch.nn.Linear(6, 10)
    evidence = build_router_evidence(weights, tokens, projection, visual_rms=torch.ones(tokens.shape[0]))
    assert evidence.dtype == torch.float32
    evidence.sum().backward()
    assert tokens.grad is not None
    assert projection.weight.grad is not None


def test_router_keeps_fp32_math_inside_bfloat16_autocast():
    torch.manual_seed(9)
    router = QuestionImageRelationalRouter(u_dim=4, q_dim=6, hidden_dim=8)
    tokens = torch.randn(1, 4, 4, dtype=torch.bfloat16, requires_grad=True)
    question = torch.randn(1, 6, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        weights = router(tokens, question, image_grid_thw=torch.tensor([[1, 2, 2]]))
    assert weights.dtype == torch.float32
    weights.sum().backward()
    assert tokens.grad is not None
    assert all(parameter.grad is not None for parameter in router.parameters())


def test_evidence_keeps_fp32_projection_inside_bfloat16_autocast():
    torch.manual_seed(10)
    tokens = torch.randn(1, 4, 6, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.rand(1, 4, dtype=torch.bfloat16, requires_grad=True)
    projection = torch.nn.Linear(6, 10)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        evidence = build_router_evidence(weights, tokens, projection, visual_rms=torch.ones(tokens.shape[0]))
    assert evidence.dtype == torch.float32
    evidence.sum().backward()
    assert tokens.grad is not None
    assert projection.weight.grad is not None


def test_evidence_preserves_token_count_and_gradient():
    torch.manual_seed(2)
    tokens = torch.randn(2, 7, 6, requires_grad=True)
    weights = torch.rand(2, 7, requires_grad=True)
    projection = torch.nn.Linear(6, 10)
    evidence = build_router_evidence(weights, tokens, projection, visual_rms=torch.ones(tokens.shape[0]))
    assert evidence.shape == (2, 7, 10)
    evidence.sum().backward()
    assert tokens.grad is not None
    assert weights.grad is not None
    assert projection.weight.grad is not None
