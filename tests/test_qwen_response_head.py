"""Gather hidden states before lm_head without losing response alignment/gradients."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import pytest

spec = importlib.util.spec_from_file_location("qwen_response_test", Path(__file__).parents[1] / "verl/models/transformers/qwen3_5.py")
qwen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qwen)


class Outputs(SimpleNamespace):
    def __getitem__(self, key):
        return self.last_hidden_state if key == 0 else None


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = nn.Linear(5, 13)
        self.hidden = nn.Parameter(torch.randn(2, 12, 5))
        self.seen = []
        self.lm_head.register_forward_pre_hook(lambda m, args: self.seen.append(args[0].shape))
    def model(self, input_ids, **kwargs):
        assert "response_start_idx" not in kwargs and "response_length" not in kwargs
        assert "skip_lm_head" not in kwargs
        return Outputs(last_hidden_state=self.hidden, past_key_values=None,
                       hidden_states=None, attentions=None, rope_deltas=None,
                       final_hidden_state=self.hidden, visual_pre_merge=None, visual_post_merge=None)


def test_per_row_shifted_positions_match_full_head_and_second_derivatives():
    torch.manual_seed(19)
    model = Model()
    starts = torch.tensor([4, 8])
    positions = starts[:, None] - 1 + torch.arange(3)[None, :]
    full = qwen.forward_with_normal_backend(model).logits
    expected = full.gather(1, positions[..., None].expand(2, 3, 13))
    selected = qwen.forward_with_normal_backend(model, response_start_idx=starts, response_length=3).logits
    assert selected.shape == (2, 3, 13)
    assert model.seen[-1] == (2, 3, 5)
    torch.testing.assert_close(selected, expected)
    args = tuple(model.parameters())
    def derivatives(out):
        first = torch.autograd.grad(out.square().mean(), args, create_graph=True, retain_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in first), args, retain_graph=True)
        return first + second
    for a, b in zip(derivatives(selected), derivatives(expected)):
        torch.testing.assert_close(a, b)


def test_tail_prediction_positions_and_feature_probe_skip_vocab_head():
    model = Model()
    full = qwen.forward_with_normal_backend(model).logits
    selected = qwen.forward_with_normal_backend(model, response_length=3).logits
    torch.testing.assert_close(selected, full[:, -4:-1])
    model.seen.clear()
    probe = qwen.forward_with_normal_backend(model, skip_lm_head=True, return_visual_features=True)
    assert probe.logits is None and not model.seen
    assert probe.final_hidden_state is model.hidden


@pytest.mark.parametrize("starts,length", [(torch.tensor([0, 2]), 3), (torch.tensor([12, 12]), 3),
                                         (torch.tensor([3]), 3), (None, 0)])
def test_invalid_prediction_positions_fail(starts, length):
    with pytest.raises(ValueError):
        qwen.forward_with_normal_backend(Model(), response_start_idx=starts, response_length=length)


def test_masked_gt_padding_may_extend_past_shorter_row_without_affecting_loss():
    model = Model()
    starts, mask = torch.tensor([12, 7]), torch.tensor([[1, 0, 0], [1, 1, 1]])
    full = qwen.forward_with_normal_backend(model).logits
    expected = full[0, 11].square().sum() + full[1, 6:9].square().sum()
    selected = qwen.forward_with_normal_backend(model, response_length=3,
        response_start_idx=starts, response_mask=mask).logits
    loss = (selected.square().sum(-1) * mask).sum()
    torch.testing.assert_close(loss, expected)
    for a, b in zip(torch.autograd.grad(loss, tuple(model.parameters())),
                    torch.autograd.grad(expected, tuple(model.parameters()))):
        torch.testing.assert_close(a, b)
