"""Unit tests for the patched Qwen3.5 PPO output contract."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch


_QWEN_PATH = Path(__file__).parents[1] / "verl" / "models" / "transformers" / "qwen3_5.py"
_SPEC = importlib.util.spec_from_file_location("qwen3_5_patch", _QWEN_PATH)
_QWEN_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_QWEN_MODULE)


class _DummyHead(torch.nn.Module):
    def forward(self, hidden_states):
        return hidden_states + 1


class _DummyConditionalGeneration:
    def __init__(self, outputs):
        self._outputs = outputs
        self.lm_head = _DummyHead()

    def model(self, input_ids, **kwargs):
        return self._outputs


def test_qwen3_5_normal_backend_preserves_router_and_cache_outputs():
    hidden_states = torch.randn(2, 3, 5)
    visual_pre_merge = torch.randn(8, 7)
    visual_post_merge = torch.randn(2, 5)
    past_key_values = object()
    class _Outputs(SimpleNamespace):
        def __getitem__(self, index):
            assert index == 0
            return self.last_hidden_state

    outputs = _Outputs(
        last_hidden_state=hidden_states,
        hidden_states=(hidden_states,),
        attentions=(torch.randn(1),),
        past_key_values=past_key_values,
        rope_deltas=torch.tensor([2, 3]),
        visual_pre_merge=visual_pre_merge,
        visual_post_merge=visual_post_merge,
        final_hidden_state=hidden_states,
    )
    model = _DummyConditionalGeneration(outputs)
    result = _QWEN_MODULE.forward_with_normal_backend(model, input_ids=torch.ones(2, 3, dtype=torch.long))

    assert torch.equal(result.logits, hidden_states + 1)
    assert result.past_key_values is past_key_values
    assert result.hidden_states == outputs.hidden_states
    assert result.attentions == outputs.attentions
    assert torch.equal(result.rope_deltas, outputs.rope_deltas)
    assert result.visual_pre_merge is visual_pre_merge
    assert result.visual_post_merge is visual_post_merge
    assert result.final_hidden_state is hidden_states


def test_qwen3_5_input_embeddings_are_supported_without_input_ids():
    class _Embedding(torch.nn.Module):
        def forward(self, input_ids):
            return torch.zeros(*input_ids.shape, 4)

    class _Model:
        def get_input_embeddings(self):
            return _Embedding()

    inputs_embeds = torch.randn(2, 3, 4)
    result = _QWEN_MODULE._get_input_embeds(_Model(), input_ids=None, inputs_embeds=inputs_embeds)
    assert result["inputs_embeds"] is inputs_embeds
    assert result["attention_mask"] is None


def test_qwen3_5_multimodal_inputs_return_updated_embeddings_with_router_grad():
    class _Embedding(torch.nn.Module):
        def forward(self, input_ids):
            return torch.zeros(*input_ids.shape, 4)

    class _Visual(torch.nn.Module):
        dtype = torch.float32

        def forward(self, pixel_values, grid_thw):
            return SimpleNamespace(
                last_hidden_state=torch.ones(4, 4),
                pooler_output=torch.full((1, 4), 3.0),
            )

    class _Model:
        def __init__(self):
            self.embedding = _Embedding()
            self.visual = _Visual()
            self.config = SimpleNamespace(
                image_token_id=9,
                vision_config=SimpleNamespace(spatial_merge_size=2),
            )

        def get_input_embeddings(self):
            return self.embedding

    model = _Model()
    input_ids = torch.tensor([[1, 9, 2]])
    pixel_values = torch.ones(4, 4)
    image_grid_thw = torch.tensor([[1, 2, 2]])
    router_evidence = torch.full((1, 4, 4), 2.0, requires_grad=True)

    result = _QWEN_MODULE._get_input_embeds(
        model,
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        router_evidence=router_evidence,
    )

    returned = result["inputs_embeds"]
    assert returned.requires_grad
    assert torch.equal(returned[0, 0], torch.zeros(4))
    assert torch.equal(returned[0, 1], torch.full((4,), 5.0))
    returned.sum().backward()
    assert router_evidence.grad is not None
