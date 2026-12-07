"""Execute the production actor's forward methods without importing Ray/FSDP."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def actor_methods():
    tree = ast.parse((ROOT / "verl/workers/actor/dp_actor.py").read_text(encoding="utf-8"))
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "DataParallelPPOActor")
    wanted = {"_call_model", "_forward_micro_batch", "_select_response_positions", "_build_response_positions"}
    cls.bases = []
    cls.body = [x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name in wanted]
    globals_ = {"torch": torch, "nn": nn, "Optional": Optional,
        "functional_meta_call": load("meta_wiring_runtime", "verl/workers/meta_model.py").functional_meta_call,
        "logprobs_from_logits": lambda logits, responses: logits.log_softmax(-1).gather(-1, responses[..., None]).squeeze(-1)}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "production_actor_forward", "exec"), globals_)
    return globals_["DataParallelPPOActor"]


class Config(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


class BackboneOutput(SimpleNamespace):
    def __getitem__(self, key):
        return self.last_hidden_state


@pytest.mark.parametrize("kind", ["actor", "meta", "ref"])
@pytest.mark.parametrize("explicit_start", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.filterwarnings("ignore:In CPU autocast, but the target dtype is not supported:UserWarning")
def test_actual_forward_selects_before_head_without_selecting_twice(kind, explicit_start, dtype):
    qwen = load("qwen_wiring", "verl/models/transformers/qwen3_5.py")
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(19, 7)
            self.lm_head = nn.Linear(7, 19)
            self.config = SimpleNamespace(model_type="qwen3_5")
            self.seen = []
            self._mate_checkpoint_full_call = True
            self.lm_head.register_forward_pre_hook(lambda m, args: self.seen.append(args[0].shape))
        def model(self, ids, **kwargs):
            return BackboneOutput(last_hidden_state=self.embedding(ids), past_key_values=None,
                                  hidden_states=None, attentions=None, rope_deltas=None)
        def forward(self, input_ids, **kwargs):
            return qwen.forward_with_normal_backend(self, input_ids=input_ids, **kwargs)

    torch.manual_seed(11)
    model = Model()
    actor = actor_methods()()
    actor.actor_module = model
    actor.meta_student_module = model if kind == "meta" else None
    actor.config = Config() if kind == "ref" else Config(policy_loss=Config(loss_mode="mate_opd"))
    actor.use_fused_kernels = actor.use_remove_padding = actor.use_ulysses_sp = actor.use_prefix_grouper = False
    actor.device_name, actor.param_dtype = "cpu", dtype
    ids = torch.randint(0, 19, (2, 12))
    responses = torch.randint(0, 19, (2, 3))
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "responses": responses,
             "position_ids": torch.arange(12)[None, None, :].expand(2, 4, 12)}
    if explicit_start:
        batch["response_start_idx"] = torch.tensor([4, 8])
    with torch.autocast("cpu", dtype=dtype, enabled=dtype != torch.float32):
        full = actor._call_model(model, None, input_ids=ids).logits
        expected_logits = actor._select_response_positions(full, 3, batch.get("response_start_idx"))
        expected_all = expected_logits.float().log_softmax(-1) if kind in ("actor", "meta") else expected_logits.log_softmax(-1)
        expected = expected_all.gather(-1, responses[..., None]).squeeze(-1)
    model.seen.clear()
    result = actor._forward_micro_batch(batch, temperature=1.0, return_all_logps=True)
    assert model.seen[-1][1] == (12 if kind == "ref" else 3)
    assert result["all_logps"].shape == (2, 3, 19)
    # Projecting [B,R,H] instead of [B,S,H] can change BF16 GEMM rounding.
    tol = dict(atol=0.02, rtol=0.001) if dtype == torch.bfloat16 else dict(atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(result["log_probs"], expected, **tol)
    torch.testing.assert_close(result["all_logps"], expected_all, **tol)
