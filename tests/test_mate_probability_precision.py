"""Run the real teacher/student probability paths on CPU BF16 forward outputs."""
import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch
from torch import nn

from test_mate_response_wiring import actor_methods, Config
from test_reliable_opd_loss import load_production_loss, inputs
from test_router_stability import router_module

ROOT = Path(__file__).resolve().parents[1]


def teacher_actor(monkeypatch):
    # Replace dependency imports, not production method bodies.
    monkeypatch.setitem(sys.modules, "verl.models.vision_router", router_module)
    mm = ModuleType("verl.utils.model")
    mm.extract_multi_modal_inputs = lambda value: value
    monkeypatch.setitem(sys.modules, "verl.utils.model", mm)
    tree = ast.parse((ROOT / "verl/workers/actor/dp_actor.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DataParallelPPOActor")
    cls.bases = []
    cls.body = [n for n in cls.body if getattr(n, "name", None) in
                {"_forward_mate_opd_teacher", "_mate_question_summary"}]
    scope = dict(torch=torch, logprobs_from_logits=lambda x, ids: x.log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1))
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "real_teacher_forward", "exec"), scope)
    return scope[cls.name]()


class TinyTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = NS(model_type="qwen3_5", vision_config=NS(spatial_merge_size=2))
        torch.manual_seed(31)
        self.register_buffer("visual", torch.randn(4, 4))
        self.register_buffer("original_visual", torch.randn(1, 6))
        self.register_buffer("hidden", torch.randn(1, 5, 6))
        self.head = nn.Linear(6, 17, bias=False)
        self.requires_grad_(False)
        self.output_logits = None

    def forward(self, return_visual_features=False, router_evidence=None, **kwargs):
        if return_visual_features:
            return NS(visual_pre_merge=self.visual, visual_post_merge=self.original_visual,
                      final_hidden_state=self.hidden)
        residual = router_evidence.reshape(1, 1, 4, 6).mean(2)
        self.output_logits = self.head(self.original_visual[None] + residual).expand(1, 2, 17)
        return NS(logits=self.output_logits)


@pytest.mark.parametrize("requires_grad,evidence_on", [(True, True), (False, True), (False, False)])
def test_real_teacher_normalizes_bf16_logits_in_fp32_and_reports_injection(monkeypatch, requires_grad, evidence_on):
    actor = teacher_actor(monkeypatch)
    actor.teacher_module = TinyTeacher()
    actor.actor_module = None
    actor.router = router_module.QuestionImageRelationalRouter(4, 6, hidden_dim=8)
    actor.router_evidence_proj = nn.Linear(4, 6, bias=False)
    actor.config = NS(router=NS(evidence_scale=1.))
    actor.device_name, actor.param_dtype = "cpu", torch.bfloat16
    teacher_inputs = dict(input_ids=torch.ones(1, 5, dtype=torch.long), attention_mask=torch.ones(1, 5),
                          position_ids=torch.arange(5)[None], response_start_idx=torch.tensor([3]),
                          responses=torch.tensor([[0, 1]]))
    model_inputs = dict(response_mask=torch.ones(1, 2), multi_modal_inputs={
        "pixel_values": torch.ones(4, 2), "image_grid_thw": torch.tensor([[1, 2, 2]])})
    result, metrics = actor._forward_mate_opd_teacher(model_inputs, teacher_inputs, .7, True,
                                                     router_requires_grad=requires_grad, evidence_enabled=evidence_on)
    assert actor.teacher_module.output_logits.dtype == torch.bfloat16
    assert result["all_logps"].dtype == torch.float32
    expected = (actor.teacher_module.output_logits.float() / .7).log_softmax(-1)
    torch.testing.assert_close(result["all_logps"], expected)
    torch.testing.assert_close(result["all_logps"].exp().sum(-1), torch.ones(1, 2))
    torch.testing.assert_close(result["log_probs"], expected.gather(-1, teacher_inputs["responses"][..., None]).squeeze(-1))
    assert result["all_logps"].requires_grad == requires_grad
    assert metrics["mate_opd/evidence_to_visual_rms"] > 0 if evidence_on else metrics["mate_opd/evidence_to_visual_rms"] == 0
    assert "mate_opd/router_score_min" in metrics
    if requires_grad:
        result["all_logps"][..., 0].sum().backward()
        assert actor.router.proj_u.weight.grad.abs().sum() > 0
        assert actor.router_evidence_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["actor", "meta"])
def test_real_student_and_meta_use_same_fp32_distribution(kind):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = NS(model_type="qwen3_5")
            self.logits = nn.Parameter(torch.linspace(-5, 5, 17))
        def forward(self, input_ids, response_length=None, **kwargs):
            n = response_length or input_ids.shape[-1]
            return NS(logits=self.logits.bfloat16()[None, None, :].expand(1, n, 17))
    model = Model()
    actor = actor_methods()()
    actor.actor_module = model
    actor.meta_student_module = model if kind == "meta" else None
    actor.config = Config(policy_loss=Config(loss_mode="mate_opd"))
    actor.use_fused_kernels = actor.use_remove_padding = actor.use_ulysses_sp = actor.use_prefix_grouper = False
    actor.device_name, actor.param_dtype = "cpu", torch.bfloat16
    batch = dict(input_ids=torch.ones(1, 5, dtype=torch.long), attention_mask=torch.ones(1, 5),
                 position_ids=torch.arange(5)[None], responses=torch.tensor([[0, 1]]))
    result = actor._forward_micro_batch(batch, temperature=.7, return_all_logps=True)
    expected = (model.logits.bfloat16().float() / .7).log_softmax(-1)[None, None].expand(1, 2, 17)
    assert result["all_logps"].dtype == torch.float32 and result["log_probs"].dtype == torch.float32
    torch.testing.assert_close(result["all_logps"], expected)
    torch.testing.assert_close(result["log_probs"], expected.gather(-1, batch["responses"][..., None]).squeeze(-1))


def test_full_vocabulary_kl_promotes_low_precision_arithmetic():
    args = inputs()
    for name in ("student_log_probs", "teacher_log_probs", "student_all_log_probs", "teacher_all_log_probs"):
        args[name] = args[name].bfloat16()
    loss, _ = load_production_loss()(**args)
    precise = {k: v.float() if torch.is_tensor(v) else v for k, v in args.items()}
    expected, _ = load_production_loss()(**precise)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected)
