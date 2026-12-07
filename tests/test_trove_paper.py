"""CPU checks for TROVE's distinct original/crop paths and paper objective."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from test_causal_outer_opd import case
from test_reliable_opd_actor import load_file


def modules(monkeypatch):
    math_ops = load_file("paper_math_ops", "verl/models/trove.py")
    monkeypatch.setitem(sys.modules, "verl.models.trove", math_ops)
    from types import ModuleType
    utils = ModuleType("verl.utils.model")
    utils.extract_multi_modal_inputs = lambda rows: {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    monkeypatch.setitem(sys.modules, "verl.utils.model", utils)
    runner = load_file("paper_teacher", "verl/workers/trove_teacher.py")
    router = load_file("paper_router", "verl/models/vision_router.py")
    return math_ops, runner, router


def test_stabilized_router_score_with_paper_spatial_coefficient(monkeypatch):
    _, _, module = modules(monkeypatch)
    torch.manual_seed(42)
    model = module.QuestionImageRelationalRouter(4, 6, hidden_dim=8, relational_lambda=.5)
    x, h = torch.randn(1, 8, 4), torch.randn(1, 6)
    grid = torch.tensor([[1, 2, 4]])
    with torch.no_grad():
        model.rel_row_embed.weight.uniform_(.1, .3)
    keys = model.proj_u(x)
    keys = keys / (keys.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    query = (model.proj_q(h) * model.proj_g(keys.mean(1))) @ model.score_weight
    query = query / (query.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    bias = model._compute_2d_relative_bias_summary(8, 1, 2, 4, x.device)
    scores = (query[:, None] * keys).sum(-1) / 8**.5 + .5*bias
    expected = scores.sigmoid()
    torch.testing.assert_close(model(x, h, image_grid_thw=grid), expected)
    assert model(x * .1, h * .1, image_grid_thw=grid).std(unbiased=False) > .01


def test_trove_global_question_split():
    split = load_file("trove_identity_test", "verl/trainer/ppo/mate_ground_truth.py").trove_dispatch_order
    ids = ["a", "b", "c", "a", "b", "d", "e", "f"]
    order = split(ids, 4)
    assert sorted(order) == list(range(8))
    assert {ids[i] for i in order[::2]}.isdisjoint(ids[i] for i in order[1::2])


def test_original_and_crop_use_distinct_slots_and_off_has_no_crop(monkeypatch):
    math_ops, runner, routers = modules(monkeypatch)
    torch.manual_seed(1)

    class Teacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = NS(vision_config=NS(spatial_merge_size=2), vision_end_token_id=9)
            self.images = []
            self.features = torch.randn(8, 4)
            self.head = nn.Linear(6, 12)
            self.requires_grad_(False)

        def forward(self, input_ids, pixel_values, position_ids, **kw):
            self.images.append(float(pixel_values.mean()))
            emb = torch.ones(input_ids.shape + (6,)) * pixel_values.mean()
            if kw.get("return_visual_features"):
                return NS(final_hidden_state=emb, visual_pre_merge=self.features)
            if "trove_evidence" in kw:
                emb = math_ops.attach_evidence(emb, kw["trove_slot_mask"], kw["trove_evidence"])
                assert kw["response_start_idx"].item() == 13
                assert input_ids[0, :3].tolist() == [2, 8, 9]
                assert position_ids.shape == (4, 1, 15)
                assert kw["trove_evidence"].shape == (1, 8, 6)
            else:
                assert kw["response_start_idx"].item() == 5
            return NS(logits=self.head(emb.sum(1))[:,None].expand(-1,2,-1))

    teacher = Teacher()
    cfg = NS(trove_evidence_source="crop", trove_gate="learned", max_reprompt_len=13)
    actor = NS(config=NS(self_distillation=cfg),teacher_module=teacher,device_name="cpu",param_dtype=torch.bfloat16,
               router=routers.QuestionImageRelationalRouter(4,6,hidden_dim=8,relational_lambda=.5),
               router_evidence_proj=nn.Linear(4,6,bias=False))
    mm = lambda grid,value: [{"pixel_values":torch.full((int(torch.tensor(grid).prod()),4),value),
                              "image_grid_thw":torch.tensor([grid])}]
    ids=torch.tensor([[2,8,9,3,4,5,6]])
    old={"input_ids":ids,"attention_mask":torch.ones_like(ids),"position_ids":torch.arange(7).expand(1,4,-1),
         "response_start_idx":torch.tensor([5])}
    inputs={"responses":ids[:,-2:],"response_mask":torch.ones(1,2),"multi_modal_inputs":mm([1,2,2],2.),
            "trove_crop_multi_modal_inputs":mm([1,2,4],5.),"trove_crop_input_ids":ids[:,:5],
            "trove_crop_attention_mask":torch.ones(1,5),"trove_crop_position_ids":torch.arange(5).expand(1,4,-1),
            "trove_crop_question_mask":torch.tensor([[False,True,False,True,False]])}
    off,_=runner.teacher_forward(actor,inputs,old,1.,True,False,False)
    assert teacher.images==[2.] and not off["all_logps"].requires_grad
    on,metrics=runner.teacher_forward(actor,inputs,old,1.,True,True,True)
    assert metrics["trove/crop_gate_std"] > .01
    assert teacher.images==[2.,5.,2.]
    on["log_probs"].mean().backward()
    assert actor.router_evidence_proj.weight.grad.abs().sum()>0
    assert actor.router.proj_u.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in teacher.parameters())


@pytest.mark.parametrize("alpha",[0.,.5,1.])
def test_trove_full_vocab_virtual_update(monkeypatch, alpha):
    modules(monkeypatch)
    actor,router,teacher,cfg,inner,outer,_,_=case()
    cfg.alpha=alpha
    cfg.trove_enabled=True
    cfg.trove_outer="full"
    actor.config.loss_agg_mode="seq-mean-token-mean"
    metrics=actor._update_mate_opd_outer_meta_impl(inner,outer,1.,cfg,1)
    assert metrics["mate_opd/outer_loss"] == pytest.approx(metrics["mate_opd/outer_on_ce"] + metrics["mate_opd/causal_loss"])
    assert router.grad is not None and torch.isfinite(router.grad) and router.grad.abs()>0
    assert teacher.weight.grad is None


def test_tiny_qwen_original_image_and_different_crop(monkeypatch):
    _, runner, routers = modules(monkeypatch)
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    patched = load_file("paper_tiny_qwen", "verl/models/transformers/qwen3_5.py")
    config = Qwen3_5Config(
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         vocab_size=80, layer_types=["full_attention"],
                         rope_parameters={"rope_type": "default", "mrope_section": [1, 1, 2], "rope_theta": 10000.0}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                           patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
                           out_hidden_size=32, num_position_embeddings=16),
        image_token_id=72, vision_start_token_id=71, vision_end_token_id=73, video_token_id=74)
    config._attn_implementation = "eager"
    torch.manual_seed(42)
    model = Qwen3_5ForConditionalGeneration(config).eval().requires_grad_(False)
    monkeypatch.setattr(type(model.model), "forward", patched.qwen3_5_base_forward)
    monkeypatch.setattr(type(model), "forward", patched.forward_with_normal_backend)
    actor = NS(teacher_module=model, device_name="cpu", param_dtype=torch.bfloat16,
               config=NS(self_distillation=NS(trove_evidence_source="crop", trove_gate="learned", max_reprompt_len=20)),
               router=routers.QuestionImageRelationalRouter(32,32,hidden_dim=12,relational_lambda=.5),
               router_evidence_proj=nn.Linear(32,32,bias=False))
    original=torch.tensor([[2,71,72,73,3,4,11,12]])
    crop=torch.tensor([[2,71,72,72,73,3,4]])
    mm=lambda w:[{"pixel_values":torch.randn(2*w,24),"image_grid_thw":torch.tensor([[1,2,w]])}]
    inputs={"responses":original[:,-2:],"response_mask":torch.ones(1,2),"multi_modal_inputs":mm(2),
            "trove_crop_multi_modal_inputs":mm(4),"trove_crop_input_ids":crop,
            "trove_crop_attention_mask":torch.ones_like(crop),"trove_crop_position_ids":torch.arange(7).expand(1,4,-1),
            "trove_crop_question_mask":torch.tensor([[False,False,True,True,False,True,False]])}
    common={"input_ids":original,"attention_mask":torch.ones_like(original),
            "position_ids":torch.arange(8).expand(1,4,-1),"response_start_idx":torch.tensor([6])}
    off,_=runner.teacher_forward(actor,inputs,common,1.,True,False,False)
    on,_=runner.teacher_forward(actor,inputs,common,1.,True,True,True)
    assert on["all_logps"].shape==off["all_logps"].shape==(1,2,80)
    assert not torch.equal(on["all_logps"],off["all_logps"])
    on["log_probs"].sum().backward()
    assert torch.isfinite(actor.router.proj_u.weight.grad).all() and actor.router.proj_u.weight.grad.abs().sum()>0
