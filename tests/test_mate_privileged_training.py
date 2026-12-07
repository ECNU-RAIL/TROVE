"""Exercise crop/text wiring, response alignment and real Router gradients."""
import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from test_mate_probability_precision import teacher_actor
from test_router_stability import router_module
from test_reliable_gt_batch import Batch, Config, gt_builder, select_actor_fields

ROOT = Path(__file__).resolve().parents[1]


def helper(monkeypatch=None):
    path = ROOT / "verl/trainer/ppo/mate_privileged.py"
    assert path.exists(), "Crop/text training helper is missing"
    spec = importlib.util.spec_from_file_location("mate_privileged_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if monkeypatch:
        monkeypatch.setitem(sys.modules, "verl.trainer.ppo.mate_privileged", mod)
    return mod


def fixture_batch():
    raw = [[{"role": "user", "content": [{"type": "image", "image": "ORIGINAL"},
             {"type": "text", "text": f"Question {i}? A. red B. blue"}]}] for i in range(2)]
    return Batch({"input_ids": torch.tensor([[1, 2, 7, 8], [1, 2, 7, 0]]),
                  "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
                  "position_ids": torch.arange(4)[None].repeat(2, 1),
                  "responses": torch.tensor([[7, 8], [7, 0]]),
                  "response_mask": torch.tensor([[1, 1], [1, 0]])},
                 {"raw_prompt": raw, "bbox_images": [["CROP0"], ["CROP1"]],
                  "reward_model": [{"ground_truth": "B"}, {"ground_truth": "B"}],
                  "privileged_visual_evidence": ["VISIBLE_BLUE", "VISIBLE_BLUE"],
                  "privileged_solution": ["REFERENCE_SHORT", "REFERENCE_LONGER"],
                  "privileged_answer": ["B", "B"]})


def fixture_trainer():
    trainer = NS(config=Config(data=Config(max_prompt_length=100, choice_answer_only=True),
                      actor_rollout_ref=Config(actor=Config(policy_loss=Config(loss_mode="mate_opd"),
                          self_distillation=Config(privileged_teacher_enabled=True, privileged_include_answer=True,
                              teacher_image_key="bbox_images", max_reprompt_len=100,
                              teacher_reliability_enabled=False, teacher_ce_fallback_enabled=False,
                              answer_target_calibration_enabled=False)))),
                 tokenizer=NS(pad_token_id=0, eos_token_id=9, encode=lambda *a, **k: [3]))
    calls = []

    def swap(messages, images):
        new = copy.deepcopy(messages)
        new[0]["content"][0]["image"] = images[0]
        return new

    def encode(messages, response, mask, **kwargs):
        calls.append(copy.deepcopy(messages))
        is_reference = "REFERENCE" in str(messages)
        width = 6 if "LONGER" in str(messages) else (5 if is_reference else 3)
        ids = torch.cat([torch.arange(10, 10 + width), response.cpu()])
        attention = torch.cat([torch.ones(width, dtype=torch.long), mask.long().cpu()])
        positions = torch.arange(len(ids))[None].repeat(4, 1)
        image = messages[0]["content"][0]["image"]
        mm = {"pixel_values": torch.ones(4, 2) * (2 if image.startswith("CROP") else 9),
              "image_grid_thw": torch.tensor([[1, 2, 2]])}
        return ids, attention, positions, torch.tensor(width), mm

    trainer._swap_images_in_messages = swap
    trainer._build_teacher_prompt_inputs = encode
    return trainer, calls


def test_real_trainer_builds_crop_teacher_clean_router_original_outer(monkeypatch):
    helper(monkeypatch)
    batch, (trainer, calls) = fixture_batch(), fixture_trainer()
    before = copy.deepcopy(batch.non_tensor_batch)
    result, metrics = gt_builder()(trainer, batch, torch.zeros(2, 2))
    assert "router_context_input_ids" in result.batch
    assert result.batch["teacher_response_start_idx"].tolist() == [5, 6]
    for i, start in enumerate(result.batch["teacher_response_start_idx"]):
        assert torch.equal(result.batch["teacher_input_ids"][i, start:start+2], batch.batch["responses"][i])
    assert result.batch["router_context_input_ids"].shape == (2, 3)
    assert result.batch["router_context_position_ids"].shape == (2, 4, 3)
    teacher_calls = [m for m in calls if "REFERENCE" in str(m)]
    assert len(teacher_calls) == 2 and all("CROP" in str(m) for m in teacher_calls)
    assert any("ORIGINAL" in str(m) for m in calls)  # outer GT always uses Student view
    assert batch.non_tensor_batch == before
    assert result.non_tensor_batch["teacher_multi_modal_inputs"][0]["pixel_values"].mean() == 2
    assert result.non_tensor_batch["gt_multi_modal_inputs"][0]["pixel_values"].mean() == 9
    assert metrics["mate_opd/privileged_teacher_enabled"] == 1
    transport = Batch({**batch.batch, **result.batch, "old_log_probs": torch.zeros(2, 2)}, result.non_tensor_batch)
    selected = select_actor_fields(transport, causal=True, privileged=True)
    assert "router_context_input_ids" in selected.batch
    assert "teacher_multi_modal_inputs" in selected.non_tensor_batch


def test_missing_reference_or_crop_is_not_silently_replaced(monkeypatch):
    m = helper(monkeypatch)
    for field in ("bbox_images", "privileged_solution", "privileged_answer"):
        batch, (trainer, _) = fixture_batch(), fixture_trainer()
        del batch.non_tensor_batch[field]
        with pytest.raises((ValueError, KeyError), match=field):
            m.build_privileged_teacher_batch(trainer, batch)


class CropTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = NS(model_type="qwen3_5")
        torch.manual_seed(12)
        self.register_buffer("u", torch.randn(4, 4))
        self.head = nn.Linear(6, 11, bias=False)
        self.requires_grad_(False)
        self.calls = []

    def forward(self, input_ids, pixel_values, return_visual_features=False, router_evidence=None, **kwargs):
        self.calls.append((return_visual_features, input_ids.detach().clone(), pixel_values.detach().clone(),
                           None if router_evidence is None else router_evidence.detach().clone()))
        original = torch.ones(1, 6, dtype=torch.float64) * pixel_values.mean()
        if return_visual_features:
            return NS(visual_pre_merge=self.u.double(), visual_post_merge=original,
                      final_hidden_state=input_ids.double().unsqueeze(-1).expand(-1, -1, 6))
        hidden = original + router_evidence.mean(1) + input_ids[:, :1] * .001
        return NS(logits=self.head(hidden).unsqueeze(1).expand(-1, 2, -1))


def teacher_case(monkeypatch):
    actor = teacher_actor(monkeypatch)
    actor.teacher_module = CropTeacher().double()
    actor.actor_module = None
    actor.router = router_module.QuestionImageRelationalRouter(4, 6, hidden_dim=8).double()
    actor.router_evidence_proj = nn.Linear(4, 6, bias=False, dtype=torch.float64)
    actor.config = NS(router=NS(evidence_scale=1.), self_distillation=NS(privileged_teacher_enabled=True))
    actor.device_name, actor.param_dtype = "cpu", torch.bfloat16
    crop = {"pixel_values": torch.full((4, 2), 2.), "image_grid_thw": torch.tensor([[1, 2, 2]])}
    teacher = dict(input_ids=torch.tensor([[90, 91, 92, 93, 94, 0, 1]]),
                   attention_mask=torch.ones(1, 7), position_ids=torch.arange(7)[None],
                   responses=torch.tensor([[0, 1]]), response_start_idx=torch.tensor([5]), multi_modal_inputs=crop)
    inputs = dict(response_mask=torch.ones(1, 2), multi_modal_inputs={
                      "pixel_values": torch.full((16, 2), 9.), "image_grid_thw": torch.tensor([[1, 4, 4]])},
                  router_context_input_ids=torch.tensor([[2, 3, 4]]),
                  router_context_attention_mask=torch.ones(1, 3),
                  router_context_position_ids=torch.arange(3)[None], router_context_response_start_idx=torch.tensor([3]))
    return actor, inputs, teacher


def test_production_teacher_uses_crop_in_both_passes_and_text_only_in_supervision(monkeypatch):
    actor, inputs, teacher = teacher_case(monkeypatch)
    result, metrics = actor._forward_mate_opd_teacher(inputs, teacher, 1., True)
    calls = actor.teacher_module.calls
    assert calls[0][1].tolist() == [[2, 3, 4]], "Router context must not contain reference text or rollout"
    assert torch.equal(calls[1][1], teacher["input_ids"])
    assert all(c[2].shape == (4, 2) and c[2].mean() == 2 for c in calls)
    assert result["all_logps"].shape == (1, 2, 11)
    result["all_logps"][..., 0].sum().backward()
    assert actor.router.proj_u.weight.grad.norm() > 0
    assert actor.router_evidence_proj.weight.grad.norm() > 0
    assert all(p.grad is None for p in actor.teacher_module.parameters())
    actor.teacher_module.calls.clear()
    _, metrics = actor._forward_mate_opd_teacher(inputs, teacher, 1., True,
                                                 router_requires_grad=False, evidence_enabled=False)
    assert actor.teacher_module.calls[1][3].count_nonzero() == 0
    assert actor.teacher_module.calls[1][2].mean() == 2
    assert torch.equal(actor.teacher_module.calls[1][1], teacher["input_ids"])


def test_new_mode_requires_explicit_clean_context_and_crop(monkeypatch):
    actor, inputs, teacher = teacher_case(monkeypatch)
    del inputs["router_context_input_ids"]
    with pytest.raises(ValueError, match="Router context"):
        actor._forward_mate_opd_teacher(inputs, teacher, 1., True)


def test_protocol_prevents_old_or_different_text_data_resume():
    m = helper()
    new = Config(privileged_teacher_enabled=True, privileged_include_answer=True,
                 privileged_dataset_fingerprint="dataset-1")
    m.validate_checkpoint_protocol(m.input_protocol(new), new)
    m.validate_checkpoint_protocol(None, Config())
    for saved in (None, {"view": "original_v1"},
                  m.input_protocol(Config(**{**new, "privileged_dataset_fingerprint": "dataset-2"})),
                  m.input_protocol(Config(**{**new, "privileged_include_answer": False}))):
        with pytest.raises(ValueError, match="protocol/data"):
            m.validate_checkpoint_protocol(saved, new)


def test_actual_crop_teacher_virtual_update_has_correct_mixed_gradient(monkeypatch):
    from types import MethodType
    from test_reliable_opd_actor import production_actor
    actual, inputs, teacher = teacher_case(monkeypatch)
    actor = production_actor()()
    actor.__dict__.update(actual.__dict__)
    actor._forward_mate_opd_teacher = MethodType(type(actual)._forward_mate_opd_teacher, actor)
    actor.config = Config(grad_clip=1., loss_agg_mode="token-mean", global_batch_info={},
                         router=NS(causal_outer_enabled=True, evidence_scale=1.),
                         self_distillation=NS(privileged_teacher_enabled=True))
    student = nn.Linear(1, 11, bias=False, dtype=torch.float64)
    actor.meta_student_module = student
    actor._meta_base_optimizer_state = {"weight": {"step": torch.tensor(3.),
        "exp_avg": torch.full_like(student.weight, .02), "exp_avg_sq": torch.full_like(student.weight, .03)}}
    actor._meta_base_param_groups = [{"params": ["weight"], "lr": .02, "betas": (.9, .999),
                                    "eps": .1, "weight_decay": .01}]
    actor._log_mate_meta_memory = lambda _: None

    def student_forward(batch, functional_params=None, **kwargs):
        assert batch["multi_modal_inputs"]["pixel_values"].mean() == 9
        x = torch.ones(batch["responses"].shape[0], 1, dtype=torch.float64)
        logits = (torch.func.functional_call(student, functional_params, (x,))
                  if functional_params is not None else student(x))
        lp = logits.log_softmax(-1)[:, None].expand(-1, batch["responses"].shape[1], -1)
        return {"all_logps": lp, "log_probs": lp.gather(-1, batch["responses"][..., None]).squeeze(-1)}

    actor._forward_micro_batch = student_forward
    inner = {**inputs, "input_ids": torch.ones(1, 6, dtype=torch.long), "responses": teacher["responses"],
             "teacher_multi_modal_inputs": teacher["multi_modal_inputs"],
             **{"teacher_" + k: v for k, v in teacher.items() if k in
                ("input_ids", "attention_mask", "position_ids", "response_start_idx")}}
    outer = {"gt_input_ids": torch.ones(1, 4, dtype=torch.long), "gt_attention_mask": torch.ones(1, 4),
             "gt_position_ids": torch.arange(4)[None], "gt_responses": torch.tensor([[3, 4]]),
             "gt_response_mask": torch.ones(1, 2), "gt_answer_mask": torch.tensor([[1, 0]]),
             "gt_response_start_idx": torch.tensor([2]), "gt_multi_modal_inputs": inputs["multi_modal_inputs"]}
    sd = NS(full_logit_distillation=True, distillation_topk=None, alpha=1., gamma=1., is_clip=None,
            teacher_reliability_enabled=False, teacher_ce_fallback_enabled=False, answer_target_calibration_enabled=False)
    before = student.weight.detach().clone()
    def run():
        actor.router.zero_grad()
        actor.router_evidence_proj.zero_grad()
        return actor._update_mate_opd_outer_meta_impl(inner, outer, 1., sd, 1)
    run()
    assert actor.router.proj_u.weight.grad.norm() > 0
    gradient = actor.router_evidence_proj.weight.grad[0, 0].item()
    epsilon = 1e-5
    with torch.no_grad(): actor.router_evidence_proj.weight[0, 0] += epsilon
    upper = run()["mate_opd/outer_loss"]
    with torch.no_grad(): actor.router_evidence_proj.weight[0, 0] -= 2 * epsilon
    lower = run()["mate_opd/outer_loss"]
    with torch.no_grad(): actor.router_evidence_proj.weight[0, 0] += epsilon
    assert gradient == pytest.approx((upper-lower)/(2*epsilon), rel=2e-4, abs=1e-8)
    torch.testing.assert_close(student.weight, before)


def test_prompt_tokenizer_never_truncates_privileged_context():
    import ast
    from typing import Optional
    tree = ast.parse((ROOT / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RayPPOTrainer")
    method = next(n for n in cls.body if getattr(n, "name", "") == "_build_teacher_prompt_inputs")
    scope = {"torch": torch, "Optional": Optional, "compute_position_id_with_mask": lambda mask: mask.cumsum(-1)-1}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "production_prompt", "exec"), scope)
    config = Config(data=Config(apply_chat_template_kwargs={}), actor_rollout_ref=Config(
        actor=Config(self_distillation=Config(privileged_teacher_enabled=True))))
    class Processor:
        def apply_chat_template(self, *a, **k): return "long reference"
        def __call__(self, **kwargs):
            assert kwargs["truncation"] is False
            return {"input_ids": torch.arange(10)[None], "attention_mask": torch.ones(1, 10, dtype=torch.long)}
    trainer = NS(config=config, processor=Processor(), _extract_images_from_messages=lambda m: [])
    with pytest.raises(ValueError, match="prompt has 10 tokens"):
        scope[method.name](trainer, [], torch.tensor([7]), torch.tensor([1]), 5)
    ids, mask, pos, start, _ = scope[method.name](trainer, [], torch.tensor([7, 8]), torch.tensor([1, 0]), 12)
    assert start == 10 and ids[-2:].tolist() == [7, 8] and mask[-2:].tolist() == [1, 0]


def test_worker_checkpoint_roundtrip_and_input_protocol_rejection(tmp_path, monkeypatch):
    import ast
    import os
    helper(monkeypatch)
    tree = ast.parse((ROOT / "verl/workers/fsdp_workers.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ActorRolloutRefWorker")
    cls.bases = []
    cls.decorator_list = []
    names = {"_save_mate_router_checkpoint", "_load_mate_router_checkpoint", "_cpu_checkpoint_state", "_atomic_torch_save"}
    cls.body = [n for n in cls.body if getattr(n, "name", "") in names]
    scope = {"torch": torch, "os": os, "MATE_ROUTER_CHECKPOINT_VERSION": 1, "copy_to_local": lambda p: p,
             "dist": NS(get_rank=lambda: 0, broadcast_object_list=lambda *a, **k: None)}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "production_checkpoint", "exec"), scope)
    worker = scope[cls.name]()
    worker._router_checkpoint_enabled = True
    worker.rank = 0
    sd = Config(privileged_teacher_enabled=True, privileged_include_answer=True, privileged_dataset_fingerprint="sample-data")
    worker.config = NS(actor=NS(self_distillation=sd))
    worker.router, worker.router_evidence_proj = nn.Linear(2, 2), nn.Linear(2, 3)
    params = list(worker.router.parameters()) + list(worker.router_evidence_proj.parameters())
    worker.router_optimizer = torch.optim.AdamW(params, lr=.01)
    sum(p.square().sum() for p in params).backward()
    worker.router_optimizer.step()
    before = [p.detach().clone() for p in params]
    state = copy.deepcopy(worker.router_optimizer.state_dict())
    worker._raise_distributed_sidecar_errors = lambda op, err: (_ for _ in ()).throw(RuntimeError(err)) if err else None
    worker._broadcast_mate_router_state = lambda: None
    worker._save_mate_router_checkpoint(str(tmp_path), 2)
    with torch.no_grad():
        for p in params: p.zero_()
    assert worker._load_mate_router_checkpoint(str(tmp_path)) == 2
    for got, expected in zip(params, before): torch.testing.assert_close(got, expected)
    for i, values in state["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(worker.router_optimizer.state_dict()["state"][i][key], value)
    sd["privileged_dataset_fingerprint"] = "other-data"
    with pytest.raises(RuntimeError, match="protocol/data"):
        worker._load_mate_router_checkpoint(str(tmp_path))


def test_reference_columns_survive_rollout_batch_extraction():
    import ast
    tree = ast.parse((ROOT / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RayPPOTrainer")
    method = next(n for n in cls.body if getattr(n, "name", "") == "_get_gen_batch")
    scope = {"DataProto": Batch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "production_rollout_extract", "exec"), scope)
    batch = fixture_batch()
    batch.non_tensor_batch["index"] = [0, 1]
    def pop(batch_keys, non_tensor_batch_keys):
        return Batch({}, {key: batch.non_tensor_batch.pop(key) for key in non_tensor_batch_keys})
    batch.pop = pop
    trainer, _ = fixture_trainer()
    trainer.async_rollout_mode = True
    generated = scope[method.name](trainer, batch)
    for key in ("bbox_images", "privileged_solution", "privileged_visual_evidence", "privileged_answer"):
        assert key in batch.non_tensor_batch and key in generated.non_tensor_batch
    assert "REFERENCE" not in str(generated.non_tensor_batch["raw_prompt"])
