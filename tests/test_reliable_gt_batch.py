"""Execute the production GT builder without the distributed runtime imports."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

ROOT = Path(__file__).parents[1]


class Config(dict):
    def __getattr__(self, name):
        return self[name]


class Tensors(dict):
    @property
    def batch_size(self):
        return next(iter(self.values())).shape[:1]


class Batch:
    def __init__(self, tensors, non_tensors=None):
        self.batch = Tensors(tensors)
        self.non_tensor_batch = non_tensors or {}
        self.meta_info = {}

    @classmethod
    def from_dict(cls, tensors, non_tensors):
        return cls(tensors, non_tensors)

    def select(self, batch_keys, non_tensor_batch_keys):
        return Batch({key: self.batch[key] for key in batch_keys},
                     {key: self.non_tensor_batch[key] for key in non_tensor_batch_keys})


def select_actor_fields(batch, causal=False, privileged=False):
    # Execute the production field selection to catch dropped transport keys
    # before an expensive Teacher/Student forward would run on the server.
    tree = ast.parse((ROOT / "verl/workers/actor/dp_actor.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DataParallelPPOActor")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "update_policy")
    start = next(i for i, node in enumerate(method.body)
                 if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "select_keys")
    end = next(i for i in range(start, len(method.body))
               if isinstance(method.body[i], ast.Assign)
               and ast.unparse(method.body[i].value).startswith("data.select("))
    actor = SimpleNamespace(
        use_prefix_grouper=False, config=Config(use_kl_loss=False,
                                               self_distillation=Config(privileged_teacher_enabled=privileged)),
        self_distillation_required_keys={"teacher_input_ids", "teacher_attention_mask", "teacher_position_ids",
                                         "teacher_response_start_idx", "self_distillation_mask"},
        _has_non_empty_multi_modal_inputs=bool,
    )
    scope = {"self": actor, "data": batch, "self_distillation_enabled": True,
             "mate_opd_enabled": True, "reliability_enabled": False, "target_calibration_enabled": not causal,
             "self_distillation_required_keys": actor.self_distillation_required_keys,
             "router_cfg": SimpleNamespace(meta_student_enabled=True, causal_outer_enabled=causal)}
    selection = ast.Module(body=method.body[start:end + 1], type_ignores=[])
    exec(compile(selection, "production_actor_select", "exec"), scope)
    return scope["data"]


def gt_builder():
    tree = ast.parse((ROOT / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RayPPOTrainer")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_maybe_build_self_distillation_batch")
    namespace = {"torch": torch, "Optional": Optional, "DataProto": Batch}
    spec = importlib.util.spec_from_file_location("gt_choice_helper", ROOT / "verl/utils/dataset/choice_prompt.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    namespace.update(normalize_choice_answer=helper.normalize_choice_answer,
                     CHOICE_ONLY_INSTRUCTION=helper.CHOICE_ONLY_INSTRUCTION)
    exec(compile(ast.Module(body=[method], type_ignores=[]), "production_gt_batch", "exec"), namespace)
    return namespace[method.name]


@pytest.mark.parametrize("eos_id", [0, 5, None])
@pytest.mark.parametrize("mode", ["weighted", "gated", "calibrated", "causal"])
def test_gt_builder_separates_answer_content_from_eos_and_padding(eos_id, mode):
    fallback = mode in ("gated", "calibrated")
    prompts = [[{"role": "user", "content": "<image> Question and A/B/C/D options"}]] * 2
    # Different lengths ensure the shorter row's padding is also excluded.
    encoded_answers = {"B": [2], "BC": [2, 3]}
    if fallback:
        spec = importlib.util.spec_from_file_location("test_prompt", ROOT / "verl/utils/dataset/choice_prompt.py")
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        prompts = [helper.add_choice_instruction(p) for p in prompts]
    trainer = SimpleNamespace(
        config=Config(actor_rollout_ref=Config(actor=Config(
            policy_loss=Config(loss_mode="mate_opd"), self_distillation=Config(
                teacher_ce_fallback_enabled=mode == "gated", answer_target_calibration_enabled=mode == "calibrated"),
        )), data=Config(max_prompt_length=100, choice_answer_only=fallback)),
        tokenizer=SimpleNamespace(eos_token_id=eos_id, pad_token_id=0,
                                  encode=lambda answer, **kwargs: list(encoded_answers[answer]),
                                  decode=lambda ids: "B"),
    )

    def encode_prompt(prompt, response, mask, **kwargs):
        assert prompt in prompts  # No answer hint is added to the question.
        ids = torch.cat([torch.tensor([8, 9]), response])
        return ids, torch.ones_like(ids), torch.arange(len(ids)), torch.tensor(2), {"image": True}

    trainer._build_teacher_prompt_inputs = encode_prompt
    batch = Batch(
        {"input_ids": torch.tensor([[8, 9, 1, 1], [8, 9, 1, 1]]),
         "attention_mask": torch.ones(2, 4, dtype=torch.long),
         "position_ids": torch.arange(4).repeat(2, 1),
         "responses": torch.ones(2, 2, dtype=torch.long), "response_mask": torch.ones(2, 2)},
        {"reward_model": [{"ground_truth": "B"}, {"ground_truth": "b" if fallback else "BC"}],
         "raw_prompt": prompts},
    )
    result, _ = gt_builder()(trainer, batch, torch.zeros(2, 2))
    assert "gt_answer_mask" in result.batch, "Reliability needs a mask separate from outer CE"
    if eos_id is None:
        expected_response = [[2, 0], [2, 3]]
        expected_ce = expected_answer = [[1, 0], [1, 1]]
    else:
        expected_response = [[2, eos_id, 0], [2, 3, eos_id]]
        expected_ce = [[1, 1, 0], [1, 1, 1]]
        expected_answer = [[1, 0, 0], [1, 1, 0]]
    if fallback:
        expected_response = [[2, eos_id], [2, eos_id]] if eos_id is not None else [[2], [2]]
        expected_ce = [[1, 1], [1, 1]] if eos_id is not None else [[1], [1]]
        expected_answer = [[1, 0], [1, 0]] if eos_id is not None else [[1], [1]]
    torch.testing.assert_close(result.batch["gt_responses"], torch.tensor(expected_response))
    torch.testing.assert_close(result.batch["gt_response_mask"], torch.tensor(expected_ce))
    torch.testing.assert_close(result.batch["gt_answer_mask"], torch.tensor(expected_answer))
    # The normal OPD input still contains the Student rollout, not GT answers.
    torch.testing.assert_close(result.batch["teacher_input_ids"], batch.batch["input_ids"])
    actor_batch = Batch({**batch.batch, **result.batch, "old_log_probs": torch.zeros(2, 2)}, result.non_tensor_batch)
    selected = select_actor_fields(actor_batch, causal=mode == "causal")
    torch.testing.assert_close(selected.batch["gt_answer_mask"], torch.tensor(expected_answer))
