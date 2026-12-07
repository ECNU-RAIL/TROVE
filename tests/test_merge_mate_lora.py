"""Exercise actual PEFT merging, checkpoint validation, and clean HF export."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]


def helper():
    path = ROOT / "scripts/merge_mate_lora.py"
    assert path.exists(), "Missing checkpoint LoRA merge script"
    spec = importlib.util.spec_from_file_location("mate_lora_export", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inputs(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    save_file({"linear.weight": torch.eye(2)}, base / "model.safetensors")
    checkpoint = tmp_path / "global_step_110"
    adapter = checkpoint / "actor/lora_adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 1,
        "lora_alpha": 2, "target_modules": ["linear"], "bias": "none"}))
    save_file({"base_model.model.linear.lora_A.weight": torch.tensor([[1., 2.]]),
               "base_model.model.linear.lora_B.weight": torch.tensor([[3.], [4.]])},
              adapter / "adapter_model.safetensors")
    return checkpoint, base, adapter


def test_inspection_uses_original_adapter_alpha_not_merger_placeholder(tmp_path):
    ckpt, base, _ = inputs(tmp_path)
    report = helper().inspect_checkpoint(ckpt, base)
    assert report["lora_alpha"] == 2
    assert report["adapter_tensor_count"] == 2
    assert report["step"] == 110


@pytest.mark.parametrize("problem", ["missing_adapter", "zero_alpha", "missing_b", "nan", "missing_base_shard"])
def test_incomplete_or_invalid_checkpoint_rejected_before_model_allocation(tmp_path, problem):
    ckpt, base, adapter = inputs(tmp_path)
    cfg_path = adapter / "adapter_config.json"
    tensors = load_file(adapter / "adapter_model.safetensors")
    if problem == "missing_adapter":
        cfg_path.unlink()
    elif problem == "zero_alpha":
        cfg = json.loads(cfg_path.read_text()); cfg["lora_alpha"] = 0
        cfg_path.write_text(json.dumps(cfg))
    elif problem == "missing_b":
        tensors.pop("base_model.model.linear.lora_B.weight")
        save_file(tensors, adapter / "adapter_model.safetensors")
    elif problem == "nan":
        tensors["base_model.model.linear.lora_A.weight"].fill_(float("nan"))
        save_file(tensors, adapter / "adapter_model.safetensors")
    else:
        (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "missing.safetensors"}}))
    with pytest.raises((ValueError, FileNotFoundError)):
        helper().inspect_checkpoint(ckpt, base)


def test_actual_peft_merge_changes_base_by_alpha_over_rank_and_removes_lora(tmp_path):
    pytest.importorskip("peft")
    ckpt, _, adapter = inputs(tmp_path)
    base = torch.nn.Module()
    base.linear = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        base.linear.weight.copy_(torch.eye(2))
    merged, stats = helper().merge_adapter_into_model(base, adapter)
    # I + 2 * [[3],[4]] @ [[1,2]], not the frozen base or an alpha=0 export.
    torch.testing.assert_close(merged.linear.weight, torch.tensor([[7., 12.], [8., 17.]]))
    assert stats["loaded_adapter_tensors"] == 2
    assert not any("lora" in key for key in merged.state_dict())


def test_missing_expected_adapter_is_not_silently_loaded_as_random_weights(tmp_path):
    pytest.importorskip("peft")
    _, _, adapter = inputs(tmp_path)
    base = torch.nn.Module()
    base.linear = torch.nn.Linear(2, 2, bias=False)
    base.other = torch.nn.Linear(2, 2, bias=False)
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    cfg["target_modules"].append("other")
    (adapter / "adapter_config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="adapter keys"):
        helper().merge_adapter_into_model(base, adapter)


def test_export_refuses_existing_output_without_touching_it(tmp_path):
    ckpt, base, _ = inputs(tmp_path)
    output = tmp_path / "export"
    output.mkdir(); sentinel = output / "keep.txt"; sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        helper().export_checkpoint(ckpt, base, output)
    assert sentinel.read_text() == "keep"
