"""Load real tiny HF Qwen3.5 weights with the released Vision-OPD prefixes."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration


ROOT = Path(__file__).resolve().parents[1]


def helper():
    path = ROOT / "verl/utils/qwen35_base_loading.py"
    assert path.is_file(), "Missing strict Qwen3.5 base loader"
    spec = importlib.util.spec_from_file_location("qwen_base_loading_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_config():
    return Qwen3_5Config(
        text_config={
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 4, "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 3, "max_position_embeddings": 64,
            "attention_dropout": 0.0, "use_cache": False,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                                "partial_rotary_factor": 1.0, "mrope_section": [2, 3, 3]},
        },
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 24,
                       "num_heads": 2, "in_channels": 3, "patch_size": 2,
                       "temporal_patch_size": 1, "spatial_merge_size": 2,
                       "out_hidden_size": 32, "num_position_embeddings": 16},
        image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63,
        tie_word_embeddings=False, attn_implementation="eager",
    )


@pytest.fixture
def base_checkpoint(tmp_path):
    torch.manual_seed(91)
    model = Qwen3_5ForConditionalGeneration(tiny_config())
    source = tmp_path / "Vision-OPD-9B"
    model.save_pretrained(source, save_original_format=False)
    expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return source, expected


def make_legacy(source):
    path = source / "model.safetensors"
    raw = load_file(path)
    legacy = {}
    for key, value in raw.items():
        if key.startswith("model.language_model."):
            key = "language_model.model." + key[len("model.language_model."):]
        elif key.startswith("model.visual."):
            key = "visual." + key[len("model.visual."):]
        legacy[key] = value
    save_file(legacy, path, metadata={"format": "pt"})
    return legacy


def test_released_prefixes_reproduce_missing_pretrained_language_weights(base_checkpoint):
    source, _ = base_checkpoint
    make_legacy(source)
    _, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        source, local_files_only=True, output_loading_info=True, attn_implementation="eager"
    )
    assert "model.language_model.embed_tokens.weight" in info["missing_keys"]
    assert "language_model.model.embed_tokens.weight" in info["unexpected_keys"]


@pytest.mark.parametrize("legacy", [True, False])
def test_strict_load_preserves_every_tensor_without_modifying_source(base_checkpoint, legacy):
    source, expected = base_checkpoint
    if legacy:
        make_legacy(source)
    before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    model = helper().load_pretrained_checked(
        Qwen3_5ForConditionalGeneration, source, local_files_only=True, attn_implementation="eager"
    )
    loaded = model.state_dict()
    assert set(loaded) == set(expected)
    for key in expected:
        torch.testing.assert_close(loaded[key], expected[key], rtol=0, atol=0)
    report = model._mate_base_loading_report
    assert report["missing_keys"] == report["unexpected_keys"] == report["mismatched_keys"] == 0
    assert bool(report["renamed_tensors"]) == legacy
    assert {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()} == before


@pytest.mark.parametrize("defect", ["missing", "unexpected", "mismatched", "collision"])
def test_invalid_base_fails_instead_of_returning_newly_initialized_model(base_checkpoint, defect):
    source, _ = base_checkpoint
    tensors = make_legacy(source)
    key = "language_model.model.embed_tokens.weight"
    if defect == "missing":
        del tensors[key]
    elif defect == "unexpected":
        tensors["unknown.weight"] = torch.ones(2)
    elif defect == "mismatched":
        tensors[key] = tensors[key][:-1].clone()
    else:
        tensors["model.language_model.embed_tokens.weight"] = tensors[key].clone()
    save_file(tensors, source / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises((ValueError, RuntimeError), match="(?i)(missing|unexpected|mismatch|collision|base load)"):
        helper().load_pretrained_checked(
            Qwen3_5ForConditionalGeneration, source, local_files_only=True,
            attn_implementation="eager", ignore_mismatched_sizes=True,
        )


def test_sharded_base_uses_real_header_keys_and_checks_index(base_checkpoint):
    source, expected = base_checkpoint
    tensors = make_legacy(source)
    names = sorted(tensors)
    chunks = [names[::2], names[1::2]]
    mapping = {}
    for i, keys in enumerate(chunks):
        name = f"model-{i + 1:05d}-of-00002.safetensors"
        save_file({key: tensors[key] for key in keys}, source / name, metadata={"format": "pt"})
        mapping.update({key: name for key in keys})
    (source / "model.safetensors").unlink()
    index = source / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, "weight_map": mapping}), encoding="utf-8")
    loaded = helper().load_pretrained_checked(
        Qwen3_5ForConditionalGeneration, source, local_files_only=True, attn_implementation="eager"
    )
    for key, value in loaded.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    mapping[names[0]] = "missing.safetensors"
    index.write_text(json.dumps({"metadata": {}, "weight_map": mapping}), encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError)):
        helper().load_pretrained_checked(Qwen3_5ForConditionalGeneration, source, local_files_only=True)


def test_cpu_verification_compares_all_loaded_values_and_catches_corruption(base_checkpoint):
    source, expected = base_checkpoint
    make_legacy(source)
    loader = helper()
    model = loader.load_pretrained_checked(
        Qwen3_5ForConditionalGeneration, source, local_files_only=True, attn_implementation="eager"
    )
    report = loader.verify_model_values(model, source)
    assert report["verified_tensors"] == len(expected)
    with torch.no_grad():
        model.model.language_model.embed_tokens.weight[0, 0].add_(1)
    with pytest.raises(RuntimeError, match="(?i)value mismatch"):
        loader.verify_model_values(model, source)


def test_merger_base_entry_uses_same_checked_mapping(base_checkpoint):
    source, expected = base_checkpoint
    make_legacy(source)
    path = ROOT / "scripts/merge_mate_lora.py"
    spec = importlib.util.spec_from_file_location("merge_checked_base_test", path)
    merger = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(merger)
    model = merger.load_base_model(source, dtype="float32")
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    assert model._mate_base_loading_report["renamed_tensors"] > 0
