#!/usr/bin/env python3
"""Export a MATE Student's saved LoRA + original base as a standalone HF model.

CPU only. Uses checkpoint/actor/lora_adapter, NOT Router/EMA sidecars or the
generic FSDP merger (which extracts adapters without merging their deltas).
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_hf_weights(directory):
    directory = Path(directory)
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        mapping = read_json(index).get("weight_map", {})
        if not mapping:
            raise ValueError(f"Empty weight index: {index}")
        names = sorted(set(mapping.values()))
    else:
        names = ["model.safetensors"]
    for name in names:
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing/invalid HF weight shard: {path}")
    return names


def load_adapter(directory):
    import torch
    from safetensors.torch import load_file

    directory = Path(directory)
    config = read_json(directory / "adapter_config.json")
    if config.get("peft_type") != "LORA":
        raise ValueError("This export requires a saved PEFT LORA adapter")
    for name in ("r", "lora_alpha"):
        value = config.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid saved {name}={value}; do not use the generic merger's alpha=0 adapter")
    for name in ("rank_pattern", "alpha_pattern"):
        if any(not math.isfinite(v) or v <= 0 for v in (config.get(name) or {}).values()):
            raise ValueError(f"Invalid saved {name}")
    if config.get("bias", "none") != "none" or config.get("modules_to_save") or config.get("use_dora"):
        raise ValueError("Expected this experiment's bias=none, standard LoRA (no DoRA/modules_to_save)")
    if config.get("lora_bias") or config.get("target_parameters") or config.get("layer_replication"):
        raise ValueError("Unsupported LoRA variant in this experiment's export")
    raw = load_file(directory / "adapter_model.safetensors", device="cpu")
    tensors = {}
    for key, value in raw.items():
        name = key.replace("_fsdp_wrapped_module.", "").replace(".default.weight", ".weight")
        if name in tensors:
            raise ValueError(f"Duplicate adapter key after FSDP normalization: {name}")
        if not re.fullmatch(r".+\.lora_[AB]\.weight", name):
            raise ValueError(f"Unexpected tensor in Student LoRA adapter: {key}")
        if value.ndim != 2 or not torch.isfinite(value).all():
            raise ValueError(f"Invalid shape or nonfinite LoRA tensor: {key}")
        tensors[name] = value
    a_keys = [k for k in tensors if k.endswith(".lora_A.weight")]
    if not a_keys or len(tensors) != 2 * len(a_keys):
        raise ValueError("Incomplete/empty LoRA A/B pairs")
    for key in a_keys:
        b_key = key.replace(".lora_A.weight", ".lora_B.weight")
        if b_key not in tensors or tensors[key].shape[0] != tensors[b_key].shape[1]:
            raise ValueError(f"Missing or incompatible LoRA B for {key}")
    if not any(torch.count_nonzero(tensors[k.replace('.lora_A.weight', '.lora_B.weight')]).item()
               and torch.count_nonzero(tensors[k]).item() for k in a_keys):
        raise ValueError("All LoRA updates are zero; refusing to export an apparently untrained base")
    return config, tensors


def inspect_checkpoint(checkpoint, base):
    checkpoint, base = Path(checkpoint).resolve(), Path(base).resolve()
    adapter = checkpoint / "actor/lora_adapter"
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter / name).is_file():
            raise FileNotFoundError(f"Missing {adapter / name}. The checkpoint may be incomplete, pruned, "
                                    "or its LoRA save failed. Do not export only the frozen base.")
    config, tensors = load_adapter(adapter)
    base_cfg = read_json(base / "config.json")
    if base_cfg.get("model_type") not in ("qwen3_5", "qwen3_5_moe") or base_cfg.get("quantization_config"):
        raise ValueError("Expected an unquantized Qwen3.5 base model")
    shards = validate_hf_weights(base)
    trained_cfg = checkpoint / "actor/huggingface/config.json"
    if trained_cfg.is_file():
        saved = read_json(trained_cfg)
        if saved.get("model_type") != base_cfg.get("model_type"):
            raise ValueError("Checkpoint model_type differs from the supplied base")
        for section in ("text_config", "vision_config"):
            for key in ("hidden_size", "num_hidden_layers", "vocab_size", "intermediate_size"):
                a, b = saved.get(section, {}).get(key), base_cfg.get(section, {}).get(key)
                if a is not None and b is not None and a != b:
                    raise ValueError(f"Checkpoint/base mismatch: {section}.{key}: {a} vs {b}")
    match = re.fullmatch(r"global_step_(\d+)", checkpoint.name)
    return {"checkpoint": str(checkpoint), "base_model": str(base), "adapter_dir": str(adapter),
            "step": int(match[1]) if match else None, "r": config["r"], "lora_alpha": config["lora_alpha"],
            "adapter_tensor_count": len(tensors), "base_weight_shards": len(shards),
            "adapter_sha256": {n: sha256(adapter / n) for n in ("adapter_config.json", "adapter_model.safetensors")}}


def merge_adapter_into_model(base_model, adapter_dir, *, fsdp_actor_dir=None, recovery_dir=None):
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    _, tensors = load_adapter(adapter_dir)
    config = LoraConfig.from_pretrained(str(adapter_dir), local_files_only=True)
    peft_model = get_peft_model(base_model, config)
    expected = get_peft_model_state_dict(peft_model)
    missing, extra = set(expected) - set(tensors), set(tensors) - set(expected)
    recovery_report = {}
    if missing and not extra and fsdp_actor_dir is not None:
        print(f"Saved adapter is missing {len(missing)} tensors (including visual layers). "
              "Recovering the COMPLETE Student adapter from FSDP model shards.", flush=True)
        path = Path(__file__).with_name("recover_mate_lora.py")
        spec = importlib.util.spec_from_file_location("mate_fsdp_lora_recovery", path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        recovery_dir = Path(recovery_dir or Path(adapter_dir).parent / "recovered_lora_adapter")
        recovered, recovery_report = module.recover_fsdp_lora(fsdp_actor_dir, recovery_dir)
        if set(recovered) != set(expected):
            raise ValueError(f"Recovered FSDP adapter keys still mismatch: "
                             f"missing={sorted(set(expected) - set(recovered))[:12]}, "
                             f"extra={sorted(set(recovered) - set(expected))[:12]}")
        for key, value in tensors.items():
            if recovered[key].shape != value.shape or not torch.equal(recovered[key].to(value.dtype), value):
                raise ValueError(f"Saved adapter and FSDP shard values differ at {key}; refusing to mix checkpoints")
        from safetensors.torch import save_file
        recovery_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(adapter_dir) / "adapter_config.json", recovery_dir / "adapter_config.json")
        save_file(recovered, recovery_dir / "adapter_model.safetensors")
        recovery_report.update(recovered_missing_tensors=len(missing),
                               recovered_adapter_sha256=sha256(recovery_dir / "adapter_model.safetensors"))
        tensors = recovered
        missing, extra = set(expected) - set(tensors), set(tensors) - set(expected)
        print(f"Recovered all {len(tensors)} Student adapter tensors; "
              f"restored {recovery_report['recovered_missing_tensors']} missing tensors.", flush=True)
    if missing or extra:
        raise ValueError(f"Student adapter keys do not match the base + saved config: "
                         f"missing={sorted(missing)[:12]}, extra={sorted(extra)[:12]}. Refusing partial merge.")
    for key, value in tensors.items():
        if value.shape != expected[key].shape:
            raise ValueError(f"Adapter shape mismatch: {key}: {value.shape} vs {expected[key].shape}")
    set_peft_model_state_dict(peft_model, tensors, adapter_name="default")
    loaded = get_peft_model_state_dict(peft_model)
    for key, value in tensors.items():
        if not torch.equal(loaded[key].detach().cpu(), value.to(dtype=loaded[key].dtype)):
            raise ValueError(f"Saved Student adapter was not loaded exactly: {key}")
    count = len(tensors)
    del expected, loaded, tensors
    peft_model.eval()
    with torch.no_grad():
        merged = peft_model.merge_and_unload(safe_merge=True)
    if any("lora_" in name or ".base_layer." in name for name, _ in merged.named_parameters()):
        raise RuntimeError("LoRA wrappers remain after merge")
    return merged, {"loaded_adapter_tensors": count, "merge": "PEFT merge_and_unload(safe_merge=True)", **recovery_report}


def load_base_model(base, dtype="bfloat16"):
    """Use the same verified base loader as training, without importing Ray."""
    import torch
    try:
        from transformers import AutoModelForImageTextToText as AutoVisionModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVisionModel
    path = Path(__file__).resolve().parents[1] / "verl/utils/qwen35_base_loading.py"
    spec = importlib.util.spec_from_file_location("mate_merge_base_loading", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper.load_pretrained_checked(
        AutoVisionModel, str(base), torch_dtype=getattr(torch, dtype),
        device_map={"": "cpu"}, low_cpu_mem_usage=True, attn_implementation="eager", local_files_only=True,
    )


def export_checkpoint(checkpoint, base, output, dtype="bfloat16", threads=8):
    checkpoint, base, output = Path(checkpoint).resolve(), Path(base).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output}")
    if output.is_relative_to(checkpoint) or output.is_relative_to(base):
        raise ValueError("Export must be outside the checkpoint and base model directories")
    report = inspect_checkpoint(checkpoint, base)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    try:
        # Copy the small LoRA files FIRST: later training checkpoints can prune step 110.
        snapshot = staging / "merge_source/lora_adapter"
        snapshot.mkdir(parents=True)
        for name, expected in report["adapter_sha256"].items():
            shutil.copy2(Path(report["adapter_dir"]) / name, snapshot / name)
            if sha256(snapshot / name) != expected:
                raise ValueError("Checkpoint changed while snapshotting the Student adapter; retry a completed save")
        print(f"Student adapter preserved at {snapshot}", flush=True)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU merge; never attach to training GPUs.
        import torch
        import transformers
        from transformers import AutoProcessor, AutoTokenizer
        import peft

        torch.set_num_threads(threads)
        print(f"CPU merge: torch={torch.__version__}, transformers={transformers.__version__}, "
              f"peft={peft.__version__}, r={report['r']}, alpha={report['lora_alpha']}", flush=True)
        # Use the same native processor/template as the baseline evaluations.
        processor = AutoProcessor.from_pretrained(str(base), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
        print(f"Loading original base on CPU: {base}", flush=True)
        model = load_base_model(base, dtype=dtype)
        report["base_loading"] = getattr(model, "_mate_base_loading_report", None)
        merged, stats = merge_adapter_into_model(model, snapshot, fsdp_actor_dir=checkpoint / "actor",
                    recovery_dir=staging / "merge_source/recovered_lora_adapter")
        print(f"Saving merged Student: {output}", flush=True)
        # transformers 5.5.1 reverses nested Qwen key conversions by default,
        # duplicating language_model prefixes and moving visual under it.
        # HF can load these back but vLLM cannot. Save native state_dict names.
        merged.save_pretrained(str(staging), safe_serialization=True, max_shard_size="4GB",
                               save_original_format=False)
        processor.save_pretrained(str(staging))
        tokenizer.save_pretrained(str(staging))
        shards = validate_hf_weights(staging)
        from safetensors import safe_open
        exported_keys = set()
        with torch.no_grad():
            for name in shards:
                with safe_open(staging / name, framework="pt", device="cpu") as f:
                    if any("lora_" in key or ".base_layer." in key for key in f.keys()):
                        raise RuntimeError(f"Unmerged LoRA keys in exported shard {name}")
                    if any("language_model.language_model." in key or "language_model.visual." in key for key in f.keys()):
                        raise RuntimeError(f"Noncanonical Qwen export prefixes in {name}")
                    exported_keys.update(f.keys())
        expected_keys = set(merged.state_dict())
        if merged.config.text_config.tie_word_embeddings:
            expected_keys.discard("lm_head.weight")
        if expected_keys - exported_keys or exported_keys - set(merged.state_dict()):
            raise RuntimeError("Exported weights differ from merged Student state_dict keys")
        AutoProcessor.from_pretrained(str(staging), local_files_only=True)
        report.update(stats, dtype=dtype, device="cpu", output=str(output),
                      exported_utc=datetime.now(timezone.utc).isoformat(),
                      processor_source=str(base), weights=shards,
                      versions={"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__})
        (staging / "merge_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Output appeared during merge: {output}")
        staging.rename(output)
        print(f"MERGE COMPLETE: {output}", flush=True)
        return report
    except BaseException:
        print(f"Merge incomplete; diagnostic files/adapter snapshot preserved at {staging}. "
              "No completed output was published.", file=sys.stderr, flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads <= 0 or (not args.check_only and args.output is None):
        parser.error("--threads must be positive; merging requires --output")
    if args.check_only:
        print(json.dumps(inspect_checkpoint(args.checkpoint, args.base_model), ensure_ascii=False, indent=2))
    else:
        export_checkpoint(args.checkpoint, args.base_model, args.output, args.dtype, args.threads)


if __name__ == "__main__":
    main()
