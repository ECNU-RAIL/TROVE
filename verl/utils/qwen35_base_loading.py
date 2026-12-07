"""Load local dense Qwen3.5 bases without silently accepting random parameters.

Vision-OPD-9B publishes language_model.model.* and visual.* tensor names.
Map those names at HF load time; do not rewrite or replace any model weights.
"""
import json
from pathlib import Path


PREFIXES = (
    ("language_model.model.", "model.language_model."),
    ("visual.", "model.visual."),
)


def canonical_key(key):
    for old, new in PREFIXES:
        if key.startswith(old):
            return new + key[len(old):]
    return key


def checkpoint_plan(directory):
    """Inspect actual safetensors headers and reject ambiguous name mappings."""
    from safetensors import safe_open

    directory = Path(directory).resolve()
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3_5" or config.get("quantization_config"):
        raise ValueError("This base-load check requires an unquantized dense Qwen3.5 model")
    index = directory / "model.safetensors.index.json"
    indexed = None
    if index.is_file():
        indexed = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(indexed, dict) or not indexed:
            raise ValueError("Empty/invalid model weight index")
        filenames = sorted(set(indexed.values()))
    else:
        filenames = ["model.safetensors"]
    original_names = set()
    canonical_names = {}
    used_prefixes = set()
    renamed = 0
    for filename in filenames:
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing/invalid base shard: {path}")
        with safe_open(path, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                if key in original_names:
                    raise ValueError(f"Duplicate base tensor across shards: {key}")
                if indexed is not None and indexed.get(key) != filename:
                    raise ValueError(f"Base weight index disagrees with tensor header: {key}")
                original_names.add(key)
                canonical = canonical_key(key)
                if canonical in canonical_names:
                    raise ValueError(f"Base key collision: {canonical_names[canonical]} and {key} -> {canonical}")
                canonical_names[canonical] = key
                if canonical != key:
                    renamed += 1
                    used_prefixes.update(old for old, _ in PREFIXES if key.startswith(old))
    if indexed is not None and set(indexed) != original_names:
        raise ValueError("Base weight index lists missing tensors")
    if not original_names:
        raise ValueError("Empty base checkpoint")
    # Explicit, anchored regexes prevent matching names inside another submodule.
    import re

    mapping = {"^" + re.escape(old): new for old, new in PREFIXES if old in used_prefixes}
    return {"source": str(directory), "tensor_count": len(original_names),
            "shards": filenames, "renamed_tensors": renamed, "key_mapping": mapping}


def load_pretrained_checked(model_class, pretrained_model_name_or_path, **kwargs):
    """Keep other architectures unchanged; strictly load the dense Qwen3.5 path."""
    config = kwargs.get("config")
    model_type = getattr(config, "model_type", None)
    path = Path(pretrained_model_name_or_path)
    if model_type is None and (path / "config.json").is_file():
        model_type = json.loads((path / "config.json").read_text(encoding="utf-8")).get("model_type")
    if model_type != "qwen3_5":
        return model_class.from_pretrained(pretrained_model_name_or_path, **kwargs)
    if kwargs.get("key_mapping") is not None or kwargs.get("state_dict") is not None:
        raise ValueError("Strict Qwen3.5 base loading requires checkpoint weights without another key mapping")
    return_loading_info = kwargs.pop("output_loading_info", False)
    plan = checkpoint_plan(path)
    if plan["key_mapping"]:
        kwargs["key_mapping"] = plan["key_mapping"]
    print(f"BASE LOAD CHECK: {plan['source']}; tensors={plan['tensor_count']}; "
          f"renamed={plan['renamed_tensors']}; mapping={plan['key_mapping']}", flush=True)
    model, info = model_class.from_pretrained(
        pretrained_model_name_or_path, output_loading_info=True, **kwargs
    )
    if not isinstance(info, dict) or any(name not in info for name in (
        "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"
    )):
        raise RuntimeError("Base load returned incomplete loading diagnostics; refusing unverified weights")
    issues = {name: info.get(name) for name in (
        "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"
    ) if info.get(name)}
    if issues:
        details = "; ".join(f"{name}={str(values)[:1800]}" for name, values in issues.items())
        raise RuntimeError(
            f"BASE LOAD FAILED for {plan['source']}: {details}. "
            "Refusing training/merge with missing, mismatched or unexpected base weights."
        )
    model._mate_base_loading_report = {
        **plan, "missing_keys": 0, "unexpected_keys": 0, "mismatched_keys": 0,
    }
    print(f"BASE LOAD VERIFIED: {plan['source']}; missing=0 unexpected=0 mismatched=0; "
          f"renamed={plan['renamed_tensors']}", flush=True)
    return (model, info) if return_loading_info else model


def verify_model_values(model, directory, block_elements=1024 * 1024):
    """Compare EVERY base tensor with its loaded CPU value, in bounded blocks."""
    import torch
    from safetensors import safe_open

    if block_elements < 1:
        raise ValueError("block_elements must be positive")
    plan = checkpoint_plan(directory)
    loaded = model.state_dict()
    seen = set()
    verified = 0
    for filename in plan["shards"]:
        with safe_open(Path(directory) / filename, framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                target_key = canonical_key(key)
                if target_key not in loaded:
                    raise RuntimeError(f"Base tensor has no loaded counterpart: {key} -> {target_key}")
                target = loaded[target_key]
                if target.device.type != "cpu":
                    raise ValueError("Full base value verification requires a CPU model")
                original = tensors.get_tensor(key)
                if original.shape != target.shape:
                    raise RuntimeError(f"Base tensor shape mismatch: {target_key}")
                expected = original.reshape(-1)
                actual = target.detach().reshape(-1)
                for start in range(0, expected.numel(), block_elements):
                    stop = start + block_elements
                    expected_block = expected[start:stop].to(dtype=actual.dtype).contiguous().view(torch.uint8)
                    actual_block = actual[start:stop].contiguous().view(torch.uint8)
                    if not torch.equal(expected_block, actual_block):
                        raise RuntimeError(f"Base tensor value mismatch: {target_key}, offset={start}")
                seen.add(target_key)
                verified += 1
                if verified % 50 == 0 or verified == plan["tensor_count"]:
                    print(f"BASE VALUES {verified}/{plan['tensor_count']}", flush=True)
    if seen != set(loaded):
        raise RuntimeError(f"Loaded model contains tensors absent from base files: {sorted(set(loaded) - seen)[:12]}")
    print(f"BASE VALUES VERIFIED: {verified}/{plan['tensor_count']}; all tensor values match.", flush=True)
    return {"verified_tensors": verified, "comparison": "exact bytes after conversion to loaded dtype"}
