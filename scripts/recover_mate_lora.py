"""Recover only Student LoRA tensors from CPU-loaded FSDP model shards.

For this project's device-mesh FSDP checkpoints: DTensor (Shard/Replicate) or
ordinary replicated tensors. No process group, GPU, or optimizer files are used.
"""
import gc
import json
import os
from pathlib import Path
import re
import shutil
import tempfile


def canonical_key(key):
    return key.replace("_fsdp_wrapped_module.", "").replace(".default.weight", ".weight")


def _local_piece(value, rank):
    import torch
    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor):
        shape = tuple(value.shape)
        mesh = value.device_mesh.mesh.cpu()
        found = (mesh == rank).nonzero()
        if found.shape[0] != 1:
            raise ValueError(f"Rank {rank} does not occur exactly once in saved DTensor mesh")
        offsets = [0] * len(shape)
        sizes = list(shape)
        coordinate = found[0].tolist()
        for axis, placement in enumerate(value.placements):
            if placement.is_replicate():
                continue
            if not placement.is_shard() or type(placement).__name__ != "Shard":
                raise ValueError(f"Unsupported FSDP LoRA placement: {placement}")
            dim = placement.dim % len(shape)
            width = (sizes[dim] + mesh.shape[axis] - 1) // mesh.shape[axis]
            start = min(coordinate[axis] * width, sizes[dim])
            offsets[dim] += start
            sizes[dim] = min(width, sizes[dim] - start)
        local = value._local_tensor.detach().cpu()
        if tuple(local.shape) != tuple(sizes):
            raise ValueError(f"FSDP shard shape mismatch: rank={rank}, got={local.shape}, expected={sizes}")
        return shape, tuple(offsets), local
    if type(value) is torch.Tensor or isinstance(value, torch.nn.Parameter):
        return tuple(value.shape), (0,) * value.ndim, value.detach().cpu()
    raise ValueError(f"Unsupported checkpoint tensor {type(value)}; expected DTensor or a full Tensor")


def recover_fsdp_lora(actor_dir, recovery_dir):
    """Read one mmap'ed shard at a time; validate coverage/replicas exactly.

    Snapshot model-shard paths before recovery, so ongoing checkpoint retention
    cannot remove files during the scan. Prefer hard links, copy only if needed.
    Only the recovered small adapter remains after successful recovery.
    """
    import torch

    actor_dir, recovery_dir = Path(actor_dir).resolve(), Path(recovery_dir).resolve()
    config_path = actor_dir / "fsdp_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Cannot recover visual LoRA without {config_path}; preserve the full step checkpoint")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    world = config.get("world_size")
    if not isinstance(world, int) or isinstance(world, bool) or world < 1:
        raise ValueError(f"Invalid FSDP world_size: {world}")
    sources = [actor_dir / f"model_world_size_{world}_rank_{rank}.pt" for rank in range(world)]
    for path in sources:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing FSDP model shard: {path}; cannot recover a complete Student")
    recovery_dir.mkdir(parents=True, exist_ok=True)
    snapshot = Path(tempfile.mkdtemp(prefix="fsdp-source-", dir=recovery_dir))
    preserved = []
    report = {"fsdp_world_size": world, "fsdp_source": str(actor_dir), "fsdp_model_shards": []}
    try:
        for source in sources:
            before = source.stat()
            target = snapshot / source.name
            try:
                os.link(source, target)
            except OSError:
                print(f"Hard link unavailable; copying model shard {source.name}", flush=True)
                shutil.copy2(source, target)
            after = target.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError(f"Checkpoint changed while preserving {source}")
            preserved.append(target)
            report["fsdp_model_shards"].append({"name": source.name, "bytes": before.st_size,
                                               "mtime_ns": before.st_mtime_ns})
        # Separate recovery structures retain LoRA only, not the frozen backbone.
        assembled, coverage, layouts, keys_per_rank = {}, {}, {}, []
        for rank, path in enumerate(preserved):
            print(f"Recovering Student LoRA from FSDP rank {rank + 1}/{world}: {path.name}", flush=True)
            state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            if not isinstance(state, dict):
                raise ValueError(f"Expected model state_dict in {path}")
            seen = set()
            value = None
            for raw_key, value in state.items():
                if "lora_" not in raw_key:
                    continue
                key = canonical_key(raw_key)
                if not re.fullmatch(r".+\.lora_[AB]\.weight", key):
                    raise ValueError(f"Unsupported adapter tensor in FSDP checkpoint: {raw_key}")
                if key in seen:
                    raise ValueError(f"Duplicate normalized FSDP key: {key}")
                seen.add(key)
                shape, offsets, local = _local_piece(value, rank)
                if len(shape) != 2 or not local.is_floating_point() or not torch.isfinite(local).all():
                    raise ValueError(f"Invalid LoRA tensor {key} in rank {rank}")
                if key not in assembled:
                    assembled[key] = torch.empty(shape, dtype=local.dtype, device="cpu")
                    coverage[key] = torch.zeros(shape, dtype=torch.bool)
                    layouts[key] = (shape, local.dtype)
                if layouts[key] != (shape, local.dtype):
                    raise ValueError(f"Inconsistent LoRA shape/dtype across ranks: {key}")
                slices = tuple(slice(start, start + size) for start, size in zip(offsets, local.shape))
                present = coverage[key][slices]
                output = assembled[key][slices]
                if present.any() and not torch.equal(output[present], local[present]):
                    raise ValueError(f"FSDP replica values disagree: {key}, rank {rank}")
                output.copy_(local)
                present.fill_(True)
                del local, output, present
            keys_per_rank.append(seen)
            # Drop views before unlinking mmapped files (required on Windows).
            del state, value
            gc.collect()
        if not assembled:
            raise ValueError("No Student LoRA tensors found in FSDP model shards")
        if any(keys != keys_per_rank[0] for keys in keys_per_rank):
            raise ValueError("FSDP ranks contain different sets of LoRA keys")
        for key, mask in coverage.items():
            if not mask.all():
                raise ValueError(f"Incomplete FSDP shard coverage for {key}; refusing zero-filled recovery")
        report["recovered_adapter_tensors"] = len(assembled)
        for path in preserved:
            path.unlink()
        snapshot.rmdir()
        return assembled, report
    except BaseException:
        print(f"Recovery incomplete. Preserved model-shard links/copies are at {snapshot}", flush=True)
        raise
