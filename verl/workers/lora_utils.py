"""Small dependency-free helpers for Student/Teacher LoRA state handling."""

import torch


def is_lora_parameter_name(name: str) -> bool:
    lowered = name.lower()
    return "lora_" in lowered or lowered.endswith("lora_a") or lowered.endswith("lora_b")


def canonical_parameter_name(name: str) -> str:
    while name.startswith("module."):
        name = name[len("module."):]
    return name.replace("._fsdp_wrapped_module.", ".").replace("_fsdp_wrapped_module.", "")


def _lora_blocks(model):
    """Find adapter owners, preferring the FSDP wrapper over its inner module."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    blocks = {}
    has_adapter_modules = False
    for raw_name, module in model.named_modules():
        name = canonical_parameter_name(raw_name)
        if not is_lora_parameter_name(name):
            continue
        has_adapter_modules = True
        if any(name == parent or name.startswith(parent + ".") for parent in blocks):
            continue
        if isinstance(module, FSDP) or next(module.parameters(recurse=False), None) is not None:
            blocks[name] = module
    if has_adapter_modules and not blocks:
        raise RuntimeError("LoRA parameters are hidden by an enclosing shard; EMA requires leaf LoRA FSDP wrapping")
    return blocks


@torch.no_grad()
def update_lora_teacher(student, teacher, update_rate: float) -> int:
    """EMA logical LoRA weights even if FSDP use_orig_params differs.

    Unshard one adapter block from each model at a time. Public FSDP contexts
    expose original names/shapes and write the updated Teacher back to its
    local shard, including CPU-offloaded Teachers. Frozen 9B base weights
    are never gathered for this operation. All ranks enter in sorted order.
    Return the number of updated parameters, or zero for non-LoRA models.
    """
    import math
    from contextlib import ExitStack

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if not math.isfinite(update_rate) or not 0 <= update_rate <= 1:
        raise ValueError("Teacher EMA update rate must be finite and in [0,1]")
    student_blocks, teacher_blocks = _lora_blocks(student), _lora_blocks(teacher)
    if set(student_blocks) != set(teacher_blocks):
        missing = sorted(set(student_blocks) - set(teacher_blocks))
        extra = sorted(set(teacher_blocks) - set(student_blocks))
        raise RuntimeError(f"Student/Teacher LoRA blocks differ; missing={missing[:3]}, extra={extra[:3]}")
    updated = 0
    for name in sorted(student_blocks):
        source, target = student_blocks[name], teacher_blocks[name]
        with ExitStack() as stack:
            if isinstance(source, FSDP):
                stack.enter_context(FSDP.summon_full_params(source, recurse=True, writeback=False, rank0_only=False))
            if isinstance(target, FSDP):
                stack.enter_context(FSDP.summon_full_params(target, recurse=True, writeback=True, rank0_only=False))
            source_params = {canonical_parameter_name(n): p for n, p in source.named_parameters()}
            target_params = {canonical_parameter_name(n): p for n, p in target.named_parameters()}
            if not source_params or set(source_params) != set(target_params):
                raise RuntimeError(f"Student/Teacher LoRA logical parameters differ in {name}")
            for parameter_name in sorted(source_params):
                student_param, teacher_param = source_params[parameter_name], target_params[parameter_name]
                if "_flat_param" in parameter_name or teacher_param.shape != student_param.shape:
                    raise RuntimeError(f"LoRA EMA requires matching full parameter shapes: {name}.{parameter_name}")
            for parameter_name in sorted(source_params):
                teacher_param = target_params[parameter_name]
                student_data = source_params[parameter_name].detach().to(
                    device=teacher_param.device, dtype=teacher_param.dtype,
                )
                teacher_param.lerp_(student_data, update_rate)
                updated += 1
            # Do not retain temporary original-parameter views after FSDP
            # restores its flat/sharded representation on context exit.
            del source_params, target_params, student_param, teacher_param, student_data
    return updated


def install_lora_input_dtype_hooks(model) -> int:
    """Cast PEFT LoRA Linear inputs to the wrapped base layer's dtype/device.

    FSDP checkpoint replay can execute a PEFT layer outside the caller's
    autocast context. Casting the activation at this boundary keeps base,
    LoRA-A and LoRA-B matmuls dtype-compatible without detaching gradients.
    """
    if getattr(model, "_mate_lora_dtype_hooks_installed", False):
        return int(getattr(model, "_mate_lora_dtype_hook_count", 0))

    count = 0
    for module in model.modules():
        base_layer = getattr(module, "base_layer", None)
        lora_a = getattr(module, "lora_A", None)
        if base_layer is None or lora_a is None or not hasattr(base_layer, "weight"):
            continue

        def cast_first_input(current_module, args):
            if not args or not torch.is_tensor(args[0]) or not args[0].is_floating_point():
                return args
            weight = current_module.base_layer.weight
            return (args[0].to(device=weight.device, dtype=weight.dtype), *args[1:])

        module.register_forward_pre_hook(cast_first_input)
        count += 1
    model._mate_lora_dtype_hooks_installed = True
    model._mate_lora_dtype_hook_count = count
    return count
