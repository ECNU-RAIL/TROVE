from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_base_weight_sync_does_not_rewrap_collected_base_names():
    source = (ROOT / "verl/workers/fsdp_workers.py").read_text(encoding="utf-8")
    start = source.index('if peft_config is not None and getattr(self.rollout, "sleep_level", None) == 2:')
    block = source[start:source.index('log_gpu_memory_usage("Before offload_fsdp_model_to_cpu"', start)]
    assert "base_model_params = {replace_lora_wrapper" not in block
    assert "collect_lora_params(" in block
    assert "base_model_params = convert_weight_keys" in block
