import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("lora_utils", Path(__file__).parents[1] / "verl/workers/lora_utils.py")
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)
canonical_parameter_name = module.canonical_parameter_name
is_lora_parameter_name = module.is_lora_parameter_name
install_lora_input_dtype_hooks = module.install_lora_input_dtype_hooks

import torch
from torch import nn


def test_lora_parameter_filter_and_fsdp_name_normalization():
    assert is_lora_parameter_name("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight")
    assert is_lora_parameter_name("module._fsdp_wrapped_module.base.lora_B.default.weight")
    assert not is_lora_parameter_name("base_model.model.layers.0.self_attn.q_proj.weight")
    assert canonical_parameter_name("module._fsdp_wrapped_module.base.lora_A.default.weight") == "base.lora_A.default.weight"


def test_lora_input_hook_aligns_activation_without_detaching():
    class FakeLora(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(3, 4).bfloat16()
            self.lora_A = nn.ModuleDict({"default": nn.Linear(3, 2, bias=False).bfloat16()})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(2, 4, bias=False).bfloat16()})

        def forward(self, x):
            return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x))

    model = FakeLora()
    assert install_lora_input_dtype_hooks(model) == 1
    x = torch.randn(2, 3, requires_grad=True)
    model(x).float().sum().backward()
    assert x.grad is not None
