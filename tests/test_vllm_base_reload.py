"""Exercise native vLLM loaders on tiny CPU modules, without initializing CUDA.

Use the installed vLLM source on the training server. On a CPU development host,
use the Apache-2.0 loader excerpts from vLLM 0.21.0 in tests/fixtures. Only GPU
allocation, TP copying and logging are substituted; name mapping and loading
control flow come from vLLM itself, not a reimplementation of the fix.
"""
import ast
import asyncio
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
import importlib.util
import itertools
import json
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace as NS
from typing import Any, Generator

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def helper():
    spec = importlib.util.spec_from_file_location("base_reload_helper", ROOT / "verl/utils/vllm/lora_sync.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def default_loader(param, value):
    with torch.no_grad():
        param.copy_(value)


def native_loaders():
    installed = importlib.util.find_spec("vllm")
    if installed is not None:
        source_root = Path(next(iter(installed.submodule_search_locations))) / "model_executor"
        def source(rel):
            return (source_root / rel).read_text(encoding="utf-8")
    else:
        fixture = json.loads((ROOT / "tests/fixtures/vllm_qwen35_loaders_v021.json").read_text(encoding="utf-8"))
        def source(rel):
            return fixture["files"][rel]

    class MissingLayer(nn.Module):
        pass

    scope = dict(torch=torch, nn=nn, Iterable=Iterable, Mapping=Mapping, Any=Any,
                 dataclass=dataclass, field=field, re=re, itertools=itertools,
                 default_weight_loader=default_loader,
                 support_quantized_model_reload_from_hp_weights=lambda f: f,
                 StageMissingLayer=MissingLayer, PPMissingLayer=MissingLayer,
                 is_pp_missing_parameter=lambda name, model: False,
                 maybe_remap_kv_scale_name=lambda name, params: name,
                 maybe_prefix=lambda prefix, name: f"{prefix}.{name}" if prefix else name,
                 logger=NS(debug=lambda *a: None, warning=lambda *a: None, warning_once=lambda *a: None))

    def node(rel, cls, member=None):
        tree = ast.parse(source(rel))
        c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        if member is None:
            return c
        return next(n for n in c.body if getattr(n, "name", None) == member or
                    (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == member))

    for name in ("WeightsMapper", "AutoWeightsLoader"):
        exec(compile(ast.Module(body=[node("models/utils.py", name)], type_ignores=[]), name, "exec"), scope)
    result = {}
    for alias, rel, cls in [
        ("vision", "models/qwen3_vl.py", "Qwen3_VisionTransformer"),
        ("decoder", "models/qwen3_5.py", "Qwen3_5Model"),
        ("language", "models/qwen3_5.py", "Qwen3_5ForCausalLMBase"),
        ("root", "models/qwen3_5.py", "Qwen3_5ForConditionalGeneration"),
    ]:
        exec(compile(ast.Module(body=[node(rel, cls, "load_weights")], type_ignores=[]), cls, "exec"), scope)
        result[alias] = scope["load_weights"]
    exec(compile(ast.Module(body=[node("models/qwen3_vl.py", "Qwen3VLForConditionalGeneration",
                                       "hf_to_vllm_mapper")], type_ignores=[]), "mapper", "exec"), scope)
    result["mapper"] = scope["hf_to_vllm_mapper"]
    return result


class BaseLayerWithLoRA(nn.Module):
    """CPU allocation boundary: the same base_layer + adapter-buffer structure."""
    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        self.register_buffer("lora_a", torch.tensor([[0.5, 0.25]]))
        self.register_buffer("lora_b", torch.ones(base.weight.shape[0], 1))

    def forward(self, x):
        return self.base_layer(x) + (x @ self.lora_a.T) @ self.lora_b.T


@pytest.fixture
def lora_type(monkeypatch):
    # No real vLLM layers are imported or allocated during CPU preflight.
    module = ModuleType("vllm.lora.layers")
    module.BaseLayerWithLoRA = BaseLayerWithLoRA
    monkeypatch.setitem(sys.modules, "vllm.lora.layers", module)


class PackedLinear(nn.Linear):
    def __init__(self, chunks, bias=False):
        super().__init__(2, chunks * 2, bias=bias)
        self.weight.weight_loader = self.load
        if self.bias is not None:
            self.bias.weight_loader = self.load

    @staticmethod
    def load(param, value, shard_id=None):
        if shard_id is None:
            default_loader(param, value)
        else:
            index = {"q": 0, "k": 1, "v": 2}.get(shard_id, shard_id)
            indices = index if isinstance(index, tuple) else (index,)
            for source, dest in enumerate(indices):
                default_loader(param[dest * 2:(dest + 1) * 2], value[source * 2:(source + 1) * 2])


def make_model(wrapped=True):
    native = native_loaders()

    class Vision(nn.Module):
        load_weights = native["vision"]

    class Decoder(nn.Module):
        load_weights = native["decoder"]
        def get_expert_mapping(self):
            return []

    class Language(nn.Module):
        load_weights = native["language"]

    class Model(nn.Module):
        load_weights = native["root"]
        hf_to_vllm_mapper = native["mapper"]

    model = Model()
    model.config = NS(model_type="qwen3_5")
    model.visual = Vision()
    block = nn.Module()
    block.attn = nn.Module()
    block.attn.qkv = PackedLinear(3, bias=True)
    block.attn.proj = nn.Linear(2, 2)
    model.visual.blocks = nn.ModuleList([block])
    model.visual.merger = nn.Module()
    model.visual.merger.linear_fc1 = nn.Linear(2, 2)
    model.language_model = Language()
    model.language_model.model = Decoder()
    model.language_model.model.config = NS()
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = PackedLinear(3)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = PackedLinear(2)
    layer.linear_attn = nn.Module()
    layer.linear_attn.in_proj_qkvz = PackedLinear(4)
    layer.linear_attn.in_proj_ba = PackedLinear(2)
    model.language_model.model.layers = nn.ModuleList([layer])
    model.language_model.lm_head = nn.Linear(2, 2, bias=False)
    expected = {n: torch.arange(p.numel(), dtype=p.dtype).view_as(p) / 10 + i
                for i, (n, p) in enumerate(model.named_parameters())}
    if wrapped:
        modules = {}
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.Linear):
                parent, _, leaf = name.rpartition(".")
                wrapper = BaseLayerWithLoRA(module)
                model.get_submodule(parent)._modules[leaf] = wrapper
                # lm_head wrapper may not be in the registry: real vLLM registers
                # the separate logits_processor wrapper under its name instead.
                if leaf != "lm_head":
                    modules[name] = wrapper
        model.lora_manager = NS(modules=modules, active_adapters={1: "student"})
    return model, expected


def weights(expected, vision_split=False):
    parts = {"qkv_proj": [("q_proj", 0, 1), ("k_proj", 1, 2), ("v_proj", 2, 3)],
             "gate_up_proj": [("gate_proj", 0, 1), ("up_proj", 1, 2)],
             "in_proj_qkvz": [("in_proj_qkv", 0, 3), ("in_proj_z", 3, 4)],
             "in_proj_ba": [("in_proj_b", 0, 1), ("in_proj_a", 1, 2)]}
    if vision_split:
        parts["qkv"] = [("q", 0, 1), ("k", 1, 2), ("v", 2, 3)]
    for name, value in expected.items():
        name = name.replace("visual.", "model.visual.", 1) if name.startswith("visual.") else name
        name = name.replace("language_model.model.", "model.language_model.", 1)
        name = name.replace("language_model.lm_head.", "lm_head.", 1)
        prefix, suffix, parameter = name.rsplit(".", 2) if name.count(".") > 1 else ("", *name.split("."))
        if suffix in parts:
            for sub, start, end in parts[suffix]:
                yield f"{prefix}.{sub}.{parameter}", value[start * 2:end * 2]
        else:
            yield name, value


def test_native_visual_loader_reproduces_reported_keyerror():
    model, expected = make_model()
    with pytest.raises(KeyError, match=r"blocks.0.attn.qkv.weight"):
        model.load_weights(weights(expected))


def test_native_language_loader_silently_skips_wrapped_projections():
    model, expected = make_model()
    loaded = model.load_weights((n, v) for n, v in weights(expected) if n.startswith("model.language_model."))
    assert not loaded


@pytest.mark.parametrize("vision_split", [False, True])
def test_reload_preserves_wrappers_packing_parameters_and_adapter_across_two_wakeups(lora_type, vision_split):
    model, expected = make_model()
    wrappers = {n: m for n, m in model.named_modules() if isinstance(m, BaseLayerWithLoRA)}
    ids = {n: (id(p), p.data_ptr()) for n, p in model.named_parameters()}
    buffers = {n: b.clone() for n, b in model.named_buffers()}
    manager = model.lora_manager
    reload = helper().load_base_weights_with_lora
    for cycle in (1, 2):
        current = {n: v + cycle for n, v in expected.items()}
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(float("nan"))  # sleep2 discards base contents
        loaded = reload(model, weights(current, vision_split))
        assert set(current) <= loaded
        assert model.lora_manager is manager and manager.active_adapters == {1: "student"}
        for name, wrapper in wrappers.items():
            assert model.get_submodule(name) is wrapper
            assert wrapper is manager.modules.get(name, wrapper)
            for p_name, param in wrapper.base_layer.named_parameters():
                torch.testing.assert_close(param, current[f"{name}.{p_name}"])
            x = torch.tensor([[1.0, 2.0]])
            torch.testing.assert_close(wrapper(x) - wrapper.base_layer(x), (x @ wrapper.lora_a.T) @ wrapper.lora_b.T)
        assert ids == {n: (id(p), p.data_ptr()) for n, p in model.named_parameters()}
        for n, b in model.named_buffers():
            torch.testing.assert_close(b, buffers[n])


def test_reload_failure_restores_wrappers_and_does_not_hide_error(lora_type):
    model, expected = make_model()
    wrappers = dict(model.named_modules())
    def broken():
        yield next(weights(expected))
        raise ValueError("injected transfer failure")
    reload = helper().load_base_weights_with_lora
    with pytest.raises(ValueError, match="injected transfer failure"):
        reload(model, broken())
    assert dict(model.named_modules()) == wrappers


def test_incomplete_base_reload_is_rejected_before_generation(lora_type):
    model, expected = make_model()
    expected.pop("language_model.model.layers.0.linear_attn.in_proj_ba.weight")
    reload = helper().load_base_weights_with_lora
    with pytest.raises(RuntimeError, match="incomplete.*in_proj_ba"):
        reload(model, weights(expected))
    assert isinstance(model.visual.blocks[0].attn.qkv, BaseLayerWithLoRA)


def test_tied_parameter_aliases_are_counted_once(lora_type):
    model, expected = make_model()
    head = model.language_model.lm_head.base_layer
    model.language_model.model.embed_tokens = nn.Embedding(2, 2)
    model.language_model.model.embed_tokens.weight = head.weight
    reload = helper().load_base_weights_with_lora
    reload(model, weights(expected))
    torch.testing.assert_close(model.language_model.model.embed_tokens.weight, expected["language_model.lm_head.weight"])


def test_plain_model_loading_unchanged_without_lora():
    model, expected = make_model(wrapped=False)
    reload = helper().load_base_weights_with_lora
    assert reload(model, weights(expected)) == set(expected)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, expected[name])


def test_real_rollout_update_weights_uses_fix_then_uploads_student_adapter(lora_type, monkeypatch):
    # Execute production async update_weights, rather than a source-string test
    # that can pass while the real branch still calls the broken native loader.
    source = ast.parse((ROOT / "verl/workers/rollout/vllm_rollout/vllm_rollout.py").read_text(encoding="utf-8"))
    function = next(n for n in ast.walk(source) if isinstance(n, ast.AsyncFunctionDef) and n.name == "update_weights")
    patch = ModuleType("verl.utils.vllm.patch")
    patch.patch_vllm_moe_model_weight_loader = lambda m: None
    monkeypatch.setitem(sys.modules, "verl.utils.vllm.patch", patch)
    scope = dict(Generator=Generator, torch=torch, asdict=asdict, TensorLoRARequest=lambda **kw: NS(**kw),
                 VLLM_LORA_INT_ID=1, VLLM_LORA_NAME="student", VLLM_LORA_PATH="unused",
                 logger=NS(info=lambda *args: None), is_fp8_model=lambda cfg: False,
                 load_base_weights_with_lora=helper().load_base_weights_with_lora)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "production_rollout_update_weights", "exec"), scope)
    model, expected = make_model()
    events = []
    worker = NS(model_runner=NS(model=model, vllm_config=NS()),
                remove_lora=lambda i: events.append(("remove", i)),
                add_lora=lambda request: events.append(("add", request)))
    rollout = NS(inference_engine=NS(worker=worker))
    asyncio.run(scope["update_weights"](rollout, weights(expected), base_sync_done=False))
    torch.testing.assert_close(model.visual.blocks[0].attn.qkv.base_layer.weight,
                               expected["visual.blocks.0.attn.qkv.weight"])
    assert not events  # Base reload must not alter adapter lifecycle.

    @dataclass
    class PeftConfig:
        r: int = 8

    upload = {"visual.blocks.0.attn.qkv.lora_A.weight": torch.ones(1, 2),
              "visual.blocks.0.attn.qkv.lora_B.weight": torch.ones(6, 1)}
    asyncio.run(scope["update_weights"](rollout, iter(upload.items()), peft_config=PeftConfig(), base_sync_done=True))
    assert events[0] == ("remove", 1) and events[1][0] == "add"
    assert events[1][1].lora_tensors == upload


def test_reload_without_native_coverage_report_fails_closed(lora_type):
    model, _ = make_model()
    wrapper = model.visual.blocks[0].attn.qkv
    model.load_weights = lambda weights: None
    with pytest.raises(RuntimeError, match="no loaded parameter names"):
        helper().load_base_weights_with_lora(model, iter(()))
    assert model.visual.blocks[0].attn.qkv is wrapper


def test_bfloat16_reload_does_not_replace_or_cast_parameters(lora_type):
    model, expected = make_model()
    model.to(torch.bfloat16)
    expected = {n: p.to(torch.bfloat16) for n, p in expected.items()}
    original = {n: (id(p), p.data_ptr()) for n, p in model.named_parameters()}
    helper().load_base_weights_with_lora(model, weights(expected))
    assert original == {n: (id(p), p.data_ptr()) for n, p in model.named_parameters()}
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, expected[name.replace(".base_layer.", ".")])
