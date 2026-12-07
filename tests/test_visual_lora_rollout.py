"""Real worker/server configuration wiring and adapter coverage guards."""
import ast
import copy
from dataclasses import dataclass
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def helper():
    path = ROOT / "verl/utils/vllm/lora_sync.py"
    assert path.is_file(), "Missing visual LoRA sync helper"
    spec = importlib.util.spec_from_file_location("visual_sync_test", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


@dataclass
class LoRAConfig:
    lora_dtype: object = "auto"
    max_loras: int = 1
    max_lora_rank: int = 8
    enable_tower_connector_lora: bool = False
    fully_sharded_loras: bool = True
    target_modules: object = None


def model_config(kind="qwen3_5", rank=8):
    return NS(hf_config=NS(model_type=kind), lora_rank=rank)


def test_qwen_visual_lora_enabled_on_server_and_worker_with_options_preserved():
    h = helper()
    for kind in ("qwen3_5", "qwen3_5_moe"):
        options = h.rollout_lora_settings(model_config(kind), 8)
        assert options["enable_tower_connector_lora"] is True
        old = LoRAConfig(target_modules=["q_proj"], fully_sharded_loras=True)
        new = h.worker_lora_config(old, options, torch.bfloat16, LoRAConfig)
        assert new.enable_tower_connector_lora is True
        assert new.target_modules == ["q_proj"] and new.fully_sharded_loras
        assert new.lora_dtype == torch.bfloat16
        assert old.enable_tower_connector_lora is False


def test_text_lora_and_existing_multimodal_options_are_not_reset():
    h = helper()
    options = h.rollout_lora_settings(model_config("qwen3"), 8)
    assert "enable_tower_connector_lora" not in options
    old = LoRAConfig(enable_tower_connector_lora=True)
    assert h.worker_lora_config(old, options, torch.float32, LoRAConfig).enable_tower_connector_lora
    assert h.rollout_lora_settings(model_config(rank=0), 8) == {}


def test_unsupported_vllm_version_rejected_before_loading_gpu_model():
    h = helper()
    with pytest.raises(RuntimeError, match="enable_tower_connector_lora"):
        h.worker_lora_config(NS(max_loras=1,max_lora_rank=8,lora_dtype="auto"),
                             h.rollout_lora_settings(model_config(), 8), torch.float32, NS)


def method(path, cls, name):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in c.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)


def test_actual_worker_init_no_longer_resets_incoming_tower_flag():
    m = method("verl/workers/rollout/vllm_rollout/vllm_rollout.py", "vLLMAsyncRollout", "_init_worker")
    block = next(n for n in m.body if isinstance(n, ast.If) and ast.unparse(n.test) == "self.lora_config")
    h = helper()
    worker = NS(lora_config=h.rollout_lora_settings(model_config(), 8), config=NS(dtype="bfloat16"),
                vllm_config=NS(lora_config=LoRAConfig(enable_tower_connector_lora=True, target_modules=["q_proj"])))
    scope = dict(self=worker, torch=torch, LoRAConfig=LoRAConfig, worker_lora_config=h.worker_lora_config)
    exec(compile(ast.Module(body=[block], type_ignores=[]), "actual_worker_config", "exec"), scope)
    assert worker.vllm_config.lora_config.enable_tower_connector_lora
    assert worker.vllm_config.lora_config.target_modules == ["q_proj"]


def test_actual_server_passes_tower_flag_into_engine_args():
    tree=ast.parse((ROOT/"verl/workers/rollout/vllm_rollout/vllm_async_server.py").read_text(encoding="utf-8"))
    method_node=next(n for n in ast.walk(tree) if isinstance(n,ast.AsyncFunctionDef) and n.name=="launch_server")
    block=next(n for n in method_node.body if isinstance(n,ast.If) and ast.unparse(n.test)=="self.model_config.lora_rank > 0")
    # Run the production server branch, not a text assertion on its source.
    h=helper();scope=dict(self=NS(model_config=model_config()),args={},get_vllm_max_lora_rank=lambda r:r,
                        rollout_lora_settings=h.rollout_lora_settings)
    exec(compile(ast.Module(body=[block],type_ignores=[]),"actual_server_config","exec"),scope)
    assert scope['args']['enable_lora'] is True
    assert scope['args']['enable_tower_connector_lora'] is True


def manager(visual=True):
    names=["language_model.model.layers.0.self_attn.qkv_proj", "language_model.model.layers.1.linear_attn.in_proj_qkvz"]
    if visual:names += ["visual.blocks.0.attn.qkv", "visual.merger.linear_fc1"]
    return NS(modules=dict.fromkeys(names), packed_modules={
        names[0]:["language_model.model.layers.0.self_attn."+x for x in ["q_proj","k_proj","v_proj"]],
        names[1]:["language_model.model.layers.1.linear_attn."+x for x in ["in_proj_qkv","in_proj_z"]],
    },model=NS(config=NS(model_type="qwen3_5")))


def adapter():
    names=["language_model.model.layers.0.self_attn.q_proj", "language_model.model.layers.1.linear_attn.in_proj_z",
           "visual.blocks.0.attn.qkv", "visual.merger.linear_fc1"]
    return NS(loras={k:NS(lora_a=torch.ones(2,3),lora_b=torch.ones(4,2)) for k in names})


def test_complete_language_gdn_vision_connector_coverage():
    report=helper().validate_adapter_coverage(manager(),adapter())
    assert report=={"adapter_modules":4,"visual_modules":2,"language_modules":2}


def test_uploaded_visual_weights_without_registered_wrappers_are_rejected():
    with pytest.raises(RuntimeError,match="visual.blocks"):
        helper().validate_adapter_coverage(manager(visual=False),adapter())


def test_missing_gdn_wrapper_and_incomplete_lora_pair_are_rejected():
    mgr=manager();mgr.modules.pop("language_model.model.layers.1.linear_attn.in_proj_qkvz")
    with pytest.raises(RuntimeError,match="in_proj_z"):
        helper().validate_adapter_coverage(mgr,adapter())
    a=adapter();a.loras["visual.blocks.0.attn.qkv"].lora_b=None
    with pytest.raises(RuntimeError,match="incomplete"):
        helper().validate_adapter_coverage(manager(),a)


def test_visual_keys_missing_from_entire_upload_are_rejected_when_targeted():
    a=adapter();a.loras={k:v for k,v in a.loras.items() if not k.startswith('visual.')}
    with pytest.raises(RuntimeError,match="missing trained"):
        helper().validate_adapter_coverage(manager(),a,expected_targets=['q_proj','in_proj_z','qkv','linear_fc1'])


def test_declared_language_only_adapter_does_not_require_untrained_visual_keys():
    a=adapter();a.loras={k:v for k,v in a.loras.items() if not k.startswith('visual.')}
    result=helper().validate_adapter_coverage(manager(),a,expected_targets=['q_proj','in_proj_z'])
    assert result['adapter_modules']==2


def test_missing_adapter_no_longer_silently_generates_from_base():
    import asyncio
    tree=ast.parse((ROOT/"verl/workers/rollout/vllm_rollout/vllm_async_server.py").read_text(encoding="utf-8"))
    method_node=next(n for n in ast.walk(tree) if isinstance(n,ast.AsyncFunctionDef) and n.name=="generate")
    block=next(n for n in method_node.body if isinstance(n,ast.If) and ast.unparse(n.test)=="self.model_config.lora_rank > 0")
    template=ast.parse("async def probe(self):\n    lora_request = None\n    return lora_request\n")
    template.body[0].body.insert(1,block)
    scope=dict(VLLM_LORA_INT_ID=1,VLLM_LORA_NAME="student",VLLM_LORA_PATH="unused",LoRARequest=lambda **kw:kw)
    exec(compile(ast.fix_missing_locations(template),"actual_generate_adapter_selection","exec"),scope)
    async def missing():return []
    async def loaded():return [1]
    server=NS(model_config=model_config(),engine=NS(list_loras=missing))
    with pytest.raises(RuntimeError,match="refusing to generate"):
        asyncio.run(scope['probe'](server))
    server.engine.list_loras=loaded
    assert asyncio.run(scope['probe'](server))['lora_int_id']==1


@pytest.mark.parametrize("visual",[False,True])
def test_production_tensor_loader_enforces_coverage_before_registering(monkeypatch,visual):
    import sys
    from types import ModuleType
    tree=ast.parse((ROOT/"verl/utils/vllm/utils.py").read_text(encoding="utf-8"))
    function=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="hijack__load_adapter")
    fake=ModuleType("vllm.lora.peft_helper")
    fake.PEFTHelper=NS(from_dict=lambda cfg:NS(validate_legal=lambda cfg:None))
    monkeypatch.setitem(sys.modules,"vllm.lora.peft_helper",fake)
    class Request:pass
    request=Request();request.peft_config={};request.lora_tensors={};request.lora_int_id=1
    mgr=manager(visual);mgr.supported_lora_modules=['q_proj'];mgr.packed_modules_mapping={}
    worker=NS(_adapter_manager=mgr,lora_config=NS(lora_dtype=torch.float32),vocab_size=10,
              _lora_model_cls=NS(from_lora_tensors=lambda **kwargs:adapter()))
    scope=dict(TensorLoRARequest=Request,LoRAModel=object,validate_adapter_coverage=helper().validate_adapter_coverage)
    exec(compile(ast.Module(body=[function],type_ignores=[]),"real_tensor_loader","exec"),scope)
    if visual:
        assert len(scope[function.name](worker,request).loras)==4
        assert worker._verl_visual_lora_coverage_reported
    else:
        with pytest.raises(RuntimeError,match="visual.blocks"):
            scope[function.name](worker,request)
