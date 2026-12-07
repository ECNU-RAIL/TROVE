"""Compare pure segmented GDN with HF, including cross-block gradients."""
import ast
import importlib.util
from pathlib import Path
import pytest
import torch
from torch.utils.checkpoint import checkpoint

@pytest.fixture(scope="module")
def runtime():
    path = Path(__file__).parents[1] / "verl/workers/meta_gdn.py"
    assert path.exists(), "pure GDN recomputation implementation is missing"
    spec = importlib.util.spec_from_file_location("meta_gdn_core_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@pytest.fixture(scope="module")
def native():
    import transformers
    path = Path(transformers.__file__).parent / "models/qwen3_5/modeling_qwen3_5.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ("l2norm", "torch_chunk_gated_delta_rule")]
    namespace = {"torch": torch, "F": torch.nn.functional}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["torch_chunk_gated_delta_rule"]

def data(dtype=torch.float32, length=19):
    torch.manual_seed(271)
    q = torch.randn(1, length, 2, 3, dtype=dtype) * 0.2
    k = torch.randn_like(q) * 0.2
    v = torch.randn(1, length, 2, 4, dtype=dtype) * 0.2
    g = -torch.rand(1, length, 2) * 0.15
    beta = torch.rand(1, length, 2, dtype=dtype) * 0.5
    state = torch.randn(1, 2, 3, 4) * 0.2
    return [q, k, v, g, beta, state]

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("outer_checkpoint", [False, True])
def test_core_output_state_first_and_mixed_second_derivatives(runtime, native, dtype, outer_checkpoint):
    base = data(dtype)
    directions = [torch.randn_like(x) for x in base]
    def run(optimized):
        args = [x.clone().requires_grad_() for x in base]
        def fn(q, k, v, g, beta, state):
            opts = dict(chunk_size=8, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
            if optimized:
                return runtime.recomputed_gated_delta_rule(q, k, v, g, beta, native_rule=native, block_size=16, **opts)
            return native(q, k, v, g, beta, **opts)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            out, state = checkpoint(fn, *args, use_reentrant=False) if outer_checkpoint else fn(*args)
            loss = out.float().sin().sum() + state.float().square().sum()
        grads = torch.autograd.grad(loss, args, create_graph=True)
        second = torch.autograd.grad(sum((g.float() * d.float()).sum() for g, d in zip(grads, directions)), args)
        return [out, state, *grads, *second]
    reference, actual = run(False), run(True)
    tol = dict(rtol=0.08, atol=0.03) if dtype == torch.bfloat16 else dict(rtol=1e-4, atol=2e-5)
    for a, b in zip(actual, reference):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, **tol)

def test_last_token_loss_reaches_first_block_and_initial_state(runtime, native):
    args = [x.clone().requires_grad_() for x in data(length=24)]
    out, state = runtime.recomputed_gated_delta_rule(*args[:5], initial_state=args[5], native_rule=native,
        chunk_size=8, block_size=8, output_final_state=False, use_qk_l2norm_in_kernel=True)
    assert state is None
    grad_k, grad_state = torch.autograd.grad(out[:, -1].sum(), (args[1], args[5]), create_graph=True)
    assert grad_k[:, :8].abs().sum() > 0 and grad_state.abs().sum() > 0
    assert torch.isfinite(torch.autograd.grad(grad_state.square().sum(), args[1])[0]).all()

def test_first_backward_does_not_retain_native_triangular_intermediates(runtime, native):
    args = [x.clone().requires_grad_() for x in data(length=24)]
    shapes = []
    def pack(tensor):
        shapes.append(tuple(tensor.shape))
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        out, _ = runtime.recomputed_gated_delta_rule(*args[:5], initial_state=args[5], native_rule=native,
            chunk_size=8, block_size=8, use_qk_l2norm_in_kernel=True)
        grads = torch.autograd.grad(out.square().sum(), args, create_graph=True)
    assert not [s for s in shapes if len(s) >= 2 and s[-2:] == (8, 8)], shapes
    assert len(shapes) < 100, len(shapes)
    assert all(torch.isfinite(g).all() for g in grads)

def test_core_rejects_misaligned_blocks_and_packed_sequences(runtime, native):
    args = data(length=19)
    with pytest.raises(ValueError, match="multiple"):
        runtime.recomputed_gated_delta_rule(*args[:5], native_rule=native, block_size=10, chunk_size=8)
    with pytest.raises(ValueError, match="packed"):
        runtime.recomputed_gated_delta_rule(*args[:5], native_rule=native, cu_seqlens=torch.tensor([0, 19]))


def test_recompute_hypergradient_matches_directional_difference(runtime, native):
    # Router affects the inner target, then the updated Student is evaluated
    # independently. This differentiates through the GDN mixed derivative.
    q, k, v, g, beta, initial = data(length=17)
    def objective(router, need_grad):
        student = torch.tensor(0.7, requires_grad=True)
        output, _ = runtime.recomputed_gated_delta_rule(q * student, k, v, g, beta,
            initial_state=initial, native_rule=native, chunk_size=8, block_size=8,
            use_qk_l2norm_in_kernel=False)
        inner = (output.float() - router).square().mean()
        grad, = torch.autograd.grad(inner, student, create_graph=need_grad)
        fast = student - 0.3 * grad
        after, _ = runtime.recomputed_gated_delta_rule(q * fast, k, v, g, beta,
            initial_state=initial, native_rule=native, chunk_size=8, block_size=8)
        return (after.float() - 0.2).square().mean()
    router = torch.tensor(0.3, requires_grad=True)
    analytic, = torch.autograd.grad(objective(router, True), router)
    h = 0.02
    numeric = (objective(router.detach() + h, False) - objective(router.detach() - h, False)) / (2*h)
    assert analytic.abs() > 0
    torch.testing.assert_close(analytic, numeric, atol=2e-7, rtol=0.04)
