"""Saved-tensor offload preserves higher derivatives and bounds actual host use."""
import gc
import importlib.util
from pathlib import Path
import sys
import weakref

import pytest
import torch
from torch.utils.checkpoint import checkpoint


spec = importlib.util.spec_from_file_location("mate_offload_test", Path(__file__).parents[1] / "verl/workers/meta_offload.py")
offload = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = offload
spec.loader.exec_module(offload)


def hypergradient(enabled, use_checkpoint, device="cpu"):
    gen = torch.Generator(device=device).manual_seed(33)
    base = torch.randn(4, 4, generator=gen, device=device)
    adapter = torch.randn(4, 4, generator=gen, device=device, requires_grad=True)
    router = torch.randn(2, 4, generator=gen, device=device, requires_grad=True)
    x = torch.randn(2, 4, generator=gen, device=device, requires_grad=True)
    state = offload.meta_activation_offload(enabled=enabled, exclude_tensors=(base, adapter))

    def logits(weights):
        return ((x @ base) + x @ weights).tanh().sin()

    with state:
        inner_logits = checkpoint(logits, adapter, use_reentrant=False) if use_checkpoint else logits(adapter)
        inner = (inner_logits - router.sigmoid()).square().mean()
        grad, = torch.autograd.grad(inner, adapter, create_graph=True)
        after = logits(adapter - .1 * grad)
        outer = after.square().mean()
        hyper, = torch.autograd.grad(outer, router)
    return outer.detach(), hyper, state


@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_cpu_hypergradient_matches_without_claiming_host_transfer(use_checkpoint):
    expected = hypergradient(False, use_checkpoint)
    actual = hypergradient(True, use_checkpoint)
    torch.testing.assert_close(actual[:2], expected[:2], rtol=0, atol=0)
    stats = actual[2].stats
    assert stats.saved_tensors > 0 and stats.cpu_tensors > 0
    assert stats.offloaded_tensors == stats.offloaded_bytes == stats.restored_tensors == stats.restored_bytes == 0
    assert stats.live_host_bytes == stats.peak_host_bytes == 0
    if not use_checkpoint:
        assert stats.excluded_tensors > 0


def test_cpu_exclusions_cover_views_and_reuse_tracks_first_backward_saves():
    parameter = torch.randn(3, 3, requires_grad=True)
    state = offload.meta_activation_offload(exclude_tensors=(parameter,))
    with state:
        result = (parameter.transpose(0, 1).sin() ** 3).sum()
    forward_count = state.stats.saved_tensors
    with state:
        first, = torch.autograd.grad(result, parameter, create_graph=True)
    assert state.stats.saved_tensors > forward_count
    assert state.stats.excluded_tensors >= 1
    first.sum().backward()
    assert torch.isfinite(parameter.grad).all()


def test_disabled_context_leaves_surrounding_hooks_untouched():
    seen = []
    state = offload.meta_activation_offload(enabled=False)
    x = torch.ones(3, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: seen.append(t.shape) or t.detach(), lambda t: t):
        with state:
            result = x.square().sum()
    result.backward()
    assert seen and state.stats.saved_tensors == 0


def test_checkpoint_retains_its_own_hooks_and_outer_catches_checkpoint_inputs():
    x = torch.randn(4, requires_grad=True)
    state = offload.meta_activation_offload()
    calls = []

    def function(value):
        calls.append(1)
        return value.sin().square()

    with state:
        output = checkpoint(function, x, use_reentrant=False)
        # Only checkpoint's input saver (empty sentinel and x), not internal ops.
        assert state.stats.saved_tensors == 2
        first, = torch.autograd.grad(output.sum(), x, create_graph=True)
        second, = torch.autograd.grad(first.sum(), x)
    assert len(calls) >= 2
    torch.testing.assert_close(second, 2 * torch.cos(2 * x))


@pytest.mark.parametrize("limit", [-1, True, 1.2])
def test_invalid_budget_rejected(limit):
    with pytest.raises(ValueError, match="max_host_bytes"):
        offload.meta_activation_offload(max_host_bytes=limit)


def test_per_rank_budget_reserves_headroom_and_respects_user_ceiling():
    gib = 1024**3
    assert offload.resolve_offload_budget(16, 8, available_bytes=64*gib) == 4*gib
    assert offload.resolve_offload_budget(16, 8, available_bytes=1024*gib) == 16*gib
    assert offload.resolve_offload_budget(0, 8, available_bytes=1024*gib) == 0
    with pytest.raises(ValueError):
        offload.resolve_offload_budget(float("inf"), 8)


def test_large_host_budget_uses_configured_fraction_without_exceeding_it():
    gib = 1024**3
    assert offload.resolve_offload_budget(128, 8, available_bytes=1500*gib, available_fraction=0.75) == 128*gib
    assert offload.resolve_offload_budget(128, 8, available_bytes=800*gib, available_fraction=0.75) == 75*gib
    with pytest.raises(ValueError, match="fraction"):
        offload.resolve_offload_budget(128, 8, available_fraction=1.1)


def test_196_gib_ceiling_accounts_for_decimal_host_capacity_and_existing_use():
    gib = 1024**3
    # 1800 GB is only 1676 GiB; do not treat the vendor label as GiB.
    assert offload.resolve_offload_budget(196, 8, available_bytes=1800*10**9, available_fraction=0.95) == 196*gib
    # When other allocations leave only 1600 GB, keep the real RAM guard.
    limited = offload.resolve_offload_budget(196, 8, available_bytes=1600*10**9, available_fraction=0.95)
    assert limited == int(1600*10**9 * 0.95 / 8) < 196*gib


def test_exhausted_cpu_budget_does_not_silently_save_to_gpu():
    state = offload.meta_activation_offload(max_host_bytes=48)
    state.stats.live_host_bytes = 48
    with pytest.raises(offload.OffloadBudgetExceeded, match="budget.*exhausted"):
        state._budget_exceeded(torch.ones(12), 48)
    assert state.stats.capacity_skipped_bytes == 48


def test_restored_payload_cache_is_weak_and_version_checked():
    packed = offload._PackedTensor(torch.zeros(4), torch.device("cpu"))
    restored = torch.ones(4)
    packed.remember_restored(restored)
    assert packed.cached_restored() is restored
    restored.add_(1)
    assert packed.cached_restored() is None
    packed.remember_restored(restored)
    probe = weakref.ref(restored)
    del restored
    gc.collect()
    assert probe() is None and packed.cached_restored() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires real CUDA transfers")
@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_cuda_hypergradient_and_actual_traffic(use_checkpoint):
    expected = hypergradient(False, use_checkpoint, "cuda")
    actual = hypergradient(True, use_checkpoint, "cuda")
    torch.testing.assert_close(actual[:2], expected[:2], rtol=1e-6, atol=1e-7)
    stats = actual[2].stats
    assert stats.offloaded_bytes > 0 and stats.offloaded_tensors > 0
    assert stats.restored_bytes > 0 and stats.restored_tensors > 0
    assert stats.peak_host_bytes > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires real CUDA transfers")
def test_cuda_pack_is_cpu_snapshot_without_source_graph_and_budget_releases():
    source = torch.arange(12, device="cuda", dtype=torch.float32).reshape(3, 4)
    state = offload.meta_activation_offload(max_host_bytes=source.numel() * source.element_size())
    packed = state._pack(source.transpose(0, 1))
    assert packed.value.device.type == "cpu" and packed.value.grad_fn is None
    assert packed.value.is_contiguous()
    torch.testing.assert_close(packed.value, source.transpose(0, 1).cpu())
    assert state.stats.live_host_bytes == state.stats.peak_host_bytes == 48
    with pytest.raises(offload.OffloadBudgetExceeded):
        state._pack(source)
    assert state.stats.capacity_skipped_tensors == 1
    with torch.no_grad():
        source.add_(10)
    restored = state._unpack(packed)
    torch.testing.assert_close(restored, (source - 10).transpose(0, 1))
    del packed
    gc.collect()
    assert state.stats.live_host_bytes == 0
    second_version = state._pack(source)
    torch.testing.assert_close(second_version.value, source.cpu())
    del second_version
    gc.collect()
    assert state.stats.live_host_bytes == 0 and state.stats.peak_host_bytes == 48


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA parameter exclusion")
def test_cuda_parameter_views_stay_on_device_without_consuming_budget():
    parameter = torch.randn(8, 8, device="cuda", requires_grad=True)
    state = offload.meta_activation_offload(exclude_tensors=(parameter,))
    packed = state._pack(parameter.transpose(0, 1))
    assert packed.value.device == parameter.device and packed.owner is None
    assert state.stats.excluded_tensors == 1
    assert state.stats.offloaded_bytes == state.stats.live_host_bytes == 0


def test_saved_view_cache_requires_same_live_storage_layout_and_version():
    source = torch.randn(3, 4)
    context = offload.meta_activation_offload()
    packed = offload._PackedTensor(source.clone(), torch.device("cpu"))
    context._remember_saved_view(source, packed)
    assert context._cached_saved_view(source.view_as(source)) is packed
    assert context._cached_saved_view(source.t()) is None
    assert context._cached_saved_view(source.clone()) is None
    source.add_(1)
    assert context._cached_saved_view(source) is None


def test_saved_view_cache_does_not_keep_source_or_host_payload_alive():
    source = torch.randn(3, 4)
    context = offload.meta_activation_offload()
    packed = offload._PackedTensor(source.clone(), torch.device("cpu"))
    context._remember_saved_view(source, packed)
    source_ref, packed_ref = weakref.ref(source), weakref.ref(packed)
    del source
    gc.collect()
    assert source_ref() is None
    del packed
    gc.collect()
    assert packed_ref() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires real CUDA transfers")
def test_repeated_cuda_view_uses_one_host_payload_and_releases_budget():
    source = torch.randn(12, device="cuda")
    context = offload.meta_activation_offload(max_host_bytes=48)
    first = context._pack(source)
    second = context._pack(source.view_as(source))
    assert second is first and context.stats.offloaded_bytes == 48
    assert context.stats.live_host_bytes == 48 and context.stats.deduplicated_tensors == 1
    del first, second
    gc.collect()
    assert context.stats.live_host_bytes == 0
