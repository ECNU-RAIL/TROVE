"""Bounded saved-tensor CPU offload for differentiable MATE inner updates.

Only CUDA tensors are copied. CPU runs exercise autograd semantics, but report
zero offloaded/restored bytes. Copies are synchronous, even with pinned memory.
Repeated exact views reuse a host payload only while source storage/version and
the payload are alive. Cache entries are weak and never retain GPU tensors.

Keep the context active across the forward AND autograd.grad(create_graph=True)
so tensors saved by the first backward can be offloaded too. Non-reentrant
torch checkpoint installs its own inner hooks; those intentionally take
precedence. Do not install this context inside checkpoint's forward/recompute
contexts: doing so would replace checkpoint's hooks and defeat recomputation.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
import weakref
import math
from pathlib import Path
from contextvars import ContextVar

import torch


DEFAULT_MAX_HOST_BYTES = 32 * 1024**3
_ACTIVE = ContextVar("mate_saved_tensor_offload_active", default=False)


def meta_activation_offload_active():
    """Whether the current forward/backward scope owns saved-tensor hooks."""
    return bool(_ACTIVE.get())


def resolve_offload_budget(max_gib=32.0, local_ranks=8, *, available_bytes=None, available_fraction=0.5):
    """Per-rank ceiling constrained by available system/cgroup memory.

    Bounds tensor payloads, not all process/Ray memory. Unallocated fraction is
    headroom for other allocations. Default half for generic callers; the
    configured 1800-GB MATE host uses 0.95 and a 196-GiB per-rank ceiling.
    This is a payload allowance, not a reservation or an overall RAM guarantee.
    """
    if not math.isfinite(max_gib) or max_gib < 0 or local_ranks < 1:
        raise ValueError("offload budget requires finite nonnegative GiB and positive local_ranks")
    if not math.isfinite(available_fraction) or not 0 < available_fraction < 1:
        raise ValueError("available_fraction must be finite and between 0 and 1")
    if available_bytes is None:
        import psutil
        limits = [psutil.virtual_memory().available]
        pairs = [("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                 ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")]
        for limit_path, usage_path in pairs:
            try:
                raw = Path(limit_path).read_text().strip()
                if raw != "max":
                    limits.append(max(0, int(raw) - int(Path(usage_path).read_text())))
            except (FileNotFoundError, PermissionError, ValueError):
                pass
        available_bytes = min(limits)
    return max(0, min(int(max_gib * 1024**3), int(available_bytes * available_fraction / local_ranks)))


class OffloadBudgetExceeded(RuntimeError):
    """Stop before silently moving the activation backlog back to GPU."""


def _storage_identity(tensor):
    if tensor.layout != torch.strided or tensor.is_meta:
        return None, None
    storage = tensor.untyped_storage()
    key = (tensor.device.type, tensor.device.index, storage.data_ptr(), storage.nbytes())
    return key, storage


@dataclass
class OffloadStats:
    """Actual hook traffic; host bytes count live CPU payloads, not an estimate."""

    saved_tensors: int = 0
    offloaded_tensors: int = 0
    offloaded_bytes: int = 0
    restored_tensors: int = 0
    restored_bytes: int = 0
    live_host_bytes: int = 0
    peak_host_bytes: int = 0
    excluded_tensors: int = 0
    cpu_tensors: int = 0
    unsupported_tensors: int = 0
    capacity_skipped_tensors: int = 0
    capacity_skipped_bytes: int = 0
    deduplicated_tensors: int = 0
    deduplicated_bytes: int = 0
    restore_reused_tensors: int = 0
    restore_reused_bytes: int = 0


class _PackedTensor:
    """A saved value without a reference to the source tensor's autograd graph."""

    __slots__ = ("value", "device", "nbytes", "owner", "_restored_ref", "_restored_version", "__weakref__")

    def __init__(self, value, device, nbytes=0, owner=None):
        self.value = value
        self.device = device
        self.nbytes = nbytes
        self.owner = owner
        self._restored_ref = None
        self._restored_version = None

    def cached_restored(self):
        tensor = self._restored_ref() if self._restored_ref is not None else None
        if tensor is not None and tensor._version == self._restored_version:
            return tensor
        return None

    def remember_restored(self, tensor):
        self._restored_ref = weakref.ref(tensor)
        self._restored_version = tensor._version

    def __del__(self):
        owner = self.owner
        if owner is not None:
            owner._release(self.nbytes)


class SavedTensorOffload:
    """Reusable context with a live-host-memory cap and storage exclusions.

    ``exclude_tensors`` should include the persistent meta-student parameters
    and buffers. All views sharing their current storage stay on-device, so a
    frozen base is not copied to RAM on every matmul. Exclusions are weak: they
    do not keep obsolete FSDP/all-gather buffers alive. Call ``add_exclusions``
    again if a caller subsequently changes a parameter's storage.

    The utility cap defaults to 32 GiB per process, not per node. A tensor that
    would exceed it raises OffloadBudgetExceeded; never silently retain it on GPU.
    Callers may select another nonnegative byte cap or explicitly use ``None``
    for no limit. Raising the cap requires sufficient host/cgroup RAM on every
    rank. Metrics are cumulative across sequential uses of this object.
    """

    def __init__(self, *, enabled=True, pin_memory=False, exclude_tensors=(),
                 max_host_bytes=DEFAULT_MAX_HOST_BYTES):
        if max_host_bytes is not None and (
            not isinstance(max_host_bytes, int) or isinstance(max_host_bytes, bool) or max_host_bytes < 0
        ):
            raise ValueError("max_host_bytes must be a nonnegative integer or None")
        self.enabled = bool(enabled)
        self.pin_memory = bool(pin_memory)
        self.max_host_bytes = max_host_bytes
        self.stats = OffloadStats()
        self._lock = RLock()
        self._excluded_storages = {}
        self._saved_views = {}
        self._contexts = []
        self.add_exclusions(exclude_tensors)

    def add_exclusions(self, tensors):
        """Exclude current parameter/buffer storages, including detached views."""
        with self._lock:
            for tensor in tensors:
                key, storage = _storage_identity(tensor)
                if key is not None:
                    self._excluded_storages[key] = weakref.ref(storage)

    def _is_excluded(self, tensor):
        key, storage = _storage_identity(tensor)
        ref = self._excluded_storages.get(key)
        if ref is None:
            return False
        # Identity check protects against allocation-address reuse after a
        # parameter is moved/replaced and its old storage has been freed.
        if ref() is storage:
            return True
        self._excluded_storages.pop(key, None)
        return False

    def _release(self, nbytes):
        with self._lock:
            self.stats.live_host_bytes -= nbytes

    @staticmethod
    def _view_identity(tensor):
        key, storage = _storage_identity(tensor)
        if key is None:
            return None, None
        try:
            version = tensor._version
        except RuntimeError:  # inference tensors have no tracked version
            return None, None
        return (key, tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype,
                version, tensor.is_conj(), tensor.is_neg()), storage

    def _cached_saved_view(self, tensor):
        key, storage = self._view_identity(tensor)
        entry = self._saved_views.get(key)
        if entry is None:
            return None
        if entry[0]() is storage:
            return entry[1]()
        self._saved_views.pop(key, None)
        return None

    def _remember_saved_view(self, tensor, packed):
        key, storage = self._view_identity(tensor)
        if key is None:
            return
        owner = weakref.ref(self)
        def expired(reference):
            current = owner()
            if current is not None:
                with current._lock:
                    entry = current._saved_views.get(key)
                    if entry is not None and (entry[0] is reference or entry[1] is reference):
                        current._saved_views.pop(key, None)
        self._saved_views[key] = (weakref.ref(storage, expired), weakref.ref(packed, expired))

    def _pack(self, tensor):
        with self._lock:
            self.stats.saved_tensors += 1
            if self._is_excluded(tensor):
                self.stats.excluded_tensors += 1
                return _PackedTensor(tensor.detach(), tensor.device)
            if tensor.device.type == "cpu":
                self.stats.cpu_tensors += 1
                return _PackedTensor(tensor.detach(), tensor.device)
            if (tensor.device.type != "cuda" or tensor.layout != torch.strided
                    or tensor.is_quantized or tensor.numel() == 0):
                self.stats.unsupported_tensors += 1
                return _PackedTensor(tensor.detach(), tensor.device)
            nbytes = tensor.numel() * tensor.element_size()
            shared = self._cached_saved_view(tensor)
            if shared is not None:
                self.stats.deduplicated_tensors += 1
                self.stats.deduplicated_bytes += nbytes
                return shared
            if self.max_host_bytes is not None and self.stats.live_host_bytes + nbytes > self.max_host_bytes:
                return self._budget_exceeded(tensor, nbytes)
            # A compact CPU tensor bounds allocation by its logical size even
            # when the saved CUDA tensor is a noncontiguous view of large storage.
            host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=self.pin_memory)
            host.copy_(tensor.detach(), non_blocking=False)
            self.stats.offloaded_tensors += 1
            self.stats.offloaded_bytes += nbytes
            self.stats.live_host_bytes += nbytes
            self.stats.peak_host_bytes = max(self.stats.peak_host_bytes, self.stats.live_host_bytes)
            packed = _PackedTensor(host, tensor.device, nbytes, self)
            self._remember_saved_view(tensor, packed)
            return packed

    def _budget_exceeded(self, tensor, nbytes):
        self.stats.capacity_skipped_tensors += 1
        self.stats.capacity_skipped_bytes += nbytes
        raise OffloadBudgetExceeded(
            f"MATE CPU offload budget exhausted: live={self.stats.live_host_bytes / 2**30:.3f} GiB, "
            f"limit={self.max_host_bytes / 2**30:.3f} GiB, requested={nbytes / 2**20:.2f} MiB, "
            f"shape={tuple(tensor.shape)}. No GPU fallback was performed. Check container RAM and "
            "META_ACTIVATION_MAX_HOST_GIB / META_ACTIVATION_HOST_FRACTION before retrying."
        )

    def _unpack(self, packed):
        if packed.owner is None:
            return packed.value
        # Reuse only while an actual consumer still owns this restored Tensor,
        # and only if unchanged. A weak reference never keeps a CUDA allocation
        # resident just for caching; no unbounded GPU restore cache is created.
        with self._lock:
            cached = packed.cached_restored()
            if cached is not None:
                self.stats.restore_reused_tensors += 1
                self.stats.restore_reused_bytes += packed.nbytes
                return cached
        restored = packed.value.to(device=packed.device, non_blocking=False)
        with self._lock:
            packed.remember_restored(restored)
            self.stats.restored_tensors += 1
            self.stats.restored_bytes += packed.nbytes
        return restored

    @contextmanager
    def scope(self):
        """A fresh hook scope sharing this object's counters and host budget."""
        if not self.enabled:
            yield self
            return
        token = _ACTIVE.set(True)
        try:
            with torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack):
                yield self
        finally:
            _ACTIVE.reset(token)

    def __enter__(self):
        context = self.scope()
        self._contexts.append(context)
        return context.__enter__()

    def __exit__(self, exc_type, exc_value, traceback):
        return self._contexts.pop().__exit__(exc_type, exc_value, traceback)


def meta_activation_offload(*, enabled=True, pin_memory=False, exclude_tensors=(),
                            max_host_bytes=DEFAULT_MAX_HOST_BYTES):
    """Build the reusable offload context; ``with ... as state`` exposes stats."""
    return SavedTensorOffload(enabled=enabled, pin_memory=pin_memory,
                              exclude_tensors=exclude_tensors, max_host_bytes=max_host_bytes)
