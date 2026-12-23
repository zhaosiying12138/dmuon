"""Unit tests for Commit 1 hot-path invariant caching and no_sync foreach batching."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from dmuon._backends.ddp.group import DedicatedParamGroupDDP
from dmuon._backends.fsdp2.group import DedicatedParamGroup
from dmuon._core.state import _group_defers_to_root, _group_has_sharded_adamw
from dmuon.optim import muon as muon_mod
from dmuon.optim.muon import Muon


class _FakeEvent:
    def record(self, _stream=None):
        pass


class _FakeStream:
    def wait_stream(self, _other):
        pass

    def wait_event(self, _event):
        pass

    def record_event(self):
        return _FakeEvent()


class _FakeRuntime:
    def __init__(self):
        self.compute = _FakeStream()
        self.reduce = _FakeStream()
        self.broadcast = _FakeStream()
        self.current_stream_calls = 0

    def current_stream(self):
        self.current_stream_calls += 1
        return self.compute

    def Event(self, enable_timing=False):
        return _FakeEvent()

    @contextmanager
    def stream(self, _stream):
        yield


def _make_fsdp2_param(shape, dtype=torch.float32, grad_dtype=None, *, sharded=False):
    param = nn.Parameter(torch.zeros(shape, dtype=dtype))
    return SimpleNamespace(
        _unsharded_param=param,
        _is_unsharded=True,
        _accumulated_grad=None,
        _reduced_grad=None,
        _sharded_adamw_grad=None,
        _grad_dtype=grad_dtype,
        _orig_size=param.shape,
        _owned_data=torch.zeros(shape, dtype=dtype),
        owner_rank=(0, 0),
        owner_shard=0,
        is_owner=True,
        uses_sharded_adamw=lambda: sharded,
        uses_sharded_muon_forward=lambda: False,
        _dmuon_route="sharded_adamw" if sharded else "muon",
        local_grad_for_reduce=lambda g: g,
    )


def _make_ddp_param(shape, dtype=torch.float32):
    param = nn.Parameter(torch.zeros(shape, dtype=dtype))

    def clear_live_grad():
        param.grad = None

    def set_live_grad_from_local(tensor):
        param.grad = tensor

    return SimpleNamespace(
        _orig_param=param,
        _accumulated_grad=None,
        _reduced_grad=None,
        _grad_dtype=None,
        _orig_size=param.shape,
        owner_rank=(0, 0),
        owner_shard=0,
        is_owner=True,
        local_grad_for_reduce=lambda g: g,
        clear_live_grad=clear_live_grad,
        set_live_grad_from_local=set_live_grad_from_local,
    )


def test_state_helpers_use_cached_group_flags_and_fallback():
    class CountingParam:
        def __init__(self, sharded):
            self.calls = 0
            self._sharded = sharded
            self._alias_modules = ()

        def uses_sharded_adamw(self):
            self.calls += 1
            return self._sharded

    p0 = CountingParam(False)
    p1 = CountingParam(True)
    cached_group = SimpleNamespace(
        params=[p0, p1], _has_sharded_adamw=True, _has_alias_modules=False
    )
    assert _group_has_sharded_adamw(cached_group) is True
    assert _group_defers_to_root(cached_group) is False
    assert p0.calls == 0 and p1.calls == 0

    uncached_group = SimpleNamespace(params=[p0, p1])
    assert _group_has_sharded_adamw(uncached_group) is True
    assert p0.calls == 1 and p1.calls == 1


def test_pre_forward_wait_fast_returns_without_querying_stream():
    runtime = _FakeRuntime()
    group = object.__new__(DedicatedParamGroup)
    group._device_module = runtime
    group._tp_scatter_state = None
    group._replicate_broadcast_state = None
    group._sharded_muon_publish_state = None
    group._debug_name = "layer0"

    group._pre_forward_wait()
    assert runtime.current_stream_calls == 0


def test_unshard_skips_profile_counters_when_profiling_disabled(monkeypatch):
    runtime = _FakeRuntime()
    group = object.__new__(DedicatedParamGroup)
    group.params = []
    group._sharded_adamw_params = []
    group._sharded_muon_params = []
    group._has_sharded_adamw = False
    group._packed_buf_by_owner = {}
    group._copy_in_dsts_by_owner = {}
    group._by_owner = {}
    group._global_owner_ranks = {}
    group._matrix_params = None
    group._copy_executor = SimpleNamespace(run=lambda tasks, validate=False: None)
    group.device = torch.device("cpu")
    group._device_module = runtime
    group._dp_group = SimpleNamespace(rank=lambda: 0)
    group._tp_scatter_state = None
    group._replicate_broadcast_state = None
    group._sharded_muon_publish_state = None
    group._is_unsharded = False
    group._broadcast_event = None
    group._sharded_adamw_unshard_event = None
    group._last_unshard_total_bytes = -1
    group._last_unshard_prefetch = False
    group._debug_name = "layer0"

    counter_calls = []
    group.comm_ctx = SimpleNamespace(
        record_forward_profile=False,
        broadcast_stream=runtime.broadcast,
        sharded_adamw_unshard_separate_stream_enabled=False,
        record_forward_unshard_counter=lambda *args, **kwargs: counter_calls.append(kwargs),
        record_forward_unshard_event=lambda **kwargs: None,
    )

    monkeypatch.setattr(torch.distributed, "_coalescing_manager", lambda **kwargs: nullcontext())
    group.unshard(prefetch=False)
    assert counter_calls == []
    assert group._last_unshard_total_bytes == -1

    # Reset and enable profiling: counter must be recorded.
    group._broadcast_event = None
    group.comm_ctx.record_forward_profile = True
    group.unshard(prefetch=False)
    assert len(counter_calls) == 1
    assert group._last_unshard_total_bytes == 0


def test_fsdp2_no_sync_batches_foreach_copy_and_add_and_isolates_source(monkeypatch):
    runtime = _FakeRuntime()
    params = [_make_fsdp2_param((3, 4), dtype=torch.float32) for _ in range(4)]
    group = object.__new__(DedicatedParamGroup)
    group.params = params
    group._matrix_params = None
    group.device = torch.device("cpu")
    group._device_module = runtime
    group.comm_ctx = SimpleNamespace(reduce_stream=runtime.reduce)
    group.reduce_grads_enabled = False
    group._stage1_reduce_event = None

    copy_calls = []
    add_calls = []
    orig_foreach_copy = torch._foreach_copy_
    orig_foreach_add = torch._foreach_add_

    def spy_copy(dsts, srcs):
        copy_calls.append(len(dsts))
        return orig_foreach_copy(dsts, srcs)

    def spy_add(dsts, srcs):
        add_calls.append(len(dsts))
        return orig_foreach_add(dsts, srcs)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_copy)
    monkeypatch.setattr(torch, "_foreach_add_", spy_add)

    # Microbatch 0: batched foreach_copy_, isolated from caller mutations.
    sources_m0 = [torch.full((3, 4), float(i + 1)) for i in range(4)]
    for p, src in zip(params, sources_m0):
        p._unsharded_param.grad = src
    group.reduce_grads()
    assert copy_calls == [4]
    assert add_calls == []
    for p, src in zip(params, sources_m0):
        assert p._unsharded_param.grad is None
        assert p._accumulated_grad is not None
        assert p._accumulated_grad.data_ptr() != src.data_ptr()
        src.fill_(-999.0)

    # Microbatch 1 & 2: batched foreach_add_.
    for micro in (2, 3):
        for i, p in enumerate(params):
            p._unsharded_param.grad = torch.full((3, 4), float((i + 1) * micro))
        group.reduce_grads()

    assert copy_calls == [4]
    assert add_calls == [4, 4]
    for i, p in enumerate(params):
        expected = torch.full((3, 4), float((i + 1) * (1 + 2 + 3)))
        torch.testing.assert_close(p._accumulated_grad, expected, rtol=0, atol=0)


def test_ddp_no_sync_and_sync_merge_batch_foreach(monkeypatch):
    params = [_make_ddp_param((2, 3), dtype=torch.float32) for _ in range(3)]
    group = object.__new__(DedicatedParamGroupDDP)
    group.params = params
    group.device = torch.device("cpu")
    group._device_module = _FakeRuntime()
    group.comm_ctx = SimpleNamespace(reduce_stream=_FakeStream())
    group._dp_group = SimpleNamespace(rank=lambda: 0)
    group._global_owner_ranks = {(0, 0): 0}
    group._post_reduce_event = None
    group._pending_reduce = []
    group.reduce_grads_enabled = False

    copy_calls = []
    add_calls = []
    orig_foreach_copy = torch._foreach_copy_
    orig_foreach_add = torch._foreach_add_

    def spy_copy(dsts, srcs):
        copy_calls.append(len(dsts))
        return orig_foreach_copy(dsts, srcs)

    def spy_add(dsts, srcs):
        add_calls.append(len(dsts))
        return orig_foreach_add(dsts, srcs)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_copy)
    monkeypatch.setattr(torch, "_foreach_add_", spy_add)
    monkeypatch.setattr(torch.distributed, "_coalescing_manager", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.distributed, "reduce", lambda *args, **kwargs: None)

    for i, p in enumerate(params):
        p._orig_param.grad = torch.full((2, 3), float(i + 1))
    group.reduce_grads()
    assert copy_calls == [3]

    for i, p in enumerate(params):
        p._orig_param.grad = torch.full((2, 3), float(2 * (i + 1)))
    group.reduce_grads()
    assert add_calls == [3]

    # Final synchronized microbatch merges _accumulated_grad via foreach_add_.
    group.reduce_grads_enabled = True
    for i, p in enumerate(params):
        p._orig_param.grad = torch.full((2, 3), float(3 * (i + 1)))
    group.reduce_grads()
    assert add_calls == [3, 3]
    for i, (grad_buf, _plist) in enumerate(group._pending_reduce):
        expected = torch.full((6,), float(6 * (i + 1)))
        torch.testing.assert_close(grad_buf, expected, rtol=0, atol=0)


def test_muon_caches_compute_backend_and_group_owned_params(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    resolve_calls = []
    orig_resolve = muon_mod.resolve_compute_backend

    def spy_resolve(device, compute_backend="auto"):
        resolve_calls.append((device, compute_backend))
        return orig_resolve(device, compute_backend)

    monkeypatch.setattr(muon_mod, "resolve_compute_backend", spy_resolve)

    dps = []
    for _ in range(3):
        owned = torch.randn(2, 2)
        dp = SimpleNamespace(
            _owned_data=owned,
            _reduced_grad=torch.randn(2, 2),
            tp_group=None,
            is_dtensor=False,
            is_owner=True,
            _optim_dtype=torch.float32,
            _dmuon_route="muon",
        )
        dps.append(dp)

    opt = Muon.__new__(Muon)
    opt.state = {}
    opt._device_module = _FakeRuntime()
    opt._compute_backend = "auto"
    opt._compute_backend_cache = {}
    opt._nesterov = True
    opt._tp_distributed_gram = False
    opt._first_step_progress_shape = lambda *args, **kwargs: None
    opt._profile_event_start = lambda name: None
    opt._profile_event_end = lambda token: None
    opt._profile_add = lambda *args: None
    opt._ns_compute = lambda value, is_tp: value
    opt._dp_to_muon_group_idx = {id(dp): 0 for dp in dps}
    opt._dp_to_adamw_group_idx = {}
    opt._group_owned_params = {}

    group_cfg = {"lr": 0.01, "weight_decay": 0.0, "momentum": 0.9}
    opt._step_muon_params(dps, group_cfg)
    assert len(resolve_calls) == 1

    # Second step reuses the cached compute backend (no extra resolve call).
    for dp in dps:
        dp._reduced_grad = torch.randn(2, 2)
    opt._step_muon_params(dps, group_cfg)
    assert len(resolve_calls) == 1

    # Precomputed / cached per-group owned param lookup returns cached tuple.
    fake_group = SimpleNamespace(params=dps)
    first = opt._owned_params_for_group(fake_group)
    second = opt._owned_params_for_group(fake_group)
    assert first is second
    assert first[0] == dps and first[1] == []
