"""CPU unit tests for Tight-AG unshard and coalesced RS/packed grad reduce."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch
import torch.nn as nn

from dmuon._backends.fsdp2 import group as group_mod
from dmuon._backends.fsdp2.group import (
    DedicatedParamGroup,
    _COALESCED_CUDA_MAX_PAD_RATIO,
    _COALESCED_NPU_MAX_PAD_RATIO,
    _effective_ag_max_pad_ratio,
    _effective_rs_max_pad_ratio,
)
from dmuon._backends.fsdp2.param import DedicatedParam


class _FakeStream:
    def __init__(self, stream_id: int):
        self.stream_id = stream_id

    def wait_stream(self, _other):
        pass

    def wait_event(self, _event):
        pass

    def record_event(self):
        return object()


class _FakeRuntime:
    def __init__(self):
        self.compute = _FakeStream(0)
        self.broadcast = _FakeStream(1)
        self.reduce = _FakeStream(2)

    def current_stream(self, _device=None):
        return self.compute

    @contextmanager
    def stream(self, _stream):
        yield


class _FakeGroup:
    def __init__(self, rank: int, size: int):
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def test_pad_ratio_thresholds_calibrate_per_backend_and_allow_override(monkeypatch):
    cuda_dev = SimpleNamespace(type="cuda")
    npu_dev = SimpleNamespace(type="npu")
    assert _effective_ag_max_pad_ratio(cuda_dev) == _COALESCED_CUDA_MAX_PAD_RATIO
    assert _effective_rs_max_pad_ratio(cuda_dev) == _COALESCED_CUDA_MAX_PAD_RATIO
    assert _effective_ag_max_pad_ratio(npu_dev) == _COALESCED_NPU_MAX_PAD_RATIO
    assert _effective_rs_max_pad_ratio(npu_dev) == _COALESCED_NPU_MAX_PAD_RATIO

    monkeypatch.setattr(group_mod, "_COALESCED_AG_MAX_PAD_RATIO", 0.0)
    monkeypatch.setattr(group_mod, "_COALESCED_RS_MAX_PAD_RATIO", 0.0)
    assert _effective_ag_max_pad_ratio(cuda_dev) == 0.0
    assert _effective_rs_max_pad_ratio(npu_dev) == 0.0


def test_tight_ag_unshard_and_reshard_bind_zero_padding_storage(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda _pg, r: r)
    monkeypatch.setattr(torch.distributed, "_coalescing_manager", lambda **kwargs: nullcontext())
    runtime = _FakeRuntime()
    monkeypatch.setattr(group_mod, "get_device_module", lambda _dev: runtime)

    dp_group = _FakeGroup(rank=0, size=4)
    mod = nn.Module()
    # Owner sizes: rank0=12, rank1=8, rank2=8, rank3=8 -> sum=36, max=12,
    # pad_ratio = 12*4/36 = 1.333 (> 1.05 -> Tight-AG, <= 1.35).
    specs = [("p0", (3, 4), 0), ("p1", (2, 4), 1), ("p2", (2, 4), 2), ("p3", (2, 4), 3)]
    dparams = []
    for idx, (name, shape, owner) in enumerate(specs):
        p = nn.Parameter(torch.full(shape, float(idx + 1), dtype=torch.float32))
        mod.register_parameter(name, p)
        dparams.append(DedicatedParam(p, mod, name, owner, dp_group, torch.device("cpu")))

    comm_ctx = SimpleNamespace(
        device=torch.device("cpu"),
        broadcast_stream=runtime.broadcast,
        reduce_stream=runtime.reduce,
        replicate_reduce_stream=runtime.reduce,
        replicate_group=None,
        record_forward_profile=False,
        record_post_step_profile=False,
    )
    group = DedicatedParamGroup(dparams, comm_ctx)
    assert group._unshard_ag_buf is not None
    assert group._unshard_ag_tight is True
    assert group._unshard_ag_buf.numel() == 36
    assert group._unshard_ag_buf.untyped_storage().nbytes() == 0

    ag_calls = []

    def fake_all_gather(out, inp, *, group):
        ag_calls.append((out.numel(), inp.numel()))
        out.zero_()
        out[0:12].copy_(inp[:12])
        out[12:20].fill_(2.0)
        out[24:32].fill_(3.0)
        out[36:44].fill_(4.0)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", fake_all_gather)
    group.unshard()
    group.wait_for_unshard()
    assert ag_calls == [(48, 12)]
    # No persistent communication scratch should be pinned onto comm_ctx.
    assert not hasattr(comm_ctx, "_shared_comm_scratch")
    for idx, dp in enumerate(dparams):
        torch.testing.assert_close(
            dp._unsharded_param.detach(),
            torch.full(specs[idx][1], float(idx + 1)),
            rtol=0.0,
            atol=0.0,
        )

    group.reshard()
    assert group._unshard_ag_buf.untyped_storage().nbytes() == 0


def test_coalesced_rs_zeros_padding_tails_and_preserves_single_owner_zero_copy(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda _pg, r: r)
    monkeypatch.setattr(torch.distributed, "_coalescing_manager", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    runtime = _FakeRuntime()
    monkeypatch.setattr(group_mod, "get_device_module", lambda _dev: runtime)

    # Simulate a recycled caching-allocator block containing stale NaN payloads.
    orig_empty = torch.empty

    def poisoned_empty(*args, **kwargs):
        t = orig_empty(*args, **kwargs)
        if t.is_floating_point():
            t.fill_(float("nan"))
        return t

    monkeypatch.setattr(torch, "empty", poisoned_empty)

    dp_group = _FakeGroup(rank=1, size=2)
    comm_ctx = SimpleNamespace(
        device=torch.device("cpu"),
        broadcast_stream=runtime.broadcast,
        reduce_stream=runtime.reduce,
        replicate_reduce_stream=runtime.reduce,
        replicate_group=None,
        record_forward_profile=False,
        record_post_step_profile=False,
    )

    mod = nn.Module()
    p0 = nn.Parameter(torch.ones(6))
    p1 = nn.Parameter(torch.ones(4))
    mod.register_parameter("p0", p0)
    mod.register_parameter("p1", p1)
    dp0 = DedicatedParam(p0, mod, "p0", 0, dp_group, torch.device("cpu"))
    dp1 = DedicatedParam(p1, mod, "p1", 1, dp_group, torch.device("cpu"))
    group = DedicatedParamGroup([dp0, dp1], comm_ctx)
    dp0._is_unsharded = True
    dp1._is_unsharded = True
    dp0._unsharded_param.grad = torch.full((6,), 2.0)
    dp1._unsharded_param.grad = torch.full((4,), 5.0)

    rs_out_ptrs = []

    def fake_rs(out, inp, *, op, group):
        assert torch.isfinite(inp).all(), "padding tail retained stale NaN!"
        torch.testing.assert_close(inp[10:12], torch.zeros(2), rtol=0, atol=0)
        rs_out_ptrs.append(out.data_ptr())
        out.copy_(inp[6:12])

    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", fake_rs)
    group.reduce_grads()
    # Direct view into transient out_chunk avoids an extra full-layer unpack copy.
    assert group._pending_reduce[0][0].data_ptr() == rs_out_ptrs[0]
    group.wait_for_reduce()
    torch.testing.assert_close(dp1._reduced_grad, torch.full((4,), 5.0), rtol=0, atol=0)
    assert dp0._reduced_grad is None
    assert not hasattr(comm_ctx, "_shared_comm_scratch")

    # Single-owner fallback preserves zero-copy accumulator pointer.
    mod2 = nn.Module()
    ps = nn.Parameter(torch.ones(4))
    mod2.register_parameter("ps", ps)
    dps = DedicatedParam(ps, mod2, "ps", 1, dp_group, torch.device("cpu"))
    group_single = DedicatedParamGroup([dps], comm_ctx)
    stash = torch.full((4,), 7.0)
    stash_ptr = stash.data_ptr()
    dps._accumulated_grad = stash
    monkeypatch.setattr(torch.distributed, "reduce", lambda *args, **kwargs: None)
    group_single.reduce_grads()
    assert group_single._pending_reduce[0][0].data_ptr() == stash_ptr


def test_coalesced_rs_in_place_postscale_when_npu_lowering_active(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda _pg, r: r)
    monkeypatch.setattr(torch.distributed, "_coalescing_manager", lambda **kwargs: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    monkeypatch.setattr(group_mod, "_use_npu_sum_postscale", lambda *args: True)
    monkeypatch.setattr(group_mod, "_COALESCED_RS_MAX_PAD_RATIO", 2.0)
    runtime = _FakeRuntime()
    monkeypatch.setattr(group_mod, "get_device_module", lambda _dev: runtime)

    dp_group = _FakeGroup(rank=1, size=4)
    comm_ctx = SimpleNamespace(
        device=torch.device("cpu"),
        broadcast_stream=runtime.broadcast,
        reduce_stream=runtime.reduce,
        replicate_reduce_stream=runtime.reduce,
        replicate_group=None,
        record_forward_profile=False,
        record_post_step_profile=False,
    )
    mod = nn.Module()
    p0 = nn.Parameter(torch.ones(4))
    p1 = nn.Parameter(torch.ones(4))
    mod.register_parameter("p0", p0)
    mod.register_parameter("p1", p1)
    dp0 = DedicatedParam(p0, mod, "p0", 0, dp_group, torch.device("cpu"))
    dp1 = DedicatedParam(p1, mod, "p1", 1, dp_group, torch.device("cpu"))
    group = DedicatedParamGroup([dp0, dp1], comm_ctx)
    dp0._is_unsharded = True
    dp1._is_unsharded = True
    dp0._unsharded_param.grad = torch.full((4,), 2.0)
    dp1._unsharded_param.grad = torch.full((4,), 8.0)

    seen_ops = []

    def fake_rs(out, inp, *, op, group):
        seen_ops.append(op)
        # Simulate SUM of 4 ranks all holding 8.0 -> 32.0 on owner shard 1.
        out.copy_(inp[4:8] * 4.0)

    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", fake_rs)
    group.reduce_grads()
    group.wait_for_reduce()
    assert seen_ops == [torch.distributed.ReduceOp.SUM]
    torch.testing.assert_close(dp1._reduced_grad, torch.full((4,), 8.0), rtol=0, atol=0)
    assert dp0._reduced_grad is None


def test_stream_local_temps_do_not_self_record_stream(monkeypatch):
    """Stream-allocated comm temps must not call record_stream on their own stream.

    Calling record_stream(S) on a tensor allocated on stream S disables immediate
    same-stream FIFO block recycling in PyTorch/NPU caching allocators and locks
    multi-layer buffers in deferred-event limbo. Only cross-stream handoffs
    (compute->reduce for grads, reduce->compute in wait_for_reduce) should call
    record_stream.
    """
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda _pg, r: r)
    monkeypatch.setattr(torch.distributed, "_coalescing_manager", lambda **kwargs: nullcontext())
    runtime = _FakeRuntime()
    monkeypatch.setattr(group_mod, "get_device_module", lambda _dev: runtime)

    recorded: list[tuple[int, int]] = []
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda self, stream: recorded.append((self.data_ptr(), stream.stream_id)),
    )

    dp_group = _FakeGroup(rank=0, size=4)
    mod = nn.Module()
    specs = [("p0", (3, 4), 0), ("p1", (2, 4), 1), ("p2", (2, 4), 2), ("p3", (2, 4), 3)]
    dparams = []
    for idx, (name, shape, owner) in enumerate(specs):
        p = nn.Parameter(torch.full(shape, float(idx + 1), dtype=torch.float32))
        mod.register_parameter(name, p)
        dparams.append(DedicatedParam(p, mod, name, owner, dp_group, torch.device("cpu")))

    comm_ctx = SimpleNamespace(
        device=torch.device("cpu"),
        broadcast_stream=runtime.broadcast,
        reduce_stream=runtime.reduce,
        replicate_reduce_stream=runtime.reduce,
        replicate_group=None,
        record_forward_profile=False,
        record_post_step_profile=False,
    )
    group = DedicatedParamGroup(dparams, comm_ctx)

    ag_ptrs: set[int] = set()

    def fake_ag(out, inp, *, group):
        ag_ptrs.add(out.data_ptr())
        ag_ptrs.add(inp.data_ptr())
        out.zero_()

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", fake_ag)
    group.unshard()
    group.wait_for_unshard()
    assert not any(ptr in ag_ptrs for ptr, _sid in recorded)

    rs_ptrs: set[int] = set()

    def fake_rs(out, inp, *, op, group):
        rs_ptrs.add(out.data_ptr())
        rs_ptrs.add(inp.data_ptr())
        out.zero_()

    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", fake_rs)
    for dp in dparams:
        dp._unsharded_param.grad = torch.ones_like(dp._unsharded_param)
    group.reduce_grads()
    # Neither in_flat nor out_chunk self-recorded reduce_stream.
    assert not any(
        ptr in rs_ptrs and sid == runtime.reduce.stream_id for ptr, sid in recorded
    )
    group.wait_for_reduce()
    # wait_for_reduce records compute_stream on out_chunk at the reduce->compute handoff.
    assert any(
        ptr in rs_ptrs and sid == runtime.compute.stream_id for ptr, sid in recorded
    )
