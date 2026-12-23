"""Unit tests for Ascend NPU ReduceOp.AVG -> SUM + owner post-scale lowering."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.distributed as dist

from dmuon._backends.fsdp2.group import (
    _NPU_LOW_PRECISION_SUM_POSTSCALE_MAX_RANKS,
    _use_npu_sum_postscale,
)


def test_npu_sum_postscale_gate_respects_device_dtype_and_rank_cap():
    cuda = SimpleNamespace(type="cuda")
    cpu = SimpleNamespace(type="cpu")
    npu = SimpleNamespace(type="npu")

    # Non-NPU devices and non-AVG ops never lower.
    assert not _use_npu_sum_postscale(cuda, dist.ReduceOp.AVG, 8, torch.float32)
    assert not _use_npu_sum_postscale(cuda, dist.ReduceOp.AVG, 8, torch.bfloat16)
    assert not _use_npu_sum_postscale(cpu, dist.ReduceOp.AVG, 8, torch.float32)
    assert not _use_npu_sum_postscale(npu, dist.ReduceOp.SUM, 8, torch.float32)
    assert not _use_npu_sum_postscale(npu, dist.ReduceOp.AVG, 1, torch.float32)

    # FP32 lowers unconditionally for any world_size > 1 on NPU.
    assert _use_npu_sum_postscale(npu, dist.ReduceOp.AVG, 4, torch.float32)
    assert _use_npu_sum_postscale(npu, dist.ReduceOp.AVG, 64, torch.float32)

    # Low-precision (BF16/FP16) lowers up to the saturation-safe rank cap.
    cap = _NPU_LOW_PRECISION_SUM_POSTSCALE_MAX_RANKS
    assert _use_npu_sum_postscale(npu, dist.ReduceOp.AVG, cap, torch.bfloat16)
    assert _use_npu_sum_postscale(npu, dist.ReduceOp.AVG, cap, torch.float16)
    assert not _use_npu_sum_postscale(npu, dist.ReduceOp.AVG, cap + 1, torch.bfloat16)
    assert not _use_npu_sum_postscale(npu, dist.ReduceOp.AVG, cap + 1, torch.float16)
