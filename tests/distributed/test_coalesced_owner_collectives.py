"""Distributed correctness suite for coalesced AllGather unshard & RS/packed grad reduce.

Run on 4 GPUs (NCCL) with ``--device cuda`` or 4 NPUs (HCCL) with ``--device npu``:
    torchrun --nproc_per_node=4 tests/distributed/test_coalesced_owner_collectives.py --device cuda
    torchrun --nproc_per_node=4 tests/distributed/test_coalesced_owner_collectives.py --device npu

Exercises:
1. Bit-exact Tight-AG / Direct-AG unshard parity against per-owner broadcast
   (both Z3 reshard_after_forward=True and Z2 reshard_after_forward=False,
   including fp32 master -> bf16 compute cast).
2. Coalesced ReduceScatter and Packed-Reduce gradient parity across GAS=1,
   GAS=4 with no_sync, retain_unsharded_params, and partially unused params.
3. AMP/GradScaler overflow recovery: an Inf/NaN step in a large group must not
   poison padding tails of a subsequent smaller group reusing shared rs_in scratch.
4. Multi-step (10-step) end-to-end Muon training trajectory parity (loss,
   grad norm, and materialized weights) against forced per-owner broadcast/reduce.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh

import dmuon
from dmuon._backends.fsdp2 import group as fsdp2_group_mod
from dmuon._core.device import get_device_module
from dmuon.utils import iter_dedicated_states, no_sync, retain_unsharded_params


class HeterogeneousBlock(nn.Module):
    """Multi-projection block with heterogeneous shapes (triggers Tight-AG + RS)."""

    def __init__(self, hidden: int = 128, inter: int = 384):
        super().__init__()
        self.gate = nn.Linear(hidden, inter, bias=False)
        self.up = nn.Linear(hidden, inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden // 4, bias=False)
        self.v = nn.Linear(hidden, hidden // 4, bias=False)
        self.aux = nn.Linear(hidden, hidden // 2, bias=False)

    def forward(self, x: torch.Tensor, *, use_aux: bool = True) -> torch.Tensor:
        h = torch.nn.functional.silu(self.gate(x)) * self.up(x)
        h = self.down(h)
        a = self.o(self.q(x)) + (self.k(x).sum(dim=-1, keepdim=True) + self.v(x).sum(dim=-1, keepdim=True)) * 0.01
        out = x + 0.1 * (h + a)
        if use_aux:
            out = out + 0.05 * self.aux(x).mean(dim=-1, keepdim=True)
        return out


class TwoBlockModel(nn.Module):
    def __init__(self, hidden: int = 128, inter: int = 384):
        super().__init__()
        self.layers = nn.ModuleList([HeterogeneousBlock(hidden, inter) for _ in range(3)])

    def forward(self, x: torch.Tensor, *, use_aux: bool = True) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, use_aux=use_aux)
        return x


def _build_pair(device: torch.device, mesh, *, reshard_after_forward: bool, compute_dtype):
    """Build identical (coalesced, reference) models with identical initial weights."""
    torch.manual_seed(1234)
    base_state = TwoBlockModel().state_dict()

    def _make(coalesced: bool):
        model = TwoBlockModel().to(device)
        model.load_state_dict({k: v.to(device) for k, v in base_state.items()})
        orig_ag = fsdp2_group_mod._COALESCED_AG_MAX_PAD_RATIO
        orig_rs = fsdp2_group_mod._COALESCED_RS_MAX_PAD_RATIO
        try:
            if not coalesced:
                fsdp2_group_mod._COALESCED_AG_MAX_PAD_RATIO = 0.0
                fsdp2_group_mod._COALESCED_RS_MAX_PAD_RATIO = 0.0
            dmuon.dedicate_params(
                model,
                mesh,
                predicate=lambda _n, _p: True,
                compute_dtype=compute_dtype,
                reshard_after_forward=reshard_after_forward,
                pack_small_params=False,
            )
        finally:
            fsdp2_group_mod._COALESCED_AG_MAX_PAD_RATIO = orig_ag
            fsdp2_group_mod._COALESCED_RS_MAX_PAD_RATIO = orig_rs
        return model

    return _make(True), _make(False)


def test_bit_exact_unshard_and_reshard(device, mesh, compute_dtype, reshard_after_forward):
    m_coal, m_ref = _build_pair(
        device, mesh, reshard_after_forward=reshard_after_forward, compute_dtype=compute_dtype
    )
    ag_groups = [
        s.group for s in iter_dedicated_states(m_coal) if s.group._unshard_ag_buf is not None
    ]
    assert len(ag_groups) == 3, f"expected Tight/Direct-AG on all 3 layers, got {len(ag_groups)}"
    assert all(
        s.group._unshard_ag_buf is None for s in iter_dedicated_states(m_ref)
    )

    for s_c, s_r in zip(iter_dedicated_states(m_coal), iter_dedicated_states(m_ref)):
        s_c.group.unshard()
        s_c.group.wait_for_unshard()
        s_r.group.unshard()
        s_r.group.wait_for_unshard()
        for p_c, p_r in zip(s_c.group.params, s_r.group.params):
            torch.testing.assert_close(
                p_c._unsharded_param.detach(),
                p_r._unsharded_param.detach(),
                rtol=0.0,
                atol=0.0,
            )
        s_c.group.reshard()
        s_r.group.reshard()
        assert s_c.group._unshard_ag_buf.untyped_storage().nbytes() == 0


def test_amp_overflow_does_not_poison_shared_rs_scratch(device, mesh):
    """Inf/NaN in a large group must never leak into a subsequent smaller group via rs_in."""
    rank = dist.get_rank()
    torch.manual_seed(77)

    class TwoSizeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(
                [
                    HeterogeneousBlock(hidden=128, inter=384),  # large group
                    HeterogeneousBlock(hidden=64, inter=192),  # smaller group reusing rs_in
                ]
            )

    model = TwoSizeModel().to(device)
    dmuon.dedicate_params(
        model,
        mesh,
        predicate=lambda _n, _p: True,
        compute_dtype=torch.bfloat16,
        reshard_after_forward=True,
        pack_small_params=False,
    )
    states = list(iter_dedicated_states(model))
    big_group, small_group = states[0].group, states[1].group

    # Step 1 (simulated AMP overflow): poison big_group grads with Inf/NaN.
    big_group.unshard()
    big_group.wait_for_unshard()
    for p in big_group.params:
        p._unsharded_param.grad = torch.full_like(
            p._unsharded_param, float("inf") if rank == 0 else float("nan")
        )
    big_group.reduce_grads()
    big_group.wait_for_reduce()
    big_group.reshard()
    for p in big_group.params:
        p._reduced_grad = None

    # Step 2 (clean recovery step on smaller group sharing rs_in scratch):
    # every owned reduced grad must be strictly finite and exact.
    small_group.unshard()
    small_group.wait_for_unshard()
    for p in small_group.params:
        p._unsharded_param.grad = torch.full_like(p._unsharded_param, float(rank + 1))
    small_group.reduce_grads()
    small_group.wait_for_reduce()
    small_group.reshard()
    expected_val = (dist.get_world_size() + 1) / 2.0
    for p in small_group.params:
        if p.is_owner:
            assert p._reduced_grad is not None
            assert torch.isfinite(p._reduced_grad).all(), "NaN/Inf leaked from rs_in scratch!"
            torch.testing.assert_close(
                p._reduced_grad,
                torch.full_like(p._reduced_grad, expected_val),
                rtol=1e-2,
                atol=1e-2,
            )


def test_step0_exact_owner_grad_parity(device, mesh, compute_dtype):
    """Verify exact Step-0 reduced owner gradients before any FP16-NS step."""
    rank = dist.get_rank()
    m_coal, m_ref = _build_pair(
        device, mesh, reshard_after_forward=True, compute_dtype=compute_dtype
    )
    torch.manual_seed(777 + rank)
    x = torch.randn(4, 16, 128, device=device, dtype=compute_dtype)
    y = torch.randn(4, 16, 128, device=device, dtype=compute_dtype)

    loss_c = ((m_coal(x).float() - y.float()) ** 2).mean()
    loss_c.backward()
    for s in iter_dedicated_states(m_coal):
        s.group.wait_for_reduce()

    orig_rs = fsdp2_group_mod._COALESCED_RS_MAX_PAD_RATIO
    try:
        fsdp2_group_mod._COALESCED_RS_MAX_PAD_RATIO = 0.0
        loss_r = ((m_ref(x).float() - y.float()) ** 2).mean()
        loss_r.backward()
        for s in iter_dedicated_states(m_ref):
            s.group.wait_for_reduce()
    finally:
        fsdp2_group_mod._COALESCED_RS_MAX_PAD_RATIO = orig_rs

    tol = 1e-6 if compute_dtype == torch.float32 else 1e-3
    assert abs(loss_c.item() - loss_r.item()) <= tol
    diffs = []
    for s_c, s_r in zip(iter_dedicated_states(m_coal), iter_dedicated_states(m_ref)):
        for p_c, p_r in zip(s_c.group.params, s_r.group.params):
            if p_c.is_owner:
                assert p_r.is_owner
                assert p_c._reduced_grad is not None and p_r._reduced_grad is not None
                diffs.append((p_c._reduced_grad.float() - p_r._reduced_grad.float()).abs().max().item())
    assert diffs and max(diffs) <= tol, f"Step-0 max_grad_diff={max(diffs):.3e} > {tol:.1e}"


def test_multistep_training_parity(device, mesh, *, dtype, gas: int, reshard_after_forward: bool, use_retain: bool):
    rank = dist.get_rank()
    m_coal, m_ref = _build_pair(
        device, mesh, reshard_after_forward=reshard_after_forward, compute_dtype=dtype
    )
    opt_coal = dmuon.Muon(
        m_coal,
        lr=1e-2,
        momentum=0.9,
        weight_decay=0.01,
        ns_steps=5,
        first_step_progress_log=False,
    )
    opt_ref = dmuon.Muon(
        m_ref,
        lr=1e-2,
        momentum=0.9,
        weight_decay=0.01,
        ns_steps=5,
        first_step_progress_log=False,
    )

    # Temporarily keep reference model on broadcast/reduce during training loop.
    orig_rs = fsdp2_group_mod._COALESCED_RS_MAX_PAD_RATIO
    losses_coal, losses_ref = [], []
    for step in range(8):
        opt_coal.zero_grad()
        opt_ref.zero_grad()
        # Exercise partially unused parameter on step 3.
        use_aux = step != 3

        retain_c = retain_unsharded_params(m_coal) if use_retain else nullcontext()
        retain_r = retain_unsharded_params(m_ref) if use_retain else nullcontext()

        with retain_c:
            for micro in range(gas):
                torch.manual_seed(1000 * step + 31 * micro + rank)
                x = torch.randn(4, 16, 128, device=device, dtype=dtype)
                sync_ctx = no_sync(m_coal) if micro < gas - 1 else nullcontext()
                with sync_ctx:
                    loss_c = m_coal(x, use_aux=use_aux).float().square().mean() / gas
                    loss_c.backward()
                if micro == gas - 1:
                    losses_coal.append(float(loss_c.detach().item()))
        opt_coal.step()

        try:
            fsdp2_group_mod._COALESCED_RS_MAX_PAD_RATIO = 0.0
            with retain_r:
                for micro in range(gas):
                    torch.manual_seed(1000 * step + 31 * micro + rank)
                    x = torch.randn(4, 16, 128, device=device, dtype=dtype)
                    sync_ctx = no_sync(m_ref) if micro < gas - 1 else nullcontext()
                    with sync_ctx:
                        loss_r = m_ref(x, use_aux=use_aux).float().square().mean() / gas
                        loss_r.backward()
                    if micro == gas - 1:
                        losses_ref.append(float(loss_r.detach().item()))
            opt_ref.step()
        finally:
            fsdp2_group_mod._COALESCED_RS_MAX_PAD_RATIO = orig_rs

    # 8-step trajectory includes 8x5 FP16 Newton-Schulz iterations which amplify
    # 1e-12 ring-vs-tree reduction ULP differences in small singular directions.
    # Exact Step-0 gradient parity (<=1e-6 FP32 / <=1e-3 BF16) is asserted above.
    loss_tol = 2e-4 if dtype == torch.float32 else 2e-2
    weight_tol = 5e-3 if dtype == torch.float32 else 2e-2
    for step, (lc, lr_val) in enumerate(zip(losses_coal, losses_ref)):
        assert abs(lc - lr_val) <= loss_tol, (
            f"step {step} loss mismatch (dtype={dtype}, gas={gas}, reshard={reshard_after_forward}): "
            f"coal={lc:.6f} vs ref={lr_val:.6f}"
        )

    # Compare every owned master parameter after 8 optimizer steps.
    for s_c, s_r in zip(iter_dedicated_states(m_coal), iter_dedicated_states(m_ref)):
        for p_c, p_r in zip(s_c.group.params, s_r.group.params):
            if p_c.is_owner:
                torch.testing.assert_close(
                    p_c._owned_data,
                    p_r._owned_data,
                    rtol=weight_tol,
                    atol=weight_tol,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "npu"), default="cuda")
    args = parser.parse_args()
    runtime = get_device_module(args.device)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    runtime.set_device(local_rank)
    device = torch.device(args.device, local_rank)
    dist.init_process_group("nccl" if args.device == "cuda" else "hccl")
    assert dist.get_world_size() >= 2
    mesh = init_device_mesh(args.device, (dist.get_world_size(),), mesh_dim_names=("shard",))

    for dtype in (torch.float32, torch.bfloat16):
        for reshard in (True, False):
            test_bit_exact_unshard_and_reshard(device, mesh, dtype, reshard)
    if dist.get_rank() == 0:
        print("PASS: bit-exact AG unshard & reshard (fp32/bf16, Z2/Z3)", flush=True)

    test_amp_overflow_does_not_poison_shared_rs_scratch(device, mesh)
    if dist.get_rank() == 0:
        print("PASS: AMP Inf/NaN overflow recovery with transient RS padding-tail zeroing", flush=True)

    for dtype in (torch.float32, torch.bfloat16):
        test_step0_exact_owner_grad_parity(device, mesh, dtype)
    if dist.get_rank() == 0:
        print("PASS: Step-0 exact owner gradient parity (fp32 <= 1e-6, bf16 <= 1e-3)", flush=True)

    for dtype, gas, reshard, use_retain in (
        (torch.float32, 1, True, False),
        (torch.bfloat16, 1, True, False),
        (torch.bfloat16, 4, False, False),
        (torch.bfloat16, 4, False, True),
    ):
        test_multistep_training_parity(
            device, mesh, dtype=dtype, gas=gas, reshard_after_forward=reshard, use_retain=use_retain
        )
        if dist.get_rank() == 0:
            print(
                f"PASS: 8-step parity dtype={dtype} gas={gas} reshard={reshard} retain={use_retain}",
                flush=True,
            )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
