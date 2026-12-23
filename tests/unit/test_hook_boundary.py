"""Unit tests for hook-boundary module selection (single GPU, no dist required)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
import torch.nn as nn

from dmuon.api import _find_hook_module, _resolve_hook_module


class TinyLinear(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, d, bias=False)
        self.fc2 = nn.Linear(d, d, bias=False)


class VitBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = TinyLinear(d)
        self.mlp = TinyLinear(d)


class VisionTower(nn.Module):
    def __init__(self, d=64, n=4):
        super().__init__()
        self.blocks = nn.ModuleList([VitBlock(d) for _ in range(n)])


class DecoderLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn = TinyLinear(d)
        self.mlp = TinyLinear(d)


class ToyVLA(nn.Module):
    def __init__(self, d=64, n_vit=4, n_dec=3):
        super().__init__()
        self.visual = VisionTower(d, n_vit)
        self.layers = nn.ModuleList([DecoderLayer(d) for _ in range(n_dec)])


def _boundary(mod):
    return isinstance(mod, (VisionTower, DecoderLayer))


def test_vit_params_collapse_to_vision_tower():
    """All ViT params should map to the same VisionTower hook module."""
    m = ToyVLA()
    vit_params = [p for n, p in m.named_parameters() if "visual.blocks" in n]
    assert len(vit_params) > 1
    hook_modules = [_find_hook_module(m, p, _boundary) for p in vit_params]
    assert all(h is m.visual for h in hook_modules), (
        f"expected all ViT params → m.visual, got {set(id(h) for h in hook_modules)} modules"
    )


def test_decoder_params_collapse_to_own_layer():
    """Each decoder layer's params should map to its own DecoderLayer module."""
    m = ToyVLA()
    for i, layer in enumerate(m.layers):
        layer_params = [p for n, p in m.named_parameters() if f"layers.{i}." in n]
        assert len(layer_params) > 1
        hook_modules = [_find_hook_module(m, p, _boundary) for p in layer_params]
        assert all(h is layer for h in hook_modules), (
            f"layer {i}: expected all params → m.layers[{i}], "
            f"got {[type(h).__name__ for h in hook_modules]}"
        )


def test_strict_raises_on_unmatched_param():
    """Strict mode should raise when a param has no ancestor matching the predicate."""
    m = ToyVLA()
    p = m.visual.blocks[0].attn.fc1.weight

    def never(mod):
        return False

    with pytest.raises(ValueError, match="no ancestor matched"):
        _find_hook_module(m, p, never, strict=True)


def test_lenient_falls_back_to_parent():
    """Lenient mode falls back to parent module when predicate matches nothing."""
    m = ToyVLA()
    p = m.visual.blocks[0].attn.fc1.weight

    def never(mod):
        return False

    mod = _find_hook_module(m, p, never, strict=False)
    assert mod is m.visual.blocks[0].attn.fc1, (
        f"expected fallback to direct parent (nn.Linear), got {type(mod).__name__}"
    )


def test_predicate_none_returns_none():
    """If predicate is None, caller should use the old path; helper returns None."""
    m = ToyVLA()
    p = m.visual.blocks[0].attn.fc1.weight
    mod = _find_hook_module(m, p, None)
    assert mod is None


def test_resolver_can_select_non_ancestor_boundary():
    """Resolver supports execution boundaries that are not parameter ancestors."""
    m = ToyVLA()
    p = m.visual.blocks[0].attn.fc1.weight

    mod = _resolve_hook_module(
        m,
        p,
        param_fqn="visual.blocks.0.attn.fc1.weight",
        hook_boundary_predicate=None,
        hook_boundary_resolver=lambda _name, _param: m.layers[1],
        strict=True,
    )

    assert mod is m.layers[1]


def test_resolver_strict_raises_on_unmatched_param():
    m = ToyVLA()
    p = m.visual.blocks[0].attn.fc1.weight

    with pytest.raises(ValueError, match="hook_boundary_resolver returned None"):
        _resolve_hook_module(
            m,
            p,
            param_fqn="visual.blocks.0.attn.fc1.weight",
            hook_boundary_predicate=None,
            hook_boundary_resolver=lambda _name, _param: None,
            strict=True,
        )


def test_composite_proxy_boundary_orders_prefetch_and_is_discovered_by_iter():
    """Non-submodule proxy boundaries derive order & discovery from param parent modules."""
    from types import SimpleNamespace

    from dmuon.api import (
        _attach_dedicated_state,
        _earliest_param_module,
        _link_forward_prefetch_states,
    )
    from dmuon.utils import iter_dedicated_states

    model = ToyVLA(d=16, n_vit=2, n_dec=4)
    # Create two non-submodule proxy modules wrapping layers[0..1] and layers[2..3]
    # with NO special magic attributes (such as _dmuon_member_modules).
    proxy_late = nn.Module()
    proxy_early = nn.Module()
    assert proxy_early not in list(model.modules())
    assert proxy_late not in list(model.modules())

    state_late = SimpleNamespace(
        module=proxy_late,
        group=SimpleNamespace(
            params=[
                SimpleNamespace(module=model.layers[2].self_attn.fc1),
                SimpleNamespace(module=model.layers[3].mlp.fc2),
            ]
        ),
        _next_group=None,
        _next_groups=[],
    )
    state_early = SimpleNamespace(
        module=proxy_early,
        group=SimpleNamespace(
            params=[
                SimpleNamespace(module=model.layers[0].self_attn.fc1),
                SimpleNamespace(module=model.layers[1].mlp.fc2),
            ]
        ),
        _next_group=None,
        _next_groups=[],
    )
    state_vit = SimpleNamespace(
        module=model.visual,
        group=SimpleNamespace(params=[SimpleNamespace(module=model.visual.blocks[0].attn.fc1)]),
        _next_group=None,
        _next_groups=[],
    )

    module_order = {id(mod): idx for idx, mod in enumerate(model.modules())}
    for state in (state_late, state_early, state_vit):
        anchor = (
            None
            if id(state.module) in module_order
            else _earliest_param_module(state, module_order)
        )
        _attach_dedicated_state(state.module, state, anchor_module=anchor)

    comm_ctx = SimpleNamespace(all_states=[])
    _link_forward_prefetch_states(model, [state_late, state_early, state_vit], comm_ctx)

    # Topological order: visual -> proxy_early (layers 0..1) -> proxy_late (layers 2..3).
    assert comm_ctx.all_states == [state_vit, state_early, state_late]
    assert state_vit._next_group is state_early.group
    assert state_early._next_group is state_late.group
    assert state_late._next_group is None

    # iter_dedicated_states(model) discovers every state once in model-walk order.
    discovered = list(iter_dedicated_states(model))
    assert discovered == [state_vit, state_early, state_late]
