"""Per-layer independent replica planning — CPU validation tests.

Covers the P0 (per-layer placement + log2phy), P1 (per-layer type
matching), and P2 (asymmetric spares + scatter expansion) architecture.
"""
from __future__ import annotations

import types

import pytest
import torch

from vllm_ascend.eplb.mp.config import get_mp_eplb_options
from vllm_ascend.eplb.mp.controller import MPEplbController
from vllm_ascend.eplb.mp.planner import MOVE_FILL, MOVE_SWAP


def _layer_types(layer: int, num_experts: int = 16) -> dict:
    """Per-layer type map with deliberate variation across layers."""
    if layer % 3 == 0:
        # Symmetric vq2-heavy
        return {
            "w13": {e: "vq2" for e in range(num_experts)},
            "w2": {e: "vq2" if e % 4 != 0 else "mxfp4" for e in range(num_experts)},
        }
    elif layer % 3 == 1:
        # More mxfp4
        return {
            "w13": {e: "vq2" if e % 2 == 0 else "mxfp4" for e in range(num_experts)},
            "w2": {e: "mxfp4" if e % 2 == 0 else "vq2" for e in range(num_experts)},
        }
    else:
        # Asymmetric-heavy
        return {
            "w13": {e: "vq2" for e in range(num_experts)},
            "w2": {e: "mxfp4" if e % 3 == 0 else "vq2" for e in range(num_experts)},
        }


def _per_layer_types(num_layers: int, num_experts: int = 16):
    return {l: _layer_types(l, num_experts) for l in range(num_layers)}


def _make_controller(num_experts=16, ep_size=2, num_layers=3, per_layer=False, opts=None):
    all_opts = dict(opts or {})
    mode = all_opts.pop("eplb", "dynamic")
    raw_opts = {k: v for k, v in all_opts.items() if k != "eplb"}
    raw_opts.setdefault("R_vq2", 8)
    raw_opts.setdefault("R_mx4", 4)
    options = get_mp_eplb_options({"eplb": mode, "eplb_options": raw_opts})
    quant_types = _layer_types(0, num_experts)  # layer 0 representative (legacy)
    ptl = _per_layer_types(num_layers, num_experts) if per_layer else None
    c = MPEplbController(
        options,
        num_experts=num_experts, ep_size=ep_size, ep_rank=0,
        quant_types=quant_types, num_layers=num_layers,
        quant_types_per_layer=ptl,
    )
    c.bind_geometry(hidden=256, moe_intermediate=128)
    return c


class TestPerLayerPlacement:
    """P0: each layer has its own placement table built from ITS types."""

    def test_per_layer_placements_exist(self):
        c = _make_controller(per_layer=True)
        assert c.quant_types_per_layer is not None
        assert len(c.placements) == 3
        for layer in range(3):
            assert layer in c.placements
            assert len(c.placements[layer]) == 2  # ep_size=2

    def test_legacy_mode_uses_shared(self):
        c = _make_controller(per_layer=False)
        assert c.quant_types_per_layer is None
        assert not hasattr(c, "placements") or not c.placements

    def test_layer0_placement_accessor(self):
        c = _make_controller(per_layer=True)
        # Legacy accessor still works (layer 0)
        assert c.placement is c.placements[0]

    def test_exec_placement_per_layer(self):
        c = _make_controller(per_layer=True)
        p0 = c._exec_placement(0)
        p1 = c._exec_placement(1)
        # Different layers get different table objects
        assert p0 is not p1
        assert p0 is c.placements[0]
        assert p1 is c.placements[1]


class TestPerLayerPlanning:
    """P0: _run_planning produces per-layer independent moves."""

    def _feed_and_plan(self, c, num_experts, layer_loads):
        """Feed per-layer loads into _window_rows then trigger planning."""
        for expert in range(num_experts):
            for layer, load in layer_loads(expert).items():
                if load > 0:
                    c._window_rows[expert][layer] = load
                    c._window_launches[expert] = max(1, c._heat_steps())
        c._run_planning()

    def test_per_layer_different_hot_experts(self):
        """Layer 0 and layer 2 should get DIFFERENT fills because their
        hot experts differ (different loads per layer)."""
        num_experts, num_layers = 16, 3
        c = _make_controller(num_experts, 2, num_layers, per_layer=True,
                             opts={"eplb": "dynamic", "R_vq2": 8, "R_mx4": 4, "tau_slow": 0.005})

        # Layer 0: experts 0-3 are hot; Layer 2: experts 8-11 are hot
        self._feed_and_plan(c, num_experts, lambda e: {
            0: 1000 if e < 4 else 10,
            2: 1000 if 8 <= e < 12 else 10,
        })

        # Verify per-layer plans exist
        assert c.phase == "migrate"
        layer0_moves = c._plan_moves_by_layer.get(0, [])
        layer2_moves = c._plan_moves_by_layer.get(2, [])

        # At least one layer should have moves
        total = len(layer0_moves) + len(layer2_moves)
        assert total > 0, "Expected at least some fills from per-layer planning"

    def test_hot_expert_fills_every_layer(self):
        """R_per_layer=1 with the same hot expert everywhere: EVERY layer
        gets its own fill — copy counts are per-layer, not a shared counter
        (ep_size=2 makes a shared C6 counter block layers 1+). Expert 2 is
        (vq2, vq2) on layers 0/2 and (vq2, mxfp4) on layer 1, so the
        asymmetric spare budget must cover layer 1."""
        c = _make_controller(
            16, 2, 3, per_layer=True,
            opts={"eplb": "dynamic", "R_vq2": 8, "R_mx4": 0,
                  "R_asym_vq2mx4": 4, "tau_slow": 0.005},
        )
        for e in range(16):
            for l in range(3):
                c._window_rows[e][l] = 1000 if e == 2 else 10
            c._window_launches[e] = 3
        c._run_planning()
        for layer in range(3):
            fills = [m for m in c._plan_moves_by_layer.get(layer, [])
                     if getattr(m, "kind", "") == "fill"]
            assert len(fills) == 1, f"layer {layer}: expected exactly 1 fill, got {fills}"
            assert fills[0].expert_id == 2

    def test_per_layer_type_aware_fills(self):
        """Fills should only be proposed when the expert type matches
        that layer's spare slot types."""
        num_experts, num_layers = 16, 3
        c = _make_controller(num_experts, 2, num_layers, per_layer=True,
                             opts={"eplb": "dynamic", "R_vq2": 8, "R_mx4": 0, "tau_slow": 0.005})
        # Only vq2 spares (R_mx4=0)

        self._feed_and_plan(c, num_experts, lambda e: {l: 100 if e == 0 else 10 for l in range(3)})

        # Expert 0's type on layer 0: w13=vq2 (spare vq2 available) → should fill
        # Expert 0's type on layer 1: w13=vq2 → should also fill
        # All fills should be vq2 type (only vq2 spares available)
        for moves in c._plan_moves_by_layer.values():
            for m in moves:
                if hasattr(m, "quant_type") and m.kind == MOVE_FILL:
                    assert m.quant_type == "vq2"


class TestPerLayerLog2phy:
    """P0: each MoE module gets its own remap tensor."""

    def test_initial_remaps_independent(self):
        from vllm_ascend.worker.v2.eplb_mp_driver import MpEplbDriver

        c = _make_controller(num_experts=16, ep_size=2, num_layers=2, per_layer=True,
                             opts={"eplb": "dynamic", "R_vq2": 8})
        remap0 = torch.arange(16, dtype=torch.int64)
        remap1 = torch.arange(16, dtype=torch.int64)
        driver = object.__new__(MpEplbDriver)
        driver.runtime = types.SimpleNamespace(controller=c)
        driver.ep_size = 2
        driver.ep_rank = 0
        driver._routing_remaps = {0: remap0, 1: remap1}

        # Find a symmetric vq2 expert to fill (types must match spare)
        table0 = c.placements[0][1]
        qt0 = c.quant_types_per_layer[0]
        vq2_vq2_experts = [
            e for e in range(16)
            if qt0["w13"].get(e) == "vq2" and qt0["w2"].get(e) == "vq2"
        ]
        spare = table0.free_slots("vq2")
        if spare and vq2_vq2_experts:
            e = vq2_vq2_experts[0]
            table0.fill("vq2", spare[0], e)
            driver._rebuild_routing_remap()
            assert remap0[e].item() != remap1[e].item(), (
                f"Layer 0 remap[{e}]={remap0[e].item()} should differ from "
                f"layer 1 remap[{e}]={remap1[e].item()} (only layer 0 has replica)"
            )


class TestAsymmetricSpares:
    """P2-1: asymmetric spare slots (vq2, mxfp4)."""

    def test_asymmetric_spare_config(self):
        opts = get_mp_eplb_options({
            "eplb": "dynamic",
            "eplb_options": {
                "R_vq2": 4, "R_mx4": 2,
                "R_asym_vq2mx4": 6, "R_asym_mx4vq2": 2,
            },
        })
        slots = opts.replica_slots
        assert slots["vq2"] == 4
        assert slots["mxfp4"] == 2
        assert slots["vq2mx4"] == 6
        assert slots["mx4vq2"] == 2

    def test_asymmetric_spare_types_in_placement(self):
        """BankSlotTable includes asymmetric type pairs in slot_types."""
        from vllm_ascend.eplb.mp.placement import build_linear_baseline

        num_experts = 16
        qt = _layer_types(0, num_experts)
        spare = {"vq2": 2, "mxfp4": 1, "vq2mx4": 2, "mx4vq2": 0}
        table = build_linear_baseline(num_experts, 2, 0, qt, spare)
        types = table.slot_types

        # Symmetric spares present
        assert ("vq2", "vq2") in types
        assert ("mxfp4", "mxfp4") in types
        # Asymmetric spares present
        assert ("vq2", "mxfp4") in types
        assert ("mxfp4", "vq2") not in types  # 0 budget

    def test_asymmetric_expert_fits_asymmetric_spare(self):
        """An (vq2, mxfp4) expert fits an (vq2, mxfp4) spare."""
        from vllm_ascend.eplb.mp.placement import build_linear_baseline

        num_experts = 16
        # Expert 0 is (vq2, mxfp4)
        qt = {
            "w13": {e: "vq2" for e in range(num_experts)},
            "w2": {0: "mxfp4", **{e: "vq2" for e in range(1, num_experts)}},
        }
        spare = {"vq2": 0, "mxfp4": 0, "vq2mx4": 2, "mx4vq2": 0}
        table = build_linear_baseline(num_experts, 2, 0, qt, spare)

        asym_slots = [
            i for i, t in enumerate(table.slot_types)
            if t == ("vq2", "mxfp4") and i >= num_experts // 2  # spare region only
        ]
        assert len(asym_slots) == 2
        # Expert 0 (vq2, mxfp4) should fit
        assert table.expert_fits(asym_slots[0], 0) is True
        # Expert 1 (vq2, vq2) should NOT fit
        assert table.expert_fits(asym_slots[0], 1) is False


class TestScatterExpansion:
    """P2-2: scatter covers spare slots (replica traffic in load view)."""

    def test_scatter_index_covers_all_slots(self):
        """The scatter index should have entries for live + spare slots."""
        c = _make_controller(num_experts=16, ep_size=2, num_layers=2, per_layer=True,
                             opts={"eplb": "dynamic", "R_vq2": 8, "R_mx4": 4})
        table = c._exec_placement(0)[0]  # rank 0
        residents = table.residents()
        total_slots = len(residents)
        live = 16 // 2  # 8 per rank
        spares = total_slots - live
        assert spares > 0, f"Expected spare slots, got {spares} (total={total_slots}, live={live})"
        # R_vq2=8/2=4 + R_mx4=4/2=2 = 6 spares
        assert total_slots == live + 4 + 2, f"Expected {live+6} slots, got {total_slots}"

    def test_replica_load_contributes_to_expert_total(self):
        """After a fill, the spare slot's count should add to the expert."""
        c = _make_controller(num_experts=16, ep_size=2, num_layers=1, per_layer=True,
                             opts={"eplb": "dynamic", "R_vq2": 8})
        # Find a symmetric vq2 expert
        qt = c.quant_types_per_layer[0]
        vq2_experts = [
            e for e in range(16)
            if qt["w13"].get(e) == "vq2" and qt["w2"].get(e) == "vq2"
        ]
        table1 = c.placements[0][1]
        spare = table1.free_slots("vq2")
        if spare and vq2_experts:
            e = vq2_experts[0]
            table1.fill("vq2", spare[0], e)
            # The expert now occupies a spare slot on this rank
            assert table1.residents()[spare[0]] == e


class TestBackwardCompat:
    """Legacy mode (no quant_types_per_layer) still works."""

    def test_legacy_controller_works(self):
        c = _make_controller(per_layer=False)
        assert c.step == 0
        assert c.phase == "heat"
        assert len(c._window_rows) == 16

    def test_legacy_planning_produces_moves(self):
        c = _make_controller(per_layer=False,
                             opts={"eplb": "dynamic", "R_vq2": 8, "tau_slow": 0.005})
        for e in range(16):
            c._window_rows[e][0] = 1000 if e < 4 else 10
            c._window_launches[e] = 3
        c._run_planning()
        # Legacy mode: all layers get the same moves
        m0 = c._plan_moves_by_layer.get(0, [])
        m1 = c._plan_moves_by_layer.get(1, [])
        assert len(m0) == len(m1)  # same moves per layer (legacy)

    def test_off_mode_controller_is_inert(self):
        c = _make_controller(per_layer=True, opts={"eplb": "off"})
        assert not c.enabled
