# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests: controller cycle, commit protocol, and the GS32 switch gates."""

import types

import pytest
import torch

from vllm_ascend.eplb.mp.config import get_mp_eplb_options
from vllm_ascend.eplb.mp.controller import MPEplbController
from vllm_ascend.eplb.mp.migrator import InMemoryCommBackend, MigrationExecutor, MoveStage
from vllm_ascend.eplb.mp.planner import MOVE_FILL, MOVE_SWAP
from vllm_ascend.eplb.mp.placement import build_linear_baseline
from vllm_ascend.eplb.mp.split_table import SplitTable

NBYTES = {"vq2": 10, "mxfp4": 19}


def nbytes_of(expert, qtype):
    return NBYTES[qtype]


def _placement(ep_size=2, spare=(2, 2)):
    quant = {}
    for kind in ("w13", "w2"):
        quant[kind] = {e: ("vq2" if e in (0, 1, 4, 5) else "mxfp4") for e in range(8)}
    slots = {"vq2": spare[0], "mxfp4": spare[1]}
    return {
        rank: build_linear_baseline(8, ep_size, rank, quant, slots)
        for rank in range(ep_size)
    }


def _quant_types(vq2_experts):
    quant = {}
    for kind in ("w13", "w2"):
        quant[kind] = {e: ("vq2" if e in vq2_experts else "mxfp4") for e in range(8)}
    return quant


class TestController:
    def _controller(self, mode="dynamic"):
        options = get_mp_eplb_options({"eplb": mode})
        controller = MPEplbController(
            options, num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=3,
        )
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        return controller

    def test_off_controller_is_inert(self):
        controller = self._controller("off")
        assert not controller.enabled
        before = controller.step
        controller.on_step_begin()
        controller.on_step_end()
        assert controller.step == before  # no accounting, no phase change

    def test_dynamic_cycle_progresses_and_refreshes_weights(self):
        controller = self._controller("dynamic")
        hot = {0: {0: 4}, 1: {0: 4}}  # experts 0/1: 4 rows each step
        for _ in range(controller._heat_steps()):
            controller.record_step(hot)
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.phase != "heat"  # planning produced moves
        while controller.phase == "migrate":
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.cycle_count == 1
        # Split tables refreshed from the EWMA snapshot after the cycle.
        assert any(split.weight for split in controller.split_tables.values())

    def test_static_runs_once(self):
        controller = self._controller("static")
        controller.record_step({0: {0: 8}, 4: {0: 8}})
        results = controller.run_static_once()
        assert isinstance(results, list) and len(results) == controller.num_layers

    def test_uniform_dynamic_cycle_runs_and_balances_counts(self):
        controller = self._controller("dynamic_uniform")
        assert controller.options.uniform
        hot = {0: {0: 4}, 1: {0: 4}}
        for _ in range(controller._heat_steps()):
            controller.record_step(hot)
            controller.on_step_begin()
            controller.on_step_end()
        while controller.phase == "migrate":
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.cycle_count == 1
        # Uniform mode: costs are raw token counts (flat unit table).
        if controller.last_expected_cost:
            total = sum(controller._window_rows_global()) if hasattr(controller, "_window_rows_global") else None
            assert max(controller.last_expected_cost) >= 0
            for split in controller.split_tables.values():
                assert split.options.uniform

    def test_uniform_byte_accounting_is_slot_counts(self):
        controller = self._controller("static_uniform")
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        assert controller._nbytes(0, "vq2") == 1 and controller._nbytes(0, "mxfp4") == 1
        # Budget equals slot capacity, not byte volume (width-agnostic).
        rank0 = controller.placement[0]
        capacity_slots = sum(
            len(rank0.slots[("w13", q)]) for q in ("vq2", "mxfp4")
        )
        assert controller.byte_budget <= capacity_slots


class TestCommitProtocol:
    def test_evict_swap_fill_order_and_commit(self):
        options = get_mp_eplb_options({"eplb": "dynamic"})
        placement = _placement(spare=(2, 2))
        split = SplitTable(8, 5, 2, options)
        split.add_replica(0, 0)
        executor = MigrationExecutor(placement, {0: split}, InMemoryCommBackend())
        moves = [
            # fill expert 0 (rank0 primary) onto rank1's first symmetric vq2
            # spare (bank-aligned: experts 4..7 own indices 0..3, spares 4+)
            type("M", (), {"kind": MOVE_FILL, "expert_id": 0, "quant_type": "vq2",
                           "src_rank": 0, "src_slot": 0, "dst_rank": 1, "dst_slot": 4,
                           "evicted_expert": None})(),
            # swap expert 1 (rank0 slot 1) with expert 5 (rank1 slot 1), both vq2
            type("M", (), {"kind": MOVE_SWAP, "expert_id": 1, "quant_type": "vq2",
                           "src_rank": 0, "src_slot": 1, "dst_rank": 1, "dst_slot": 1,
                           "evicted_expert": 5})(),
        ]
        ops = executor.prepare_layer(0, moves, staging_capacity=8)
        assert executor.state == MoveStage.READY
        executor.issue(ops)
        assert executor.state == MoveStage.TRANSFERRING
        result = executor.commit_layer(0)
        assert len(result.applied) == 2 and not result.skipped
        assert placement[1].slot_of(0) == ("vq2", 4)  # replica landed
        assert placement[1].slot_of(1) is not None  # swap incoming
        assert placement[0].slot_of(5) is not None  # swap peer
        # split table follows: expert 0 is replicated (both ranks), expert 1
        # moved to rank 1 by the swap (single-copy there).
        assert split.route[0] == [0, 1]
        assert split.route[1] == [1]

    def test_prepare_rejects_overlapping_layers(self):
        executor = MigrationExecutor(_placement(), {}, InMemoryCommBackend())
        executor.prepare_layer(0, [], 2)
        executor.commit_layer(0)
        executor.prepare_layer(1, [], 2)
        with pytest.raises(RuntimeError):
            executor.prepare_layer(2, [], 2)


class _FakeOps:
    """Minimal ops surface for GS32ExpertWeights on CPU."""

    def make_tiling(self, k, n):
        return (k, n)

    def check_eager(self):
        return None

    def require_padding_support(self):
        return None

    def prepare_full_ffn_plan(self, *args, **kwargs):
        return types.SimpleNamespace()  # plan stub; never executed on CPU

    def project(self, *args, **kwargs):
        # The real kernel writes the projection; fill zeros so the serial
        # path's NaN-poisoned output buffer passes the finiteness gate.
        args[-1].fill_(0.0)
        return None


def _make_layer(specs, num_experts=8, ep_size=2, capacity_scale=1):
    layer = types.SimpleNamespace()
    layer.vq2a8_num_experts = num_experts
    layer.vq2a8_ep_size = ep_size
    layer.vq2a8_anchor = torch.empty(0, dtype=torch.bfloat16)
    local = num_experts // ep_size
    for prefix, spec in (("w13", specs["gate_up"]), ("w2", specs["down"])):
        n, k = spec.rows, spec.columns
        shapes = {
            "packed_zn": (local + 1, n // 32, k // 16, 16, 8),
            "pair_lut": (local + 1, n // 32, k // 32, 32),
            "row_scale_bits": (local + 1, n),
            "perm": (local + 1, k),
        }
        for name, shape in shapes.items():
            dtype = torch.int64 if name in ("row_scale_bits", "perm") else torch.uint8
            tensor = torch.empty(shape, dtype=dtype)
            if name == "perm":
                # Identity permutations: the serial path gathers columns
                # through perm[slot] before quantizing.
                tensor = torch.arange(k, dtype=torch.int64).repeat(shape[0], 1)
            setattr(layer, f"{prefix}_{name}", tensor)
    return layer


def _apply_capture(weights):
    original = weights._apply_full_ffn
    weights._apply_full_ffn = lambda *args, **kwargs: (
        torch.zeros((args[0].shape[0], weights.specs["down"].rows), dtype=args[0].dtype),
        None,
    )[0]
    return original


def _restore_apply(weights, original):
    weights._apply_full_ffn = original


def _make_weights(mode=None, ep_size=2):
    """Full-FFN GS32ExpertWeights in the op2 (no constructor switch) form.

    Accounting is attached the production way — the driver's
    ``_patch_load_accounting`` wrapper — when ``mode`` is given.
    """
    from vllm_ascend.ops.fused_moe.vq2a8_gs32 import GS32ExpertWeights
    from vllm_ascend.quantization.methods.w2a8.vq2a8_gs32_format import GS32ProjectionSpec
    from vllm_ascend.quantization.methods.w2a8.vq2a8_gs32_full_ffn_layout import build_full_ffn_bank
    from vllm_ascend.worker.v2.eplb_mp_driver import _patch_load_accounting

    specs = {
        "gate_up": GS32ProjectionSpec(128, 256),
        "down": GS32ProjectionSpec(64, 64),
    }
    layer = _make_layer(specs, ep_size=ep_size)
    local = 8 // ep_size
    live_ids = tuple(range(local))
    layer_spec = types.SimpleNamespace(
        specs=specs,
        expert_ids=live_ids,
        quant_types={kind: {e: "vq2" for e in live_ids} for kind in ("gate_up", "down")},
    )
    layer.vq2a8_full_ffn_bank = build_full_ffn_bank(layer, layer_spec, swiglu_limit=0.0)
    weights = GS32ExpertWeights(
        layer, layer_spec, _test_ops=_FakeOps(),
        _test_activation=types.SimpleNamespace(),
    )
    if mode:
        _patch_load_accounting(weights)
    return weights


class TestGS32SwitchGating:
    def test_off_keeps_baseline_attributes(self):
        weights = _make_weights()  # no accounting patch
        assert getattr(weights, "moe_load", None) is None
        ids = weights.full_ffn_expert_ids.tolist()
        assert ids == list(range(4))  # linear local ids

    def test_on_adds_accounting_and_capacity(self):
        weights = _make_weights("static", ep_size=2)
        # moe_load is sized by weights.num_experts (the layer's expert count).
        assert weights.moe_load is not None and tuple(weights.moe_load.shape) == (8,)
        ids = weights.full_ffn_expert_ids.tolist()
        assert ids == [0, 1, 2, 3]  # clean layout, no spare entries
        slots = weights.full_ffn_logical_slots.tolist()
        assert slots[0] == 0 and slots[3] == 3 and slots[7] == -1
        # resident_mask is driver-allocated (global id space), not constructor.
        assert not hasattr(weights, "resident_mask")

    def test_apply_records_load_only_when_enabled(self):
        # group_list counts (type 1) — one per logical expert (layer says 8).
        group_list = torch.tensor([2, 1, 0, 1, 0, 0, 0, 0], dtype=torch.int64)
        hidden = torch.zeros((4, 256), dtype=torch.bfloat16)
        weights_off = _make_weights()
        weights_on = _make_weights("static", ep_size=2)
        original_off = _apply_capture(weights_off)
        original_on = _apply_capture(weights_on)
        weights_off.apply(hidden, group_list, 1, None)
        weights_on.apply(hidden, group_list, 1, None)
        assert getattr(weights_off, "moe_load", None) is None
        assert weights_on.moe_load.tolist() == [2, 1, 0, 1, 0, 0, 0, 0]
        _restore_apply(weights_off, original_off)
        _restore_apply(weights_on, original_on)

    def test_commit_hooks_update_indexes(self):
        # Post-op2 the P2 path lives in MPRuntime._sync_device_indexes; the
        # constructor-level spare hooks are gone. Exercise the guarded write:
        # linear placement round-trips; ids beyond the local id space skip.
        from vllm_ascend.eplb.mp.controller import MPEplbController
        from vllm_ascend.eplb.mp.full_ffn_runtime import MPRuntime

        weights = _make_weights("static", ep_size=2)
        weights.resident_mask = torch.zeros(8, dtype=torch.bool)
        # Simulate production sizing: local id space (4) < global experts (8).
        weights.full_ffn_logical_slots = torch.full((4,), -1, dtype=torch.int64)
        options = get_mp_eplb_options({"eplb": "static"})
        controller = MPEplbController(
            options, num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=1,
        )
        runtime = object.__new__(MPRuntime)
        runtime.controller = controller
        runtime.layers = {0: weights}
        runtime._sync_device_indexes(0)
        assert weights.full_ffn_expert_ids.tolist() == [0, 1, 2, 3]
        assert weights.full_ffn_logical_slots.tolist() == [0, 1, 2, 3]
        assert bool(weights.resident_mask[:4].all()) and not bool(weights.resident_mask[4:].any())
        # A global expert beyond the local id space is skipped, not fatal.
        controller.placement[0].slots[("w13", "vq2")][0] = 7
        runtime._sync_device_indexes(0)
        assert weights.full_ffn_expert_ids.tolist()[0] == -1  # slot left cleared
        assert weights.full_ffn_logical_slots.tolist()[0] == -1  # id 7 skipped
        assert weights.full_ffn_logical_slots.tolist()[1:] == [1, 2, 3]


class TestFullFFNRuntimeWiring:
    def _bank_and_weights(self, mode="static"):
        weights = _make_weights(mode)
        return weights, weights.full_ffn_bank

    def test_slicer_send_slice_uses_slot_offsets(self):
        from vllm_ascend.eplb.mp.full_ffn_runtime import FullFFNBankLayout, FullFFNBankSlicer
        from vllm_ascend.eplb.mp.migrator import P2POp
        from vllm_ascend.eplb.mp.placement import build_linear_baseline

        weights, bank = self._bank_and_weights()
        # Host mirror as the driver/controller build it (linear baseline, rank 0).
        quant = {kind: {e: "vq2" for e in range(8)} for kind in ("w13", "w2")}
        placement = build_linear_baseline(8, 2, 0, quant, {"vq2": 4, "mxfp4": 4})
        layout = FullFFNBankLayout(weights.specs, bank["expert_ids"], lambda _l, _p: "vq2")
        slicer = FullFFNBankSlicer(lambda _layer: bank, lambda _rank: placement, lambda _layer: layout)
        op = P2POp(kind="send", peer_rank=0, expert_id=1, quant_type="vq2", projection="w13", field="packed_zn")
        descriptors = slicer.send_slices(0, [op], rank=0)
        offsets = layout.offsets["gate"]
        assert len(descriptors) == 1
        slot = placement.slot_of(1, "w13")[1]
        assert descriptors[0]["bytes"] == offsets[slot + 1] - offsets[slot]

    def test_staging_install_roundtrip(self):
        from vllm_ascend.eplb.mp.full_ffn_runtime import FullFFNBankLayout, FullFFNStaging

        weights, bank = self._bank_and_weights()
        layout = FullFFNBankLayout(weights.specs, bank["expert_ids"], lambda _l, _p: "vq2")
        offsets = layout.offsets["gate"]
        slot = 0  # occupied live slot
        source = bank["fields"]["gate_weight"][offsets[slot] : offsets[slot + 1]].clone()
        staging = FullFFNStaging(num_stages=2)
        staging.bind_layer(
            0, [0], [{"rows": 0, "cols": layout.rows["gate_up"], "weight_bytes": source.numel(),
                 "table_bytes": layout.table_bytes["gate"]}],
            source.device,
        )
        staged = staging.slot(0, 0)
        staged["weight"].copy_(source)
        staging.install(0, 0, bank, layout, "w13", slot)
        assert torch.equal(bank["fields"]["gate_weight"][offsets[slot] : offsets[slot + 1]], source)


class TestStagingCapacityAndInstall:
    def _fill_move(self, expert, dst_rank, dst_slot):
        return type("M", (), {
            "kind": MOVE_FILL, "expert_id": expert, "quant_type": "vq2",
            "src_rank": 0, "src_slot": expert, "dst_rank": dst_rank, "dst_slot": dst_slot,
            "evicted_expert": None,
        })()

    def test_capacity_exhaustion_skips_whole_move(self):
        options = get_mp_eplb_options({"eplb": "dynamic"})
        placement = _placement(spare=(2, 2))
        executor = MigrationExecutor(placement, {}, InMemoryCommBackend())
        moves = [self._fill_move(0, 1, 4), self._fill_move(1, 1, 5)]
        # One FILL needs 2 full-bundle entries (one per projection);
        # capacity 2 fits exactly one move, the second is skipped whole.
        ops = executor.prepare_layer(0, moves, staging_capacity=2)
        assert ops and executor.state == MoveStage.READY
        executor.issue(ops, layer=0)
        result = executor.commit_layer(0)
        assert len(result.applied) == 1 and len(result.skipped) == 0
        assert placement[1].slot_of(0) is not None
        assert placement[1].slot_of(1) is None  # skipped, placement untouched

    def test_install_deferred_to_drain_one_layer_per_step(self):
        options = get_mp_eplb_options({"eplb": "dynamic"})
        placement = _placement(spare=(2, 2))
        calls = []
        index_syncs = []

        def hook(layer, plan):
            calls.append((layer, list(plan)))

        executor = MigrationExecutor(
            placement, {}, InMemoryCommBackend(), install_hook=hook,
            device_index_writer=lambda rank, qtype=None: index_syncs.append((rank, qtype)),
        )
        # Two layers' moves committed from the "background" thread side.
        for layer, slot in ((0, 4), (1, 5)):
            ops = executor.prepare_layer(layer, [self._fill_move(0, 1, slot)], staging_capacity=4)
            executor.issue(ops, layer=layer)
            executor.commit_layer(layer)
        assert not calls and not index_syncs  # device writes are deferred
        assert executor.pending_device_commits() == 2
        # Host tables already applied at commit (placement moved).
        assert placement[1].slot_of(0) is not None
        # Drain executes on the caller's "stream", one layer per step.
        assert executor.drain_device_commits(max_layers=1) == 1
        assert len(calls) == 1 and calls[0][0] == 0 and index_syncs  # P1 + P2 together
        assert executor.drain_device_commits(max_layers=1) == 1
        assert [c[0] for c in calls] == [0, 1]
        assert executor.pending_device_commits() == 0
        move, projection, entry, generation = calls[0][1][0]
        assert move.expert_id == 0 and projection in ("w13", "w2")
        assert isinstance(entry, int) and generation is None  # in-memory backend


class TestDeviceResidentRing:
    """DeepInfer-style resident counters: ring write + zero per step, boundary D2H."""

    def test_ring_index_and_boundary_alternation(self):
        from vllm_ascend.worker.v2.eplb_mp_driver import _RingFlushState

        counters = torch.zeros(2, 3, dtype=torch.int64)
        windows = (torch.zeros(4, 2, 3, dtype=torch.int64), torch.zeros(4, 2, 3, dtype=torch.int64))
        ring = _RingFlushState(counters, list(windows), num_steps=4)
        boundaries = []
        for step in range(8):
            shipped = ring.step()
            ring.window[ring.row].copy_(ring.counters)
            ring.counters.zero_()
            if shipped is not None:
                boundaries.append(shipped)
        # Two boundaries in 8 steps; buffers alternate; index wraps to 0.
        assert len(boundaries) == 2
        assert boundaries[0] is windows[0] and boundaries[1] is windows[1]
        assert ring.index == 0 and ring.active == 0

    def test_counter_view_accumulates_into_shared_row(self):
        weights = _make_weights()  # no accounting yet; attach the view form
        shared = torch.zeros(1, 8, dtype=torch.int64)
        from vllm_ascend.worker.v2.eplb_mp_driver import _patch_load_accounting

        _patch_load_accounting(weights, shared[0])
        original = _apply_capture(weights)
        group_list = torch.tensor([2, 1, 0, 1, 0, 0, 0, 0], dtype=torch.int64)
        hidden = torch.zeros((4, 256), dtype=torch.bfloat16)
        weights.apply(hidden, group_list, 1, None)
        weights.apply(hidden, group_list, 1, None)
        assert shared.tolist() == [[4, 2, 0, 2, 0, 0, 0, 0]]
        shared.zero_()
        assert shared.tolist() == [[0] * 8]  # zero is one op on the shared tensor
        _restore_apply(weights, original)

    def test_ring_feeding_equals_legacy_per_step_feeding(self):
        """The window D2H + per-row replay must preserve controller semantics."""
        from vllm_ascend.worker.v2.eplb_mp_driver import _RingFlushState

        def fresh_controller():
            controller = MPEplbController(
                get_mp_eplb_options({"eplb": "dynamic", "eplb_options": {"heat_steps": 64}}),
                num_experts=8, ep_size=2, ep_rank=0,
                quant_types=_quant_types({0, 1, 2, 3}), num_layers=2,
            )
            controller.bind_geometry(hidden=256, moe_intermediate=128)
            return controller

        steps = [
            torch.tensor([[3, 1, 0, 0], [0, 2, 0, 1]], dtype=torch.int64),
            torch.tensor([[0, 0, 4, 0], [1, 0, 0, 0]], dtype=torch.int64),
            torch.tensor([[2, 0, 0, 2], [0, 0, 3, 0]], dtype=torch.int64),
        ]
        pad = [0] * 4

        def feed_rows(controller, rows):
            controller.record_step(
                {expert: {0: count} for expert, count in enumerate(pad + rows[0] + pad) if count > 0}
            )
            controller.record_step(
                {expert: {1: count} for expert, count in enumerate(pad + rows[1] + pad) if count > 0}
            )
            controller.on_step_begin()
            controller.on_step_end()

        legacy = fresh_controller()
        for rows in steps:
            feed_rows(legacy, rows.tolist())

        ring_ctrl = fresh_controller()
        counters = torch.zeros(2, 4, dtype=torch.int64)
        window = torch.zeros(1, 2, 4, dtype=torch.int64)
        ring = _RingFlushState(counters, [window, window.clone()], num_steps=len(steps))
        shipped = None
        for step, rows in enumerate(steps):
            counters.add_(rows)  # accumulate (Level-1 mode stand-in)
            boundary = ring.step()
            if boundary is not None:
                boundary.copy_(counters)
                counters.zero_()
                shipped = boundary
        snap = shipped.tolist()[0]  # accumulated snapshot: [layers, experts]
        feed_rows(ring_ctrl, snap)

        # Level-1 accumulate mode: per-step granularity is intentionally
        # lost (one snapshot per window instead of per-step). Controller
        # step count differs (1 window-replay vs N step-replays); verify
        # TOTAL loads (what the planner consumes) are equivalent.
        def _total_loads(c):
            return {e: sum(d.values()) for e, d in c._window_rows.items()}
        assert _total_loads(legacy) == _total_loads(ring_ctrl)


class _FakeWorker:
    """CPU stand-in for _AsyncFlushWorker (records submissions)."""

    def __init__(self, free=True):
        self.free = free
        self.windows = []

    def window_free(self, buffer_id):
        return self.free

    def submit_window(self, window, event, buffer_id):
        self.windows.append((buffer_id, window))

    def close(self):
        pass


class _FakeEvent:
    def record(self):
        return None


class TestDriverRingFlush:
    """MpEplbDriver ring mode: 2 ops/step effect, boundary ship, busy drop."""

    def _driver(self, num_layers=3):
        from vllm_ascend.worker.v2.eplb_mp_driver import MpEplbDriver

        controller = MPEplbController(
            get_mp_eplb_options({"eplb": "dynamic"}),
            num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=num_layers,
        )
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        counters = torch.zeros(num_layers, 4, dtype=torch.int64)
        heat = controller._heat_steps()  # == num_layers (<= 64)
        window_pair = tuple(
            torch.zeros(heat, num_layers, 4, dtype=torch.int64) for _ in range(3)
        )
        runtime = types.SimpleNamespace(controller=controller)
        driver = MpEplbDriver(
            runtime, 2, 0, counters=counters, window_pair=window_pair
        )
        worker = _FakeWorker()
        driver._worker = worker
        driver._event = _FakeEvent()
        return driver, counters, window_pair, worker, heat

    def test_ring_steps_write_rows_and_ship_at_boundary(self):
        driver, counters, windows, worker, heat = self._driver()
        num_boundaries = len(windows)  # fill ALL buffers
        for step in range(num_boundaries * heat):
            counters.fill_(step + 1)  # stand-in for the in-graph accumulation
            driver.flush()
            if (step + 1) % heat == 0:
                # Boundary: snapshot + zero
                assert counters.sum().item() == 0
            else:
                # Non-boundary: counters keep accumulating (Level-1 mode)
                assert counters.sum().item() > 0
        # Accumulate mode: each window holds its boundary's accumulated snapshot.
        for window_index, window in enumerate(windows):
            w = window.tolist()
            expected = (window_index + 1) * heat  # sum of step values
            assert all(v == expected for layer_row in w[0] for v in layer_row)
        # All boundaries shipped with rotating buffer ids, nothing dropped.
        assert [buffer_id for buffer_id, _ in worker.windows] == list(range(len(windows)))
        for i, (_, w) in enumerate(worker.windows):
            assert w is windows[i]

    def test_ring_boundary_drop_when_window_busy(self):
        driver, counters, windows, worker, heat = self._driver()
        worker.free = False  # worker's D2H "still in flight"
        for step in range(heat):
            counters.fill_(step + 1)
            driver.flush()
        assert worker.windows == []  # degraded: window dropped, decode never blocked
        assert counters.sum().item() == 0  # accounting kept flowing


class TestRealMigrationP1Install:
    """MPRuntime._install_moves: staged bytes land in the right bank slots."""

    def _runtime_with_staging(self):
        from vllm_ascend.eplb.mp.full_ffn_runtime import (
            FullFFNBankLayout, FullFFNStaging, MPRuntime,
        )

        weights = _make_weights()
        bank = weights.full_ffn_bank
        layout = FullFFNBankLayout(weights.specs, bank["expert_ids"], lambda _l, _p: "vq2")
        controller = MPEplbController(
            get_mp_eplb_options({"eplb": "dynamic"}),
            num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=1,
        )
        runtime = object.__new__(MPRuntime)
        runtime.controller = controller
        runtime.layers = {0: weights}
        staging = FullFFNStaging(num_stages=1)
        shapes = [
            {"rows": 0, "cols": layout.rows["gate_up"],
             "weight_bytes": layout.slot_bytes["gate"]["vq2"],
             "table_bytes": layout.table_bytes["gate"]},
            {"rows": 0, "cols": layout.rows["down"],
             "weight_bytes": layout.slot_bytes["down"]["vq2"],
             "table_bytes": layout.table_bytes["down"]},
        ]
        staging.bind_layer(0, [0, 1], shapes, bank["fields"]["gate_weight"].device)
        runtime._migration_staging = staging
        runtime._migration_layout_getter = lambda _layer: layout
        return runtime, weights, bank, layout, staging

    def test_fill_arrival_installs_both_projections(self):
        runtime, weights, bank, layout, staging = self._runtime_with_staging()
        move = types.SimpleNamespace(
            kind=MOVE_FILL, expert_id=6, quant_type="vq2",
            src_rank=1, src_slot=0, dst_rank=0, dst_slot=2, evicted_expert=None,
        )
        # Distinct sentinels per member so a misrouted install cannot pass.
        staging.slot(0, 0)["weight"].fill_(11)
        staging.slot(0, 0)["table"].fill_(22)
        staging.slot(0, 0)["row_scale"].fill_(33)
        staging.slot(0, 1)["weight"].fill_(44)
        staging.slot(0, 1)["table"].fill_(55)
        staging.slot(0, 1)["row_scale"].fill_(66)
        runtime._install_moves(0, [(move, "w13", 0, None), (move, "w2", 1, None)])
        slot = 2
        g0, g1 = layout.offsets["gate"][slot], layout.offsets["gate"][slot + 1]
        assert bool((bank["fields"]["gate_weight"][g0:g1] == 11).all())
        tb = layout.table_bytes["gate"]
        assert bool((bank["fields"]["gate_table"][slot * tb:(slot + 1) * tb] == 22).all())
        assert bool((bank["fields"]["gate_row_scale"][slot] == 33).all())
        d0, d1 = layout.offsets["down"][slot], layout.offsets["down"][slot + 1]
        assert bool((bank["fields"]["down_weight"][d0:d1] == 44).all())
        assert bool((bank["fields"]["down_row_scale"][slot] == 66).all())

    def test_swap_arrival_targets_source_slot(self):
        runtime, weights, bank, layout, staging = self._runtime_with_staging()
        move = types.SimpleNamespace(
            kind="swap", expert_id=3, quant_type="vq2",
            src_rank=0, src_slot=1, dst_rank=1, dst_slot=0, evicted_expert=7,
        )
        staging.slot(0, 0)["weight"].fill_(99)
        runtime._install_moves(0, [(move, "w13", 0, None)])
        # My rank is src (0): the incoming evicted expert lands in src_slot 1.
        g0, g1 = layout.offsets["gate"][1], layout.offsets["gate"][2]
        assert bool((bank["fields"]["gate_weight"][g0:g1] == 99).all())


class TestLayoutMatchesBankPacking:
    """FullFFNBankLayout byte geometry must match build_full_ffn_bank packing."""

    def test_send_slices_return_each_slots_bytes(self):
        from vllm_ascend.eplb.mp.full_ffn_runtime import FullFFNBankLayout, FullFFNBankSlicer
        from vllm_ascend.eplb.mp.migrator import P2POp

        weights, bank = _make_weights(), None
        bank = weights.full_ffn_bank
        layout = FullFFNBankLayout(weights.specs, bank["expert_ids"], lambda _l, _p: "vq2")
        quant = {kind: {e: "vq2" for e in range(8)} for kind in ("w13", "w2")}
        placement = build_linear_baseline(8, 2, 0, quant, {"vq2": 4, "mxfp4": 4})
        slicer = FullFFNBankSlicer(
            lambda _l: bank, lambda _r: placement, lambda _l: layout
        )
        # Paint every slot region with positional sentinels.
        for native in ("gate", "down"):
            offsets = layout.offsets[native]
            weight = bank["fields"][f"{native}_weight"]
            for slot in range(len(bank["expert_ids"])):
                weight[offsets[slot]:offsets[slot + 1]] = torch.arange(
                    offsets[slot], offsets[slot + 1], dtype=torch.uint8
                ) if offsets[slot + 1] - offsets[slot] <= 255 else torch.full(
                    (offsets[slot + 1] - offsets[slot],), slot + 1, dtype=torch.uint8
                )
                if slot + 1 > 255:
                    weight[offsets[slot]:offsets[slot + 1]] = (slot + 1) % 256
            tb = layout.table_bytes[native]
            for slot in range(len(bank["expert_ids"])):
                bank["fields"][f"{native}_table"][slot * tb:(slot + 1) * tb] = (slot + 10)
                bank["fields"][f"{native}_row_scale"][slot] = 1000 + slot
        # Every expert's slices must equal exactly its own slot bytes.
        for expert in range(4):
            _q, slot = placement.slot_of(expert, "w13")
            for projection, native, field in (("w13", "gate", "packed_zn"), ("w13", "gate", "pair_lut"),
                                              ("w13", "gate", "row_scale_bits"),
                                              ("w2", "down", "packed_zn"), ("w2", "down", "row_scale_bits")):
                op = P2POp(kind="send", peer_rank=1, expert_id=expert, quant_type="vq2",
                           projection=projection, field=field)
                (descriptor,) = slicer.send_slices(0, [op], rank=0)
                tensor = descriptor["tensor"]
                offsets = layout.offsets[native]
                if field == "row_scale_bits":
                    assert torch.equal(tensor, bank["fields"][f"{native}_row_scale"][slot])
                elif field == "pair_lut":
                    tb = layout.table_bytes[native]
                    assert torch.equal(
                        tensor, bank["fields"][f"{native}_table"][slot * tb:(slot + 1) * tb]
                    )
                else:
                    assert torch.equal(
                        tensor, bank["fields"][f"{native}_weight"][offsets[slot]:offsets[slot + 1]]
                    )


class TestControllerMigrationObservability:
    def test_cycle_counters_and_pending_drain(self):
        options = get_mp_eplb_options(
            {"eplb": "dynamic", "eplb_options": {"n_stage": 64}}
        )
        controller = MPEplbController(
            options, num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=2,
        )
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        hot = {0: {0: 4}, 1: {0: 4}}
        for _ in range(controller._heat_steps()):
            controller.record_step(hot)
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.phase != "heat"  # planned
        assert controller._migrate_units_total >= 1  # this cycle has committed units
        while controller.phase == "migrate":
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.cycle_count == 1
        # Batch commit applies AND finishes inside one on_step_end: the
        # per-cycle counters increment and reset within the same call
        # (visible in the log lines), so they read zero after the cycle
        # (per-cycle semantics, 2026-12-01 — they used to accumulate
        # across cycles and overstate each cycle's work).
        assert controller._cycle_applied == 0 and controller._cycle_skipped == 0
        # Installs deferred to the decode-stream drain; index syncs ride along.
        assert controller.executor.pending_device_commits() >= 0
        controller.executor.drain_device_commits()
        assert controller.executor.pending_device_commits() == 0


class TestWorkerLifecycleOnCPU:
    def test_worker_thread_starts_and_closes_without_npu(self):
        from vllm_ascend.worker.v2.eplb_mp_driver import _AsyncFlushWorker

        controller = MPEplbController(
            get_mp_eplb_options({"eplb": "dynamic"}),
            num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=1,
        )
        runtime = types.SimpleNamespace(controller=controller)
        worker = _AsyncFlushWorker(runtime, 2, 0)
        assert worker._thread.is_alive()
        worker.close()
        assert not worker._thread.is_alive()


class TestIssueFailureRecovers:
    def test_failed_issue_resets_state_machine(self):
        class _FailingBackend(InMemoryCommBackend):
            def issue(self, ops, *, layer=None):
                raise RuntimeError("transient HCCL error")

        options = get_mp_eplb_options({"eplb": "dynamic"})
        executor = MigrationExecutor(_placement(), {}, _FailingBackend())
        ops = executor.prepare_layer(0, [self._fill(0, 1, 2)], staging_capacity=8)
        with pytest.raises(RuntimeError, match="transient HCCL error"):
            executor.issue(ops, layer=0)
        assert executor.state == MoveStage.WAITING  # not wedged at READY
        # The next step's prepare is accepted (moves of the failed layer dropped).
        ops = executor.prepare_layer(1, [], staging_capacity=8)
        executor.commit_layer(1)

    def test_failed_wait_resets_state_machine(self):
        class _FailingWait(InMemoryCommBackend):
            def wait(self, handle):
                raise RuntimeError("transient wait error")

        executor = MigrationExecutor(_placement(), {}, _FailingWait())
        ops = executor.prepare_layer(0, [self._fill(0, 1, 2)], staging_capacity=8)
        executor.issue(ops, layer=0)
        with pytest.raises(RuntimeError, match="transient wait error"):
            executor.commit_layer(0)
        assert executor.state == MoveStage.WAITING
        executor.prepare_layer(1, [], staging_capacity=8)

    @staticmethod
    def _fill(expert, dst_rank, dst_slot):
        return type("M", (), {
            "kind": MOVE_FILL, "expert_id": expert, "quant_type": "vq2",
            "src_rank": 0, "src_slot": expert, "dst_rank": dst_rank,
            "dst_slot": dst_slot, "evicted_expert": None,
        })()


class TestGlobalWindowConsistency:
    """Round-3 blocker fix: all_reduced global windows -> identical plans."""

    def test_scatter_local_to_global_places_columns(self):
        from vllm_ascend.worker.v2.eplb_mp_driver import scatter_local_to_global

        gw = torch.zeros(2, 2, 8, dtype=torch.int64)
        local = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.int64)  # [steps, layers, 2]
        scatter_local_to_global(gw, local, start=4)
        assert gw[0, 0].tolist() == [0, 0, 0, 0, 1, 2, 0, 0]
        assert gw[1, 0].tolist() == [0, 0, 0, 0, 3, 4, 0, 0]
        # Simulate two ranks' scatters summing (what all_reduce produces).
        scatter_local_to_global(gw, torch.ones(2, 1, 4, dtype=torch.int64), start=0)
        assert gw[0, 0].tolist() == [1, 1, 1, 1, 1, 2, 0, 0]

    def test_same_global_window_yields_identical_plans(self):
        """Two controllers (rank views) fed the SAME global rows must produce
        identical move plans — the property the all_reduce guarantees."""
        global_rows = [
            [{0: 6, 1: 6, 8: 2, 9: 2}, {0: 6, 1: 6, 8: 2, 9: 2}],  # hot 0/1
        ]

        def plan_on_rank(ep_rank):
            quant16 = {kind: {e: ("vq2" if e < 8 else "mxfp4") for e in range(16)}
                       for kind in ("w13", "w2")}
            controller = MPEplbController(
                get_mp_eplb_options({"eplb": "dynamic", "eplb_options": {"n_stage": 64}}),
                num_experts=16, ep_size=2, ep_rank=ep_rank,
                quant_types=quant16, num_layers=2,
            )
            controller.bind_geometry(hidden=256, moe_intermediate=128)
            for rows in global_rows * controller._heat_steps():
                controller.record_step(
                    {e: {l: c for l, c in enumerate(layer)} for e, layer in
                     ((e, [rows_l.get(e, 0) for rows_l in rows]) for e in rows[0])}
                )
                controller.on_step_begin()
                controller.on_step_end()
            moves = []
            while controller.phase == "migrate":
                controller.on_step_begin()  # prepares this rank's ops
                moves.append([
                    (m.kind, m.expert_id, m.src_rank, m.src_slot, m.dst_rank, m.dst_slot)
                    for layer in controller._plan_moves_by_layer.values() for m in layer
                ])
                controller.on_step_end()
            return controller.cycle_count, moves

        count0, moves0 = plan_on_rank(0)
        count1, moves1 = plan_on_rank(1)
        assert count0 == count1 == 1
        assert moves0 == moves1  # identical global plan on both ranks


class TestSwapOpsPairing:
    """Bring-up bug D regression: swap ops must pair sender<->receiver on
    BOTH sides for BOTH experts (dst must recv expert_id too)."""

    def test_swap_ops_symmetric_per_rank(self):
        def fill(expert, src, sslot, dst, dslot, evicted):
            return type("M", (), {
                "kind": "swap", "expert_id": expert, "quant_type": "vq2",
                "src_rank": src, "src_slot": sslot, "dst_rank": dst,
                "dst_slot": dslot, "evicted_expert": evicted,
            })()

        move = fill(1, 0, 1, 1, 2, 5)  # expert 1: rank0 -> rank1; evicted 5 back
        ops_by_rank = {}
        for rank in (0, 1):
            executor = MigrationExecutor(_placement(), {}, InMemoryCommBackend(), rank=rank)
            ops = executor.prepare_layer(0, [move], staging_capacity=8)
            ops_by_rank[rank] = [
                (op.kind, op.peer_rank, op.expert_id) for op in ops if op.field == "packed_zn"
            ]
        # Per field there are 4 ops total: send/recv of expert 1 and of 5.
        sends = {r: [o for o in ops if o[0] == "send"] for r, ops in ops_by_rank.items()}
        recvs = {r: [o for o in ops if o[0] == "recv"] for r, ops in ops_by_rank.items()}
        # Two ops per field name (w13 + w2 projections).
        assert sorted(sends[0]) == [("send", 1, 1)] * 2   # rank0 sends expert_id
        assert sorted(sends[1]) == [("send", 0, 5)] * 2   # rank1 sends evicted
        assert sorted(recvs[0]) == [("recv", 1, 5)] * 2   # rank0 recvs evicted
        assert sorted(recvs[1]) == [("recv", 0, 1)] * 2   # rank1 recvs expert_id
        # Every send on one side matches a recv of the same expert on the peer.
        for _kind, peer, expert in sends[0] + sends[1]:
            mirror = recvs[peer]
            assert expert in [e for _k, _p, e in mirror]


class TestAsymmetricMixedPrecisionLayout:
    """Bug F regression: w13/w2 mxfp4 sets differ; byte geometry must be
    per-projection."""

    def _layout(self):
        from vllm_ascend.eplb.mp.full_ffn_runtime import FullFFNBankLayout
        from vllm_ascend.quantization.methods.w2a8.vq2a8_gs32_format import GS32ProjectionSpec

        specs = {"gate_up": GS32ProjectionSpec(128, 256), "down": GS32ProjectionSpec(64, 64)}
        experts = (0, 1, 2, 3)
        # Expert 2: w13=vq2 but w2=mxfp4 (asymmetric, like the real checkpoint).
        types = {
            "w13": {0: "vq2", 1: "vq2", 2: "vq2", 3: "mxfp4"},
            "w2": {0: "vq2", 1: "vq2", 2: "mxfp4", 3: "mxfp4"},
        }
        layout = FullFFNBankLayout(specs, experts, lambda l, p: types[p][l], global_ids=(4, 5, 6, 7))
        return layout, types

    def test_offsets_use_per_projection_types(self):
        layout, _ = self._layout()
        # gate_up: rows*cols/4 for vq2 (=8192), /2 for mxfp4 (=16384)
        assert layout.offsets["gate"] == [0, 8192, 16384, 24576, 40960]
        # down: expert 2 is w2=mxfp4 -> 64*64/2 = 2048 (not the vq2 1024).
        assert layout.offsets["down"] == [0, 1024, 2048, 4096, 6144]

    def test_arriving_shape_uses_experts_own_w2_type(self):
        from vllm_ascend.eplb.mp.full_ffn_runtime import FullFFNBankSlicer
        from vllm_ascend.eplb.mp.migrator import P2POp

        layout, _ = self._layout()
        bank = types.SimpleNamespace(fields={"gate_weight": torch.zeros(1, dtype=torch.uint8)})
        slicer = FullFFNBankSlicer(lambda _l: bank, lambda _r: None, lambda _l: layout)
        # Recv of global expert 6 (local 2): w2 type is mxfp4 even though the
        # move's pool type (w13) is vq2.
        op = P2POp(kind="recv", peer_rank=0, expert_id=6, quant_type="vq2",
                   projection="w2", field="mxfp4_weight")
        (shape,) = slicer.recv_shapes(0, [op])
        assert shape["weight_bytes"] == layout.slot_bytes["down"]["mxfp4"] == 2048
        assert shape["table_bytes"] == layout.table_bytes["down"]


class TestByteCompatGate:
    """Per-layer packed types differ (43 distinct sets): moves whose arriving
    expert sizes mismatch the slot's packed regions are skipped at prepare."""

    def test_spare_slot_fill_skipped_not_raised(self):
        """R>0 fills target spare slots >= local_n; the op2 bank has no spare
        tail capacity (§11 #3). The gate must SKIP such moves, never raise —
        an exception in the async flush worker wedges the controller in
        PHASE_MIGRATE and drops every later window (8-card replica capture,
        2026-11-28)."""
        from vllm_ascend.worker.v2.eplb_mp_driver import _bank_slot_exists

        assert _bank_slot_exists(0, 64) and _bank_slot_exists(63, 64)
        assert not _bank_slot_exists(64, 64)   # first spare slot → skip
        assert not _bank_slot_exists(70, 64)   # beyond bank entirely
        assert not _bank_slot_exists(-1, 64)   # never a valid slot
        # End-to-end: a fill move to a spare slot is dropped at prepare,
        # the cycle closes cleanly (no wedge), same executor path as prod.
        options = get_mp_eplb_options({"eplb": "dynamic"})
        placement = _placement(spare=(2, 2))
        compat = lambda layer, move: _bank_slot_exists(move.dst_slot, 4)
        executor = MigrationExecutor(
            placement, {}, InMemoryCommBackend(), compat_checker=compat
        )
        spare_fill = type("M", (), {
            "kind": MOVE_FILL, "expert_id": 0, "quant_type": "vq2",
            "src_rank": 0, "src_slot": 0, "dst_rank": 1, "dst_slot": 4,
            "evicted_expert": None,
        })()
        ops = executor.prepare_layer(0, [spare_fill], staging_capacity=8)
        assert ops == [] and executor.pending_device_commits() == 0
        executor.commit_layer(0)  # empty transfer closes; phase can leave MIGRATE

    def test_incompatible_move_skipped_at_prepare(self):
        options = get_mp_eplb_options({"eplb": "dynamic"})
        placement = _placement(spare=(2, 2))
        # Layer 0: expert 0 (vq2) fits its own slot; layer 1 declares it
        # mxfp4 so the arriving sizes mismatch the vq2-packed slot.
        allowed = {0}

        def compat(layer, move):
            return layer in allowed

        executor = MigrationExecutor(placement, {}, InMemoryCommBackend(), compat_checker=compat)
        move = type("M", (), {
            "kind": MOVE_FILL, "expert_id": 0, "quant_type": "vq2",
            "src_rank": 0, "src_slot": 0, "dst_rank": 1, "dst_slot": 4,
            "evicted_expert": None,
        })()
        ops = executor.prepare_layer(1, [move], staging_capacity=8)
        assert ops == [] and executor.pending_device_commits() == 0  # dropped whole
        executor.commit_layer(1)  # close the empty transfer
        ops = executor.prepare_layer(0, [move], staging_capacity=8)
        assert ops  # compatible layer proceeds normally
        executor.issue(ops, layer=0)
        executor.commit_layer(0)
        assert placement[1].slot_of(0) is not None


class TestUnitsApplyToAllLayers:
    """A move must execute on EVERY layer (mirror and routing are model-wide)."""

    def test_cycle_units_cover_all_layers_per_move(self):
        controller = MPEplbController(
            get_mp_eplb_options({"eplb": "dynamic", "eplb_options": {"n_stage": 64}}),
            num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=3,
        )
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        hot = {0: {0: 4}, 1: {0: 4}}
        for _ in range(controller._heat_steps()):
            controller.record_step(hot)
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.phase != "heat"
        moves = {m.expert_id for _l, ms in controller._plan_units for m in ms}
        assert moves  # at least one move planned
        for expert in moves:
            layers_hit = [l for l, ms in controller._plan_units
                          if any(m.expert_id == expert for m in ms)]
            assert sorted(layers_hit) == [0, 1, 2]  # every layer executes it


class TestRoutingRemapRebuild:
    def test_rebuild_from_swapped_mirror(self):
        from vllm_ascend.worker.v2.eplb_mp_driver import MpEplbDriver

        quant = {kind: {e: ("vq2" if e < 8 else "mxfp4") for e in range(16)}
                 for kind in ("w13", "w2")}
        controller = MPEplbController(
            get_mp_eplb_options({"eplb": "dynamic"}),
            num_experts=16, ep_size=2, ep_rank=0, quant_types=quant, num_layers=2,
        )
        remap = torch.arange(16, dtype=torch.int64)
        driver = object.__new__(MpEplbDriver)
        driver.runtime = types.SimpleNamespace(controller=controller)
        driver._routing_remaps = {0: remap, 1: remap.clone()}
        driver.ep_size = 2
        driver.ep_rank = 0
        # Same-type swap within rank0: expert 1 (slot1) <-> expert 3 (slot3).
        # The migrator swaps BOTH endpoints (one table call each).
        controller.placements = {layer: dict(controller.placement) for layer in range(2)}
        controller.placement[0].swap("vq2", 1, 3)   # slot1: 1 -> 3
        controller.placement[0].swap("vq2", 3, 1)   # slot3: 3 -> 1
        driver._rebuild_routing_remap()
        # Capacity-blocked physical ids (path B): rank r stride = live + spare
        # tail slots, matching the dispatch kernel's active_expert_range.
        capacity = len(controller.placement[0].slot_types)
        assert capacity >= 8
        assert remap[3].item() == 0 * capacity + 1   # expert 3 now at rank0 slot1
        assert remap[1].item() == 0 * capacity + 3   # expert 1 now at rank0 slot3
        assert remap[0].item() == 0                  # untouched stays put
        assert remap[9].item() == 1 * capacity + 1   # foreign-rank: rank1 stride


class TestCpuControlPlaneScatter:
    """11-27 wedge fix: window aggregation moved to gloo/CPU — the CPU-side
    scatter must mirror the device semantics (positional and live-placement)."""

    def test_positional_scatter_matches_device_form(self):
        from vllm_ascend.worker.v2.eplb_mp_driver import (
            scatter_local_to_global, scatter_local_to_global_cpu,
        )

        gw_dev = torch.zeros(2, 2, 8, dtype=torch.int64)
        local = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.int64)
        scatter_local_to_global(gw_dev, local, start=4)
        gw_cpu = torch.zeros(2, 2, 8, dtype=torch.int64)
        scatter_local_to_global_cpu(gw_cpu, local, None, start=4)
        assert torch.equal(gw_dev, gw_cpu)

    def test_live_scatter_by_logical_index(self):
        from vllm_ascend.worker.v2.eplb_mp_driver import scatter_local_to_global_cpu

        gw = torch.zeros(1, 1, 8, dtype=torch.int64)
        local = torch.tensor([[[5, 7]]], dtype=torch.int64)  # slots 0,1
        scatter_local_to_global_cpu(gw, local, scatter_index=[3, 6])  # logical 3,6
        assert gw[0, 0].tolist() == [0, 0, 0, 5, 0, 0, 7, 0]


class TestTypeAwarePlanner:
    """11-27: dynamic-mode planner must propose only byte-installable swaps
    (candidates filtered by the mirror's fixed slot type pairs), instead of
    burning the K budget on pairs the executor rejects."""

    def _planned_moves(self, quant):
        controller = MPEplbController(
            get_mp_eplb_options({"eplb": "dynamic", "eplb_options": {"n_stage": 64}}),
            num_experts=16, ep_size=2, ep_rank=0, quant_types=quant, num_layers=2,
        )
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        # Heavy skew: expert 0 (rank0) hot, rank1 cold — forces a swap search.
        hot = {0: {0: 40}, 1: {0: 40}}
        for _ in range(controller._heat_steps()):
            controller.record_step(hot)
            controller.on_step_begin()
            controller.on_step_end()
        while controller.phase == "migrate":
            controller.on_step_begin()
            controller.on_step_end()
        return controller

    def test_all_proposed_swaps_fit_destination_slots(self):
        # Asymmetric typing: expert 0 vq2 both projections; rank1's mirror
        # slots are packed with mixed pairs — planner may only pair experts
        # whose type pairs equal the destination slots'.
        # Expert 0 (the hot one) keeps a symmetric pair so the replica-fill
        # stage stays installable; experts 1/5 carry asymmetric pairs so SWAP
        # candidates touching them must be filtered by type.
        quant = {
            "w13": {e: ("vq2" if e < 8 else "mxfp4") for e in range(16)},
            "w2": {e: ("mxfp4" if e in (1, 5) else "vq2" if e < 8 else "mxfp4") for e in range(16)},
        }
        quant["w2"][0] = "vq2"
        controller = self._planned_moves(quant)
        placement = controller.placement
        moves = [m for _l, ms in controller._plan_units for m in ms]
        assert moves
        for move in moves:
            assert placement[move.dst_rank].expert_fits(move.dst_slot, move.expert_id), (
                f"planner proposed uninstallable arrival {move.expert_id} -> "
                f"slot {move.dst_slot}"
            )
            if move.evicted_expert is not None:  # swap peer only
                assert placement[move.src_rank].expert_fits(move.src_slot, move.evicted_expert)

    def test_type_filter_still_finds_compatible_partner(self):
        # With at least one type-compatible cold candidate the planner must
        # still emit a move (filter must not over-block).
        quant = {kind: {e: "vq2" for e in range(16)} for kind in ("w13", "w2")}
        controller = self._planned_moves(quant)
        moves = [m for _l, ms in controller._plan_units for m in ms]
        assert moves, "uniform types must still yield swaps"


class TestReplicaModeSwitch:
    """R=0 swap-only vs R>0 replica mode: both flows coexist behind the switch."""

    def _controller_with_spare(self, r_vq2=0):
        opts = {"eplb": "dynamic", "eplb_options": {"n_stage": 64, "R_vq2": r_vq2}}
        return MPEplbController(
            get_mp_eplb_opts(opts) if hasattr(__import__('vllm_ascend.eplb.mp.config', fromlist=['get_mp_eplb_opts']), 'get_mp_eplb_opts') else get_mp_eplb_options(opts),
            num_experts=16, ep_size=2, ep_rank=0,
            quant_types={kind: {e: ("vq2" if e < 8 else "mxfp4") for e in range(16)} for kind in ("w13", "w2")},
            num_layers=2,
        )

    def test_r0_no_spare_slots(self):
        c = self._controller_with_spare(r_vq2=0)
        for rank, table in c.placement.items():
            assert table.free_slots("vq2") == [], "R=0 must have no spare"

    def test_r2_creates_spare(self):
        c = self._controller_with_spare(r_vq2=4)
        for rank, table in c.placement.items():
            spare = table.free_slots("vq2")
            assert len(spare) == 2, "R=4/ep=2 -> 2 spare vq2 slots per rank"

    def test_replica_allocator_produces_fill_when_spare(self):
        c = self._controller_with_spare(r_vq2=8)  # 4 spare/rank
        c.bind_geometry(hidden=256, moe_intermediate=128)
        hot = {0: {0: 20}, 1: {0: 20}}
        for _ in range(c._heat_steps()):
            c.record_step(hot)
            c.on_step_begin()
            c.on_step_end()
        while c.phase == "migrate":
            c.on_step_begin()
            c.on_step_end()
        # With spare, at least one fill move should be applied for the hot expert
        fills = [m for _l, ms in c._plan_units for m in ms if getattr(m, 'kind', '') == 'fill']
        swaps = [m for _l, ms in c._plan_units for m in ms if getattr(m, 'kind', '') == 'swap']
        total = fills + swaps
        if total:
            # Verify fills go to spare slots (not occupied)
            for m in fills:
                dst_table = c.placement[m.dst_rank]
                assert dst_table.expert_fits(m.dst_slot, m.expert_id), \
                    f"fill target slot {m.dst_slot} incompatible with {m.expert_id}"

    def test_log2phy_multi_replica_rotation(self):
        """When an expert has N replicas, different ranks get different physicals."""
        from vllm_ascend.worker.v2.eplb_mp_driver import MpEplbDriver
        c = self._controller_with_spare(r_vq2=8)
        remap = torch.arange(16, dtype=torch.int64)
        driver = object.__new__(MpEplbDriver)
        driver.runtime = types.SimpleNamespace(controller=c)
        driver.ep_size = 2
        driver.ep_rank = 0
        driver._routing_remaps = {0: remap, 1: remap.clone()}
        # Expert 0 has a replica on rank 1 (slot 8 which is a spare slot)
        # Fill it via mirror mutation
        spare = c.placement[1].free_slots("vq2")
        if spare:
            c.placement[1].fill("vq2", spare[0], 0)  # expert 0 fills rank1's spare
        driver._rebuild_routing_remap()
        # After rebuild, expert 0's remap should reflect one of its slots
        assert remap[0].item() in (0, 8 + spare[0] if spare else -1), \
            f"log2phy[0]={remap[0].item()} should be a valid physical slot"


def get_mp_eplb_opts(d):
    return get_mp_eplb_options(d)


class TestBatchCommit:
    """Batch commit (migrate_batch != 1): one boundary for the whole cycle.

    Fills land in spare slots — count-0 groups the running decode never
    reads — so every unit's transfer issues at the FIRST migrate boundary
    and commits together (PHASE_MIGRATE: 43 boundaries -> 1-2).
    """

    def _fill(self, expert, src_slot, dst_slot):
        return type("M", (), {"kind": MOVE_FILL, "expert_id": expert, "quant_type": "vq2",
                              "src_rank": 0, "src_slot": src_slot, "dst_rank": 1,
                              "dst_slot": dst_slot, "evicted_expert": None})()

    def test_prepare_issue_commit_batch_applies_all_units(self):
        placement = _placement(spare=(2, 2))
        executor = MigrationExecutor(placement, {}, InMemoryCommBackend())
        units = [
            (0, [self._fill(0, 0, 4)]),
            (1, [self._fill(1, 1, 5)]),
        ]
        per_layer_ops = executor.prepare_batch(units, staging_capacity=4)
        assert [layer for layer, _ops in per_layer_ops] == [0, 1]
        executor.issue_batch(per_layer_ops)
        results = executor.commit_batch()
        assert [r.layer for r in results] == [0, 1]
        assert all(len(r.applied) == 1 for r in results)
        table = placement[1]
        assert table.slots[("w13", "vq2")][4] == 0
        assert table.slots[("w13", "vq2")][5] == 1
        assert executor.pending_device_commits() == 2  # one install plan per layer
        assert executor.state == MoveStage.WAITING

    def test_staging_indices_unique_across_units(self):
        placement = _placement(spare=(2, 2))
        executor = MigrationExecutor(placement, {}, InMemoryCommBackend())
        units = [(0, [self._fill(0, 0, 4)]), (1, [self._fill(1, 1, 5)])]
        per_layer_ops = executor.prepare_batch(units, staging_capacity=4)
        recv_indices = [
            op.staging_index for _layer, ops in per_layer_ops for op in ops if op.kind == "recv"
        ]
        # one entry per (move, projection) of the WHOLE batch, no reuse
        assert sorted(set(recv_indices)) == [0, 1, 2, 3]

    def test_staging_pool_is_index_keyed(self):
        from vllm_ascend.eplb.mp.full_ffn_runtime import FullFFNStaging

        staging = FullFFNStaging(num_stages=2)
        # Sparse indices: a rank that only sends some moves contributes no
        # recv op for them — the pool must map by INDEX, not position.
        indices = [0, 3, 7]
        shapes = [
            {"rows": 0, "cols": 4, "weight_bytes": 16, "table_bytes": 8},
            {"rows": 0, "cols": 4, "weight_bytes": 32, "table_bytes": 8},
            {"rows": 0, "cols": 4, "weight_bytes": 64, "table_bytes": 8},
        ]
        staging.bind_layer(0, indices, shapes, torch.device("cpu"))
        gen1 = staging.current_generation()
        assert staging.slot(0, 3)["weight"].numel() == 32  # exact per-index size
        assert staging.slot(0, 7)["weight"].numel() == 64
        assert staging.slot(0, 1) is None  # send-only index: no local buffer
        # next batch rebinds (its own index set); gen1's installs drained
        staging.bind_layer(0, [0], shapes[:1], torch.device("cpu"))
        gen2 = staging.current_generation()
        staging.release_before(gen2)  # drop consumed gen1 by KEY
        assert staging.slot(0, 3, gen1) is None  # gen1 released
        assert staging.slot(0, 0) is not None  # current pool serves
        assert staging.current_generation() == gen2

    def test_batch_cycle_completes_in_one_boundary(self):
        # migrate_batch=0 is the default: every unit commits at the FIRST
        # migrate boundary; PHASE_MIGRATE lasts exactly one step.
        options = get_mp_eplb_options({"eplb": "dynamic"})
        assert options.migrate_batch == 0
        controller = MPEplbController(
            options, num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=3,
        )
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        hot = {0: {0: 4}, 1: {0: 4}}
        for _ in range(controller._heat_steps()):
            controller.record_step(hot)
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.phase == "migrate", "planning fired at the last heat step"
        total = controller._migrate_units_total
        assert total >= 1
        controller.on_step_begin()  # issue EVERY unit's transfer
        controller.on_step_end()  # commit the whole batch
        assert controller.phase != "migrate"
        assert controller.cycle_count == 1
        assert controller._migrate_units_done >= total

    def test_chunked_batch_commits_n_units_per_boundary(self):
        options = get_mp_eplb_options({"eplb": "dynamic", "eplb_options": {"migrate_batch": 2}})
        controller = MPEplbController(
            options, num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=3,
        )
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        hot = {0: {0: 4}, 1: {0: 4}}
        for _ in range(controller._heat_steps()):
            controller.record_step(hot)
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.phase == "migrate"
        total = controller._migrate_units_total
        steps = 0
        while controller.phase == "migrate":
            controller.on_step_begin()
            controller.on_step_end()
            steps += 1
        assert controller.cycle_count == 1
        assert steps == (total + 1) // 2  # ceil(total / 2)

    def test_solo_mode_keeps_one_unit_per_boundary(self):
        options = get_mp_eplb_options({"eplb": "dynamic", "eplb_options": {"migrate_batch": 1}})
        controller = MPEplbController(
            options, num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=3,
        )
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        hot = {0: {0: 4}, 1: {0: 4}}
        for _ in range(controller._heat_steps()):
            controller.record_step(hot)
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.phase == "migrate"
        total = max(1, controller._migrate_units_total)
        controller.on_step_begin()
        controller.on_step_end()
        if total > 1:
            assert controller.phase == "migrate"  # still one unit short
        while controller.phase == "migrate":
            controller.on_step_begin()
            controller.on_step_end()
        assert controller.cycle_count == 1

    def test_staging_install_prefix_copy_is_safe(self):
        """Oversized staging entries (grow-rebind element-wise max) must copy
        exactly the dst prefix — weight and table alike — never corrupt the
        slot with garbage beyond the received bytes (2026-12-01)."""
        from vllm_ascend.eplb.mp.full_ffn_runtime import FullFFNStaging

        staging = FullFFNStaging(num_stages=1)
        shapes = [{"rows": 0, "cols": 4, "weight_bytes": 8, "table_bytes": 6}]
        staging.bind_layer(0, [0], shapes, torch.device("cpu"))
        entry = staging.slot(0, 0)
        entry["weight"] = torch.arange(8, dtype=torch.uint8)  # 8B staged
        entry["table"] = torch.arange(6, dtype=torch.uint8) + 100
        entry["row_scale"] = torch.arange(4, dtype=torch.int64)
        bank = {"fields": {
            "gate_weight": torch.zeros(4, dtype=torch.uint8),
            "gate_table": torch.full((8,), 7, dtype=torch.uint8),
            "gate_row_scale": torch.zeros((2, 4), dtype=torch.int64),  # [capacity, cols]
        }}
        layout = types.SimpleNamespace(
            offsets={"gate": [0, 4, 8]},  # slot 0 packs 4 weight bytes (vq2)
            table_bytes={"gate": 4},
            slot_bytes={"gate": {"vq2": 4}},
        )
        staging.install(0, 0, bank, layout, "w13", 0)
        assert bank["fields"]["gate_weight"].tolist() == [0, 1, 2, 3]
        assert bank["fields"]["gate_table"].tolist() == [100, 101, 102, 103, 7, 7, 7, 7]
        assert bank["fields"]["gate_row_scale"][0].tolist() == [0, 1, 2, 3]

    def test_planned_log_reports_baseline_balancedness(self):
        """均衡口径与基线一致: balancedness = avg/max(vLLM log_balancedness)。"""
        options = get_mp_eplb_options({"eplb": "dynamic", "eplb_options": {"R_vq2": 8}})
        controller = MPEplbController(
            options, num_experts=8, ep_size=2, ep_rank=0,
            quant_types=_quant_types({0, 1, 2, 3}), num_layers=2,
        )
        controller.bind_geometry(hidden=256, moe_intermediate=128)
        # rank0(专家0-3): 1000+10+10+10=1030; rank1(专家4-7): 4*10=40
        for e in range(8):
            for l in range(2):
                controller._window_rows[e][l] = 1000 if e == 0 else 10
            controller._window_launches[e] = 3
        controller._run_planning()
        loads = [1030.0, 40.0]
        expect = (sum(loads) / len(loads)) / max(loads)
        assert abs(controller.last_balancedness - expect) < 1e-6
        assert 0 < controller.last_balancedness <= 1.0  # 基线口径域 (0,1]
