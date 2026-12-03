# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed-precision EPLB controller: the slow-ring cycle state machine.

Mirrors the ``EplbUpdator`` three-phase cadence (heat collection ->
planning -> layer-wise migration) while staying injectable/mockable: the
runtime hook points (MRV1 forward_before/forward_end, GS32 load accounting)
call into this controller only when the config switch is enabled.

Phases per cycle (design doc 2.2):

    steps [0, heat):            collect slot-level loads (accounting hook)
    step heat-1:                finalize window -> planner inputs
    steps [heat, heat+algo):    plan (ReplicaAllocator + TCSB) off the hot path
    steps after:                layer-by-layer issue/commit migration
    cycle end:                  refresh SplitTable weights from EWMA snapshot

``on_step_begin`` / ``on_step_end`` are the only entry points the runtime
needs; both are no-ops unless ``enabled``.
"""

from __future__ import annotations


from .config import MPEplbOptions
from .cost_model import CostTable, amortized_unit_cost
from .migrator import InMemoryCommBackend, MigrationExecutor
from .placement import BankSlotTable, build_linear_baseline
from .planner import ReplicaAllocator, TCSBPlanner
from .split_table import SplitTable

from vllm.logger import logger

PHASE_HEAT = "heat"
PHASE_PLAN = "plan"
PHASE_MIGRATE = "migrate"


class _MoveCarrier:
    """Wraps a frozen ExpertMove; suppresses the shared-mirror mutation."""

    __slots__ = ("move", "apply_mirror")

    def __init__(self, move):
        self.move = move
        self.apply_mirror = False

    def __getattr__(self, name):
        return getattr(self.move, name)


class MPEplbController:
    """One instance per rank owns the local placement mirror and split tables."""

    def __init__(
        self,
        options: MPEplbOptions,
        num_experts: int,
        ep_size: int,
        ep_rank: int,
        quant_types: dict[str, dict[int, str]],
        num_layers: int,
        layer_load_hook=None,
        comm=None,
        cost_table: CostTable | None = None,
        quant_types_per_layer: dict[int, dict[str, dict[int, str]]] | None = None,
    ):
        self.options = options
        self.enabled = options.enabled
        self.num_experts = num_experts
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.num_layers = num_layers
        # Width-agnostic variant: flat unit costs, byte accounting disabled
        # (the fixed bank capacity already bounds resident memory, I2/I3).
        self.cost_table = cost_table or (
            CostTable.uniform() if options.uniform else CostTable.defaults()
        )

        spare = {q: options.replica_slots[q] // ep_size for q in options.replica_slots}
        self.quant_types_per_layer = quant_types_per_layer
        if quant_types_per_layer is not None:
            # Per-layer independent placement (2026-11-30): each layer gets
            # its own BankSlotTable built from THAT layer's real types. This
            # enables per-layer hot expert selection and correct type
            # matching for replica fills (no more layer-0 representative).
            self.quant_types_per_layer = quant_types_per_layer
            self.placements: dict[int, dict[int, BankSlotTable]] = {}
            for layer in range(num_layers):
                self.placements[layer] = {}
                for rank in range(ep_size):
                    self.placements[layer][rank] = build_linear_baseline(
                        num_experts, ep_size, rank,
                        quant_types_per_layer[layer], spare,
                    )
            # Backward compat: layer 0's placement for legacy accessors
            self.placement = self.placements[0]
        else:
            self.quant_types_per_layer = None
            self.placement: dict[int, BankSlotTable] = {}
            for rank in range(ep_size):
                self.placement[rank] = build_linear_baseline(
                    num_experts, ep_size, rank, quant_types, spare
                )
        self.split_tables = {
            layer: SplitTable(num_experts, self._capacity(), ep_size, options)
            for layer in range(num_layers)
        }
        self.executor = MigrationExecutor(
            self._get_placement_for, self.split_tables, comm or InMemoryCommBackend()
        )
        self.replica_allocator = ReplicaAllocator(options, self.cost_table)
        self.tcsb = TCSBPlanner(options, self.cost_table)

        # accounting state
        self._window_rows: dict[int, dict[int, int]] = {e: {} for e in range(num_experts)}
        self._window_launches: dict[int, int] = {e: 0 for e in range(num_experts)}
        self.replica_alloc: dict[int, int] = {}
        self.revoke_history: dict[tuple[int, int], int] = {}
        # Per-layer planning carries its own revoke hysteresis: the
        # allocator now derives copy counts from each layer's placement,
        # and a shared (rank, expert) history would mix layers.
        self._layer_revoke_history: dict[int, dict[tuple[int, int], int]] = {}
        self._nbytes_fn = None
        self._spare_bytes_by_type = {"vq2": 0, "mxfp4": 0}
        self.byte_budget = 0  # finalized by bind_geometry()

        # cycle state
        self.step = 0
        self.phase = PHASE_HEAT
        self._plan_moves_by_layer: dict[int, list] = {}
        self._plan_units: list[tuple[int, list]] = []
        self._migrate_units_total = 0
        self._migrate_layer = 0
        self._migrate_units_done = 0  # batch commit cursor
        self._cycle_applied = 0
        self._cycle_skipped = 0
        self.cycle_count = 0
        self.last_expected_cost: list[float] = []
        self.last_balancedness: float = 1.0  # avg/max, baseline log_balancedness 口径
        self._layer_load_hook = layer_load_hook

    def _exec_placement(self, layer: int) -> dict[int, BankSlotTable]:
        """Placement tables for the executor — per-layer or shared fallback."""
        if self.quant_types_per_layer is not None:
            return self.placements[layer]
        return self.placement

    def _get_placement_for(self, layer: int = 0) -> dict[int, BankSlotTable]:
        """Callable accessor for the MigrationExecutor."""
        return self._exec_placement(layer)

    # -- construction helpers -------------------------------------------------

    def _capacity(self) -> int:
        tables = self.placements[0].values() if self.quant_types_per_layer is not None else self.placement.values()
        per_type = [len(t.slots[("w13", q)]) for t in tables for q in ("vq2", "mxfp4")]
        return max(1, max(per_type)) if per_type else 1

    def _default_byte_budget(self) -> int:
        """Rank byte budget B_r: busiest baseline rank plus spare capacity.

        Replicas and staging must fit inside the spare headroom (I2). With no
        geometry bound yet this returns 0 (planning refuses to run).
        """
        if self._nbytes_fn is None:
            return 0
        tables = self.placements[0].values() if self.quant_types_per_layer is not None else self.placement.values()
        budgets = []
        for table in tables:
            active = table.bytes_used(self._nbytes)
            spare = sum(
                len(table.free_slots(q)) * self._spare_bytes_by_type[q] for q in ("vq2", "mxfp4")
            )
            budgets.append(active + spare)
        return max(budgets) if budgets else 0

    def _nbytes(self, expert: int, qtype: str) -> int:
        if self._nbytes_fn is None:
            raise RuntimeError("bind_geometry() must be called before planning.")
        return self._nbytes_fn(expert, qtype)

    def bind_geometry(self, hidden: int, moe_intermediate: int, nbytes_fn=None) -> None:
        """Inject per-expert bundle bytes (hidden/inter from hf config).

        Overrides are accepted for tests or device-measured NZ footprints.
        Uniform mode replaces bytes with per-expert counts of 1, which turns
        every byte constraint into a slot-count constraint — exactly the
        capacity invariant that already holds (I3).
        """
        from .cost_model import bundle_bytes

        if self.options.uniform:
            self._nbytes_fn = nbytes_fn or (lambda expert, qtype: 1)
            self._spare_bytes_by_type = {"vq2": 1, "mxfp4": 1}
            self.byte_budget = self._default_byte_budget()
            return

        gate_up_rows, down_rows = 2 * moe_intermediate, hidden
        cache: dict[tuple[int, str], int] = {}

        def nbytes(expert: int, qtype: str) -> int:
            key = (expert, qtype)
            if key not in cache:
                cache[key] = bundle_bytes(qtype, gate_up_rows, hidden, down_rows)
            return cache[key]

        self._nbytes_fn = nbytes_fn or nbytes
        self._spare_bytes_by_type = {
            q: bundle_bytes(q, gate_up_rows, hidden, down_rows) for q in ("vq2", "mxfp4")
        }
        self.byte_budget = self._default_byte_budget()

    # -- accounting hook (GS32 apply tail; enabled only) ----------------------

    def record_step(self, slot_rows: dict[int, dict[int, int]]) -> None:
        """Accumulate one forward's per-slot row counts.

        ``slot_rows[logical_expert][slot_id] = rows``; launches increment per
        slot with rows > 0 (doc C.5 raw quantities).
        """
        for expert, slots in slot_rows.items():
            for slot, rows in slots.items():
                if rows <= 0:
                    continue
                self._window_rows[expert][slot] = self._window_rows[expert].get(slot, 0) + rows
                self._window_launches[expert] += 1

    # -- cycle machine ----------------------------------------------------------

    def on_step_begin(self) -> None:
        if not (self.enabled and self.options.dynamic):
            return
        if self.phase == PHASE_MIGRATE:
            if self._batch_mode():
                self._prepare_migrate_batch()
                return
            if self._plan_units:
                layer, moves = self._plan_units[self._migrate_layer]
            else:
                layer, moves = self._migrate_layer, self._plan_moves_by_layer.get(self._migrate_layer, [])
            # Capacity counts bundle ENTRIES: one move needs 2 projections x
            # (weight+table entry, row_scale entry) = 4. n_stage is the buffer
            # double-buffering depth, a different concept — derive a floor of
            # one full move per layer-commit from it.
            ops = self.executor.prepare_layer(
                layer, moves, max(4, 2 * self.options.staging_buffers)
            )
            self.executor.issue(ops, layer=layer)

    def on_step_end(self) -> None:
        if not (self.enabled and self.options.dynamic):
            return
        self.step += 1
        if self.phase == PHASE_HEAT and self._heat_done():
            self._run_planning()
        elif self.phase == PHASE_MIGRATE:
            if self._batch_mode():
                self._commit_migrate_batch()
                return
            unit_layer = self._plan_units[self._migrate_layer][0] if self._plan_units else self._migrate_layer
            result = self.executor.commit_layer(unit_layer)
            self._cycle_applied += len(result.applied)
            self._cycle_skipped += len(result.skipped)
            if result.applied or result.skipped:
                logger.info(
                    "[mp-eplb] cycle=%d migrate: layer=%d applied=%d skipped=%d "
                    "(pending device commits: %d layer(s))",
                    self.cycle_count, result.layer, len(result.applied), len(result.skipped),
                    self.executor.pending_device_commits(),
                )
            self._migrate_layer += 1
            if self._migrate_layer >= max(1, self._migrate_units_total):
                logger.info(
                    "[mp-eplb] cycle=%d migrate done: applied=%d skipped=%d move(s) total",
                    self.cycle_count, self._cycle_applied, self._cycle_skipped,
                )
                self._finish_cycle()

    # -- batch commit (migrate_batch != 1) --------------------------------------

    def _batch_mode(self) -> bool:
        return getattr(self.options, "migrate_batch", 1) != 1

    def _batch_size(self) -> int:
        """Units committed per boundary: 0 = all remaining, N = N per boundary."""
        batch = getattr(self.options, "migrate_batch", 0)
        total = max(1, self._migrate_units_total)
        return total if batch <= 0 else min(total, batch)

    def _prepare_migrate_batch(self) -> None:
        """Issue the next chunk's transfers at THIS boundary (batch commit).

        Fills target spare slots — count-0 groups the running decode never
        reads — so the whole cycle's bytes move in one boundary instead of
        one boundary per layer (PHASE_MIGRATE: 43 boundaries -> 1-2).
        """
        done = self._migrate_units_done
        if done >= max(1, self._migrate_units_total):
            return
        size = self._batch_size()
        if self._plan_units:
            chunk = self._plan_units[done : done + size]
        else:  # legacy non-units form: per-layer move lists
            chunk = [
                (layer, self._plan_moves_by_layer.get(layer, []))
                for layer in range(done, min(done + size, self.num_layers))
            ]
        # Capacity = bundle ENTRIES over the chunk (2 projections per move).
        capacity = sum(max(1, len(moves)) for _layer, moves in chunk) * 2
        per_layer_ops = self.executor.prepare_batch(chunk, capacity)
        self.executor.issue_batch(per_layer_ops)

    def _commit_migrate_batch(self) -> None:
        results = self.executor.commit_batch()
        for result in results:
            self._cycle_applied += len(result.applied)
            self._cycle_skipped += len(result.skipped)
        self._migrate_units_done += len(results) if results else 1
        if results:
            logger.info(
                "[mp-eplb] cycle=%d migrate batch: units=%d applied=%d skipped=%d "
                "(pending device commits: %d layer(s))",
                self.cycle_count, len(results), self._cycle_applied, self._cycle_skipped,
                self.executor.pending_device_commits(),
            )
        if self._migrate_units_done >= max(1, self._migrate_units_total):
            logger.info(
                "[mp-eplb] cycle=%d migrate done: applied=%d skipped=%d move(s) total",
                self.cycle_count, self._cycle_applied, self._cycle_skipped,
            )
            self._finish_cycle()

    def _heat_done(self) -> bool:
        return self.step >= self._heat_steps()

    def _heat_steps(self) -> int:
        # Explicit override (night mod 2026-11-28 exp2: planning-period sweep
        # 100..3000); 0 = legacy auto window min(64, num_layers).
        if getattr(self.options, "heat_steps", 0):
            return max(1, int(self.options.heat_steps))
        return max(1, min(64, self.num_layers))  # V1: compact heat window

    def _algo_steps(self) -> int:
        return 2  # planning is synchronous in V1 (still off the forward path)

    def _run_planning(self) -> None:
        import copy

        heat = self._heat_steps()
        # Level-1 accumulate mode compensation.
        for expert in self._window_launches:
            if self._window_launches[expert] == 1 and self._window_rows.get(expert):
                self._window_launches[expert] = heat

        excluded: set[int] = set()  # hash layers are filtered by the caller (C5)
        all_layer_moves: dict[int, list] = {}  # layer → moves
        agg_moves_count = 0

        if self.quant_types_per_layer is not None:
            # ===== Per-layer planning (2026-11-30) =====
            # Each layer independently selects its own hot experts and
            # proposes its own fills using THAT layer's type table.
            for layer in range(self.num_layers):
                if layer in excluded:
                    continue
                # Per-layer loads from _window_rows[expert][layer]
                layer_loads: dict[int, float] = {}
                layer_unit_costs: dict[int, float] = {}
                for expert in range(self.num_experts):
                    layer_val = self._window_rows.get(expert, {}).get(layer, 0)
                    if layer_val <= 0:
                        continue
                    layer_loads[expert] = float(layer_val)
                    qtype = self._quant_of(expert) or "vq2"
                    layer_unit_costs[expert] = amortized_unit_cost(
                        qtype, layer_val, heat, self.cost_table
                    )
                if not layer_loads:
                    all_layer_moves[layer] = []
                    continue

                layer_placement = {
                    r: copy.deepcopy(t) for r, t in self.placements[layer].items()
                }
                layer_moves = []
                if self.cycle_count % self.options.replica_replan_every == 0:
                    l_hist = self._layer_revoke_history.setdefault(layer, {})
                    l_moves, _, self._layer_revoke_history[layer] = \
                        self.replica_allocator.allocate(
                            layer_placement, layer_loads, self._nbytes,
                            self.byte_budget, excluded, {}, l_hist,
                        )
                    layer_moves.extend(l_moves)
                l_plan = self.tcsb.plan(
                    layer_placement, layer_loads, layer_unit_costs,
                    self._nbytes, self.byte_budget,
                )
                layer_moves.extend(l_plan.moves)
                all_layer_moves[layer] = layer_moves
                agg_moves_count += len(layer_moves)

                # Update the per-layer placement with the proposals
                self.placements[layer] = layer_placement
        else:
            # Legacy: shared planning (single placement, aggregated loads)
            loads: dict[int, float] = {}
            unit_costs: dict[int, float] = {}
            for expert in range(self.num_experts):
                total = sum(self._window_rows[expert].values())
                launches = max(1, self._window_launches[expert])
                loads[expert] = float(total)
                qtype = self._quant_of(expert) or "vq2"
                unit_costs[expert] = amortized_unit_cost(qtype, total, launches, self.cost_table)
            working = {r: copy.deepcopy(t) for r, t in self.placement.items()}
            if self.cycle_count % self.options.replica_replan_every == 0:
                moves_a, self.replica_alloc, self.revoke_history = self.replica_allocator.allocate(
                    working, loads, self._nbytes, self.byte_budget, excluded,
                    self.replica_alloc, self.revoke_history,
                )
            else:
                moves_a = []
            plan = self.tcsb.plan(working, loads, unit_costs, self._nbytes, self.byte_budget)
            all_moves = moves_a + plan.moves
            self.last_expected_cost = plan.expected_cost
            for layer in range(self.num_layers):
                all_layer_moves[layer] = list(all_moves)
            agg_moves_count = len(all_moves)

        # Build per-layer plan units: each layer's OWN moves (not shared)
        self._plan_units = []
        for layer in range(self.num_layers):
            layer_moves = all_layer_moves.get(layer, [])
            if not layer_moves:
                continue
            last_layer = self.num_layers - 1
            for mi, move in enumerate(layer_moves):
                if mi < len(layer_moves) - 1:
                    carrier = _MoveCarrier(move)
                    self._plan_units.append((layer, [carrier]))
                else:
                    self._plan_units.append((layer, [move]))
        self._plan_moves_by_layer = {
            layer: [m for (l, ms) in self._plan_units if l == layer for m in ms]
            for layer in range(self.num_layers)
        }
        self._migrate_layer = 0
        self._migrate_units_done = 0
        self._migrate_units_total = len(self._plan_units)
        self.phase = PHASE_MIGRATE

        # Observability: aggregate stats for the cycle log
        total_moves = sum(len(v) for v in all_layer_moves.values())
        total_load = sum(
            sum(self._window_rows.get(e, {}).values()) for e in range(self.num_experts)
        )
        if total_load > 0:
            rank_loads = [0.0] * self.ep_size
            live_per_rank = self.num_experts // self.ep_size
            for expert in range(self.num_experts):
                v = sum(self._window_rows.get(expert, {}).values())
                rank_loads[expert // live_per_rank] += v
            # Baseline-consistent balance metric (2026-12-01): vLLM EPLB's
            # log_balancedness = avg_tokens / max_tokens (<=1, 1.0 = perfectly
            # balanced; vllm/distributed/eplb/eplb_state.py). Printed beside
            # the raw rank_loads so the old max/min reading can still be
            # derived; moe_lb-style max/avg = 1 / balancedness.
            max_load = max(rank_loads)
            self.last_balancedness = (
                (total_load / self.ep_size) / max_load if max_load > 0 else 0.0
            )
            logger.info(
                "[mp-eplb] cycle=%d planned: layers=%d/%d total_rows=%.0f "
                "rank_loads=%s balancedness=%.4f moves=%d (per-layer) expected_cost=%s",
                self.cycle_count,
                sum(1 for v in all_layer_moves.values() if v), self.num_layers,
                total_load, [f"{v:.0f}" for v in rank_loads],
                self.last_balancedness,
                total_moves, self.last_expected_cost,
            )
        else:
            logger.info("[mp-eplb] cycle=%d planned: empty window (no load observed)", self.cycle_count)

    def _finish_cycle(self) -> None:
        # Swap the host mirror to the committed working copy is already done
        # via the executor's placement reference; refresh split weights from
        # the EWMA snapshot (doc C.3 / E1: the only place weights change).
        for split in self.split_tables.values():
            split.refresh_weights(self._rank_shares_snapshot())
        self._window_rows = {e: {} for e in range(self.num_experts)}
        self._window_launches = {e: 0 for e in range(self.num_experts)}
        self.step = 0
        self.phase = PHASE_HEAT
        self.cycle_count += 1
        # Per-cycle semantics (2026-12-01): without this the "migrate batch/
        # done: applied=N" lines accumulated across cycles and overstated
        # each cycle's work (cycle1 logged applied=224 = 130+94 lifetime).
        self._cycle_applied = 0
        self._cycle_skipped = 0

    def _rank_shares_snapshot(self) -> dict[int, float]:
        shares = {r: 0.0 for r in range(self.ep_size)}
        for split in self.split_tables.values():
            for r, v in split.rank_time_shares().items():
                shares[r] = max(shares.get(r, 0.0), v)
        return shares

    def _quant_of(self, expert: int) -> str | None:
        for table in self.placement.values():
            qtype = table.quant_type_of(expert)
            if qtype is not None:
                return qtype
        return None

    # -- static mode -----------------------------------------------------------

    def run_static_once(self) -> list:
        """P0 `static` mode: one planning pass + immediate layer commits."""
        import copy

        loads, unit_costs = self._snapshot_inputs()
        # Level-1 accumulate mode compensation: when the window is an
        # ACCUMULATED snapshot (one record_step call per window instead of
        # per-step), launches[e] is artificially 1. Use heat_steps as the
        # lower bound so amortized_unit_cost gets a sane denominator.
        heat = self._heat_steps()
        for expert in self._window_launches:
            if self._window_launches[expert] == 1 and self._window_rows.get(expert):
                self._window_launches[expert] = heat

        working = {r: copy.deepcopy(t) for r, t in self.placement.items()}
        moves_a, self.replica_alloc, self.revoke_history = self.replica_allocator.allocate(
            working, loads, self._nbytes, self.byte_budget, set(),
            self.replica_alloc, self.revoke_history,
        )
        plan = self.tcsb.plan(working, loads, unit_costs, self._nbytes, self.byte_budget)
        self.last_expected_cost = plan.expected_cost
        moves = moves_a + plan.moves
        results = []
        by_layer = {layer: [] for layer in range(self.num_layers)}
        for index, move in enumerate(moves):
            by_layer[index % self.num_layers].append(move)
        for layer in range(self.num_layers):
            ops = self.executor.prepare_layer(layer, by_layer[layer], self.options.staging_buffers)
            self.executor.issue(ops)
            results.append(self.executor.commit_layer(layer))
        for split in self.split_tables.values():
            split.refresh_weights(self._rank_shares_snapshot())
        return results

    def _snapshot_inputs(self):
        loads: dict[int, float] = {}
        unit_costs: dict[int, float] = {}
        for expert in range(self.num_experts):
            total = sum(self._window_rows[expert].values())
            launches = max(1, self._window_launches[expert])
            loads[expert] = float(total)
            qtype = self._quant_of(expert) or "vq2"
            unit_costs[expert] = amortized_unit_cost(qtype, total, launches, self.cost_table)
        return loads, unit_costs
