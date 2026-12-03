# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bundle-level migration executor with a two-phase commit protocol.

Design doc 2.5. The executor is transport-agnostic: a ``CommBackend`` builds
the P2P request list (``plan_ops``) and waits on them. In production the
backend wraps ``dist.batch_isend_irecv`` over the EP group (E3); unit tests
inject an in-memory backend, keeping the commit protocol itself testable.

Move ordering per layer is evict -> swap -> fill so bytes are freed before
they are consumed (D5). The P2 commit (index refresh) is a pure value-level
operation on fixed-shape tensors — the graph-stable core of the design.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from enum import Enum

from .cost_model import QUANT_TYPES
from .planner import MOVE_EVICT, MOVE_FILL, MOVE_SWAP, ExpertMove
from .split_table import SplitTable

logger = logging.getLogger(__name__)

# Per-type resident field names (doc 2.3 ExpertBundle).
BUNDLE_FIELDS = {
    "vq2": ("packed_zn", "pair_lut", "row_scale_bits", "perm"),
    "mxfp4": ("mxfp4_weight", "mxfp4_scale"),
}
PROJECTIONS = ("w13", "w2")


@dataclass(frozen=True)
class BundleSpec:
    """Field layout of one expert bundle inside the banks."""

    quant_type: str
    expert_id: int
    slot: int

    def field_names(self):
        for proj in PROJECTIONS:
            for name in BUNDLE_FIELDS[self.quant_type]:
                yield proj, name


class MoveStage(Enum):
    WAITING = 0  # waiting for a layer's moves from the planner
    READY = 1  # P2P ops issued, transfer in flight (overlaps forward)
    TRANSFERRING = 2  # transfer done pending commit


@dataclass
class P2POp:
    """Transport-neutral description of one bundle-slice transfer."""

    kind: str  # "send" | "recv"
    peer_rank: int
    expert_id: int
    quant_type: str
    projection: str
    field: str
    staging_index: int = 0
    src_slot: int | None = None  # resolved from the move (mirror may have moved)
    # Recv-side landing slot (2026-12-01): the recv buffer is sized by the
    # DESTINATION slot's packed bytes — the bitmap gate guarantees the
    # source slot packs the same type, so sender bytes == dst slot size.
    dst_slot: int | None = None


class CommBackend:
    """Interface implemented by the production HCCL backend and test mocks."""

    def issue(self, ops: list[P2POp], *, layer: int | None = None) -> object:
        raise NotImplementedError

    def wait(self, handle: object) -> None:
        raise NotImplementedError

    def reserve(self, entries: int, per_layer_recv_ops: list) -> None:
        """Pre-bind staging for a whole batch (batch commit, 2026-11-30).

        ``entries`` is the batch-wide staging entry count; the default is a
        no-op (backends without a staging pool). Production backends must
        guarantee one distinct pool entry per staging index of the batch —
        indices map directly, never reused within a batch.
        """
        return None


class InMemoryCommBackend(CommBackend):
    """Single-rank test backend: transfers resolve immediately."""

    def __init__(self):
        self.issued: list[list[P2POp]] = []

    def issue(self, ops: list[P2POp], *, layer: int | None = None) -> object:
        self.issued.append(list(ops))
        return len(self.issued) - 1

    def wait(self, handle: object) -> None:
        return None


@dataclass
class LayerCommitResult:
    layer: int
    applied: list[ExpertMove] = field(default_factory=list)
    skipped: list[ExpertMove] = field(default_factory=list)


class MigrationExecutor:
    """Per-layer issue -> wait -> commit pipeline (doc 2.5 pseudocode)."""

    def __init__(
        self,
        placement,  # dict[rank, BankSlotTable] (host mirror, working copy)
        split_tables: dict[int, SplitTable] | None,
        comm: CommBackend,
        device_index_writer=None,  # callable(rank, qtype) -> device tensors; optional
        rank: int | None = None,  # this worker's EP rank; None = global/test view
        install_hook=None,  # callable(layer, install_plan); P1 bytes -> bank slots
        compat_checker=None,  # callable(layer, move) -> bool; byte geometry gate
    ):
        self._placement_src = placement
        # Per-layer placement accessor: if the controller passed a callable,
        # each layer gets its own placement table (per-layer architecture);
        # otherwise all layers share the same dict (legacy).
        if callable(placement):
            self._get_placement = placement
        else:
            self._get_placement = lambda layer: placement
        self.placement = placement if not callable(placement) else placement(0)
        # Per-layer architecture: the controller's planning writeback
        # (``placements[layer] = layer_workspace``) already commits proposals
        # into each layer's mirror, so executor-side mirror mutation would be
        # a SECOND application of the same move — and since _apply has no
        # layer context it landed everything on layer 0, polluting its mirror
        # with other layers' fill targets (found 2026-12-01 in the first real
        # batch-commit cycle: skipped=67/292 from occupied-slot collisions).
        self._per_layer = callable(placement)
        self.split_tables = split_tables or {}
        self.comm = comm
        self.device_index_writer = device_index_writer
        self.rank = rank
        self.install_hook = install_hook
        self.compat_checker = compat_checker
        self.state = MoveStage.WAITING
        self._pending: list[ExpertMove] = []
        self._handle = None
        self._staging_used = 0
        # Batch commit (2026-11-30): staged units accumulate across layers
        # so one window boundary can prepare/issue/commit the WHOLE cycle.
        self._batch: list[dict] = []
        self._batch_entries = 0
        # (move, projection, entry) — pinned to a staging pool generation at
        # commit and consumed by the install hook on the decode stream.
        self._install_plan: list[tuple[ExpertMove, str, int]] = []
        # Device-side commits deferred to the decode stream (see commit_layer):
        # produced by the background thread, drained by the driver's flush().
        self._device_lock = threading.Lock()
        self._pending_installs: list[tuple[int, list]] = []
        self._pending_index_syncs: set[tuple[int, str | None]] = set()
        self._index_syncs: set[tuple[int, str | None]] = set()

    # -- issue side (forward_before) ----------------------------------------

    def prepare_layer(self, layer: int, moves: list[ExpertMove], staging_capacity: int) -> list[P2POp]:
        if self.state != MoveStage.WAITING:
            raise RuntimeError("Previous layer commit still in flight.")
        counter = {"used": 0}
        ops, unit = self._stage_unit(layer, moves, staging_capacity, counter)
        self._pending = unit["pending"]
        self._install_plan = unit["install_plan"]
        self._staging_used = counter["used"]
        self.state = MoveStage.READY if ops else MoveStage.TRANSFERRING
        return ops

    def _stage_unit(
        self, layer: int, moves: list[ExpertMove], staging_capacity: int, counter: dict
    ) -> tuple[list[P2POp], dict]:
        """Shared body of prepare_layer / prepare_batch for ONE unit.

        ``counter["used"]`` is the shared staging allocation counter: solo
        calls pass a fresh dict (per-unit indices restart at 0), batch calls
        share one dict so indices stay unique across the whole batch and map
        directly onto staging pool entries.
        """
        ordered = [m for m in moves if m.kind == MOVE_EVICT]
        ordered += [m for m in moves if m.kind == MOVE_SWAP]
        ordered += [m for m in moves if m.kind == MOVE_FILL]
        pending: list[ExpertMove] = []
        install_plan: list[tuple[ExpertMove, str, int]] = []
        index_syncs: set[tuple[int, str | None]] = set()
        ops: list[P2POp] = []
        for move in ordered:
            if move.kind == MOVE_EVICT:
                pending.append(move)  # local table change only, no transfer
                continue
            if self.compat_checker is not None and not self.compat_checker(layer, move):
                logger.warning(
                    "[mp-eplb] skipping byte-incompatible %s move for expert %d on layer %d "
                    "(per-layer packed types differ)", move.kind, move.expert_id, layer,
                )
                continue
            entries = self._allocate_staging(move, staging_capacity, counter)
            if entries is None:
                logger.warning(
                    "[mp-eplb] staging capacity %d exhausted; skipping %s move for expert %d "
                    "(raise options.n_stage to migrate more experts per layer)",
                    staging_capacity, move.kind, move.expert_id,
                )
                continue
            pending.append(move)
            for projection, entry in entries.items():
                install_plan.append((move, projection, entry))
                for field_name in BUNDLE_FIELDS[move.quant_type]:
                    ops.extend(self._ops_for_field(move, projection, field_name, entry))
        unit = {
            "layer": layer,
            "pending": pending,
            "install_plan": install_plan,
            "index_syncs": index_syncs,
            "handle": None,
        }
        return ops, unit

    def _allocate_staging(self, move: ExpertMove, staging_capacity: int, counter: dict):
        """Reserve one FULL bundle entry per projection (weight + table +
        row_scale together). Split byte/scale entries misalign pool indices
        for mxfp4 moves, whose bundle has no row_scale field (bring-up bug C).
        Returns None when capacity is exhausted (the move is skipped whole —
        partial bundles corrupt banks). ``counter["used"]`` is advanced so
        batch staging indices stay unique across units."""
        entries: dict[str, int] = {}
        for projection in PROJECTIONS:
            if counter["used"] + 1 > staging_capacity:
                return None
            entries[projection] = counter["used"]
            counter["used"] += 1
        return entries

    # -- batch commit (2026-11-30): one boundary for the whole cycle ---------

    def prepare_batch(self, units: list[tuple[int, list[ExpertMove]]], staging_capacity: int):
        """Stage every (layer, moves) unit for a single-boundary commit.

        Fills land in spare slots — count-0 groups the running decode never
        reads — so all layers' transfers can be issued at ONE window
        boundary and committed together; PHASE_MIGRATE shrinks from one
        boundary per layer to ceil(units / migrate_batch). Staging indices
        are unique across the batch (shared counter); the caller issues the
        returned per-layer op lists via issue_batch, which reserves staging
        pool entries for the whole batch before the first transfer.
        """
        if self.state != MoveStage.WAITING or self._batch:
            raise RuntimeError("Previous layer/batch commit still in flight.")
        counter = {"used": 0}
        self._batch = []
        per_layer_ops: list[tuple[int, list[P2POp]]] = []
        for layer, moves in units:
            ops, unit = self._stage_unit(layer, moves, staging_capacity, counter)
            self._batch.append(unit)
            if ops:
                per_layer_ops.append((layer, ops))
        self._batch_entries = counter["used"]
        self.state = MoveStage.READY if per_layer_ops else MoveStage.TRANSFERRING
        return per_layer_ops

    def issue_batch(self, per_layer_ops: list[tuple[int, list[P2POp]]]) -> None:
        """Reserve batch-wide staging, then issue each unit's transfers.

        The reserve runs BEFORE any transfer: the shared pool must hold one
        entry per staged (move, projection) of the WHOLE batch (indices map
        directly), and per-unit installs pin the generation at commit time.
        Per-unit issue order equals the plan order on every rank (identical
        plans), so isend/irecv pairing stays consistent.
        """
        reserve = getattr(self.comm, "reserve", None)
        if callable(reserve) and self._batch_entries:
            per_layer_recv = [
                (layer, [op for op in ops if op.kind == "recv"])
                for layer, ops in per_layer_ops
            ]
            per_layer_recv = [(l, ops) for l, ops in per_layer_recv if ops]
            if per_layer_recv:
                reserve(self._batch_entries, per_layer_recv)
        for layer, ops in per_layer_ops:
            unit = self._batch_unit(layer)
            try:
                unit["handle"] = self.comm.issue(ops, layer=layer)
            except Exception:
                # A failed issue must not wedge the state machine (solo-path
                # semantics): drop the whole batch so the next boundary can
                # prepare again.
                self._batch = []
                self.state = MoveStage.WAITING
                raise
        self.state = MoveStage.TRANSFERRING if per_layer_ops else self.state

    def _batch_unit(self, layer: int) -> dict:
        for unit in self._batch:
            if unit["layer"] == layer:
                return unit
        raise KeyError(f"layer {layer} not staged in the current batch.")

    def commit_batch(self) -> list[LayerCommitResult]:
        """Wait every in-flight transfer, apply all host mirrors, queue all
        device installs (one LayerCommitResult per unit, plan order)."""
        results: list[LayerCommitResult] = []
        try:
            for unit in self._batch:
                if unit["handle"] is not None:
                    self.comm.wait(unit["handle"])
                    unit["handle"] = None
            for unit in self._batch:
                result = LayerCommitResult(layer=unit["layer"])
                for move in unit["pending"]:
                    try:
                        self._apply(move, unit["index_syncs"])
                        result.applied.append(move)
                    except ValueError:
                        result.skipped.append(move)  # rollback: P1 left untouched
                results.append(result)
            generation = getattr(self.comm, "last_generation", None)
            with self._device_lock:
                for unit in self._batch:
                    if unit["install_plan"]:
                        self._pending_installs.append(
                            (unit["layer"], [(m, p, e, generation) for (m, p, e) in unit["install_plan"]])
                        )
                    self._pending_index_syncs.update(unit["index_syncs"])
        except Exception:
            self._batch = []
            self.state = MoveStage.WAITING
            raise
        self._batch = []
        self.state = MoveStage.WAITING
        return results

    def _ops_for_field(self, move: ExpertMove, projection: str, field_name: str, staging_index: int):
        """Rank-relative P2P ops for one bundle field.

        FILL: expert_id travels src -> dst. SWAP: expert_id travels src -> dst
        and evicted_expert travels dst -> src. A worker only emits the ops for
        transfers it participates in (rank is None keeps the legacy global
        view used by the CPU unit tests)."""
        my = self.rank
        am_src = my is None or move.src_rank == my
        am_dst = my is None or move.dst_rank == my
        ops = []
        if am_src:
            ops.append(P2POp(
                kind="send", peer_rank=move.dst_rank, expert_id=move.expert_id,
                quant_type=move.quant_type, projection=projection, field=field_name,
                staging_index=staging_index,
                src_slot=move.src_slot,
            ))
        if am_dst:
            # expert_id lands in dst_slot for BOTH fill and swap (bring-up
            # bug D, 11-25: the swap dst never issued this recv, so its
            # staging pool stayed unbound and the deferred install crashed).
            ops.append(P2POp(
                kind="recv", peer_rank=move.src_rank, expert_id=move.expert_id,
                quant_type=move.quant_type, projection=projection, field=field_name,
                staging_index=staging_index,
                dst_slot=move.dst_slot,
            ))
        if move.kind == MOVE_SWAP:
            if am_dst:
                ops.append(P2POp(
                    kind="send", peer_rank=move.src_rank, expert_id=move.evicted_expert,
                    quant_type=move.quant_type, projection=projection, field=field_name,
                    staging_index=staging_index,
                    src_slot=move.dst_slot,  # evicted lives in the dst slot
                ))
            if am_src:
                ops.append(P2POp(
                    kind="recv", peer_rank=move.dst_rank, expert_id=move.evicted_expert,
                    quant_type=move.quant_type, projection=projection, field=field_name,
                    staging_index=staging_index,
                    dst_slot=move.src_slot,  # evicted lands back in the src slot
                ))
        return ops

    def issue(self, ops: list[P2POp], layer: int | None = None) -> None:
        if self.state != MoveStage.READY or not ops:
            return
        try:
            self._handle = self.comm.issue(ops, layer=layer)
        except Exception:
            # A failed issue must not wedge the state machine: reset so the
            # next step's prepare_layer is accepted (this layer's moves are
            # dropped — bring-up bug B, 11-24: one transient comm error used
            # to cascade into every subsequent step).
            self._pending = []
            self._install_plan = []
            self.state = MoveStage.WAITING
            raise
        self.state = MoveStage.TRANSFERRING

    # -- commit side (forward_end) -------------------------------------------

    def commit_layer(self, layer: int) -> LayerCommitResult:
        """Wait for the transfer, apply HOST tables now, defer device writes.

        Device-side effects (P1 install copies into bank slots + P2 index
        refresh) are queued rather than executed: they must run on the decode
        stream between graph replays (bank reads), i.e. from the driver's
        flush(), not from this (background) thread. Transfers themselves run
        on the backend's dedicated migration stream and overlap decode.
        """
        if self.state != MoveStage.TRANSFERRING:
            raise RuntimeError("commit_layer requires an issued (or empty) transfer.")
        if self._handle is not None:
            try:
                self.comm.wait(self._handle)
            except Exception:
                self._handle = None
                self._pending = []
                self._install_plan = []
                self.state = MoveStage.WAITING
                raise
            self._handle = None
        result = LayerCommitResult(layer=layer)
        self._index_syncs.clear()
        for move in self._pending:
            try:
                self._apply(move, self._index_syncs)
                result.applied.append(move)
            except ValueError:
                result.skipped.append(move)  # rollback: P1 left untouched
        generation = getattr(self.comm, "last_generation", None)
        with self._device_lock:
            if self._install_plan:
                self._pending_installs.append(
                    (layer, [(m, p, e, generation) for (m, p, e) in self._install_plan])
                )
            if self._index_syncs:
                self._pending_index_syncs.update(self._index_syncs)
        self._pending = []
        self._install_plan = []
        self.state = MoveStage.WAITING
        return result

    def drain_device_commits(self, max_layers: int | None = None) -> int:
        """Execute queued device-side commits on the CALLER's stream.

        The driver calls this from flush() (decode stream, between replays):
        install copies read staging written by the migration stream and write
        bank slots the next replay will read — both orderings are only safe
        when the ops are stream-ordered with the replays. ``max_layers``
        spreads one layer's installs per step (amortization, doc 2.5).
        """
        drained = 0
        with self._device_lock:
            while self._pending_installs and (max_layers is None or drained < max_layers):
                layer, plan = self._pending_installs.pop(0)
                if self.install_hook is not None:
                    self.install_hook(layer, plan)
                drained += 1
            index_syncs = sorted(self._pending_index_syncs)
            self._pending_index_syncs.clear()
        if self.device_index_writer is not None:
            for rank, quant_type in index_syncs:
                self.device_index_writer(rank, quant_type)
        # Release staging generations whose installs have drained: batch
        # commit binds one exact-sized pool per cycle — without this the
        # generation map leaks one bundle set per cycle (HBM creep).
        release = getattr(self.comm, "release_staging_before", None)
        if callable(release):
            pending_gens = [
                gen
                for (_layer, plan) in self._pending_installs
                for (_m, _p, _e, gen) in plan
                if gen is not None
            ]
            release(min(pending_gens) if pending_gens else None)
        return drained

    def pending_device_commits(self) -> int:
        with self._device_lock:
            return len(self._pending_installs)

    # -- P1/P2 application ----------------------------------------------------

    def _apply(self, move: ExpertMove, index_syncs: set) -> None:
        if not getattr(move, "apply_mirror", True):
            return  # all-layer units: mirror mutates once, on the final unit
        if self._per_layer:
            # Planning writeback owns per-layer placement mirrors (see
            # __init__). Split-table replica tracking still rides here; swap
            # split maintenance needs the swapped-out expert, which only the
            # mirror mutation knows — skipped along with it (SplitTable is
            # not in the routing hot path).
            if move.kind == MOVE_FILL:
                self._split_add(move.expert_id, move.dst_rank)
            elif move.kind == MOVE_EVICT:
                self._split_remove(move.expert_id, move.dst_rank)
            index_syncs.add((move.dst_rank, move.quant_type))
            return
        table = self._get_placement(0)[move.dst_rank]
        if move.kind == MOVE_EVICT:
            table.evict(move.quant_type, move.dst_slot, move.expert_id)
            self._split_remove(move.expert_id, move.dst_rank)
        elif move.kind == MOVE_FILL:
            table.fill(move.quant_type, move.dst_slot, move.expert_id)
            self._split_add(move.expert_id, move.dst_rank)
        elif move.kind == MOVE_SWAP:
            swapped_out = table.swap(move.quant_type, move.dst_slot, move.expert_id)
            self.placement[move.src_rank].swap(move.quant_type, move.src_slot, move.evicted_expert)
            # split route: primary ownership follows the swap for both experts
            self._split_remove(swapped_out, move.dst_rank)
            self._split_add(swapped_out, move.src_rank)
            self._split_remove(move.expert_id, move.src_rank)
            self._split_add(move.expert_id, move.dst_rank)
        else:
            raise ValueError(f"Unknown move kind {move.kind!r}.")
        index_syncs.add((move.dst_rank, move.quant_type))

    def _split_add(self, expert: int, rank: int) -> None:
        for split in self.split_tables.values():
            if 0 <= expert < split.num_experts and rank not in split.route[expert]:
                split.add_replica(expert, rank)

    def _split_remove(self, expert: int, rank: int) -> None:
        for split in self.split_tables.values():
            if 0 <= expert < split.num_experts and rank in split.route[expert]:
                split.remove_replica(expert, rank)
