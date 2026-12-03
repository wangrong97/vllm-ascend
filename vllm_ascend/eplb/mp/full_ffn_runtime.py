# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Production wiring between MP-EPLB and the full-FFN GS32 bank.

The migrator core is transport-agnostic: it emits :class:`P2POp` bundles
(per-field logical names) and calls a ``CommBackend`` plus, on commit, a
``device_index_writer`` hook. This module provides the full-FFN pieces:

``FullFFNBankSlicer``  — map ops to packed bank byte ranges: the complete
FFN bank stores each projection as one flat uint8 weight blob with
per-slot variable-length offsets, one flat table blob with fixed slots and
one row_scale row per slot, so transfers move byte ranges, not tensors.

``FullFFNStaging``     — staging bundles (``options.n_stage``) that receive
incoming bytes; ``install`` copies a staged bundle into its target slot at
commit time (P1 bytes), before index refresh (P2).

``MPRuntime``          — per-rank bridge owning the controller, the layer
registry and the device index sync after each committed layer.
"""

from __future__ import annotations

import logging

import torch

from .migrator import CommBackend, P2POp
from .planner import MOVE_SWAP

logger = logging.getLogger(__name__)

# Old bundle field names -> packed bank member (identity perm: no bytes).
_FIELD_TO_MEMBER = {"packed_zn": "weight", "pair_lut": "table", "row_scale_bits": "row_scale", "perm": None,
                    "mxfp4_weight": "weight", "mxfp4_scale": "table"}
PROJECTION_TO_NATIVE = {"w13": "gate", "w2": "down"}


class FullFFNBankLayout:
    """Host-side byte geometry of one packed full-FFN bank (op2 schema).

    The production ``build_full_ffn_bank`` packs each projection as one flat
    uint8 weight blob with per-slot variable length (vq2 = rows*cols/4 bytes,
    mxfp4 = rows*cols/2), one flat fixed-slot table blob (rows*cols/SCALE_GROUP
    per slot) and one fixed ``[slots, rows]`` int64 row_scale. It does not
    export offsets/geometry, so migration derives them here from the layer
    specs plus the per-slot quant type (driver's global quant map).
    """

    def __init__(self, specs, expert_ids, quant_of, global_ids=None):
        """``quant_of(local_expert_id, projection)`` -> ``"vq2" | "mxfp4"``.

        Types are per-projection (bring-up bug F): w13/w2 mxfp4 sets differ in
        real mixed checkpoints. ``global_ids`` (bank slot order) enables
        ``quant_of_global`` for sizing recv buffers by the arriving expert."""
        from vllm_ascend.quantization.methods.w2a8.vq2a8_gs32_full_ffn_layout import SCALE_GROUP

        self.experts = list(expert_ids)
        self._quant_of = quant_of
        self.offsets: dict[str, list[int]] = {}
        self.rows: dict[str, int] = {}
        self.table_bytes: dict[str, int] = {}
        self.slot_bytes: dict[str, dict[str, int]] = {}
        self._global_of = {g: i for i, g in enumerate(global_ids or [])}
        for kind, native, projection in (
            ("gate_up", "gate", "w13"), ("down", "down", "w2"),
        ):
            spec = specs[kind]
            rows, columns = spec.rows, spec.columns
            offsets = [0]
            for local in self.experts:
                quant = quant_of(local, projection)
                offsets.append(offsets[-1] + rows * columns // (2 if quant == "mxfp4" else 4))
            self.offsets[native] = offsets
            self.rows[kind] = rows
            self.table_bytes[native] = rows * columns // SCALE_GROUP
            self.slot_bytes[native] = {
                quant: rows * columns // (2 if quant == "mxfp4" else 4)
                for quant in ("vq2", "mxfp4")
            }

    def slot_size(self, native: str, slot: int) -> int:
        """Packed byte size of one slot's weight region (baseline types)."""
        offsets = self.offsets[native]
        return offsets[slot + 1] - offsets[slot]

    def quant_of_global(self, global_id: int, projection: str, fallback: str = "vq2") -> str:
        """Arriving expert's per-projection type (pool type as fallback)."""
        local = self._global_of.get(global_id)
        if local is None:
            return fallback
        return self._quant_of(local, projection)


class FullFFNBankSlicer:
    """Resolve migration ops into packed bank slice descriptors."""

    def __init__(self, bank_getter, placement_for_rank, layout_getter, type_getter=None):
        """``bank_getter(layer)`` -> packed bank dict; ``placement_for_rank(rank)``
        -> the host :class:`BankSlotTable` mirror used to locate source slots;
        ``layout_getter(layer)`` -> :class:`FullFFNBankLayout` byte geometry;
        ``type_getter(layer, global_id, projection, fallback)`` -> the GLOBAL
        per-layer type of an arriving foreign expert (bug I: pool-type
        fallback mis-sized asymmetric w2 recv buffers -> 107001)."""
        self._bank_getter = bank_getter
        self._placement_for_rank = placement_for_rank
        self._layout_getter = layout_getter
        self._type_getter = type_getter

    def send_slices(self, layer: int, ops: list[P2POp], rank: int):
        """Outgoing byte ranges for ``expert_id`` resident on ``rank``."""
        bank = self._bank_getter(layer)
        layout = self._layout_getter(layer)
        table = self._placement_for_rank(rank)
        descriptors = []
        for op in ops:
            member = _FIELD_TO_MEMBER.get(op.field)
            if member is None:
                continue
            if op.src_slot is not None:
                # All-layer units re-execute a move whose mirror entry has
                # already moved (bug N): trust the move's resolved slot.
                slot = op.src_slot
            else:
                found = table.slot_of(op.expert_id, op.projection)
                if found is None:
                    raise ValueError(f"send op for absent expert {op.expert_id} on rank {rank}.")
                _qtype, slot = found
            descriptors.append(self._slice(bank, layout, op.projection, member, slot))
        return descriptors

    def recv_shapes(self, layer: int, ops: list[P2POp]):
        """Shape/allocinfo descriptors for staging buffers (one per op),
        sized by each arriving expert's per-projection type (bug F)."""
        layout = self._layout_getter(layer)
        descriptors = []
        for op in ops:
            member = _FIELD_TO_MEMBER.get(op.field)
            if member is None:
                continue
            descriptors.append(self._arriving_shape(layout, op, layer))
        return descriptors

    def bank_device(self, layer: int):
        """Device of the packed bank tensors (staging must live there)."""
        return self._bank_getter(layer)["fields"]["gate_weight"].device

    def _slice(self, bank, layout, projection, member, slot):
        native = PROJECTION_TO_NATIVE[projection]
        fields = bank["fields"]
        if member == "row_scale":
            tensor = fields[f"{native}_row_scale"][slot]
            return {"tensor": tensor, "rows": 1, "bytes": tensor.numel() * tensor.element_size()}
        offsets = layout.offsets[native]
        if member == "weight":
            tensor = fields[f"{native}_weight"][offsets[slot] : offsets[slot + 1]]
            return {"tensor": tensor, "rows": 0, "bytes": offsets[slot + 1] - offsets[slot]}
        table_bytes = layout.table_bytes[native]
        tensor = fields[f"{native}_table"][slot * table_bytes : (slot + 1) * table_bytes]
        return {"tensor": tensor, "rows": 0, "bytes": table_bytes}

    def _shape(self, layout, projection, member, quant_type):
        """Merged FULL-bundle shape: one entry holds weight + table + row_scale
        (single-entry staging, see MigrationExecutor._allocate_staging)."""
        native = PROJECTION_TO_NATIVE[projection]
        rows = layout.rows[{"w13": "gate_up", "w2": "down"}[projection]]
        shape = {
            "rows": 0,
            "cols": rows,
            "weight_bytes": 0,
            "table_bytes": layout.table_bytes[native],
        }
        if member == "weight":
            shape["weight_bytes"] = layout.slot_bytes[native][quant_type]
        return shape

    def _arriving_shape(self, layout, op, layer: int | None = None):
        """Merged bundle shape sized by the arriving expert's own type."""
        shape = self._shape(layout, op.projection, "weight", op.quant_type)
        native = PROJECTION_TO_NATIVE[op.projection]
        if getattr(op, "dst_slot", None) is not None:
            # 2026-12-01: size by the DESTINATION slot's packed bytes. The
            # bitmap gate guarantees source and destination slots pack the
            # same type per projection, so the sender's byte count equals
            # the dst slot size exactly. Sizing via the metadata table (or a
            # multi-slot mirror scan, which can hit a REPLICA slot packed
            # differently from this move's source) disagreed with the real
            # packing — bug O-2 produced 165 undersized buffers in one cycle.
            shape["weight_bytes"] = layout.slot_size(native, op.dst_slot)
            return shape
        if self._type_getter is not None and layer is not None:
            arriving_type = self._type_getter(layer, op.expert_id, op.projection, op.quant_type)
        else:
            arriving_type = layout.quant_of_global(op.expert_id, op.projection, fallback=op.quant_type)
        shape["weight_bytes"] = layout.slot_bytes[native][arriving_type]
        return shape


class FullFFNStaging:
    """Staging bundles for incoming expert bytes, keyed by STAGING INDEX.

    The pool is a per-generation ``{staging_index: entry}`` dict — never a
    positional list. The reserve()/bind path only sees indices where THIS
    rank receives bytes (moves where the rank only sends contribute no recv
    op), so a positional list desynced indices from buffers and randomly
    paired moves with wrong-sized bundles (2026-12-01: 337 oversized + 165
    undersized installs in one cycle). With direct keying, a recv buffer is
    sized by exactly its own move's destination slot.

    Memory: each batch-commit cycle binds one generation (exact-sized);
    generations whose installs have drained are released via
    release_before() — installs pin the generation captured at commit
    (bug J) BY KEY, so releasing older ones cannot reindex anyone.
    """

    def __init__(self, num_stages: int):
        self.num_stages = max(1, int(num_stages))  # legacy solo hint (keyed pool needs no replication)
        self._pool: dict[int, dict[str, torch.Tensor]] = {}
        self._generations: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
        self._gen_counter = 0

    def bind_layer(self, layer: int, indices, shapes, device):
        """Bind ONE generation: ``indices[i]`` (staging index) maps to
        ``shapes[i]``. Rebinding replaces the current pool — installs from
        earlier batches read their own pinned generation by key."""
        if len(indices) != len(shapes):
            raise ValueError("staging bind: indices/shapes length mismatch")

        def _entry(shape):
            # Full bundle entry: all three members always present (the
            # executor stages whole bundles, mixed vq2/mxfp4 alike).
            return {
                "weight": torch.empty(shape["weight_bytes"], dtype=torch.uint8, device=device),
                "table": torch.empty(shape["table_bytes"], dtype=torch.uint8, device=device),
                "row_scale": torch.empty(shape["cols"], dtype=torch.int64, device=device),
            }

        pool = {int(index): _entry(shape) for index, shape in zip(indices, shapes)}
        self._gen_counter += 1
        self._generations[self._gen_counter] = pool
        self._pool = pool

    def current_generation(self) -> int:
        return self._gen_counter

    def slot(self, layer: int, staging_index: int, generation: int | None = None):
        pool = self._generations.get(generation) if generation is not None else self._pool
        return pool.get(int(staging_index)) if pool else None

    def has_binding(self) -> bool:
        """Whether ANY generation is bound (2026-12-01).

        Replaces the old ``slot(layer, 0) is not None`` probe, which assumed
        index 0 always exists — a positional-list artifact. With the keyed
        pool a rank whose recv set starts at index 3 has no index-0 entry,
        and the probe misreported "unbound", re-binding per issue and
        CLOBBERING the batch-wide pool (632 skipped installs)."""
        return bool(self._generations)

    def release_before(self, generation: int | None = None) -> None:
        """Drop generations strictly older than ``generation`` (default:
        current). Installs read their pinned generation BY KEY, so releasing
        consumed generations cannot reindex anyone. The caller passes the
        oldest generation still referenced by pending installs (or nothing
        when everything has drained)."""
        floor = self._gen_counter if generation is None else int(generation)
        for gen in [g for g in self._generations if g < floor]:
            del self._generations[gen]

    def install(self, layer: int, staging_index: int, bank, layout, projection: str, slot: int,
                generation: int | None = None):
        """P1: copy one staged bundle into its target packed slot."""
        staged = self.slot(layer, staging_index, generation)
        if staged is None:
            # Released generation or an index this rank never receives into:
            # skipping loudly is the safe answer (the slot keeps its bytes).
            logger.error(
                "[mp-eplb] install skipped: no staging entry (released gen or send-only index) "
                "layer=%s proj=%s slot=%d gen=%s entry=%d",
                layer, projection, slot, generation, staging_index,
            )
            return
        native = PROJECTION_TO_NATIVE[projection]
        offsets = layout.offsets[native]
        table = bank["fields"][f"{native}_table"]
        table_bytes = layout.table_bytes[native]
        for member, tensor in staged.items():
            if member == "row_scale":
                bank["fields"][f"{native}_row_scale"][slot].copy_(tensor)
            elif member == "weight":
                target = bank["fields"][f"{native}_weight"]
                dst = target[offsets[slot] : offsets[slot + 1]]
                # Staging entries are sized by element-wise max across moves
                # (grow-rebind), so the buffer may be LARGER than this slot's
                # packed region: copy exactly the slot-sized prefix (bug K).
                if tensor.numel() < dst.numel():
                    # Underrun = staged bytes smaller than the slot's packed
                    # region (type-model drift). Skip THIS member loudly: the
                    # slot keeps its previous bytes (routing remap will not
                    # flip for a poisoned move once observed globally) but
                    # serving survives — bring-up forensics live in the log.
                    logger.error(
                        "[mp-eplb] install underrun (skipped member): layer=%s proj=%s "
                        "slot=%d dst=%d src=%d",
                        layer, projection, slot, dst.numel(), tensor.numel(),
                    )
                    continue
                dst.copy_(tensor[: dst.numel()])
            elif member == "table":
                dst = table[slot * table_bytes : (slot + 1) * table_bytes]
                if dst.numel() != tensor.numel():  # bring-up forensics (bug K)
                    logger.error(
                        "[mp-eplb] install size mismatch (table): layer=%s proj=%s slot=%d "
                        "dst=%d src=%d table_bytes=%d",
                        layer, projection, slot, dst.numel(), tensor.numel(), table_bytes,
                    )
                # Prefix-safe: the recv fills the buffer's prefix with the
                # sender's actual bytes; oversized entries (grow-rebind max)
                # carry correct data in dst.numel() prefix, garbage beyond.
                n = min(dst.numel(), tensor.numel())
                dst[:n].copy_(tensor[:n])


class HCCLCommBackend(CommBackend):
    """Issue bundle-slice transfers over HCCL batch isend/irecv on a
    dedicated migration stream (overlapped with decode).

    Conforms to :class:`CommBackend`: one ``issue(ops, layer=...)`` call per
    layer with rank-relative ops (sends resolved against this rank's bank via
    the slicer, recvs into staging entries). Staging buffers are bound lazily
    on the first transfer that touches each layer.

    Stream discipline (inter-stream overlap, doc 2.5):

    - transfers run on ``self._stream`` — sends only READ bank bytes (decode
      replays read them too; reader/reader is safe), recvs write staging that
      only this backend touches → fully overlapped with decode;
    - ``last_done_event()`` is recorded on the migration stream after each
      ``wait()`` completes; the decode-stream drain waits it before copying
      staging into bank slots (writer/writer ordering);
    - ``before_issue(stream=None)`` lets the caller make the migration stream
      wait for the decode stream's install event, so the next cycle's sends
      observe post-install bank bytes.
    """

    def __init__(self, group, slicer: FullFFNBankSlicer, staging: FullFFNStaging, rank: int):
        self._group = group
        self._slicer = slicer
        self._staging = staging
        self._rank = rank
        self._stream = None
        self._done_event = None
        self.last_generation = None  # staging pool generation of the last issue

    def _migration_stream(self, device):
        if self._stream is None:
            self._stream = torch.npu.Stream(device=device)
        return self._stream

    def before_issue(self, event=None) -> None:
        """Order the migration stream after a decode-stream install event."""
        if event is not None and self._stream is not None:
            event.wait(self._stream)

    def last_done_event(self):
        """Event recorded on the migration stream after the last wait()."""
        return self._done_event

    def release_staging_before(self, generation: int | None = None) -> None:
        """Drop staging generations strictly older than ``generation``.

        The executor calls this after device-side drains: consumed installs
        no longer read their pinned generation's buffers, and without the
        release every batch-commit cycle would leak one exact-sized pool."""
        self._staging.release_before(generation)

    def issue(self, ops, *, layer: int | None = None):
        import torch.distributed as dist

        if layer is None:
            raise ValueError("HCCLCommBackend.issue requires the migrating layer.")
        send_ops = [
            op for op in ops
            if op.kind == "send" and _FIELD_TO_MEMBER.get(op.field) is not None
        ]
        recv_ops = [
            op for op in ops
            if op.kind == "recv" and _FIELD_TO_MEMBER.get(op.field) is not None
        ]
        self._ensure_staging_bound(layer, recv_ops)
        self.last_generation = self._staging.current_generation()
        device = self._slicer.bank_device(layer)
        stream = self._migration_stream(device)
        p2p = []
        for descriptor, op in zip(self._slicer.send_slices(layer, send_ops, self._rank), send_ops):
            view = descriptor["tensor"].contiguous()
            p2p.append(dist.P2POp(dist.isend, view, op.peer_rank, self._group))
        for op in recv_ops:
            member = _FIELD_TO_MEMBER.get(op.field)
            if member is None:
                continue
            staged = self._staging.slot(layer, op.staging_index)
            if staged is None:
                raise ValueError(f"No staging entry {op.staging_index} bound for layer {layer}.")
            target = staged.get("row_scale") if member == "row_scale" else staged.get(member)
            p2p.append(dist.P2POp(dist.irecv, target, op.peer_rank, self._group))
        if not p2p:
            return None
        with torch.npu.stream(stream):
            return dist.batch_isend_irecv(p2p)

    def reserve(self, entries: int, per_layer_recv_ops: list) -> None:
        """Pre-bind the shared staging pool for a whole batch of layers.

        Aggregates shapes across ALL batch layers (they share bank geometry,
        so one template list suffices) and grows the pool replication to
        hold ``entries`` distinct bundle entries — one per staged (move,
        projection) of the batch, mapped by direct index.
        """
        if not per_layer_recv_ops:
            return
        aggregated: dict[int, dict[str, int]] = {}
        first_layer = None
        for layer, recv_ops in per_layer_recv_ops:
            if first_layer is None:
                first_layer = layer
            for op, shape in zip(recv_ops, self._slicer.recv_shapes(layer, recv_ops)):
                entry = aggregated.setdefault(
                    op.staging_index, {"rows": 0, "cols": 0, "weight_bytes": 0, "table_bytes": 0}
                )
                for key in entry:
                    entry[key] = max(entry[key], shape.get(key, 0))
        if first_layer is None or not aggregated:
            return
        indices = sorted(aggregated)
        shapes = [aggregated[index] for index in indices]
        device = self._slicer.bank_device(first_layer)
        self._staging.bind_layer(first_layer, indices, shapes, device)

    def _ensure_staging_bound(self, layer: int, recv_ops: list[P2POp]) -> None:
        # Keyed-pool guard (2026-12-01): skip only when the CURRENT pool
        # already covers EVERY recv index of this issue. The old
        # ``slot(layer, 0) is not None`` probe assumed index 0 exists — a
        # positional-list artifact that misreported "unbound" for rank-local
        # index sets (re-binding per issue clobbered the batch pool: 632
        # skipped installs); a bare has-binding check equally BREAKS solo
        # mode, where each layer's index set differs and must rebind.
        if not recv_ops or all(
            self._staging.slot(layer, op.staging_index) is not None for op in recv_ops
        ):
            return
        descriptors = self._slicer.recv_shapes(layer, recv_ops)
        aggregated: dict[int, dict[str, int]] = {}
        for op, shape in zip(recv_ops, descriptors):
            entry = aggregated.setdefault(
                op.staging_index, {"rows": 0, "cols": 0, "weight_bytes": 0, "table_bytes": 0}
            )
            for key in entry:
                entry[key] = max(entry[key], shape.get(key, 0))
        indices = sorted(aggregated)
        shapes = [aggregated[index] for index in indices]
        device = self._slicer.bank_device(layer)
        self._staging.bind_layer(layer, indices, shapes, device)

    def wait(self, handle) -> None:
        for req in handle or ():
            req.wait()
        if self._stream is not None:
            if self._done_event is None:
                self._done_event = torch.npu.Event()
            self._done_event.record(self._stream)


class MPRuntime:
    """Per-rank bridge: controller <-> GS32ExpertWeights layers."""

    def __init__(self, options, layers, *, ep_size: int, ep_rank: int, quant_types, comm=None,
                 quant_types_per_layer=None):
        from .controller import MPEplbController

        first = next(iter(layers.values()))
        self.layers = layers
        # LOGICAL expert count for the controller — NOT the physical capacity.
        # first.num_experts includes spare tail slots (e.g., 70 with R>0 on
        # EP4); the controller must see the LIVE count (64) so its placement
        # table lives at [0,64) and appends spares at [64, 64+spares).
        spare_per_rank = sum(v // ep_size for v in options.replica_slots.values())
        logical_total = (first.num_experts - spare_per_rank) * ep_size
        self.controller = MPEplbController(
            options,
            num_experts=logical_total,
            ep_size=ep_size,
            ep_rank=ep_rank,
            quant_types=quant_types,
            num_layers=len(layers),
            comm=comm,
            quant_types_per_layer=quant_types_per_layer,
        )
        self.controller.executor.device_index_writer = self._sync_device_indexes
        # Local-slot -> global-expert mapping per layer (identical across
        # layers under the linear baseline; rebuilt on commit via the host
        # mirror). Needed because moe_load is indexed by LOCAL slot while the
        # controller's window is keyed by GLOBAL logical expert id.
        self._local_to_global: dict[int, list[int]] = {
            layer: [g for g, _s in sorted(weights.expert_slots.items(), key=lambda kv: kv[1])]
            for layer, weights in layers.items()
        }

    def _sync_device_indexes(self, rank: int, quant_type: str | None = None) -> None:
        """Rebuild device index tensors from the host placement mirror (P2).

        The production bank/index tensors speak LOCAL expert ids under the
        linear baseline while the controller placement speaks GLOBAL ids, so
        a non-linear placement cannot be expressed here yet (#5: dispatcher
        expert_map wiring). Writes are bounded and skipped with a loud log
        instead of crashing — bring-up traffic must not take down serving.
        """
        if rank != self.controller.ep_rank:
            return
        table = self.controller.placement[rank]
        warned = False
        for weights in self.layers.values():
            num_local_ids = weights.full_ffn_logical_slots.numel()
            weights.full_ffn_expert_ids.fill_(-1)
            weights.full_ffn_logical_slots.fill_(-1)
            resident_mask = getattr(weights, "resident_mask", None)
            if resident_mask is not None:
                resident_mask.fill_(False)
            for qtype in ("vq2", "mxfp4"):
                for slot, expert in enumerate(table.slots[("w13", qtype)]):
                    if expert < 0:
                        continue
                    if expert >= num_local_ids:
                        if not warned:
                            logger.warning(
                                "[mp-eplb] P2 sync: global expert %d outside local id space "
                                "(%d) — device index update requires #5 global-id routing; "
                                "leaving bank indexes at the linear baseline", expert, num_local_ids,
                            )
                            warned = True
                        continue
                    weights.full_ffn_expert_ids[slot] = expert
                    weights.full_ffn_logical_slots[expert] = slot
                    if resident_mask is not None:
                        resident_mask[expert] = True

    def enable_real_migration(self, group, bank_getter, layout_getter, type_getter=None) -> None:
        """Swap the executor onto the HCCL backend + staging install path.

        ``bank_getter(layer)`` returns the packed full-FFN bank dict of that
        local layer; ``layout_getter(layer)`` its :class:`FullFFNBankLayout`;
        ``type_getter(layer, global_id, projection, fallback)`` resolves the
        per-layer type of foreign arriving experts.
        """
        self._migration_staging = FullFFNStaging(self.controller.options.staging_buffers)
        slicer = FullFFNBankSlicer(
            bank_getter, lambda rank: self.controller.placement[rank], layout_getter,
            type_getter=type_getter,
        )
        self._migration_layout_getter = layout_getter
        self.controller.executor.comm = HCCLCommBackend(
            group, slicer, self._migration_staging, self.controller.ep_rank
        )
        self.controller.executor.rank = self.controller.ep_rank
        self.controller.executor.install_hook = self._install_moves

    def _install_moves(self, layer: int, install_plan) -> None:
        """P1: copy staged bundles into their target bank slots at commit."""
        weights = self.layers.get(layer)
        staging = getattr(self, "_migration_staging", None)
        layout_getter = getattr(self, "_migration_layout_getter", None)
        if weights is None or staging is None or layout_getter is None:
            return
        bank = weights.full_ffn_bank
        layout = layout_getter(layer)
        my_rank = self.controller.ep_rank
        for move, projection, entry, generation in install_plan:
            if move.dst_rank == my_rank:
                arriving, target_slot = move.expert_id, move.dst_slot
            elif move.kind == MOVE_SWAP and move.src_rank == my_rank:
                arriving, target_slot = move.evicted_expert, move.src_slot
            else:
                continue
            staged = staging.slot(layer, entry, generation)
            native = PROJECTION_TO_NATIVE[projection]
            slot_size = layout.slot_size(native, target_slot)
            staged_size = staged["weight"].numel() if staged is not None and staged.get("weight") is not None else None
            if staged_size is not None and staged_size < slot_size:
                # UNDERRUN: the buffer cannot cover the slot's packed bytes —
                # copying would truncate; SKIP and keep the previous bytes
                # (loudly flagged). Should not fire since recv sizing reads
                # the dst slot directly (2026-12-01); last-line guard.
                logger.error(
                    "[mp-eplb] install UNDERRUN, SKIPPED: layer=%d proj=%s kind=%s arriving=%d "
                    "slot=%d slot_size=%d staged=%d gen=%s entry=%d",
                    layer, projection, move.kind, arriving, target_slot, slot_size,
                    staged_size, generation, entry,
                )
                continue
            if staged_size is not None and staged_size > slot_size:
                # Oversized staging entry (grow-rebind positional max across
                # cycles): BENIGN — the recv filled the buffer's prefix with
                # the sender's actual bytes, and install copies exactly that
                # prefix. Telemetry only.
                logger.warning(
                    "[mp-eplb] install oversized entry (prefix copy): layer=%d proj=%s kind=%s "
                    "slot=%d slot_size=%d staged=%d gen=%s entry=%d",
                    layer, projection, move.kind, target_slot, slot_size, staged_size,
                    generation, entry,
                )
            staging.install(layer, entry, bank, layout, projection, target_slot, generation)

    def on_step_end(self) -> None:
        """Feed per-layer logical row counters, then advance the slow ring.

        Local ``moe_load`` rows are indexed by LOCAL slot; translate to GLOBAL
        logical expert ids via ``expert_slots`` before recording (the original
        ``enumerate`` version wrongly reported every rank's experts as 0..N).
        """
        window = {}
        for layer, weights in self.layers.items():
            if weights.moe_load is None:
                continue
            rows = weights.moe_load.tolist()
            global_ids = self._local_to_global[layer]
            window[layer] = {global_ids[i]: rows[i] for i in range(len(rows)) if i < len(global_ids)}
            weights.moe_load.zero_()
        for layer, rows in window.items():
            self.controller.record_step({expert: {layer: count} for expert, count in rows.items()})
        self.controller.on_step_end()

    def stacked_local_loads(self) -> "torch.Tensor | None":
        """Stack every layer's local moe_load into one [num_layers, local] tensor.

        Batches the per-layer device buffers so the driver can ship the whole
        window with a single collective instead of one sync per layer.
        Returns None when accounting is disabled (moe_load is None).
        """
        bufs = [w.moe_load for w in self.layers.values() if w.moe_load is not None]
        if not bufs:
            return None
        stacked = torch.stack(bufs)
        for w in self.layers.values():
            if w.moe_load is not None:
                w.moe_load.zero_()
        return stacked

    def feed_global_window(self, global_rows: "list[list[int]]") -> None:
        """Feed one stacked window of GLOBAL per-expert rows into the controller.

        ``global_rows[layer][global_expert] = rows`` — typically produced by
        all-gathering ``stacked_local_loads()`` across the EP group.
        """
        for layer, rows in enumerate(global_rows):
            self.controller.record_step(
                {expert: {layer: count} for expert, count in enumerate(rows) if count > 0}
            )
        self.controller.on_step_begin()
        self.controller.on_step_end()
