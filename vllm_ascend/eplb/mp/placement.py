# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Placement truth for mixed-precision EPLB (host-side mirror).

``BankSlotTable`` is the host mirror of the device-side truth
(``expert_ids_tensor / logical_slots / resident_mask``). Bank capacity is
fixed at startup (active experts + spare replica slots, per quant type) and
never changes at runtime (design doc D / invariant I3), so every move only
rewrites *values*, never shapes.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cost_model import QUANT_TYPES

EMPTY_SLOT = -1


@dataclass
class BankSlotTable:
    """Per-(projection, quant_type) slot occupancy of one rank and layer.

    ``slots[(proj, qtype)]`` is a list of length ``capacity`` whose entry is a
    global logical expert id or ``EMPTY_SLOT``; entries are unique per bank
    (one logical expert at most one slot per rank, invariant I1/C6).
    """

    num_experts: int
    ep_size: int
    ep_rank: int
    capacity: dict[str, int]
    slots: dict[tuple[str, str], list[int]]
    # Per-projection expert types (bring-up bug G, 11-25): real mixed
    # checkpoints assign w13/w2 types independently, so an expert may live in
    # (w13, vq2) and (w2, mxfp4) at the SAME bank slot index.
    type_of: dict[str, dict[int, str]]
    # Fixed per-slot (w13, w2) byte-type pair from the packed baseline;
    # spare tail slots are typed symmetrically by their spare pool.
    slot_types: list[tuple[str, str]]

    @classmethod
    def create(
        cls,
        local_experts: list[int],
        quant_types: dict[str, dict[int, str]],
        num_experts: int,
        ep_size: int,
        ep_rank: int,
        spare_slots: dict[str, int],
    ) -> "BankSlotTable":
        """Build the linear baseline with spare tail slots (doc 2.5-D).

        ``quant_types[kind][expert]`` follows ``VQ2A8LayerSpec.quant_types``
        and may differ per projection; ``spare_slots[qtype]`` is the per-rank
        replica budget for that type.
        """
        slots: dict[tuple[str, str], list[int]] = {}
        capacity: dict[str, int] = {}
        # Bank-aligned layout (bug G): the packed bank uses ONE slot index per
        # expert for BOTH projections, sized by that expert's per-projection
        # types. Type-partitioned active lists would misalign asymmetric
        # experts' w13/w2 indices, so every table spans the full bank length
        # and each expert is placed at its bank index in its own-type tables.
        order = sorted(local_experts)
        total = len(order) + sum(spare_slots.values())
        for kind in ("w13", "w2"):
            for qtype in QUANT_TYPES:
                slots[(kind, qtype)] = [EMPTY_SLOT] * total
                capacity[qtype] = max(
                    capacity.get(qtype, 0),
                    sum(1 for e in order if quant_types[kind][e] == qtype)
                    + spare_slots.get(qtype, 0),
                )
        slot_types: list[tuple[str, str]] = []
        for expert in order:
            slot_types.append((quant_types["w13"][expert], quant_types["w2"][expert]))
        spare_index = len(order)
        # Symmetric spares: (vq2,vq2) or (mxfp4,mxfp4)
        for qtype in QUANT_TYPES:
            for _ in range(spare_slots.get(qtype, 0)):
                slot_types.append((qtype, qtype))
                spare_index += 1
        # Asymmetric spares (P2): (vq2,mxfp4) or (mxfp4,vq2)
        for _ in range(spare_slots.get("vq2mx4", 0)):
            slot_types.append(("vq2", "mxfp4"))
            spare_index += 1
        for _ in range(spare_slots.get("mx4vq2", 0)):
            slot_types.append(("mxfp4", "vq2"))
            spare_index += 1
        for index, expert in enumerate(order):
            slots[("w13", quant_types["w13"][expert])][index] = expert
            slots[("w2", quant_types["w2"][expert])][index] = expert
        return cls(
            num_experts=num_experts,
            ep_size=ep_size,
            ep_rank=ep_rank,
            capacity=capacity,
            slots=slots,
            type_of=quant_types,
            slot_types=slot_types,
        )

    # -- queries -----------------------------------------------------------

    def active(self, proj: str, qtype: str) -> list[int]:
        return [e for e in self.slots[(proj, qtype)] if e != EMPTY_SLOT]

    def slot_of(self, expert: int, proj: str = "w13") -> tuple[str, int] | None:
        """Locate ``expert``; both projections host it in the same-type bank."""
        for qtype in QUANT_TYPES:
            table = self.slots[(proj, qtype)]
            if expert in table:
                return qtype, table.index(expert)
        return None

    def quant_type_of(self, expert: int) -> str | None:
        found = self.slot_of(expert)
        return found[0] if found else None

    def resident_of_slot(self, slot: int) -> int | None:
        """Global expert occupying bank ``slot`` (both projections agree)."""
        for qtype in QUANT_TYPES:
            e = self.slots[("w13", qtype)][slot]
            if e != EMPTY_SLOT:
                return e
        return None

    def residents(self) -> list[int | None]:
        """Per-slot residents (None where vacant); length = bank capacity."""
        return [self.resident_of_slot(i) for i in range(len(self.slot_types))]

    def expert_fits(self, slot: int, expert: int) -> bool:
        """Whether ``expert`` can be installed into bank ``slot`` without
        repacking: the slot's FIXED (w13, w2) byte-type pair (from the packed
        baseline) must equal the expert's own per-projection types. Used by
        the type-aware planner to propose only installable swaps."""
        own = (self.type_of["w13"].get(expert, "vq2"), self.type_of["w2"].get(expert, "vq2"))
        return self.slot_types[slot] == own

    def vacant(self, slot: int) -> bool:
        """A bank slot is free iff BOTH projections' tables are empty there."""
        return all(
            self.slots[(proj, qtype)][slot] == EMPTY_SLOT
            for proj in ("w13", "w2") for qtype in QUANT_TYPES
        )

    def free_slots(self, qtype: str, proj: str = "w13") -> list[int]:
        """Vacant slots whose packed byte pair is symmetric ``(qtype, qtype)``,
        i.e. usable by a same-type replica without repacking."""
        return [
            i for i in range(len(self.slot_types))
            if self.vacant(i) and self.slot_types[i] == (qtype, qtype)
        ]

    def bytes_used(self, nbytes_of) -> int:
        """Sum bundle bytes of active slots (staging added by the caller)."""
        total = 0
        seen: set[int] = set()
        for (proj, qtype), table in self.slots.items():
            if proj != "w13":
                continue
            for e in table:
                if e != EMPTY_SLOT and e not in seen:
                    seen.add(e)
                    total += nbytes_of(e, qtype)
        return total

    # -- mutations (value-only, shape-preserving; P2 commit side) ----------

    def _w2_home(self, expert: int, slot: int) -> tuple[str, list[int]]:
        """Locate ``expert``'s w2 table entry (own type, same slot index).

        The packed bank uses ONE slot index per expert for both projections,
        but the expert's w2 pool is its own w2 type's table (asymmetric
        mixed-precision checkpoints, bug G)."""
        found = self.slot_of(expert, "w2")
        if found is None:
            raise ValueError(f"expert {expert} absent from w2 tables.")
        q2, slot2 = found
        if slot2 != slot:
            raise ValueError(
                f"w2 slot {slot2} of expert {expert} disagrees with bank slot {slot}."
            )
        return q2, self.slots[("w2", q2)]

    def swap(self, qtype: str, slot: int, incoming_expert: int) -> int:
        """Exchange the expert at ``slot`` with ``incoming_expert`` (both
        projections, per-projection typing); returns the swapped-out expert.

        When the incoming expert already lives on this rank (same-rank swap),
        ONE call performs the full exchange — the outgoing expert lands in
        the incoming's previous slot. Cross-rank swaps call this once per
        endpoint (the incoming is foreign there, prior home is None).

        Byte compatibility: a packed slot's regions are sized by its baseline
        type pair, so the incoming expert must share the outgoing's types —
        mismatched pairs raise and the migrator records the move as skipped."""
        old = self.slots[("w13", qtype)][slot]
        if old == EMPTY_SLOT:
            raise ValueError(f"swap needs an active slot, slot {slot} is empty.")
        q2_old, w2_table = self._w2_home(old, slot)
        if self.type_of["w2"].get(incoming_expert) not in (None, q2_old):
            raise ValueError(
                f"swap byte-incompatible: w2 type of {incoming_expert} "
                f"({self.type_of['w2'][incoming_expert]}) != slot's ({q2_old})."
            )
        # Resolve the incoming's prior home BEFORE mutating (slot_of would
        # otherwise find the freshly written copy first).
        prior = self.slot_of(incoming_expert, "w13")
        prior_w2 = self._w2_home(incoming_expert, prior[1]) if prior is not None else None
        self.slots[("w13", qtype)][slot] = incoming_expert
        w2_table[slot] = incoming_expert
        if prior is not None and prior != (qtype, slot) and prior_w2 is not None:
            q_prior, idx_prior = prior
            self.slots[("w13", q_prior)][idx_prior] = old
            prior_w2[1][idx_prior] = old
        return old

    def fill(self, qtype: str, slot: int, expert: int) -> None:
        pair = (self.type_of["w13"].get(expert, qtype), self.type_of["w2"].get(expert, qtype))
        if pair != self.slot_types[slot]:
            # The packed slot's byte regions are sized by its baseline type
            # pair; only experts sharing the pair can land without repacking.
            raise ValueError(
                f"fill byte-incompatible: expert {expert} types {pair} != "
                f"slot {slot} packed {self.slot_types[slot]}."
            )
        if not self.vacant(slot):
            raise ValueError(f"fill into occupied slot {slot}.")
        slots_w13 = self.slots[("w13", pair[0])]
        slots_w2 = self.slots[("w2", pair[1])]
        slots_w13[slot] = expert
        slots_w2[slot] = expert

    def evict(self, qtype: str, slot: int, expert: int) -> None:
        self.slots[("w13", qtype)][slot] = EMPTY_SLOT
        _q2, w2_table = self._w2_home(expert, slot)
        w2_table[slot] = EMPTY_SLOT

    # -- device index materialization --------------------------------------

    def device_index(self, qtype: str) -> tuple[list[int], list[int], list[bool]]:
        """(expert_ids_tensor, logical_slots, resident_mask) for one bank type.

        ``logical_slots``/``resident_mask`` cover all logical experts; empty
        tail slots carry the ``EMPTY_SLOT`` sentinel in expert_ids.
        """
        expert_ids = list(self.slots[("w13", qtype)])
        logical = [EMPTY_SLOT] * self.num_experts
        mask = [False] * self.num_experts
        for e in expert_ids:
            if e != EMPTY_SLOT:
                logical[e] = self.slots[("w13", qtype)].index(e)
                mask[e] = True
        return expert_ids, logical, mask

    def expert_map(self, global_to_local: dict[int, dict[int, int]]) -> None:
        """No-op placeholder kept for interface parity with upstream EPLB."""
        return None


def build_linear_baseline(
    num_experts: int,
    ep_size: int,
    ep_rank: int,
    quant_types: dict[str, dict[int, str]],
    spare_slots: dict[str, int],
) -> BankSlotTable:
    """Linear interval placement [rank*L, (rank+1)*L) plus spare tail slots."""
    if num_experts % ep_size:
        raise ValueError("Logical expert count must divide ep_size (E4).")
    local_count = num_experts // ep_size
    start = ep_rank * local_count
    local_experts = list(range(start, start + local_count))
    return BankSlotTable.create(
        local_experts, quant_types, num_experts, ep_size, ep_rank, spare_slots
    )
