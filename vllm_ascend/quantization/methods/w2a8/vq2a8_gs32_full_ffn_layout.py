# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time byte layouts for the mixed W2/W4 complete-FFN kernel.

The checkpoint keeps natural Gate-then-Up rows. Only the resident Gate weight
and table tiles are interleaved; W2 row scales retain their natural row order.
This module deliberately has no torch_npu, vLLM or native-library dependency.
"""

import math

import torch

N_TILE = 32
K_TILE = 16
SCALE_GROUP = 32
FP32_ONE_BITS = 0x3F800000
# Typed spare-slot sentinels for replica mode (R>0): -1 = vq2 spare,
# -2 = mxfp4 spare. Appended after the live prefix (vq2 block first) in
# BankSlotTable.create's tail order; see build_full_ffn_bank.
VQ2_SPARE_SENTINEL = -1
MXFP4_SPARE_SENTINEL = -2
# Asymmetric spare sentinels (P2, 2026-11-30): w13/w2 projections have
# DIFFERENT quant types — needed for ~25% of layers where hot experts
# are (vq2, mxfp4). The bank builder sizes each projection region
# independently to match.
VQ2_MXFP4_SPARE_SENTINEL = -3  # (w13=vq2, w2=mxfp4)
MXFP4_VQ2_SPARE_SENTINEL = -4  # (w13=mxfp4, w2=vq2) — rare, 0% observed
BITMAP_WORD_BITS = 32
SWIGLU_CLIP_LIMIT = 10.0


def swiglu_variant_for_limit(limit):
    """Map the model's clipping semantics to the supported operator variants."""
    limit = 0.0 if limit is None else limit
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit):
        raise ValueError("Complete FFN SwiGLU limit must be a finite non-negative number.")
    if limit == 0:
        return 0
    if limit == SWIGLU_CLIP_LIMIT:
        return 1
    raise ValueError("Grouped FFN supports SwiGLU limit 0 or 10; other limits require an operator extension.")


def pack_precision_bitmap(flags, device):
    words = [0] * ((len(flags) + BITMAP_WORD_BITS - 1) // BITMAP_WORD_BITS)
    for index, flag in enumerate(flags):
        if flag:
            words[index // BITMAP_WORD_BITS] |= 1 << (index % BITMAP_WORD_BITS)
    return torch.tensor(words, dtype=torch.uint32, device=device)


def interleave_gate_up_blocks(value):
    """Interleave the two halves of the first (N32 tile) axis byte-for-byte."""
    blocks = value.shape[0]
    if blocks == 0 or blocks % 2:
        raise ValueError("Complete FFN Gate rows require an even positive number of N32 tiles.")
    return value.reshape(2, blocks // 2, *value.shape[1:]).transpose(0, 1).contiguous().reshape_as(value)


def pack_mxfp4_zn(weight):
    """Convert row-K-packed E2M1 bytes to raw [N/32,K/16,16,16] zN.

    Source bytes pack adjacent K values; destination bytes pack adjacent N rows.
    Integer nibble operations preserve every code, including negative zero. The
    int16 intermediates avoid depending on unsigned-byte arithmetic on the NPU.
    """
    if weight.dtype != torch.uint8 or weight.ndim != 2:
        raise ValueError("Complete FFN MXFP4 weights must be uint8 [N,K/2].")
    rows, half_columns = weight.shape
    columns = half_columns * 2
    if rows < N_TILE or rows % N_TILE or columns < K_TILE or columns % K_TILE:
        raise ValueError("Complete FFN MXFP4 packing requires positive N32/K16 alignment.")
    tiles = weight.reshape(rows // N_TILE, N_TILE, columns // K_TILE, K_TILE // 2).to(torch.int16)
    even_rows, odd_rows = tiles[:, 0::2], tiles[:, 1::2]
    even_k = (even_rows & 15) | ((odd_rows & 15) << 4)
    odd_k = (even_rows >> 4) | (odd_rows & 240)
    return (
        torch.stack((even_k, odd_k), dim=-1)
        .permute(0, 2, 3, 4, 1)
        .contiguous()
        .reshape(rows // N_TILE, columns // K_TILE, K_TILE, N_TILE // 2)
        .to(torch.uint8)
    )


def validate_full_ffn_geometry(gate_spec, down_spec):
    """Reject unsupported shapes before allocating native weight storage."""
    if (
        gate_spec.columns % 64
        or gate_spec.rows % 128
        or down_spec.rows % N_TILE
        or gate_spec.columns <= 0
        or gate_spec.rows <= 0
        or down_spec.rows <= 0
        or down_spec.columns != gate_spec.rows // 2
    ):
        raise ValueError("Complete FFN requires K64, Gate N128, Down N32 and Down K == Gate N/2.")


def validate_full_ffn_spec(layer_spec):
    validate_full_ffn_geometry(layer_spec.specs["gate_up"], layer_spec.specs["down"])
    experts = tuple(layer_spec.expert_ids)
    live = tuple(e for e in experts if e >= 0)
    if live != tuple(sorted(set(live))):
        raise ValueError("Complete FFN resident expert ids must be unique and sorted.")
    spare_count = len(experts) - len(live)
    if spare_count > 0 and spare_count != len(experts) - len(set(live)):
        raise ValueError("Spare slots must all carry the -1 sentinel.")
    for expert in live:
        pair = tuple(layer_spec.quant_types[kind][expert] for kind in ("gate_up", "down"))
        if pair not in (("vq2", "vq2"), ("vq2", "mxfp4"), ("mxfp4", "mxfp4")):
            raise ValueError(f"Complete FFN does not support expert {expert} precision pair {pair}.")


def build_full_ffn_bank(layer, layer_spec, *, swiglu_limit):
    """Pack both projections in one resident-expert order, without requantizing.

    Call only after source-v3 field validation. The returned bank owns newly
    allocated storage, allowing the caller to release every source parameter.
    Precision bitmaps are built once from CPU checkpoint metadata and remain
    on device for the standard grouped operator, including graph replay.
    """
    variant = swiglu_variant_for_limit(swiglu_limit)
    validate_full_ffn_spec(layer_spec)
    experts = tuple(layer_spec.expert_ids)

    device = layer.vq2a8_anchor.device
    # Spare-slot support (79450ab65 approach, restored for replica mode).
    # TYPED sentinels: -1 = vq2 spare, -2 = mxfp4 spare (order: live prefix,
    # then vq2 block, then mxfp4 block — MUST match BankSlotTable.create's
    # spare tail layout, which is the planner's slot numbering). A spare is
    # packed as a byte-level COPY of the first live expert OF THE SAME TYPE,
    # so its packed width matches the future fill resident (the driver's
    # byte-compat gate rejects mismatched installs regardless). routed_ids
    # for spares carry the LAST live id (valid, non-decreasing — the
    # metadata identity-route prefix stays sorted).
    spare_indices = frozenset(i for i, e in enumerate(experts) if e < 0)
    live_count = sum(1 for e in experts if e >= 0)
    # Spare placeholder ids: SYNTHETIC, unique, ascending beyond the live
    # prefix (len(live), len(live)+1, ...) — duplicates of a live id break
    # the routing metadata's strictly-increasing invariant and invalidate
    # EVERY layer's grouped compute (43/43 validity failures, 8-card
    # replica_test2). Synthetic ids sit inside [0, num_experts) and receive
    # zero routed tokens.
    routed_ids = tuple(
        e if e >= 0 else live_count + sum(1 for x in experts[:i] if x < 0)
        for i, e in enumerate(experts)
    )

    def slot_type_of(expert, kind_types, kind=""):
        """Type of a slot's projection, handling symmetric AND asymmetric
        spare sentinels. For asymmetric sentinels (-3/-4), the returned
        type depends on WHICH projection is being queried."""
        if expert == VQ2_SPARE_SENTINEL:
            return "vq2"
        if expert == MXFP4_SPARE_SENTINEL:
            return "mxfp4"
        if expert == VQ2_MXFP4_SPARE_SENTINEL:
            return "vq2" if kind == "gate_up" else "mxfp4"
        if expert == MXFP4_VQ2_SPARE_SENTINEL:
            return "mxfp4" if kind == "gate_up" else "vq2"
        return kind_types[expert]

    bank = {"expert_ids": routed_ids, "spare_indices": spare_indices, "fields": {}}
    for kind, prefix, native_name in (("gate_up", "w13", "gate"), ("down", "w2", "down")):
        spec = layer_spec.specs[kind]
        rows, columns = spec.rows, spec.columns
        quant_types = layer_spec.quant_types[kind]
        typed_slots = {
            quant_type: {expert: slot for slot, expert in enumerate(e for e in experts if e >= 0 and quant_types[e] == quant_type)}
            for quant_type in ("vq2", "mxfp4")
        }
        offsets = [0]
        for expert in experts:
            offsets.append(
                offsets[-1]
                + rows * columns // (2 if slot_type_of(expert, quant_types, kind) == "mxfp4" else 4)
            )
        table_bytes = rows * columns // SCALE_GROUP
        weight = torch.empty(offsets[-1], dtype=torch.uint8, device=device)
        table = torch.empty(len(experts) * table_bytes, dtype=torch.uint8, device=device)
        row_scale = torch.full((len(experts), rows), FP32_ONE_BITS, dtype=torch.int64, device=device)
        flags = tuple(slot_type_of(expert, quant_types, kind) == "mxfp4" for expert in experts)
        # Donor per type = first live expert of that type, as its TYPED
        # parameter slot (the per-type loading arrays are NOT bank-indexed).
        donor_param_slot = {
            q: (
                typed_slots[q][next(e for e in experts if e >= 0 and quant_types[e] == q)]
                if any(e >= 0 and quant_types[e] == q for e in experts)
                else None
            )
            for q in ("vq2", "mxfp4")
        }
        for slot, expert in enumerate(experts):
            if expert < 0:
                # Typed spare: byte-copy the first live expert of the SAME
                # type (kernel sees a normal count-0 group until a fill
                # rewrites the slot with real hot-expert bytes). A rank with
                # NO live expert of that type has no donor parameters — pack
                # zero placeholders of the correct width (the byte-compat
                # gate still validates the install type).
                quant_type = slot_type_of(expert, quant_types, kind)
                source_slot = donor_param_slot[quant_type]
            else:
                quant_type = quant_types[expert]
                source_slot = typed_slots[quant_type][expert]
            has_donor = source_slot is not None
            if quant_type == "vq2":
                if has_donor:
                    packed = getattr(layer, f"{prefix}_packed_zn")[source_slot]
                    source_table = getattr(layer, f"{prefix}_pair_lut")[source_slot]
                    if kind == "gate_up":
                        packed = interleave_gate_up_blocks(packed)
                        source_table = interleave_gate_up_blocks(source_table)
                    row_scale[slot].copy_(getattr(layer, f"{prefix}_row_scale_bits")[source_slot])
                else:
                    packed = torch.zeros(rows * columns // 4, dtype=torch.uint8, device=device)
                    source_table = torch.zeros(table_bytes, dtype=torch.uint8, device=device)
            else:
                if has_donor:
                    packed = pack_mxfp4_zn(getattr(layer, f"{prefix}_mxfp4_weight")[source_slot])
                    source_table = getattr(layer, f"{prefix}_mxfp4_scale")[source_slot]
                    if kind == "gate_up":
                        packed = interleave_gate_up_blocks(packed)
                        source_table = interleave_gate_up_blocks(source_table.reshape(rows // N_TILE, N_TILE, -1))
                else:
                    packed = torch.zeros(rows * columns // 2, dtype=torch.uint8, device=device)
                    source_table = torch.zeros(table_bytes, dtype=torch.uint8, device=device)
            weight[offsets[slot] : offsets[slot + 1]].copy_(packed.reshape(-1))
            table[slot * table_bytes : (slot + 1) * table_bytes].copy_(source_table.reshape(-1))
        bank["fields"].update(
            {f"{native_name}_weight": weight, f"{native_name}_table": table, f"{native_name}_row_scale": row_scale}
        )
        bank[f"{native_name}_w4"] = pack_precision_bitmap(flags, device)
    bank["swiglu_limit"] = 0.0 if swiglu_limit is None else float(swiglu_limit)
    bank["swiglu_variant"] = variant
    return bank
