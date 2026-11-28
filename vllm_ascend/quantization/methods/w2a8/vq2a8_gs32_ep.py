# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Linear placement of complete GS32 experts; matrix dimensions never shard."""

from dataclasses import dataclass

GS32_EP_SIZES = (1, 2, 4, 8)


@dataclass(frozen=True)
class GS32ExpertPlacement:
    ep_size: int
    ep_rank: int
    num_global_experts: int
    num_local_experts: int
    expert_start: int
    global_ids: tuple[int, ...]
    local_ids: tuple[int, ...]


def gs32_expert_placement(expert_ids, num_experts, moe_config=None):
    """Map a global checkpoint inventory into one contiguous local EP range.

    ``num_experts`` is the local capacity supplied by RoutedExperts.create_weights.
    Sparse hash-layer inventories may contribute no resident tensors on a rank.
    Global expert IDs come directly from the source-v3 tensor names.

    Replica mode (path B): the local capacity may exceed the live count by
    the MP-EPLB typed spare budget (R_vq2/R_mx4 // ep_size, same env source
    as the bank build). LIVE experts still occupy the linear range
    [rank*live, (rank+1)*live); spares are appended later at bank packing.
    """
    ep_size = getattr(moe_config, "ep_size", 1)
    ep_rank = getattr(moe_config, "ep_rank", 0)
    global_count = getattr(moe_config, "num_logical_experts", None)
    if global_count is None:
        global_count = getattr(moe_config, "num_experts", num_experts)
    local_capacity = getattr(moe_config, "num_local_experts", num_experts)
    live_count = global_count // ep_size
    spare_budget = 0
    if local_capacity != live_count:
        # Only the MP-EPLB spare budget may grow the capacity (path B).
        try:
            from vllm_ascend.quantization.methods.w2a8.vq2a8_gs32 import _mp_eplb_spare_slots

            spare_budget = sum(_mp_eplb_spare_slots(ep_size))
        except ImportError:
            spare_budget = 0
    if (
        any(type(value) is not int for value in (ep_size, ep_rank, global_count, local_capacity, num_experts))
        or ep_size not in GS32_EP_SIZES
        or not 0 <= ep_rank < ep_size
        or global_count <= 0
        or global_count % ep_size
        or local_capacity not in (live_count, live_count + spare_budget)
        or num_experts != local_capacity
        or getattr(moe_config, "num_experts", global_count) != global_count
    ):
        raise ValueError("GS32 requires consistent linear EP placement with 1, 2, 4 or 8 ranks and no redundancy.")
    ids = tuple(expert_ids)
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(type(expert) is not int or not 0 <= expert < global_count for expert in ids)
    ):
        raise ValueError("Invalid GS32 expert inventory.")
    start = ep_rank * live_count
    global_ids = tuple(expert for expert in ids if start <= expert < start + live_count)
    return GS32ExpertPlacement(
        ep_size,
        ep_rank,
        global_count,
        local_capacity,
        start,
        global_ids,
        tuple(expert - start for expert in global_ids),
    )
