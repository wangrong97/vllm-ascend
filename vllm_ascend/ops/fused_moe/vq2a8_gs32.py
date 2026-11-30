# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Complete GS32 FFN execution over resident mixed W2/W4 expert weights."""

import os

import torch

from vllm_ascend.quantization.methods.w2a8.vq2a8_gs32_contract import gs32_graph_enabled

MAX_GROUPED_EXPERTS = 256  # Imported mixed kernel host validation limit.
DEFAULT_GRAPH_ROW_CAPACITY = 8  # One decode query with top-k up to eight.


def initialize_quantization_validity(runner, *, breakable=False):
    """Bind every GS32 layer to status storage shared by either model runner."""
    runner._quantization_validity = None
    runner._quantization_validity_buffers = ()
    config = runner.vllm_config
    if runner.model_config.quantization != "vq2a8" or not getattr(config.quant_config, "is_gs32", False):
        return
    if breakable and gs32_graph_enabled(config):
        raise ValueError("GS32 full decode graphs require VLLM_USE_BREAKABLE_CUDAGRAPH=0.")
    states = {}
    for module in runner.model.modules():
        weights = getattr(module, "vq2a8_weights", None)
        if weights is None:
            continue
        index = module.vq2a8_layer_index
        if index in states and states[index] is not weights:
            raise RuntimeError(f"Duplicate quantization validity owner for layer {index}.")
        states[index] = weights
    if set(states) != set(config.quant_config.layers):
        raise RuntimeError("Quantization validity must cover every configured expert layer.")
    owners = tuple(states[index] for index in sorted(states))
    if len({id(weights) for weights in owners}) != len(owners):
        raise RuntimeError("Quantization validity owners must be distinct for each expert layer.")
    for weights in owners:
        flag = weights.validity_buffer
        if (
            not isinstance(flag, torch.Tensor)
            or flag.dtype != torch.bool
            or flag.shape != ()
            or flag.device != runner.device
        ):
            raise RuntimeError("Quantization validity requires a device-resident boolean scalar per layer.")
    # Validate all owners before mutating any. Stable views live outside graph
    # pools; zeroing at each forward detects missed writes on graph replay.
    runner._quantization_validity = torch.zeros(len(owners), dtype=torch.bool, device=runner.device)
    runner._quantization_validity_buffers = runner._quantization_validity.unbind()
    for weights, flag in zip(owners, runner._quantization_validity_buffers):
        weights.validity_buffer = flag
        weights.defer_validity = True


def check_quantization_validity(runner):
    """Consume one aggregate device status before sampling, never in capture."""
    validity = getattr(runner, "_quantization_validity", None)
    if validity is not None and not bool(validity.all()):
        # Temporary diagnostics: identify which expert layers failed.
        flags = validity.cpu().tolist()
        failed = [i for i, ok in enumerate(flags) if not ok]
        from vllm.logger import logger
        import traceback

        state = []
        for attr in (
            "num_tokens",
            "num_scheduled_tokens",
            "input_batch.num_tokens",
            "input_batch.num_reqs",
            "is_driver_worker",
        ):
            obj = runner
            for part in attr.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None and not callable(obj):
                state.append(f"{attr}={obj}")
        logger.warning(
            "[gs32-validity] %d/%d expert layers failed: %s | runner: %s | stack: %s",
            len(failed),
            len(flags),
            failed[:20],
            "; ".join(state) if state else "n/a",
            " <- ".join(
                f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno}:{f.name}"
                for f in traceback.extract_stack()[-10:-1]
            ),
        )
        raise RuntimeError("Quantized expert forward failed validity checks.")


class _GroupedFullFFNOps:
    """Thin adapter to the packaged ACLNN operator; no raw launch ABI or plans."""

    def __init__(self, device):
        from vllm_ascend.quantization.vq2a8_gs32_runtime import OPERATOR_NAME, load_grouped_operator

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("Grouped FFN requires an explicit NPU index.")
        with torch.npu.device(self.device):
            load_grouped_operator(torch)
        self.operator = getattr(torch.ops._C_ascend, OPERATOR_NAME.split("::", 1)[1])

    def full_ffn(self, data, scales, counts, bank):
        fields = bank["fields"]
        rows, columns = data.shape
        # These are byte-preserving views, not numerical dtype conversions.
        return self.operator(
            data.view(torch.float8_e4m3fn),
            fields["gate_weight"],
            fields["gate_table"],
            fields["gate_row_scale"].view(torch.uint64),
            fields["down_weight"],
            fields["down_table"],
            fields["down_row_scale"].view(torch.uint64),
            scales.view(torch.float8_e8m0fnu).reshape(rows, columns // 64, 2),
            counts,
            bank["gate_w4"],
            bank["down_w4"],
            bank["swiglu_variant"],
        )

    @staticmethod
    def check_eager():
        capturing = getattr(torch.npu, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            raise RuntimeError("GS32 eager execution cannot run during graph capture.")


class GS32ExpertWeights:
    """Resident mixed expert weights with one complete-FFN compute path."""

    @property
    def ignores_dispatch_padding(self) -> bool:
        """Input quantization masks inactive rows; finish defines output padding."""
        return True

    def __init__(
        self,
        layer,
        layer_spec,
        *,
        graph_enabled=False,
        graph_row_capacity=DEFAULT_GRAPH_ROW_CAPACITY,
        startup_state=None,
        _test_ops=None,
        _test_activation=None,
    ):
        if type(graph_row_capacity) is not int or graph_row_capacity < 1:
            raise ValueError("GS32 graph routed row capacity must be a positive integer.")
        # The serving configuration derives this from the largest decode graph
        # bucket times top-k. It does not limit ordinary eager prefill rows.
        self.graph_row_capacity = graph_row_capacity
        if type(graph_enabled) is not bool:
            raise ValueError("GS32 graph_enabled must be boolean.")
        self.graph_enabled = graph_enabled
        self.activation = _test_activation
        if self.activation is None:
            from vllm_ascend.ops.fused_moe import vq2a8_gs32_activation

            self.activation = vq2a8_gs32_activation
        self.specs = layer_spec.specs
        # Live expert -> slot map only (typed spare sentinels -1/-2 in
        # layer_spec.expert_ids are excluded: they have no logical identity).
        self.expert_slots = {
            expert: slot
            for slot, expert in enumerate(layer_spec.expert_ids)
            if expert >= 0
        }
        self.num_experts = layer.vq2a8_num_experts
        self.allow_padding = getattr(layer, "vq2a8_ep_size", 1) > 1
        self._initialize_full_ffn(layer, _test_ops, startup_state)

    def _initialize_full_ffn(self, layer, test_ops, startup_state):
        from vllm_ascend.ops.fused_moe import vq2a8_gs32_routes

        self.full_ffn_bank = layer.vq2a8_full_ffn_bank
        bank = self.full_ffn_bank
        spare_indices = bank.get("spare_indices", frozenset())
        live_ids = tuple(e for i, e in enumerate(bank["expert_ids"]) if i not in spare_indices)
        if live_ids != tuple(sorted(self.expert_slots)):
            raise ValueError("Full FFN resident expert order does not match the loaded layer.")
        if not 1 <= self.num_experts <= MAX_GROUPED_EXPERTS or len(self.expert_slots) > MAX_GROUPED_EXPERTS:
            raise ValueError("GS32 full_ffn requires 1..256 logical and at most 256 resident experts.")
        if (
            any(type(expert) is not int or not 0 <= expert < self.num_experts for expert in live_ids)
            or tuple(live_ids) != tuple(sorted(set(live_ids)))
        ):
            raise ValueError("Full FFN identity routes require sorted unique resident expert IDs in logical range.")
        if any(
            i in spare_indices and not len(live_ids) <= bank["expert_ids"][i] < len(bank["expert_ids"])
            for i in range(len(bank["expert_ids"]))
        ):
            raise ValueError("Full FFN spare slots must carry unique synthetic IDs beyond the live prefix.")
        self.device = layer.vq2a8_anchor.device
        self.device_router = vq2a8_gs32_routes
        if startup_state is not None:
            startup_state.require_unchanged(startup_state.config)
        self.ops = test_ops if test_ops is not None else _GroupedFullFFNOps(self.device)
        self.defer_validity = False
        self.validity_buffer = torch.zeros((), dtype=torch.bool, device=self.device)
        self.capture_owners = []
        self.full_ffn_submissions = 0  # Python submissions, including capture; not a graph replay counter.
        self.full_ffn_graph_captures = 0
        self.full_ffn_limit = bank["swiglu_limit"]
        self.full_ffn_expert_ids = torch.tensor(bank["expert_ids"], dtype=torch.int64, device=self.device)
        self.full_ffn_logical_slots = torch.full((self.num_experts,), -1, dtype=torch.int64, device=self.device)
        # Spare-slot bookkeeping (79450ab65 restored): spare positions come
        # from the bank builder; expert_ids there carry the safe live
        # placeholder, and logical_slots is written ONLY at live positions —
        # writing the arange over the full (duplicated) id list would point
        # the donor expert's logical route at a spare slot.
        self.full_ffn_spare_indices = frozenset(bank.get("spare_indices", frozenset()))
        if self.expert_slots:
            live_slots = sorted(self.expert_slots.values())
            self.full_ffn_logical_slots[self.full_ffn_expert_ids[live_slots]] = torch.tensor(
                live_slots, dtype=torch.int64, device=self.device
            )
        # Spare slots' synthetic IDs also need logical_slots entries — the
        # metadata kernel's ROUND-TRIP check (back_slot == physical) fails
        # for slot j iff logical_slots[expert_ids[j]] != j. Spare IDs never
        # receive routed tokens (counts stay 0), so these entries only
        # satisfy validation without affecting real routing.
        for spare_slot in self.full_ffn_spare_indices:
            synthetic_id = int(bank["expert_ids"][spare_slot])
            self.full_ffn_logical_slots[synthetic_id] = spare_slot

    def _apply_full_ffn(self, hidden, group_list, group_type, limit, capturing):
        if limit != self.full_ffn_limit:
            raise ValueError("Full FFN SwiGLU limit must match the loaded bank.")
        if group_list.device != self.device:
            group_list = group_list.to(self.device)
        retained = [hidden, group_list] if capturing else None
        if not hidden.shape[0] or not self.expert_slots:
            result = hidden.new_zeros((hidden.shape[0], self.specs["down"].rows))
            status = (group_list == 0).all()
            if not self.allow_padding and hidden.shape[0]:
                status = status & False
            self._accept_validity(status)
            if capturing:
                self.capture_owners.append((*retained, result, status))
            return result
        # Sorted resident IDs and zero counts for every missing logical expert
        # make the dispatched live prefix already match the packed bank order.
        counts, route_flags, route_metadata = self.device_router.prepare_identity_metadata(
            hidden,
            group_list,
            group_type,
            self.full_ffn_expert_ids,
            self.full_ffn_logical_slots,
            allow_padding=self.allow_padding,
            retained=retained,
        )
        data, scales, flags = self.activation.prepare_unchecked(
            hidden, route_flags=route_flags, route_metadata=route_metadata
        )
        output, middle_scales = self.ops.full_ffn(data, scales, counts, self.full_ffn_bank)
        self.full_ffn_submissions += 1
        # Preserve finite-output sanitization and all preparation/scale checks
        # while writing the stable per-layer status directly on device.
        block_flags = self.activation.finish_full_ffn(
            output,
            middle_scales,
            flags,
            route_flags,
            route_metadata,
            self.validity_buffer,
        )
        self._check_validity()
        if capturing:
            self.full_ffn_graph_captures += 1
            self.capture_owners.append(
                (
                    *retained,
                    counts,
                    route_flags,
                    route_metadata,
                    data,
                    scales,
                    flags,
                    middle_scales,
                    output,
                    block_flags,
                    self.validity_buffer,
                )
            )
        # Eager workspaces die here; the current stream/queued launch owns them
        # until completion. Only actual captures retain per-graph storage.
        return output

    def _accept_validity(self, status):
        self.validity_buffer.copy_(status.reshape(()).bool())
        self._check_validity()

    def _check_validity(self):
        if not self.defer_validity and not bool(self.validity_buffer.cpu()):
            raise ValueError("GS32 device preparation or projection failed validity checks.")

    @torch.inference_mode()
    def apply(self, hidden_states, group_list, group_list_type, swiglu_limit):
        limit = 0.0 if swiglu_limit is None else swiglu_limit
        capturing = False
        graph_rows = self.graph_row_capacity
        if self.graph_enabled:
            capture_query = getattr(torch.npu, "is_current_stream_capturing", None)
            capturing = capture_query is not None and capture_query()
            if capturing and not self.defer_validity:
                raise RuntimeError("GS32 whole-graph capture requires a forward owner for deferred validity.")
            if capturing and hidden_states.shape[0] > graph_rows:
                raise RuntimeError(f"GS32 whole-graph execution supports at most {graph_rows} routed rows.")
        else:
            self.ops.check_eager()
        if (
            hidden_states.ndim != 2
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device != self.device
            or hidden_states.shape[1] != self.specs["gate_up"].columns
        ):
            raise ValueError("GS32 expects dispatched resident BF16 [tokens,hidden].")
        if (
            group_list_type not in (0, 1)
            or group_list.ndim != 1
            or group_list.dtype not in (torch.int32, torch.int64)
            or group_list.numel() != self.num_experts
        ):
            raise ValueError("GS32 group_list must have an integer count/prefix for every logical expert.")
        if self.graph_enabled and group_list.device != self.device:
            raise ValueError("GS32 graph group_list must be on the same device as hidden states.")
        if os.environ.get("GS32_DEBUG") and not capturing:
            # Temporary dispatch-input diagnostics (eager only, host sync).
            h = hidden_states.float()
            nan_rows = (~torch.isfinite(h)).any(dim=1)
            gl = group_list.cpu().tolist()
            from vllm.logger import logger as _logger

            _logger.warning(
                "[gs32-apply] rows=%d cols=%d type=%s nan_rows=%d live_sum=%s "
                "counts_head=%s counts_max=%s",
                hidden_states.shape[0], hidden_states.shape[1], group_list_type,
                int(nan_rows.sum()), sum(gl), gl[:6], max(gl) if gl else None,
            )
        return self._apply_full_ffn(hidden_states, group_list, group_list_type, limit, capturing), None
