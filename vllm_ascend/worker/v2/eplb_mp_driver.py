# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner wiring for mixed-precision EPLB (plan + real migration, async).

The MP-EPLB stack (``vllm_ascend.eplb.mp``) ships the controller, planner and
migrator, but nothing drives them during serving. This module is the bridge:

- ``create_mp_eplb_driver`` is called once after ``load_model`` when the
  ``MP_EPLB_MODE`` environment variable selects a dynamic mode;
- ``MpEplbDriver.flush()`` is called once per executed step on the main
  thread. It only submits two asynchronous device ops (stack + zero) and one
  event record, then hands the staged tensor to a background worker — the
  main thread never synchronizes with the device here.

The background worker mirrors upstream vLLM's EPLB async_worker pattern: a
daemon thread owning a dedicated NPU stream performs the D2H copy into a
pinned staging buffer (waiting on the decode-stream event, not blocking it),
builds the python window and advances the controller slow ring — all off the
serving hot path.

Load accounting on the op2 GS32 architecture: ``GS32ExpertWeights`` no longer
carries an EPLB switch, so the driver injects it — each layer gets a
``moe_load`` device buffer and its ``apply`` is wrapped with the counter
update. The counter is a plain torch op on the forward path, so it is
captured into decode graphs and replays with them.

Real weight migration is the only mode: every heat window is planned and
the moves are staged/installed (bring-up caveat: dispatch routing #5 and
vacated-slot semantics #3 are not wired yet, so outputs during migration
are incorrect — run on throwaway traffic until they land).
"""

from __future__ import annotations

import json
import os
import queue
import threading

import torch

from vllm.logger import logger


def scatter_local_to_global_cpu(
    global_cpu: torch.Tensor, local_cpu: torch.Tensor, scatter_index=None, start: int = 0
) -> None:
    """CPU-side scatter of one rank's local window into the global layout.

    Baseline-style control plane (bring-up 11-27 wedge fix): window
    aggregation runs on gloo/CPU tensors, physically disjoint from the HCCL
    links the decode-stream graph all2all uses, so no stream/ordering
    interaction is possible. ``scatter_index`` maps local slot -> LOGICAL
    expert under the live placement mirror (None -> linear positional slice).
    """
    if scatter_index is None:
        width = local_cpu.shape[-1]
        global_cpu[..., start : start + width].copy_(local_cpu)
    else:
        # Use index_add_ (not index_copy_) so that when a logical expert has
        # MULTIPLE replica slots, their row counts sum to the total load for
        # that expert (replica mode: R>0). P2: the scatter index now covers
        # ALL slots (live + spare) — spare slot traffic feeds the resident
        # expert's load view; empty spares map to a dummy column with 0 count.
        columns = torch.as_tensor(scatter_index, dtype=torch.long)
        src = local_cpu[..., : columns.numel()]
        global_cpu.index_add_(2, columns, src)


def scatter_local_to_global(global_window: torch.Tensor, local_window: torch.Tensor, start: int) -> None:
    """Copy one rank's local expert columns into its slice of the global layout.

    ``global_window`` ``[steps, layers, total_experts]``; ``local_window``
    ``[steps, layers, local_experts]`` lands at ``[..., start:start+local]``.
    All other columns stay zero so the following EP all_reduce sums every
    rank's contribution without positional aliasing.
    """
    width = local_window.shape[-1]
    global_window[..., start : start + width].copy_(local_window)


class _AsyncFlushWorker:
    """Daemon thread that owns the controller and a dedicated NPU stream.

    Accepts one submission kind:

    - ``window``: one full ring window ``[1, layers, local]`` (Level-1
      accumulate snapshot; DeepInfer-style resident counters) — the D2H sync
      happens only at heat-window boundaries; the worker then replays the
      slow ring with the accumulated totals (launches approximated by the
      heat-window length).

    The CPU never blocks the decode stream: transfers run on the private
    stream, ordered after the submitted decode-stream event.
    """

    def __init__(self, runtime, ep_size: int, ep_rank: int):
        self.runtime = runtime
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()
        self._consistency = None
        self._dist = None
        # Double-buffer handshake: the producer may only reuse a window once
        # the worker's D2H has finished (flag set after the private-stream
        # synchronize below).
        self._window_free: dict[int, bool] = {}
        self._thread = threading.Thread(target=self._loop, name="mp-eplb-async", daemon=True)
        self._thread.start()

    def submit_window(self, window: torch.Tensor, event, buffer_id: int) -> None:
        """Hand one full ring window (non-blocking); caller must have checked
        ``window_free[buffer_id]``."""
        self._window_free[buffer_id] = False
        self._queue.put(("window", window, event, buffer_id))

    def window_free(self, buffer_id: int) -> bool:
        return self._window_free.get(buffer_id, True)

    def enable_global_window_consistency(self, group, hccl_group=None, device=None) -> None:
        """Aggregate ring windows across the EP group on the CONTROL plane.

        Real migration requires every rank to plan from the SAME global load
        view (bring-up round 3: rank-local windows produced divergent plans ->
        unmatched P2P). Deterministic planners then emit identical moves on
        every rank, so sender/receiver ops pair.

        Aggregation path (C, 2026-11-30): during PHASE_MIGRATE, the global
        window is uploaded to NPU and all_reduced on a SEPARATE HCCL
        communicator (distinct from the decode all2all group, so no
        deadlock from DP non-lockstep issue order). During PHASE_HEAT, the
        all_reduce is SKIPPED entirely — rank-local loads suffice for
        accounting (optimization B).

        The gloo group is kept as a fallback for non-NPU setups.
        """
        import torch.distributed as dist

        total_n = self.runtime.controller.num_experts
        local_n = total_n // self.ep_size
        self._consistency = dict(
            group=group, hccl_group=hccl_group, device=device,
            local_n=local_n, start=self.ep_rank * local_n, total_n=total_n
        )
        self._dist = dist

    def _loop(self) -> None:
        stream = None
        pinned = None
        global_window = None
        scatter_index = None
        total_n = self.runtime.controller.num_experts
        local_n = total_n // self.ep_size
        start = self.ep_rank * local_n
        pad_head = [0] * start
        pad_tail = [0] * (total_n - start - local_n)

        def to_global(rows_per_layer):
            return [pad_head + layer_rows + pad_tail for layer_rows in rows_per_layer]

        def live_scatter_index():
            """Local slot -> LOGICAL expert column for the window scatter.

            Covers ALL slots (live + spare, P2): spare slots that hold a
            replica map to their resident expert's column — replica traffic
            contributes to the expert's total load in the planner's view.
            Empty spare slots (no fill yet) map to a dummy column that is
            harmlessly added (counts are 0).
            """
            table = self.runtime.controller.placement.get(self.ep_rank)
            if table is None:
                table = self.runtime.controller._exec_placement(0).get(self.ep_rank)
            if table is None:
                return None
            residents = table.residents()
            if not residents:
                return None
            # Use a per-layer table when available (per-layer architecture)
            # so spare residents reflect that layer's fills
            num_slots = len(residents)
            index = []
            for slot in range(num_slots):
                e = residents[slot]
                if e is not None:
                    index.append(e)  # map to resident logical expert
                elif slot < local_n:
                    index.append(start + slot)  # live slot, no resident (foreign)
                else:
                    index.append(0)  # empty spare: dummy col (counts are 0)
            return index

        while not self._stop.is_set():
            try:
                kind, payload, event, buffer_id = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                if stream is None:
                    stream = torch.npu.Stream(device=payload.device)
                # Cross-stream dependency: the staged tensor is produced on
                # the decode stream; wait for that event here (CPU does not
                # block — this only orders the private stream).
                if event is not None:
                    stream.wait_event(event)
                consistency = getattr(self, "_consistency", None)
                # NOTE: optimization B (skip HEAT-phase all_reduce) was
                # REVERTED — rank-local loads produce divergent plans across
                # ranks (DP0: 536 moves, DP1: 563), causing unmatched P2P
                # and engine hang. The all_reduce during HEAT is REQUIRED
                # for all ranks to plan identically.
                if consistency is not None:
                    # Control-plane aggregation (baseline discipline): D2H the
                    # LOCAL window on the private stream, then scatter+reduce
                    # on CPU via gloo — never touches the HCCL communicator
                    # the decode-graph all2all lives on.
                    if pinned is None or pinned.shape != payload.shape:
                        pinned = torch.empty(
                            payload.shape, dtype=payload.dtype,
                            device="cpu", pin_memory=True,
                        )
                    with torch.npu.stream(stream):
                        pinned.copy_(payload, non_blocking=True)
                    stream.synchronize()
                    if global_window is None or global_window.shape[0] != payload.shape[0]:
                        global_window = torch.zeros(
                            payload.shape[0], payload.shape[1], consistency["total_n"],
                            dtype=payload.dtype, device="cpu",
                        )
                    scatter_index = live_scatter_index()
                    global_window.zero_()
                    scatter_local_to_global_cpu(
                        global_window, pinned, scatter_index, consistency["start"]
                    )
                    # Optimization C (2026-11-30): HCCL all_reduce on NPU
                    # replaces gloo TCP. A SEPARATE HCCL communicator is used
                    # (distinct from the decode all2all group), eliminating
                    # the deadlock risk from DP non-lockstep issue order.
                    # NPU interconnect ~200 GB/s vs TCP loopback ~1 GB/s.
                    #
                    # Wedge fix (2026-12-01, py-spy evidence at 09:04): the
                    # collective MUST run on THIS thread's private stream.
                    # Enqueued on the default stream it queued BEHIND the
                    # main thread's incomplete DP-padding all_reduce (whose
                    # peers were queueing behind THIS collective in turn) —
                    # a 4-rank cross-stream deadlock at the first boundary
                    # (EngineCores starve -> "No available shared memory
                    # broadcast block"). MP_EPLB_HCCL_WINDOW=0 forces the
                    # proven gloo fallback.
                    hccl_window = os.environ.get("MP_EPLB_HCCL_WINDOW", "1").strip().lower() not in (
                        "0", "false", "no"
                    )
                    if consistency.get("hccl_group") is not None and consistency.get("device") and hccl_window:
                        with torch.npu.stream(stream):
                            gw_npu = global_window.to(consistency["device"], non_blocking=True)
                            self._dist.all_reduce(gw_npu, group=consistency["hccl_group"])
                            gw_cpu = gw_npu.cpu()
                        stream.synchronize()
                        global_window.copy_(gw_cpu)
                    else:
                        self._dist.all_reduce(global_window, group=consistency["group"])
                    # Rows are already in global layout: feed directly.
                    # (gloo path — fallback for non-NPU or no HCCL group)
                    for step_rows in global_window.tolist():
                        self.runtime.feed_global_window(step_rows)
                    self._window_free[buffer_id] = True
                    continue
                with torch.npu.stream(stream):
                    if pinned is None or pinned.shape != payload.shape:
                        pinned = torch.empty(
                            payload.shape, dtype=payload.dtype, device="cpu", pin_memory=True
                        )
                    pinned.copy_(payload, non_blocking=True)
                # Only this private stream is synchronized — the decode
                # stream keeps flowing.
                stream.synchronize()
                for step_rows in pinned.tolist():
                    self.runtime.feed_global_window(to_global(step_rows))
                self._window_free[buffer_id] = True
            except Exception:
                # plan-only accounting must never take down the serving path.
                if buffer_id is not None:
                    self._window_free[buffer_id] = True
                logger.exception("[mp-eplb] async flush failed; skipping this window")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


class _RingFlushState:
    """Bookkeeping for the device-resident counter ring (CPU-testable).

    Per decode step the producer submits exactly two stream-ordered device
    ops: ``window[i].copy_(counters)`` then ``counters.zero_()``. When the
    ring wraps, the filled window is shipped to the background worker for the
    boundary D2H and the producer switches to the other buffer (double
    buffering; a buffer is reused only after the worker's copy finished).
    """

    def __init__(self, counters, windows, num_steps: int):
        assert num_steps >= 1 and len(windows) >= 2
        self.counters = counters
        self.windows = windows
        self.num_windows = len(windows)
        self.num_steps = num_steps
        self.index = 0
        self.active = 0
        self.window = windows[0]
        self.row = 0
        self.shipped_id = 0

    def step(self):
        """Advance one step; return the filled window at a boundary (else None).

        Level-1 accumulate mode: non-boundary steps are no-ops (counters
        accumulate via in-graph add_); only the window-boundary step does
        snapshot+zero. The returned tensor is the ACTIVE window buffer to
        write the accumulated snapshot into.

        Triple+ buffering: with 3+ windows the async worker has 2 extra
        heat windows of slack — one slow gloo all_reduce no longer causes
        the next boundary to drop its accounting window.
        """
        self.index += 1
        if self.index >= self.num_steps:
            self.index = 0
            self.window = self.windows[self.active]
            self.row = 0  # accumulate mode: write into row 0 of the window
            shipped_id = self.active
            self.active = (self.active + 1) % self.num_windows
            self.shipped_id = shipped_id
            return self.window
        return None


class MpEplbDriver:
    """Owns the MPRuntime and its async flush worker for one worker rank.

    Flush form (Level-1 accumulate, the only form since 2026-11-28):
    device-resident shared counters accumulate in-graph over the whole heat
    window; ONLY the boundary step snapshots + zeroes (2 device ops per
    window), and the D2H ship happens only at those boundaries
    (DeepInfer-shaped steady state). The legacy per-step flush (stack + zero
    + D2H every step) was removed: its instantaneous first window skewed
    per-rank planning on EP2 (rank_loads=['N','0']) and deterministically
    wedged real migration with duplicate swap staging (staged=2x slot_size).
    """

    def __init__(self, runtime, ep_size: int, ep_rank: int,
                 counters=None, window_pair=None):
        self.runtime = runtime
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self._worker = _AsyncFlushWorker(runtime, ep_size, ep_rank)
        # npu events are created lazily on first use so the driver stays
        # constructible (and unit-testable) on CPU-only machines.
        self._event = None
        self._install_event = None
        self._ring = _RingFlushState(
            counters, list(window_pair), runtime.controller._heat_steps()
        )

    def _ensure_event(self):
        if self._event is None:
            self._event = torch.npu.Event()
        return self._event

    def flush(self) -> None:
        """Stage the accumulated counters off the hot path (non-blocking).

        Real-migration mode additionally drains ONE layer's deferred device
        commits (P1 install copies + P2 index refresh) on the CURRENT decode
        stream — between replays, where bank writes are safe; the transfers
        themselves overlapped on the migration stream.
        """
        self._drain_device_commits()
        self._flush_ring()

    def _rebuild_routing_remap(self) -> None:
        """Refresh per-layer log2phy (logical -> physical rank*cap+slot) from
        the live per-layer placement mirrors.

        Per-layer (2026-11-30): each layer has its OWN placement table and
        its own remap tensor. A fill executed on layer 0 does NOT affect
        layer 1's routing — each layer independently routes to its own
        physical slots.

        In replica mode (R>0) a logical expert may occupy MULTIPLE slots
        across ranks — the remap becomes a rank-aware rotation table
        (DeepInfer formula) so token traffic distributes among replicas.
        """
        remaps = getattr(self, "_routing_remaps", None)
        if remaps is None:
            return
        controller = self.runtime.controller
        any_multi = False
        for layer_idx, remap in remaps.items():
            layer_placement = controller._exec_placement(layer_idx)
            capacity = len(next(iter(layer_placement.values())).slot_types)
            slots_by_expert: dict[int, list[int]] = {}
            for rank, table in layer_placement.items():
                for slot, expert in enumerate(table.residents()):
                    if expert is not None:
                        slots_by_expert.setdefault(expert, []).append(rank * capacity + slot)
            remap.zero_()
            ep_rank = self.ep_rank
            multi_slot = {e: v for e, v in slots_by_expert.items() if len(v) > 1}
            for expert, physicals in slots_by_expert.items():
                if len(physicals) == 1:
                    remap[expert] = physicals[0]
                else:
                    physicals.sort()
                    remap[expert] = physicals[(ep_rank + expert) % len(physicals)]
            if multi_slot:
                any_multi = True
        if any_multi:
            logger.warning(
                "[mp-eplb] replica rotation active: multi-slot experts detected "
                "in at least one layer — token splitting live"
            )

    def _drain_device_commits(self) -> None:
        executor = self.runtime.controller.executor
        if not executor.pending_device_commits():
            return
        comm = executor.comm
        # Bank-slot installs read staging written by the migration stream:
        # order the decode stream after the transfer-done event first.
        done_getter = getattr(comm, "last_done_event", None)
        if callable(done_getter):
            event = done_getter()
            if event is not None:
                event.wait()
        # Batch commit (migrate_batch != 1) queues the whole cycle's installs
        # at one boundary: drain them ALL in this flush so the routing-remap
        # flip lands at the very next boundary (PHASE_MIGRATE total latency
        # 1-2 boundaries). Solo mode keeps the one-layer-per-step amortize.
        batch_mode = getattr(
            getattr(self.runtime.controller, "options", None), "migrate_batch", 1
        ) != 1
        executor.drain_device_commits(max_layers=None if batch_mode else 1)
        # Record an install-done event so the next cycle's sends (migration
        # stream) observe post-install bank bytes.
        before_issue = getattr(comm, "before_issue", None)
        if callable(before_issue):
            if self._install_event is None:
                self._install_event = torch.npu.Event()
            self._install_event.record()
            before_issue(self._install_event)
        # Flip the routing remap ONLY when the whole cycle's installs have
        # landed AND the controller left the migrate phase — pointing tokens
        # at a new slot before every layer holds the bytes would compute with
        # stale experts on the not-yet-migrated layers.
        if (
            not executor.pending_device_commits()
            and getattr(self.runtime.controller, "phase", None) != "migrate"
        ):
            self._rebuild_routing_remap()

    def _flush_ring(self) -> None:
        ring = self._ring
        boundary = ring.step()
        if boundary is not None:
            # Window boundary: accumulate-only ring (Level-1 optimization).
            # Counters have been accumulating for the full heat window (43
            # steps) via in-graph add_. Now: snapshot the ACCUMULATED
            # value + zero for next cycle. This replaces the per-step
            # (window[i].copy_ + counters.zero_) pair with ONE copy+zero
            # per 43 steps, eliminating 42/43 of the step-tail ring ops
            # and their pipeline disruption.
            #
            # Note: per-step granularity is lost. The controller's
            # `launches[e]` (steps with rows>0) is approximated as
            # heat_steps (43). `loads[e]` (total rows) is unaffected.
            ring.window[ring.row].copy_(ring.counters)
            ring.counters.zero_()
            # Hand the accumulated window to the worker if its
            # previous D2H finished; otherwise drop (logged) —
            # accounting degradation only, never a serving-path block.
            if self._worker.window_free(ring.shipped_id):
                event = self._ensure_event()
                event.record()
                self._worker.submit_window(boundary, event, ring.shipped_id)
            else:
                logger.warning(
                    "[mp-eplb] ring window %d still in flight at boundary; "
                    "dropping one heat window of accounting", ring.shipped_id,
                )
        # Non-boundary steps: counters just keep accumulating (in-graph add_).
        # No per-step copy/zero submitted to the decode stream.

    def close(self) -> None:
        self._worker.close()


def _patch_load_accounting(weights, counter_view=None, use_fused_op=False) -> None:
    """Inject slot-level load accounting into one GS32ExpertWeights instance.

    The wrapped apply keeps the original compute untouched and adds the raw
    routed-rows counter used by the slow ring (doc C.5). Counter ops are plain
    torch ops on the forward path, so they are recorded into decode graphs and
    replayed with them.

    ``counter_view``: optionally host this layer's counter as a row view of a
    shared ``[num_layers, local_experts]`` device tensor owned by the driver —
    the DeepInfer-style resident counter.

    ``use_fused_op``: replace the 3-4 python dispatch ops (type cast +
    clamp + prefix-sum diff + add_) with ONE fused Triton kernel
    (``ascend_eplb_record_expert_tokens`` from the baseline). This eliminates
    129-172 in-graph insertion points across 43 layers per decode step,
    reducing pipeline disruption — the dominant source of TPOT overhead (92.7%
    per profiling analysis 2026-11-28). Requires a persistent device tensor
    ``record_enabled`` to gate recording from within the graph.
    """
    device = weights.device
    if counter_view is not None:
        weights.moe_load = counter_view
    else:
        weights.moe_load = torch.zeros(weights.num_experts, dtype=torch.int64, device=device)
    original_apply = weights.apply

    if use_fused_op:
        # Single fused kernel replaces the 3-4 python ops below — reduces
        # in-graph insertion points from 129-172/step to 43/step (one per
        # layer). Graph-capture safe via mutates_args declaration.
        record_enabled = torch.ones((), dtype=torch.bool, device=device)
        weights.moe_record_enabled = record_enabled  # persistent device gate

        def fused_counted_apply(hidden_states, group_list, group_list_type, swiglu_limit):
            result = original_apply(hidden_states, group_list, group_list_type, swiglu_limit)
            torch.ops.vllm.ascend_eplb_record_expert_tokens(
                group_list,
                weights.moe_load,
                record_enabled,
                group_list_type,
                0,  # local_expert_start=0: moe_load is a full-width view
            )
            return result

        weights.apply = fused_counted_apply
        return

    def counted_apply(hidden_states, group_list, group_list_type, swiglu_limit):
        result = original_apply(hidden_states, group_list, group_list_type, swiglu_limit)
        counts = group_list.to(device=device, dtype=torch.int64).clamp_min(0)
        if group_list_type == 0:
            counts = counts - torch.cat((counts.new_zeros(1), counts[:-1]))
        weights.moe_load[: counts.numel()].add_(counts)
        return result

    weights.apply = counted_apply


def _per_layer_quant_types(model_path: str, num_experts: int, num_layers: int):
    """Per-layer per-projection type tables from experts.json.

    The mixed-precision sets differ on EVERY layer of the hot checkpoint
    (43 distinct (w13, w2) sets — bring-up bug F-2, 11-25), so byte geometry
    must be derived per layer. Returns ``{layer: {"w13": {...}, "w2": {...}}}``.
    """
    default = {
        layer: {
            "w13": {e: "vq2" for e in range(num_experts)},
            "w2": {e: "vq2" for e in range(num_experts)},
        }
        for layer in range(num_layers)
    }
    path = os.path.join(model_path, "experts.json")
    if not os.path.exists(path):
        logger.warning("[mp-eplb] experts.json not found at %s; assuming all vq2", path)
        return default
    with open(path) as f:
        data = json.load(f)
    layers = data.get("layers") or {}
    for layer_id, layer in layers.items():
        try:
            table = default[int(layer_id)]
        except (KeyError, ValueError):
            continue
        for e in layer.get("w13_mxfp4") or []:
            table["w13"][int(e)] = "mxfp4"
        for e in layer.get("w2_mxfp4") or []:
            table["w2"][int(e)] = "mxfp4"
    return default


def _global_quant_types(model_path: str, num_experts: int) -> dict[str, dict[int, str]]:
    """Build controller-level quant types from the checkpoint's experts.json.

    The controller keeps one global expert->type map (no per-layer dimension);
    layer 0's layout is used as the representative (planning cost estimates
    are insensitive to this choice). w13/w2 type sets are read
    independently (bring-up bug F, 11-25: the noperm-hot checkpoint has 4
    w13-mxfp4 but 61 w2-mxfp4 experts — mirroring w13 into w2 corrupted the
    down-projection byte geometry of 57 experts and the install copy_ died
    with aclnnInplaceCopy 107001). The slot POOL type (move.quant_type,
    BankSlotTable) still follows w13; only byte geometry is per-projection.
    """
    quant = {"w13": {e: "vq2" for e in range(num_experts)},
             "w2": {e: "vq2" for e in range(num_experts)}}
    path = os.path.join(model_path, "experts.json")
    if not os.path.exists(path):
        logger.warning("[mp-eplb] experts.json not found at %s; assuming all vq2", path)
        return quant
    with open(path) as f:
        data = json.load(f)
    layers = data.get("layers") or {}
    layer0 = layers.get("0") or next(iter(layers.values()), {})
    for e in layer0.get("w13_mxfp4") or []:
        quant["w13"][int(e)] = "mxfp4"
    for e in layer0.get("w2_mxfp4") or []:
        quant["w2"][int(e)] = "mxfp4"
    return quant



def _bank_slot_exists(slot: int, local_n: int) -> bool:
    """Whether a (dst/src) slot is a REAL packed-bank slot.

    The op2 GS32 bank has no spare tail capacity (§11 #3): only slots
    ``[0, local_n)`` exist on device. Replica-mode fills address spare
    slots ``>= local_n`` and must be skipped, not installed.
    """
    return 0 <= slot < local_n


def create_mp_eplb_driver(model_runner):
    """Create the driver after load_model when dynamic MP-EPLB is enabled.

    Returns None when the switch is off, the model carries no GS32 expert
    layers, or the mode is static (static planning runs at load time and needs
    no per-step driving).
    """
    from vllm_ascend.eplb.mp.config import get_mp_eplb_options
    from vllm_ascend.eplb.mp.full_ffn_runtime import MPRuntime

    # Switch source: MP_EPLB_MODE / MP_EPLB_OPTIONS_JSON env vars. The op2
    # contract rejects every additional_config.vq2a8 option and the ascend
    # additional_config schema has no mp-eplb key, so the mode travels via the
    # process environment (spawned workers inherit it from the launcher).
    raw_options = None
    if os.environ.get("MP_EPLB_OPTIONS_JSON"):
        raw_options = json.loads(os.environ["MP_EPLB_OPTIONS_JSON"])
    options = get_mp_eplb_options(
        {"eplb": os.environ.get("MP_EPLB_MODE", "off"), "eplb_options": raw_options}
    )
    if not (options.enabled and options.dynamic):
        return None

    layers = {}
    local_to_global: dict[int, list[int]] = {}  # bank slot order -> global id
    inventories: dict[int, tuple] = {}           # full per-layer inventory order
    module_quant_types: dict[int, dict | None] = {}
    routed_modules = []
    ep_size = ep_rank = None
    for name, module in model_runner.model.named_modules():
        weights = getattr(module, "vq2a8_weights", None)
        if weights is None:
            continue
        routed_modules.append(module)
        parts = name.split(".")
        try:
            layer_idx = int(parts[parts.index("layers") + 1])
        except (ValueError, IndexError):
            layer_idx = len(layers)
        layers[layer_idx] = weights
        # Bank slot i packs the i-th INVENTORY expert of this rank's range
        # (global_ids[i], NOT start+i) — keep the original order (bug O).
        local_to_global[layer_idx] = list(
            getattr(module, "vq2a8_local_global_expert_ids", [])
        )
        inventories[layer_idx] = tuple(getattr(module, "vq2a8_inventory", ()))
        # Ground-truth per-layer type table from the loaded inventory (the
        # packed bank is built from it); experts.json is only a fallback.
        module_quant_types[layer_idx] = getattr(module, "vq2a8_quant_types", None)
        if ep_size is None:
            ep_size = getattr(module, "vq2a8_ep_size", 1)
            ep_rank = getattr(module, "vq2a8_ep_rank", 0)
    if not layers:
        logger.warning("[mp-eplb] dynamic mode enabled but no GS32 expert layers found")
        return None

    first = next(iter(layers.values()))
    local_n = first.num_experts
    model_cfg = model_runner.model_config
    quant_types = _global_quant_types(model_cfg.model, local_n * ep_size)

    # Per-layer quant_types from the loaded modules' ground-truth types.
    # Each layer's BankSlotTable is built with ITS OWN type map, enabling
    # per-layer hot expert selection and correct type matching for fills.
    quant_types_per_layer = {
        layer_idx: table for layer_idx, table in module_quant_types.items()
        if table is not None and all(proj in table for proj in ("w13", "w2"))
    } if module_quant_types else None

    # Flush form (Level-1 accumulate, the only form): one shared counter
    # tensor whose rows are handed to the layers as views (in-graph add_
    # targets stay stable) plus a double window buffer. Counters accumulate
    # for the full heat window; only the boundary step snapshots + zeroes
    # (D2H at boundaries only). The legacy per_step flush form was removed —
    # it wedged real migration on EP2 (2026-11-28: instantaneous first
    # window skewed per-rank planning -> duplicate swap staging).
    device = first.device
    counters = torch.zeros(len(layers), local_n, dtype=torch.int64, device=device)
    # Triple buffering (ring 2026-11-30): the async worker (D2H + gloo
    # all_reduce + controller feed) can take longer than one heat window,
    # causing double-buffer drops that starve the controller of steps and
    # stall PHASE_MIGRATE mid-cycle. Three buffers give two extra heat
    # windows of slack. Window shape: [1, layers, local_n] (Level-1
    # accumulate: one snapshot per boundary).
    window_pair = tuple(
        torch.zeros(1, len(layers), local_n, dtype=torch.int64, device=device)
        for _ in range(3)
    )

    # Inject load accounting into every expert layer (op2 GS32 has no switch).
    # Level-2 (the only form for real migration): ONE fused kernel
    # (ascend_eplb_record_expert_tokens) per layer replaces the 3-4 python
    # dispatch ops — 43 in-graph insertion points per decode step on the full
    # model instead of 129-172 (the only form; 2026-11-28).
    for row, weights in enumerate(layers.values()):
        _patch_load_accounting(weights, counters[row], use_fused_op=True)

    runtime = MPRuntime(
        options,
        layers,
        ep_size=ep_size,
        ep_rank=ep_rank,
        quant_types=quant_types,
        comm=None,
        quant_types_per_layer=quant_types_per_layer,
    )
    runtime.controller.bind_geometry(
        hidden=model_cfg.hf_config.hidden_size,
        moe_intermediate=model_cfg.hf_config.moe_intermediate_size,
    )
    # #2 fix: the P2 commit path writes weights.resident_mask (global
    # expert space); production GS32ExpertWeights does not define it.
    global_experts = local_n * ep_size
    for weights in layers.values():
        if not hasattr(weights, "resident_mask"):
            weights.resident_mask = torch.zeros(
                global_experts, dtype=torch.bool, device=weights.device
            )
    # Byte geometry per layer: bank slot order (local ids) -> global id ->
    # w13 quant type (w2 mirrors w13, plan-level simplification #4).
    from vllm_ascend.eplb.mp.full_ffn_runtime import FullFFNBankLayout

    layouts = {}
    per_layer = _per_layer_quant_types(model_cfg.model, local_n * ep_size, len(layers))
    for layer_idx, table in module_quant_types.items():
        if table and all(proj in table for proj in ("w13", "w2")):
            per_layer[layer_idx] = table

    # Ground-truth per-slot types from the packed precision bitmaps
    # (gate_w4/down_w4: bit i set = slot i is mxfp4; written at bank
    # build and immutable). One EP all_gather makes every rank's slot
    # types deterministically available everywhere — the inventory
    # arithmetic kept drifting from the real packing (bug O-2).
    import torch.distributed as dist

    def _bitmap_types(bank, key, capacity):
        words = bank[key]
        types = []
        for slot in range(capacity):
            bit = (int(words[slot // 32].item()) >> (slot % 32)) & 1
            types.append("mxfp4" if bit else "vq2")
        return types

    num_layers = len(layers)
    bank_device = next(iter(layers.values())).device
    # 2026-12-01: the bitmap inventory covers the FULL bank capacity (live
    # prefix + spare tail). The w4 bitmaps are written for every packed slot
    # at bank build (path B), and replica fills target spare slots whose
    # types the old local_n-only inventory could not answer.
    capacities = {li: len(w.full_ffn_bank["expert_ids"]) for li, w in layers.items()}
    if len(set(capacities.values())) != 1:
        raise RuntimeError(f"mp-eplb: mixed bank capacities across layers: {capacities}")
    capacity = next(iter(capacities.values()))
    mine = torch.zeros(2, num_layers, capacity, dtype=torch.uint8, device=bank_device)
    for layer_idx, weights in layers.items():
        bank = weights.full_ffn_bank
        for pi, key in enumerate(("gate_w4", "down_w4")):
            for slot, t in enumerate(_bitmap_types(bank, key, capacity)):
                mine[pi, layer_idx, slot] = 1 if t == "mxfp4" else 0
    gathered = None
    if ep_size > 1:
        gathered = [torch.zeros_like(mine) for _ in range(ep_size)]
        dist.all_gather(gathered, mine)
    else:
        gathered = [mine]
    # 2026-12-01 wedge (py-spy, 09:04+09:29): slot_type() did .item() per
    # lookup — a sync on the DEFAULT stream per call; batch commit stages
    # ~300 moves x 4 lookups per boundary, so the async thread crawled for
    # minutes against a continuously-fed decode stream while EngineCores
    # starved ("No available shared memory broadcast block"). The type
    # bitmap is STATIC (bank packed at startup) — pin it to CPU once so the
    # per-move compat gate and the layout quant_of lambdas are pure CPU.
    gathered = [g.cpu() for g in gathered]

    def slot_type(rank: int, layer: int, projection: str, slot: int) -> str:
        pi = 0 if projection == "w13" else 1
        bit = int(gathered[rank][pi, layer, slot].item())
        return "mxfp4" if bit else "vq2"

    # Drift telemetry (bug O-2): quantify where the export metadata table
    # disagrees with the packed bank bitmap. The compat gate and the recv
    # sizing no longer consult the metadata, but it still seeds the planner
    # value model — this warning tracks how much reconciliation is left.
    _drift = 0
    _drift_samples = []
    for _layer in range(num_layers):
        _table = per_layer.get(_layer) or {}
        for _rank in range(ep_size):
            for _slot in range(local_n):
                _gid = _rank * local_n + _slot
                for _pi, _proj in enumerate(("w13", "w2")):
                    _meta = _table.get(_proj, {}).get(_gid)
                    if _meta is not None and _meta != slot_type(_rank, _layer, _proj, _slot):
                        _drift += 1
                        if len(_drift_samples) < 5:
                            _drift_samples.append(
                                f"L{_layer} e{_gid} {_proj} meta={_meta} bank={slot_type(_rank, _layer, _proj, _slot)}"
                            )
    if _drift:
        logger.warning(
            "[mp-eplb] type inventory drift vs packed banks (bug O-2): %d (layer,expert,proj) "
            "entries disagree; compat gate now reads bitmaps only. samples: %s",
            _drift, _drift_samples,
        )
    for layer_idx, weights in layers.items():
        global_ids = local_to_global[layer_idx]
        layouts[layer_idx] = FullFFNBankLayout(
            weights.specs,
            weights.full_ffn_bank["expert_ids"],
            lambda local, projection, _l=layer_idx: slot_type(ep_rank, _l, projection, local),
            global_ids=global_ids,
        )

    def byte_compatible(layer: int, move) -> bool:
        """Deterministic on EVERY rank (bring-up bug H, 11-25): verdicts come
        from the gathered precision bitmaps, never from rank-local layout.

        2026-12-01 rewrite: byte compatibility is BITMAP-VS-BITMAP. The
        arriving expert's type used to be read from the export metadata
        table, which has drifted from the real packing for ~252 (layer,
        expert) pairs (bug O-2) — the first real batch-commit cycle
        produced 468 size mismatches and 164 underrun-skipped installs.
        The transfer is installable iff the SOURCE slot and the DESTINATION
        slot pack the same type per projection (both read from the bitmaps);
        the two endpoint checks of a swap collapse into that one comparison,
        and a fill's evicted_expert=None endpoint disappears.
        """
        for slot in (move.src_slot, move.dst_slot):
            if not (0 <= slot < capacity):
                return False
        for projection in ("w13", "w2"):
            if slot_type(move.src_rank, layer, projection, move.src_slot) != slot_type(
                move.dst_rank, layer, projection, move.dst_slot
            ):
                return False
        return True

    runtime.controller.executor.compat_checker = byte_compatible
    from vllm.distributed import get_ep_group

    # dist.P2POp needs the underlying torch ProcessGroup; get_ep_group()
    # returns vllm's GroupCoordinator wrapper (bring-up bug A, 11-24).
    ep_group = get_ep_group().device_group
    def _expert_bitmap_type(layer: int, gid: int, proj: str, fallback: str) -> str:
        """Type of ``gid`` read from the packed bitmap of the slot that
        actually holds it (2026-12-01). The metadata table drifted from the
        real packing (bug O-2, 468 mismatch + 164 underrun in one cycle) and
        the recv sizing must agree with the compat gate bit-for-bit: the
        mirror supplies the POSITION (slot_of residents), the bitmap supplies
        the TYPE. Positions are planning-writeback accurate; every slot
        holding the expert packs the same type, so any resident match is
        valid."""
        placement = runtime.controller._exec_placement(layer)
        for rank in sorted(placement):
            residents = placement[rank].residents()
            if gid in residents:
                return slot_type(rank, layer, proj, residents.index(gid))
        return fallback

    runtime.enable_real_migration(
        ep_group,
        lambda layer: layers[layer].full_ffn_bank,
        lambda layer: layouts[layer],
        type_getter=_expert_bitmap_type,
    )
    # Plan consistency: all_reduce ring windows so every rank plans from
    # the same global load view (bring-up round 3 blocker, 11-24) —
    # wired onto the driver's worker after construction below.
    # P2 index sync mode: bring-up (UNSAFE) defaults to keeping the device
    # index tensors at the linear baseline — a partial post-swap rewrite
    # leaves -1/cleared slots that destabilize the identity-route path
    # before #5 lands. MP_EPLB_P2_SYNC=1 forces the guarded rewrite.
    p2_sync = os.environ.get("MP_EPLB_P2_SYNC", "0").strip().lower() in ("1", "true", "yes")
    if not p2_sync:
        runtime.controller.executor.device_index_writer = None
        logger.warning(
            "[mp-eplb] P2 index sync DISABLED (bring-up): device indexes stay at "
            "the linear baseline while bytes move; set MP_EPLB_P2_SYNC=1 to enable "
            "the guarded post-migration rewrite."
        )
    logger.warning(
        "[mp-eplb] driver created (async): mode=%s layers=%d experts=%d "
        "ep=%d/%d heat_window=%d steps",
        options.mode, len(layers), local_n * ep_size, ep_rank, ep_size,
        runtime.controller._heat_steps(),
    )
    logger.warning(
        "[mp-eplb] REAL MIGRATION is the only mode (plan-only removed "
        "2026-11-28): dispatch routing (#5) and vacated-slot semantics (#3) "
        "are not wired yet — outputs during migration cycles are incorrect; "
        "use throwaway traffic until they land."
    )
    if any(v > 0 for v in options.replica_slots.values()):
        bank_slots = first.num_experts
        spare_on_device = bool(getattr(first, "full_ffn_spare_indices", None))
        if spare_on_device:
            logger.warning(
                "[mp-eplb] replica mode: bank carries %d spare tail slot(s) "
                "(total %d slots) — fill/evict moves may install; first "
                "real-machine validation (path B, 2026-11-28).",
                len(first.full_ffn_spare_indices), bank_slots,
            )
        else:
            logger.warning(
                "[mp-eplb] replica slots requested (R>0) but the packed bank "
                "has NO spare tail (loading ran without MP_EPLB env, or the "
                "R budget divides to zero per rank): every fill move will be "
                "SKIPPED at the byte-compat gate — effective behavior is "
                "swap-only.",
            )
    driver = MpEplbDriver(
        runtime, ep_size, ep_rank, counters=counters, window_pair=window_pair,
    )
    # Control-plane group: prefer the EP coordinator's gloo cpu_group
    # (baseline discipline); fall back to the device group only when no
    # CPU counterpart exists.
    control_group = getattr(get_ep_group(), "cpu_group", None)
    if control_group is None:
        control_group = ep_group
        logger.warning(
            "[mp-eplb] EP group has no cpu_group; window aggregation falls "
            "back to the DEVICE group (wedge-risk form) "
            "- check parallel state init"
        )
    driver._worker.enable_global_window_consistency(control_group)
    # Optimization C (2026-11-30): create a SEPARATE HCCL communicator for
    # EPLB window aggregation. Distinct from the decode all2all group, so
    # the private-stream all_reduce cannot deadlock against the decode
    # graph's collectives. HCCL all_reduce is ~200× faster than gloo TCP
    # for the 88KB window tensor.
    import torch.distributed as _dist
    _device = next(iter(layers.values())).device
    _ep_ranks = list(range(ep_size))
    try:
        eplb_hccl_group = _dist.new_group(ranks=_ep_ranks, backend="hccl")
        logger.warning(
            "[mp-eplb] EPLB HCCL aggregation group created (separate from decode all2all)"
        )
    except Exception as e:
        eplb_hccl_group = None
        logger.warning("[mp-eplb] HCCL aggregation group creation failed (%s), using gloo", e)
    driver._worker.enable_global_window_consistency(
        control_group, hccl_group=eplb_hccl_group, device=_device,
    )
    # Routing remap (#5 wiring via the existing v1 log2phy hook): tokens
    # for a migrated expert are re-addressed to its new (rank, slot) by
    # `topk_ids = log2phy[topk_ids]` in AscendRoutedExperts. One shared
    # identity-initialized device tensor per model; the driver refreshes
    # its values from the placement mirror after each drained cycle.
    device = next(iter(layers.values())).device
    # Per-layer log2phy tensors (2026-11-30): each MoE module gets its OWN
    # remap. Initially all layers share the same capacity-blocked live
    # mapping, but after per-layer fills commit, each layer's remap diverges
    # to reflect that layer's specific replica placement.
    total_experts = runtime.controller.num_experts
    live_n = total_experts // ep_size
    driver._routing_remaps = {}
    for mi, module in enumerate(routed_modules):
        remap = torch.empty(local_n * ep_size, dtype=torch.int64, device=device)
        for logical in range(total_experts):
            remap[logical] = (logical // live_n) * local_n + (logical % live_n)
        module.log2phy = remap
        driver._routing_remaps[mi] = remap
    logger.warning(
        "[mp-eplb] routing remap armed: per-layer log2phy attached to %d MoE "
        "module(s) (capacity-blocked live mapping until fills commit)",
        len(routed_modules),
    )
    return driver
