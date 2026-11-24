# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner wiring for mixed-precision EPLB (plan-only rollout, async).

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

The controller runs in ``plan_only`` mode: accounting and planning run for
real (every cycle logs load skew, moves and expected cost), but no placement
or device mutation is applied.
"""

from __future__ import annotations

import json
import os
import queue
import threading

import torch

from vllm.logger import logger


class _AsyncFlushWorker:
    """Daemon thread that owns the controller and a dedicated NPU stream.

    Accepts two submission kinds:

    - ``step``: one staged ``[layers, local]`` counter tensor (legacy
      per-step flush) — D2H and slow-ring advance happen per step.
    - ``window``: one full ring window ``[heat_steps, layers, local]``
      (DeepInfer-style resident counters) — the D2H sync happens only at heat
      window boundaries; the worker then replays the slow ring one step per
      window row, preserving per-step semantics (launches, record_step).

    Either way the CPU never blocks the decode stream: transfers run on the
    private stream, ordered after the submitted decode-stream event.
    """

    def __init__(self, runtime, ep_size: int, ep_rank: int):
        self.runtime = runtime
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()
        # Double-buffer handshake: the producer may only reuse a window once
        # the worker's D2H has finished (flag set after the private-stream
        # synchronize below).
        self._window_free: dict[int, bool] = {}
        self._thread = threading.Thread(target=self._loop, name="mp-eplb-async", daemon=True)
        self._thread.start()

    def submit_step(self, stacked: torch.Tensor, event) -> None:
        """Hand one staged per-step counter tensor (non-blocking)."""
        self._queue.put(("step", stacked, event, None))

    def submit_window(self, window: torch.Tensor, event, buffer_id: int) -> None:
        """Hand one full ring window (non-blocking); caller must have checked
        ``window_free[buffer_id]``."""
        self._window_free[buffer_id] = False
        self._queue.put(("window", window, event, buffer_id))

    def window_free(self, buffer_id: int) -> bool:
        return self._window_free.get(buffer_id, True)

    def _loop(self) -> None:
        stream = None
        pinned = None
        total_n = self.runtime.controller.num_experts
        local_n = total_n // self.ep_size
        start = self.ep_rank * local_n
        pad_head = [0] * start
        pad_tail = [0] * (total_n - start - local_n)

        def to_global(rows_per_layer):
            return [pad_head + layer_rows + pad_tail for layer_rows in rows_per_layer]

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
                with torch.npu.stream(stream):
                    if pinned is None or pinned.shape != payload.shape:
                        pinned = torch.empty(
                            payload.shape, dtype=payload.dtype, device="cpu", pin_memory=True
                        )
                    pinned.copy_(payload, non_blocking=True)
                # Only this private stream is synchronized — the decode
                # stream keeps flowing.
                stream.synchronize()
                if kind == "step":
                    self.runtime.feed_global_window(to_global(pinned.tolist()))
                else:
                    for step_rows in pinned.tolist():
                        self.runtime.feed_global_window(to_global(step_rows))
                    self._window_free[buffer_id] = True
            except Exception:
                # plan-only accounting must never take down the serving path.
                if kind == "window" and buffer_id is not None:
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
        self.num_steps = num_steps
        self.index = 0
        self.active = 0
        self.window = windows[0]
        self.row = 0
        self.shipped_id = 0

    def step(self):
        """Advance one step; return the filled window at a boundary (else None)."""
        self.window = self.windows[self.active]
        self.row = self.index
        self.index += 1
        if self.index >= self.num_steps:
            self.index = 0
            filled = self.window
            shipped_id = self.active
            self.active = 1 - self.active
            self.shipped_id = shipped_id
            return filled
        return None


class MpEplbDriver:
    """Owns the MPRuntime and its async flush worker for one worker rank.

    Flush modes (``MP_EPLB_FLUSH``):

    - ``ring`` (default): device-resident shared counters + ring window; two
      async device ops per step (ring write + zero), D2H only at heat-window
      boundaries (DeepInfer-shaped steady state).
    - ``per_step``: legacy v4 form — per-step stack of the per-layer counters
      and an async D2H every step.
    """

    def __init__(self, runtime, ep_size: int, ep_rank: int, flush_mode: str = "ring",
                 counters=None, window_pair=None):
        self.runtime = runtime
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self._flush_mode = flush_mode
        self._worker = _AsyncFlushWorker(runtime, ep_size, ep_rank)
        # npu events are created lazily on first use so the driver stays
        # constructible (and unit-testable) on CPU-only machines.
        self._event = None
        self._install_event = None
        self._ring = None
        if flush_mode == "ring":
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
        if self._ring is not None:
            self._flush_ring()
            return
        # Legacy per-step form: stack + zero of the per-layer counters.
        stacked = self.runtime.stacked_local_loads()
        if stacked is None:
            return
        # stacked was produced (and the originals zeroed) on the current
        # stream; record the event AFTER the stack so the worker's copy sees
        # the completed tensor.
        event = self._ensure_event()
        event.record()
        self._worker.submit_step(stacked, event)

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
        executor.drain_device_commits(max_layers=1)
        # Record an install-done event so the next cycle's sends (migration
        # stream) observe post-install bank bytes.
        before_issue = getattr(comm, "before_issue", None)
        if callable(before_issue):
            if self._install_event is None:
                self._install_event = torch.npu.Event()
            self._install_event.record()
            before_issue(self._install_event)

    def _flush_ring(self) -> None:
        ring = self._ring
        boundary = ring.step()
        # Two stream-ordered async ops on the CURRENT (decode) stream — the
        # next graph replay accumulates into zeroed rows (DeepInfer step()).
        ring.window[ring.row].copy_(ring.counters)
        ring.counters.zero_()
        if boundary is not None:
            # Boundary: hand the just-completed window to the worker if its
            # previous D2H finished; otherwise drop this window (logged) —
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

    def close(self) -> None:
        self._worker.close()


def _patch_load_accounting(weights, counter_view=None) -> None:
    """Inject slot-level load accounting into one GS32ExpertWeights instance.

    The wrapped apply keeps the original compute untouched and adds the raw
    routed-rows counter used by the slow ring (doc C.5). Counter ops are plain
    torch ops on the forward path, so they are recorded into decode graphs and
    replayed with them.

    ``counter_view``: optionally host this layer's counter as a row view of a
    shared ``[num_layers, local_experts]`` device tensor owned by the driver —
    the DeepInfer-style resident counter. With one shared tensor the per-step
    flush becomes a single ring write plus a single zero (2 device ops total)
    instead of one stack per layer, and the D2H sync happens only at heat
    window boundaries. Without a view each layer allocates its own counter
    (legacy/test form).
    """
    device = weights.device
    if counter_view is not None:
        weights.moe_load = counter_view
    else:
        weights.moe_load = torch.zeros(weights.num_experts, dtype=torch.int64, device=device)
    original_apply = weights.apply

    def counted_apply(hidden_states, group_list, group_list_type, swiglu_limit):
        result = original_apply(hidden_states, group_list, group_list_type, swiglu_limit)
        counts = group_list.to(device=device, dtype=torch.int64).clamp_min(0)
        if group_list_type == 0:
            counts = counts - torch.cat((counts.new_zeros(1), counts[:-1]))
        weights.moe_load[: counts.numel()].add_(counts)
        return result

    weights.apply = counted_apply


def _global_quant_types(model_path: str, num_experts: int) -> dict[str, dict[int, str]]:
    """Build controller-level quant types from the checkpoint's experts.json.

    The controller keeps one global expert->type map (no per-layer dimension);
    layer 0's layout is used as the representative. plan_only planning cost
    estimates are insensitive to this choice. BankSlotTable assumes an expert
    occupies the same qtype slot in both projections, so w2 mirrors w13 (real
    mixed weights break that assumption; plan_only never migrates).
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
    quant["w2"] = dict(quant["w13"])
    return quant


def _resolve_plan_only() -> bool:
    """MP_EPLB_PLAN_ONLY selects plan-only (default) vs real migration.

    Real migration additionally requires MP_EPLB_MIGRATE_UNSAFE=1 until the
    routing chain is wired (#5 dispatcher expert_map, #3 zero-count kernel
    groups): without it the dispatch still routes by the linear baseline
    while bank bytes move, i.e. silently wrong outputs. The escape hatch
    exists for P1/P2 transfer-mechanics bring-up on throwaway traffic.
    """
    raw = os.environ.get("MP_EPLB_PLAN_ONLY", "1").strip().lower()
    plan_only = raw not in ("0", "false", "no", "off")
    if plan_only:
        return True
    if os.environ.get("MP_EPLB_MIGRATE_UNSAFE", "").strip() != "1":
        raise RuntimeError(
            "MP_EPLB_PLAN_ONLY=0 (real weight migration) requested, but the "
            "routing chain is not wired yet: dispatcher expert_map still "
            "routes by the linear baseline (#5) and the kernel has no "
            "zero-count group support for vacated slots (#3). Serving real "
            "traffic in this state yields silently wrong outputs. Set "
            "MP_EPLB_MIGRATE_UNSAFE=1 explicitly for transfer-mechanics "
            "bring-up on throwaway traffic only."
        )
    logger.warning(
        "[mp-eplb] REAL MIGRATION enabled (bring-up): outputs will be "
        "incorrect — dispatch routing (#5) and vacated-slot semantics (#3) "
        "are not wired, and per-rank planning can diverge (no global window "
        "all_reduce yet) which may hang unmatched P2P ops; use only to "
        "validate P1 transfer + P2 index mechanics on throwaway traffic."
    )
    return False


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
    plan_only = _resolve_plan_only()

    layers = {}
    local_to_global: dict[int, list[int]] = {}  # bank slot order -> global id
    ep_size = ep_rank = None
    for name, module in model_runner.model.named_modules():
        weights = getattr(module, "vq2a8_weights", None)
        if weights is None:
            continue
        parts = name.split(".")
        try:
            layer_idx = int(parts[parts.index("layers") + 1])
        except (ValueError, IndexError):
            layer_idx = len(layers)
        layers[layer_idx] = weights
        # Bank local id k <-> global id start+k under the linear baseline; the
        # layer attribute follows the checkpoint inventory order, so sort to
        # make the positional mapping explicit.
        local_to_global[layer_idx] = sorted(
            getattr(module, "vq2a8_local_global_expert_ids", [])
        )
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

    # Flush form: ring (default) = device-resident shared counters + window-
    # boundary D2H; per_step = legacy v4 form. Ring needs one shared counter
    # tensor whose rows are handed to the layers as views (in-graph add_
    # targets stay stable) plus a double window buffer.
    flush_mode = os.environ.get("MP_EPLB_FLUSH", "ring").strip().lower()
    if flush_mode not in ("ring", "per_step"):
        flush_mode = "ring"
    counters = window_pair = None
    if flush_mode == "ring":
        device = first.device
        heat_steps = max(1, min(64, len(layers)))
        counters = torch.zeros(len(layers), local_n, dtype=torch.int64, device=device)
        window_pair = tuple(
            torch.zeros(heat_steps, len(layers), local_n, dtype=torch.int64, device=device)
            for _ in range(2)
        )

    # Inject load accounting into every expert layer (op2 GS32 has no switch).
    for row, weights in enumerate(layers.values()):
        view = counters[row] if counters is not None else None
        _patch_load_accounting(weights, view)

    runtime = MPRuntime(
        options,
        layers,
        ep_size=ep_size,
        ep_rank=ep_rank,
        quant_types=quant_types,
        comm=None,
        plan_only=plan_only,
    )
    runtime.controller.bind_geometry(
        hidden=model_cfg.hf_config.hidden_size,
        moe_intermediate=model_cfg.hf_config.moe_intermediate_size,
    )
    if not plan_only:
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
        w13_types = quant_types["w13"]
        for layer_idx, weights in layers.items():
            global_ids = local_to_global[layer_idx]
            layouts[layer_idx] = FullFFNBankLayout(
                weights.specs,
                weights.full_ffn_bank["expert_ids"],
                lambda local, _ids=global_ids, _types=w13_types: _types[_ids[local]],
            )
        from vllm.distributed import get_ep_group

        # dist.P2POp needs the underlying torch ProcessGroup; get_ep_group()
        # returns vllm's GroupCoordinator wrapper (bring-up bug A, 11-24).
        runtime.enable_real_migration(
            get_ep_group().device_group,
            lambda layer: layers[layer].full_ffn_bank,
            lambda layer: layouts[layer],
        )
    logger.warning(
        "[mp-eplb] driver created (async): mode=%s plan_only=%s flush=%s layers=%d experts=%d "
        "ep=%d/%d heat_window=%d steps",
        options.mode, plan_only, flush_mode, len(layers), local_n * ep_size, ep_rank, ep_size,
        runtime.controller._heat_steps(),
    )
    return MpEplbDriver(
        runtime, ep_size, ep_rank,
        flush_mode=flush_mode, counters=counters, window_pair=window_pair,
    )
