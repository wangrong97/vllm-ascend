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

    Main thread: enqueue staged window tensors (already ordered on the decode
    stream via an event). Worker: wait for the event on the private stream,
    D2H into a pinned buffer, build the python window, advance the slow ring.
    """

    def __init__(self, runtime, ep_size: int, ep_rank: int):
        self.runtime = runtime
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="mp-eplb-async", daemon=True)
        self._thread.start()

    def submit(self, stacked: torch.Tensor, event) -> None:
        """Hand one staged window to the worker (non-blocking)."""
        self._queue.put((stacked, event))

    def _loop(self) -> None:
        stream = None
        pinned = None
        total_n = self.runtime.controller.num_experts
        local_n = total_n // self.ep_size
        start = self.ep_rank * local_n
        pad_head = [0] * start
        pad_tail = [0] * (total_n - start - local_n)
        while not self._stop.is_set():
            try:
                stacked, event = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                if stream is None:
                    stream = torch.npu.Stream(device=stacked.device)
                # Cross-stream dependency: the staged tensor is produced on
                # the decode stream; wait for that event here (CPU does not
                # block — this only orders the private stream).
                if event is not None:
                    stream.wait_event(event)
                with torch.npu.stream(stream):
                    if pinned is None or pinned.shape != stacked.shape:
                        pinned = torch.empty(
                            stacked.shape, dtype=stacked.dtype, device="cpu", pin_memory=True
                        )
                    pinned.copy_(stacked, non_blocking=True)
                # Only this private stream is synchronized — the decode
                # stream keeps flowing.
                stream.synchronize()
                rows = pinned.tolist()
                global_rows = [pad_head + layer_rows + pad_tail for layer_rows in rows]
                self.runtime.feed_global_window(global_rows)
            except Exception:
                # plan-only accounting must never take down the serving path.
                logger.exception("[mp-eplb] async flush failed; skipping this window")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


class MpEplbDriver:
    """Owns the MPRuntime and its async flush worker for one worker rank."""

    def __init__(self, runtime, ep_size: int, ep_rank: int):
        self.runtime = runtime
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self._worker = _AsyncFlushWorker(runtime, ep_size, ep_rank)
        self._event = torch.npu.Event()

    def flush(self) -> None:
        """Stage the accumulated window off the hot path (non-blocking).

        Submits, on the CURRENT (decode) stream: one ``stack`` of the
        per-layer counters plus the zeroing of the originals — both are
        asynchronous ops, stream-ordered after the graph replay, so the next
        replay sees zeroed counters. Then records an event and hands the
        staged tensor to the background worker; the D2H copy and the python
        window work happen on the worker's private stream/thread.
        """
        stacked = self.runtime.stacked_local_loads()
        if stacked is None:
            return
        # stacked was produced (and the originals zeroed) on the current
        # stream; record the event AFTER the stack so the worker's copy sees
        # the completed tensor.
        self._event.record()
        self._worker.submit(stacked, self._event)

    def close(self) -> None:
        self._worker.close()


def _patch_load_accounting(weights) -> None:
    """Inject slot-level load accounting into one GS32ExpertWeights instance.

    The wrapped apply keeps the original compute untouched and adds the raw
    routed-rows counter used by the slow ring (doc C.5). Counter ops are plain
    torch ops on the forward path, so they are recorded into decode graphs and
    replayed with them.
    """
    device = weights.device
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
        if ep_size is None:
            ep_size = getattr(module, "vq2a8_ep_size", 1)
            ep_rank = getattr(module, "vq2a8_ep_rank", 0)
    if not layers:
        logger.warning("[mp-eplb] dynamic mode enabled but no GS32 expert layers found")
        return None

    # Inject load accounting into every expert layer (op2 GS32 has no switch).
    for weights in layers.values():
        _patch_load_accounting(weights)

    first = next(iter(layers.values()))
    local_n = first.num_experts
    model_cfg = model_runner.model_config
    quant_types = _global_quant_types(model_cfg.model, local_n * ep_size)

    runtime = MPRuntime(
        options,
        layers,
        ep_size=ep_size,
        ep_rank=ep_rank,
        quant_types=quant_types,
        comm=None,
        plan_only=True,
    )
    runtime.controller.bind_geometry(
        hidden=model_cfg.hf_config.hidden_size,
        moe_intermediate=model_cfg.hf_config.moe_intermediate_size,
    )
    logger.warning(
        "[mp-eplb] driver created (async): mode=%s plan_only=True layers=%d experts=%d ep=%d/%d "
        "heat_window=%d steps",
        options.mode, len(layers), local_n * ep_size, ep_rank, ep_size,
        runtime.controller._heat_steps(),
    )
    return MpEplbDriver(runtime, ep_size, ep_rank)
