#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# NOVA-style fake (simulated) quantization of the DeepSeek-V4 latent KV cache.
#
# Semantics ported from NOVA-KV (see /home/w00608002/work/nova-kv):
#   - V tier  : orthogonal rotation -> percentile clip -> per-token per-group
#               asymmetric min-max INT-N -> inverse rotation
#               (python/sglang/QuantKernel/oscar_rotation_clip_int2_kv.py).
#   - The K group-VQ tier (QPCA + fp8 codebooks) needs an offline calibration
#     bundle for this checkpoint and is out of scope for the fake-quant stage;
#     the Sylvester Hadamard below is the QuaRot-style zero-calibration
#     rotation nova falls back to without calibration.
# The round-trip happens on the write path (before the cache scatter) and the
# cache still stores BF16, so only accuracy is measured, no memory is saved.
#

import logging
import os

import torch

logger = logging.getLogger(__name__)

# Cached Sylvester Hadamard matrices, keyed by (order, device).
_HADAMARD_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def sylvester_hadamard(order: int, device: torch.device) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix of order 2^k, fp32 on `device`."""
    key = (order, device)
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < order:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / torch.sqrt(torch.tensor(float(order), dtype=torch.float32))
    h = h.contiguous().to(device)
    _HADAMARD_CACHE[key] = h
    return h


def _percentile_clip_threshold(x_row: torch.Tensor, ratio: float) -> torch.Tensor:
    """Per-token |x| percentile threshold, shape [n_rows].

    Mirrors the NOVA clip: threshold = sort(|row|)[int(clip_ratio * D)].
    torch.quantile has an element-count limit, so fall back to sort+gather on
    very wide rows.
    """
    n, d = x_row.shape
    k = max(1, int(ratio * d))
    abs_x = x_row.abs().float()
    if d <= 4096:
        try:
            return torch.quantile(abs_x, ratio, dim=-1)
        except RuntimeError:
            pass
    sorted_abs = torch.sort(abs_x, dim=-1).values
    idx = torch.clamp(torch.full((n,), k - 1, device=x_row.device, dtype=torch.long), max=d - 1)
    return sorted_abs.gather(1, idx.unsqueeze(1)).squeeze(1)


def fake_quant_latent(
    x: torch.Tensor,
    bits: int,
    group_size: int = 0,
    clip_ratio: float = 1.0,
    use_hadamard: bool = True,
) -> torch.Tensor:
    """Quantize-dequantize round-trip on a BF16 latent KV tensor.

    Args:
        x: tensor whose last dim is the latent head size (e.g. [T, 1, 512]).
        bits: integer bit width (2/3/4/8), INT asymmetric min-max per group.
        group_size: coordinates per scale group; 0 means the whole latent row
            (one scale/zero per token, NOVA's per-row V tier semantics).
        clip_ratio: percentile clip before scaling, 1.0 disables.
        use_hadamard: rotate with the Sylvester Hadamard of the latent size
            before quantizing and rotate back afterwards.

    Returns:
        BF16 tensor of the same shape; values equal dequant(quant(x)).
    """
    orig_shape = x.shape
    dim = orig_shape[-1]
    n = x.numel() // dim
    dtype = x.dtype
    xf = x.reshape(n, dim).float()

    h = sylvester_hadamard(dim, x.device) if use_hadamard and dim & (dim - 1) == 0 else None
    if h is not None:
        xf = xf @ h

    if clip_ratio < 1.0:
        thr = _percentile_clip_threshold(xf, clip_ratio).unsqueeze(1)
        xf = torch.clamp(xf, min=-thr, max=thr)

    if group_size <= 0 or group_size >= dim:
        xg = xf
    else:
        xg = xf.reshape(n * (dim // group_size), group_size)

    qmax = float(2**bits - 1)
    row_min = xg.min(dim=-1, keepdim=True).values
    row_max = xg.max(dim=-1, keepdim=True).values
    scale = (row_max - row_min).clamp_min(1e-8) / qmax
    zero = (0.0 - row_min) / scale
    q = torch.clamp(torch.round(xg / scale + zero), 0.0, qmax)
    dq = (q - zero) * scale

    out = dq.reshape(n, dim) if dq.shape != (n, dim) else dq
    if h is not None:
        out = out @ h.transpose(0, 1)
    return out.reshape(orig_shape).to(dtype)


def fp8_fake_quant(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """FP8 round-trip (e4m3 / e5m2), storage dtype unchanged.

    torch_npu's copy kernel rejects fp8 casts on this stack (aclnnInplaceCopy
    561103), so fp8 simulation is not available yet; use INT modes for now.
    """
    raise RuntimeError(
        "fp8 fake-quant is not supported on this torch_npu build "
        "(fp8 cast hits aclnnInplaceCopy 561103); use VLLM_ASCEND_NOVA_BITS=2/3/4/8"
    )


class _NovaConfig:
    """Parsed once from vllm_ascend.envs on first use (worker processes)."""

    def __init__(self) -> None:
        from vllm_ascend import envs

        self.enabled = envs.VLLM_ASCEND_NOVA_FAKE_QUANT
        mode = str(envs.VLLM_ASCEND_NOVA_BITS)
        self.fp8_fmt: str | None = None
        self.vq = mode == "vq"
        if mode.startswith("fp8"):
            self.fp8_fmt = mode.split("_")[-1]  # e4m3 / e5m2
        elif not self.vq:
            self.bits = int(mode)
        self.group_size = int(envs.VLLM_ASCEND_NOVA_GROUP_SIZE)
        self.clip_ratio = float(envs.VLLM_ASCEND_NOVA_CLIP_RATIO)
        self.use_hadamard = bool(envs.VLLM_ASCEND_NOVA_HADAMARD)
        # "all" quantizes every latent write; "swa" only the 3-D [T, 1, 512]
        # SWA latent writes (compressed index KV stays BF16).
        self.scope = str(envs.VLLM_ASCEND_NOVA_SCOPE)
        self.debug = bool(envs.VLLM_ASCEND_NOVA_DEBUG)
        # VQ tier (NOVA's group-VQ K path, Hadamard-transform variant).
        self.vq_codebook = envs.VLLM_ASCEND_NOVA_VQ_CODEBOOK
        self.vq_collect = bool(envs.VLLM_ASCEND_NOVA_VQ_COLLECT)
        self.vq_dump_dir = envs.VLLM_ASCEND_NOVA_VQ_DUMP_DIR
        if self.enabled:
            # WARNING level so it is visible in worker logs: vllm attaches
            # handlers only to its own logger namespace, third-party INFO
            # propagates to a handler-less root and is dropped by lastResort.
            logger.warning(
                "[nova-kv] fake quant enabled: bits=%s group=%d clip=%.3f hadamard=%s scope=%s "
                "vq=%s collect=%s",
                mode,
                self.group_size,
                self.clip_ratio,
                self.use_hadamard,
                self.scope,
                self.vq,
                self.vq_collect,
            )
            # File-level evidence: the worker's lazily-loaded config lands in
            # /tmp/nova_hook_active_<pid> on the first KV write, proving the
            # hook fired and with what settings (logger output is not visible
            # in worker subprocesses).
            try:
                with open(f"/tmp/nova_hook_active_{os.getpid()}", "w") as f:
                    f.write(
                        f"pid={os.getpid()} bits={mode} group={self.group_size} clip={self.clip_ratio} "
                        f"hadamard={self.use_hadamard} scope={self.scope} vq={self.vq} collect={self.vq_collect}\n"
                    )
            except OSError:
                pass


_CFG: _NovaConfig | None = None


def _get_config() -> _NovaConfig:
    global _CFG
    if _CFG is None:
        _CFG = _NovaConfig()
    return _CFG


# VQ runtime state (per worker process).
_VQ_STATE: dict[str, object] = {}
_DEBUG_SEEN: set[int] = set()


def _get_vq(x: torch.Tensor):
    """Load the VQ codebook lazily; returns (codebook, ordinal_of_cache) or None."""
    if "cb" not in _VQ_STATE:
        from vllm_ascend import envs
        from vllm_ascend.nova_kv.vq import VQCodebook

        path = envs.VLLM_ASCEND_NOVA_VQ_CODEBOOK
        if not path:
            logger.warning("[nova-kv] BITS=vq but VLLM_ASCEND_NOVA_VQ_CODEBOOK is unset; VQ disabled")
            _VQ_STATE["cb"] = None
        else:
            try:
                _VQ_STATE["cb"] = VQCodebook.load(path, x.device)
            except Exception as e:  # noqa: BLE001
                logger.warning("[nova-kv] VQ codebook load failed (%s); VQ disabled", e)
                _VQ_STATE["cb"] = None
        _VQ_STATE["ord"] = {}
    return _VQ_STATE["cb"], _VQ_STATE["ord"]


def _get_collector():
    if "collector" not in _VQ_STATE:
        from vllm_ascend import envs
        from vllm_ascend.nova_kv.vq import LatentCollector

        _VQ_STATE["collector"] = LatentCollector(envs.VLLM_ASCEND_NOVA_VQ_DUMP_DIR, dim=0)
        import atexit

        atexit.register(_VQ_STATE["collector"].flush_all)
    return _VQ_STATE["collector"]


def maybe_fake_quant_kv(x: torch.Tensor, cache: torch.Tensor | None = None, tier: str = "swa") -> torch.Tensor:
    """Entry point hooked into DsaAttnKvPlan.dsa_kv_compress_scatter.

    Returns the round-tripped tensor (same dtype/shape) or x unchanged.
    `cache` (the per-layer cache tensor) identifies the layer for the VQ tier
    and the calibration collector.
    """
    cfg = _get_config()
    if not cfg.enabled or x.numel() == 0:
        return x
    # `tier` comes from the call site: SWA main KV vs compressed index KV.
    # Scope picks which tier the fake quantizer / collector touches:
    #   "all"      - every latent write
    #   "swa"      - SWA main KV only (index KV stays BF16)
    #   "compress" - compressed index KV only (SWA main KV stays BF16)
    if cfg.scope == "swa" and tier != "swa":
        return x
    if cfg.scope == "compress" and tier != "compress":
        return x
    if cfg.debug and cache is not None and id(cache) not in _DEBUG_SEEN:
        _DEBUG_SEEN.add(id(cache))
        logger.info(
            "[nova-kv][debug] cache write tier=%s shape=%s",
            tier, tuple(x.shape),
        )

    if cfg.vq_collect and cache is not None:
        dim = x.shape[-1]
        col = _get_collector()
        if col.dim == 0:
            col.dim = dim
        if dim == col.dim:
            col.add(id(cache), x)

    if cfg.vq:
        cb, ord_map = _get_vq(x)
        if cb is None or cache is None:
            return x
        key = id(cache)
        if key not in ord_map:
            ord_map[key] = len(ord_map)
        i = ord_map[key]
        if not cb.ensure(i, x.device):
            return x  # uncalibrated cache ordinal: keep BF16
        return cb.roundtrip(x, i)

    if cfg.fp8_fmt is not None:
        return fp8_fake_quant(x, cfg.fp8_fmt)
    return fake_quant_latent(
        x,
        bits=cfg.bits,
        group_size=cfg.group_size,
        clip_ratio=cfg.clip_ratio,
        use_hadamard=cfg.use_hadamard,
    )
