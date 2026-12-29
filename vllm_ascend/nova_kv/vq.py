#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Group-VQ fake quantization for the DeepSeek-V4 latent KV cache, ported from
# NOVA's K tier (calibration/group_vq_codec.py + vq_codebook.py in
# /home/w00608002/work/nova-kv):
#
#   r  = rotate(k) - mean
#   s  = sqrt(mean(r_i^2))            # per-token RMS (pertoken_norm)
#   idx[g] = argmin_j ||r_norm[g] - cb[g, j]||^2   # G=4 coords/group, K=256
#   k_hat = (cb[g, idx[g]] * s) + mean,  inverse-rotated
#
# NOVA uses a calibrated QPCA transform (forward/inverse from query second
# moments); without offline query calibration we substitute the Sylvester
# Hadamard rotation (zero-calibration), keeping the VQ tier itself intact:
# NG x 8 bit indices + one fp32 RMS per token ~= 2.06 bit/coord.
#

import logging
import os

import torch

from vllm_ascend.nova_kv.fake_quant import sylvester_hadamard

logger = logging.getLogger(__name__)

G = 4  # coords per VQ group (NOVA's packed requirement)
K = 256  # codewords per group (uint8 index)
CHUNK_TOKENS = 2048  # score tensor is [chunk, NG, K]; cap the memory


class VQCodebook:
    """Simplified NOVA-style codebook for the latent (single-head) KV.

    Layout: one codebook per *cache tensor identity*. DeepSeek-V4 has per-layer
    caches; layers are keyed by their ordinal of first appearance at runtime.
    """

    def __init__(self, dim: int, use_hadamard: bool = True) -> None:
        self.dim = dim
        self.ng = dim // G
        self.use_hadamard = use_hadamard
        # cb[i]: [NG, K, G] fp16 codebook for cache-ordinal i.
        self.cb: list[torch.Tensor] = []
        # mean[i]: [dim] fp32 (per-cache-ordinal mean in the rotated domain).
        self.mean: list[torch.Tensor] = []
        # QPCA transform (mutually exclusive with hadamard):
        #   fwd[i]/inv[i]: [dim, dim] fp32, r = (x - mean) @ fwd, x ~= r @ inv + mean.
        # fwd @ inv == I strictly (V orthogonal), see train_vq.py for construction.
        self.fwd: list[torch.Tensor] = []
        self.inv: list[torch.Tensor] = []

    # -- persistence -------------------------------------------------------

    @staticmethod
    def load(path: str, device: torch.device) -> "VQCodebook":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        cbq = VQCodebook(blob["dim"], blob["use_hadamard"])
        cbq.cb = [c.to(device) for c in blob["cb"]]
        cbq.mean = [m.to(device) for m in blob["mean"]]
        cbq.fwd = [f.to(device) for f in blob.get("fwd", [])]
        cbq.inv = [i.to(device) for i in blob.get("inv", [])]
        cbq.dim = blob["dim"]
        cbq.ng = cbq.dim // G
        logger.info("[nova-kv] VQ codebook loaded: %d caches from %s", len(cbq.cb), path)
        return cbq

    def save(self, path: str) -> None:
        blob = {"dim": self.dim, "use_hadamard": self.use_hadamard, "g": G, "k": K,
                "cb": [c.cpu() for c in self.cb], "mean": [m.cpu() for m in self.mean]}
        if self.fwd:
            blob["fwd"] = [f.cpu() for f in self.fwd]
            blob["inv"] = [i.cpu() for i in self.inv]
        torch.save(blob, path)

    def ensure(self, ordinal: int, device: torch.device) -> bool:
        """True if a codebook exists for cache ordinal `ordinal`."""
        return ordinal < len(self.cb)

    # -- quantize / dequantize ---------------------------------------------

    def roundtrip(self, x: torch.Tensor, ordinal: int) -> torch.Tensor:
        """Quantize-dequantize round-trip on a [T, ..., dim] latent tensor."""
        cb = self.cb[ordinal]
        mean = self.mean[ordinal]
        orig_shape = x.shape
        t = torch.nan_to_num(x.reshape(-1, self.dim).float(), nan=0.0, posinf=0.0, neginf=0.0)
        t = torch.clamp(t, -1e4, 1e4)  # padded/uninitialized rows must not overflow fp32 squares
        if self.use_hadamard:
            m_fwd = sylvester_hadamard(self.dim, x.device)
            m_inv = m_fwd.transpose(0, 1)
        elif self.fwd and ordinal < len(self.fwd):
            m_fwd = self.fwd[ordinal]
            m_inv = self.inv[ordinal]
        else:
            m_fwd = None
            m_inv = None
        if m_fwd is not None:
            t = t @ m_fwd
        t = t - mean
        s = t.pow(2).mean(dim=-1).clamp_min(1e-8).sqrt()  # [T]
        r = (t / s.unsqueeze(1)).reshape(-1, self.ng, G)  # [T, NG, G]

        out_rows = []
        for c0 in range(0, r.shape[0], CHUNK_TOKENS):
            rc = r[c0 : c0 + CHUNK_TOKENS]  # [C, NG, G]
            # squared distance = |rc|^2 - 2<rc,cb> + |cb|^2 (|rc|^2 is const per row)
            dist = -2.0 * torch.einsum("cng,nkg->cnk", rc, cb.float())
            dist += cb.float().pow(2).sum(-1).unsqueeze(0)  # [1, NG, K]
            idx = dist.argmin(dim=-1)  # [C, NG]
            rq = cb.float()[torch.arange(self.ng, device=x.device).unsqueeze(0), idx]  # [C, NG, G]
            out_rows.append(rq)
        rq = torch.cat(out_rows, dim=0).reshape(-1, self.dim)
        t = rq * s.unsqueeze(1) + mean
        if m_inv is not None:
            t = t @ m_inv
        return t.reshape(orig_shape).to(x.dtype)


# -- latent collection for offline codebook training -------------------------


class LatentCollector:
    """Accumulates per-cache-tensor latent writes to train VQ codebooks.

    The KV write hook sees no layer id, but every layer owns a distinct cache
    tensor, so buckets are keyed by id(cache) and ordinal-mapped by first
    appearance. Buckets are flushed to <dir>/latent_<i>.pt on shutdown-ish
    boundaries (max_tokens_per_bucket).
    """

    def __init__(self, dirpath: str, dim: int, max_tokens: int = 1024) -> None:
        os.makedirs(dirpath, exist_ok=True)
        self.dirpath = dirpath
        self.dim = dim
        self.max_tokens = max_tokens
        self._ordinals: dict[int, int] = {}
        self._bufs: dict[int, list[torch.Tensor]] = {}
        self._counts: dict[int, int] = {}
        self._flushed: dict[int, int] = {}

    def add(self, cache_id: int, x: torch.Tensor) -> None:
        if cache_id not in self._ordinals:
            self._ordinals[cache_id] = len(self._ordinals)
        i = self._ordinals[cache_id]
        rows = x.reshape(-1, self.dim).float().cpu()
        rows = rows[~torch.isnan(rows).any(dim=-1)]
        rows = rows[rows.abs().amax(dim=-1) < 100.0]  # drop magnitude-garbage rows
        self._bufs.setdefault(i, []).append(rows)
        self._counts[i] = self._counts.get(i, 0) + rows.shape[0]
        if self._counts[i] >= self.max_tokens:
            self._flush(i)

    def _flush(self, i: int) -> None:
        if not self._bufs.get(i):
            return
        # Sharded filenames: worker subprocesses die on SIGTERM without
        # running atexit handlers, so every shard is written as soon as its
        # bucket fills; training globs latent_<i>_<k>.pt per bucket.
        k = self._flushed.get(i, 0)
        torch.save(
            torch.cat(self._bufs[i], dim=0),
            os.path.join(self.dirpath, f"latent_{i}_{k}.pt"),
        )
        self._bufs[i] = []
        self._counts[i] = 0
        self._flushed[i] = k + 1

    def flush_all(self) -> None:
        for i in list(self._ordinals.values()):
            self._flush(i)
