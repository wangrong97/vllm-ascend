#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Train the simplified NOVA VQ codebook from latents collected on the KV write
# path (see vq.py LatentCollector). Lloyd k-means per (bucket, group), mirroring
# nova-kv calibration/group_vq_codec.py: random init, empty clusters revived by
# the farthest point, 25 iterations.
#
# Usage:
#   python3 -m vllm_ascend.nova_kv.train_vq --dump <dump_dir> --out codebook.pt \
#       [--device npu:8] [--iters 25]
# The bucket ordinal here equals the runtime cache ordinal, so the resulting
# file drops straight into VLLM_ASCEND_NOVA_VQ_CODEBOOK.
#

import argparse
import glob
import logging
import os
import re

import torch

from vllm_ascend.nova_kv.fake_quant import sylvester_hadamard
from vllm_ascend.nova_kv.vq import G, K, VQCodebook

logger = logging.getLogger(__name__)


def kmeans_group(data: torch.Tensor, k: int, iters: int, seed: int) -> torch.Tensor:
    """Lloyd k-means over [N, G] -> [k, G] fp32.

    data: [N, G] fp32 on device. Random init; empty clusters take the point
    farthest from its assigned centroid (nova-kv group_vq_codec.py L108-113).
    """
    n = data.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n, generator=gen)[:k].to(data.device)
    cb = data[perm].clone()

    for _ in range(iters):
        # squared distances [N, k]
        d2 = -2.0 * data @ cb.T
        d2 += cb.pow(2).sum(-1).unsqueeze(0)
        assign = d2.argmin(dim=-1)  # [N]
        new_cb = torch.zeros_like(cb)
        counts = torch.zeros(k, device=data.device, dtype=data.dtype)
        new_cb.scatter_add_(0, assign.unsqueeze(-1).expand(-1, data.shape[1]), data)
        counts.scatter_add_(0, assign, torch.ones_like(data[:, 0]))
        empty = counts == 0
        if empty.any():
            # revive with the globally farthest points
            point_err = d2.gather(1, assign.unsqueeze(1)).squeeze(1)
            far = point_err.argsort(descending=True)
            cand = far[: int(empty.sum().item())]
            new_cb[empty] = data[cand]
            counts[empty] = 1
        cb = new_cb / counts.unsqueeze(-1)
    return cb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="dir with latent_<i>.pt from LatentCollector")
    ap.add_argument("--out", required=True, help="output codebook.pt path")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transform", choices=["hadamard", "qpca"], default="hadamard",
                    help="rotation domain: hadamard (zero-calibration) or qpca "
                         "(data-adaptive whitening, Sigma_Q = I for now)")
    ap.add_argument("--sigma-q", default=None,
                    help="optional [D,D] query second-moment .pt for true QPCA; "
                         "absent -> identity (PCA whitening)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO)
    device = torch.device(args.device)
    all_files = sorted(glob.glob(os.path.join(args.dump, "latent_*.pt")),
                       key=lambda p: (int(re.search(r"latent_(\d+)", p).group(1)), p))
    buckets: dict[int, list[str]] = {}
    for f in all_files:
        buckets.setdefault(int(re.search(r"latent_(\d+)", f).group(1)), []).append(f)
    if not all_files:
        raise SystemExit(f"no latent_*.pt under {args.dump}")

    first = torch.load(all_files[0], map_location="cpu", weights_only=True)
    dim = first.shape[1]
    use_hadamard = args.transform == "hadamard"
    cbq = VQCodebook(dim, use_hadamard=use_hadamard)

    def build_qpca(x_full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """NOVA QPCA transform, Sigma_Q-weighted (identity for now):
        M = Sqrt(Sigma_Q) Cov(K) Sqrt(Sigma_Q);  V = eigh(M) desc;
        fwd = Sqrt(Sigma_Q) V (stratified column shuffle folded in);
        inv = V^T Sqrt(Sigma_Q)^-1 (strict inverse since V orthogonal).
        Transform-domain euclidean error == attention-logit distortion
        (generalized Parseval) - that is the point of QPCA.
        """
        d = x_full.shape[1]
        xs = x_full.detach().cpu().double()  # eigh in fp64 on CPU (fast at 512)
        if args.sigma_q:
            sq = torch.load(args.sigma_q, map_location="cpu", weights_only=True).double()
            if sq.ndim == 1:
                sq = torch.diag(sq)
            sq = 0.5 * (sq + sq.T)  # symmetrize
            w_sq, v_sq = torch.linalg.eigh(sq)
            w_sq = w_sq.clamp_min(1e-8)  # regularize
            sq_half = (v_sq * w_sq.sqrt().unsqueeze(0)) @ v_sq.T
            sq_ihalf = (v_sq * w_sq.rsqrt().unsqueeze(0)) @ v_sq.T
        else:
            sq_half = torch.eye(d, dtype=torch.float64)
            sq_ihalf = torch.eye(d, dtype=torch.float64)
        xs = xs - xs.mean(dim=0, keepdim=True)
        cov = (xs.T @ xs) / max(1, xs.shape[0] - 1)
        m = sq_half @ cov @ sq_half
        w, v = torch.linalg.eigh(m)
        v = v[:, torch.argsort(w, descending=True)]  # eigen-descending
        # stratified grouping (nova): coordinate i -> group i%NG, folded into cols
        ng = d // G
        perm = [g * G + (i // ng) for i in range(d) for g in [i % ng]]
        fwd = (sq_half @ v)[:, perm].contiguous().float()
        inv = (v.T @ sq_ihalf)[perm, :].contiguous().float()
        return fwd, inv

    for i, flist in sorted(buckets.items()):
        x = torch.cat([torch.load(f, map_location="cpu", weights_only=True) for f in flist], dim=0)
        x = x[~torch.isnan(x).any(dim=-1)]  # defensive: drop padded/uninitialized rows
        x = x[x.abs().amax(dim=-1) < 100.0]  # drop magnitude-garbage rows
        x = x.to(device)  # [N, dim]
        if use_hadamard:
            m_fwd = sylvester_hadamard(dim, device)
            m_inv = m_fwd.transpose(0, 1)
        else:
            fwd, inv = build_qpca(x.float())
            m_fwd, m_inv = fwd.to(device), inv.to(device)
            cbq.fwd.append(fwd.cpu()); cbq.inv.append(inv.cpu())
        xf = (x @ m_fwd).float()
        mean = xf.mean(dim=0)
        xf = xf - mean
        # NOVA keeps mean in the transform domain; xf below is (x@fwd - mean).
        s = xf.pow(2).mean(dim=-1).clamp_min(1e-8).sqrt()
        r = (xf / s.unsqueeze(1)).reshape(-1, dim // G, G)  # [N, NG, G]
        n, ng = r.shape[0], r.shape[1]
        flat = r.permute(1, 0, 2).reshape(ng, n, G).contiguous()  # [NG, N, G]
        cbs = torch.empty(ng, K, G, device=device, dtype=torch.float32)
        for g in range(ng):
            cbs[g] = kmeans_group(flat[g], K, args.iters, args.seed + i * 1000 + g)
        cbq.cb.append(cbs.to(torch.float16))
        cbq.mean.append(mean)
        # training-set reconstruction error (per-group argmin, batched)
        dist = -2.0 * torch.einsum("gnx,gkx->gnk", flat, cbs.float())
        dist += cbs.float().pow(2).sum(-1).unsqueeze(1)  # [NG, N, K]
        idx = dist.argmin(-1)  # [NG, N]
        rq = cbs.float().gather(1, idx.unsqueeze(-1).expand(-1, -1, G))  # [NG, N, G]
        err = (rq - flat).pow(2).mean().item()
        logger.info("[bucket %d] trained %d groups, roundtrip mse %.5f", i, ng, err)

    cbq.save(args.out)
    logger.info("[nova-kv] codebook saved: %s (%d buckets)", args.out, len(cbq.cb))


if __name__ == "__main__":
    main()
