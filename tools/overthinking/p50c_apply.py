#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p50c OverThinking 抑制 —— W2A8(vq2a8 source-v3)真实权重挂载工具。

算法(《OverThinking抑制算法.md》):4 对「有效/重复」前缀对齐探针做一次
teacher-forced 前向,估出残差流的重复方向 u;对打分选中的 (层,专家) w2
做超量秩一消去 W ← W − α·u·cᵀ(α=6,投影 × −5)。

写回方式(2026-12-15 用户指示:统一 MXFP4,取消 VQ2 重量化):
  * 任意格式(VQ2 / MXFP4 / BF16 原精度)的 w2:
      反量化到 W16(BF16) → 编辑(W−α·u·cᵀ) → MXFP4 重新编码 → W4
  * 原 VQ2 目标删除 codebooks/packed_indices/out_dim_scale 三件套,
      改写 weight/scale(MXFP4 两件套);不再需要 Hessian。
  * 运行时按张量名识别格式(experts.json 自述 summary),
      与现网"热点回退 MXFP4"混合格式同构。
  (历史:12-02 ~ 12-14 为 VQ2→VQ2(Hessian 重量化)/ MXFP4→MXFP4 原格式写回)

坐标系(absorbed 路线):残差流整体换基(hidden@R),attention/router/
embed/head/hc 全折叠。--src 用吸收版 ckpt。

用法:
  python tools/overthinking/p50c_apply.py measure \
      --src <吸收版 BF16> --probes probes.json --work ./ot_work
  python tools/overthinking/p50c_apply.py edit \
      --src <吸收版 BF16> --ckpt <v3 导出目录> --work ./ot_work \
      --hessian-dir <Hessian 目录> --output <编辑后的新 v3 目录>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("overthinking.p50c")

VPTQ_REPO = os.environ.get(
    "VPTQ_REPO", "/mnt/share/w00608002/work/VPTQ/VPTQ")
TILE = 32
V = 2

# =========================================================================
# 纯函数:wrap 旋转(absorbed 路线不需要,保留备用)
# =========================================================================


def _sylvester(n: int) -> torch.Tensor:
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1),
                       torch.cat([H, -H], 1)], 0)
    return H


# =========================================================================
# 纯函数:MXFP4 编码(标准 E2M1 网格 + E8M0)
# =========================================================================
_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def mxfp4_encode(w: torch.Tensor, ceil_x: float = 7.25):
    x = w.detach().float()
    n, d = x.shape
    pad = (-d) % TILE
    if pad:
        x = F.pad(x, (0, pad))
    xb = x.view(n, -1, TILE)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    s = torch.ceil(torch.log2(amax / ceil_x + 9.6e-7))
    s = s.clip(-127 - 2, 127 - 2)
    xb2 = xb.abs() / torch.exp2(s)
    grid = torch.tensor(_GRID)
    mid = (grid[1:] + grid[:-1]) / 2
    idx = torch.bucketize(xb2, mid)
    code = ((xb < 0).to(torch.uint8) << 3) | idx.to(torch.uint8)
    sb = (s + 127).to(torch.uint8)
    flush = s < -127
    sb = torch.where(flush, torch.zeros_like(sb), sb)
    code = torch.where(flush, torch.zeros_like(code), code)
    c = code.view(n, -1)
    packed = (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()
    # 2026-12-16 修:scale 必须以 F8_E8M0 存储(与 DEPLOY 原生 MXFP4、
    # 运行时 source_projection_fields 的 "F8_E8M0" 校验一致);
    # sb = s+127 恰好就是 e8m0 的偏置指数字节,直接位视图转换。
    # (旧版写 uint8,加载时报 Incorrect source-v3 tensor dtype/shape)
    scale = sb.view(n, -1)[:, :(d + 31) // 32].view(torch.float8_e8m0fnu)
    return packed[:, :d // 2], scale


# =========================================================================
# VQ2 解码:从 v3 字段反量化回稠密
# =========================================================================
def decode_vq2(cb, pk, ods, n_out, n_in):
    """v3 VQ2 字段 → 稠密 (n_out, n_in) fp32(含 row_scale 乘回)。

    cb:  codebooks (N/32, K/32, 16, 2) fp8_e4m3
    pk:  packed_indices (N/32, K/16, 16, 8) uint8
    ods: out_dim_scale (N,) uint64(低32位 = fp32 位型)

    spec 3.1 竖条约定(与 native DecodeW2Lut 一致):字节 (k16, ki, b) 的
    低 nibble 查行对 2b(行 4b..4b+1)、高 nibble 查行对 2b+1(行
    4b+2..4b+3),列 j = 16*k16 + ki。
    """
    # 解码 out_dim_scale → fp32
    scale = (ods & 0xFFFFFFFF).to(torch.int32).view(torch.float32)

    b = pk.long()
    lo = b & 0xF
    hi = b >> 4
    out = torch.empty(n_out, n_in, dtype=torch.float32)
    for n in range(pk.shape[0]):            # N/32
        for k16 in range(pk.shape[1]):      # K/16
            lut = cb[n, k16 // 2].float()   # (16 码字, 2)
            v_lo = lut[lo[n, k16]]          # (ki, b, 2)
            v_hi = lut[hi[n, k16]]
            tile = torch.empty(TILE, 16)
            tile[0::4] = v_lo[:, :, 0].t()  # (b, ki)
            tile[1::4] = v_lo[:, :, 1].t()
            tile[2::4] = v_hi[:, :, 0].t()
            tile[3::4] = v_hi[:, :, 1].t()
            out[n * TILE:(n + 1) * TILE,
                16 * k16:16 * k16 + 16] = tile

    return out * scale[:, None]


def decode_mxfp4(codes, scale_bytes, n_out, n_in):
    """v3 MXFP4 字段 → 稠密 (n_out, n_in) fp32。"""
    # 2026-12-16 修:scale 标准存储为 F8_E8M0(与 DEPLOY 原生 MXFP4 一致),
    # 先 view 回原始字节再解码;兼容旧 U8 存法。
    if scale_bytes.dtype != torch.uint8:
        scale_bytes = scale_bytes.view(torch.uint8)
    grid = torch.tensor(_GRID)
    lo = (codes & 0xF).long()
    hi = (codes >> 4).long()
    idx4 = torch.stack([lo, hi], dim=-1).reshape(n_out, n_in)
    s = (scale_bytes.long() - 127).exp2().repeat_interleave(
        TILE, dim=1)[:, :n_in]
    return torch.where((idx4 >> 3) == 1, -1.0, 1.0) * \
        grid[idx4 & 7] * s

# =========================================================================
# VQ2 重新量化(基于 Hessian)
# =========================================================================
def requantize_vq2(W_edit, hess_diag, n_out, n_in):
    """编辑后的稠密权重 → VQ2 v3 字段(基于 Hessian 的 K-means + 逐列量化)。

    简化版 VQ2:保持与原量化相同的 tile 几何(32×32, k=16, v=2),
    用 Hessian 对角加权做 K-means 码本生成,然后逐列最近邻分配索引。
    """
    nt = n_out // TILE
    kt = n_in // TILE

    # 1) row-fp8 归一化(与原量化一致)
    row_peak = W_edit.abs().amax(dim=1, keepdim=True).clamp(min=1e-10)
    row_scale = (row_peak / 448.0).squeeze(1)   # (N,)
    W_norm = W_edit / row_peak * 448.0          # 峰对齐到 448

    # 2) 按 tile 构建 K-means 数据(Hessian 对角加权)
    all_cb = torch.zeros(nt, kt, 16, V, dtype=torch.float32)
    all_pk = torch.zeros(nt, kt * 2, 16, 8, dtype=torch.uint8)

    hess_tile = hess_diag[:n_in]  # (K,) 对角

    for n in range(nt):
        for k in range(kt):
            tile = W_norm[n * TILE:(n + 1) * TILE,
                          k * TILE:(k + 1) * TILE]  # (32, 32)
            # 展开为向量:每列 16 个 v=2 的向量
            # tile (32, 32) → (16 vec, 32 cols, 2) → (32 cols, 16 vec, 2)
            vecs = tile.reshape(TILE // V, V, TILE).permute(
                2, 0, 1)  # (32, 16, 2)
            flat = vecs.reshape(-1, V)  # (32*16, 2) = (512, 2)

            # Hessian 权重(每列一个权重,expand 到向量)
            w_col = hess_tile[k * TILE:(k + 1) * TILE]  # (32,)
            w_vec = w_col.unsqueeze(1).expand(TILE, TILE // V).reshape(-1)

            # K-means(k=16,加权,少量迭代)
            k_centers = _weighted_kmeans(flat, w_vec, k=16, iters=5)
            all_cb[n, k] = k_centers  # (16, 2)

            # 分配索引(最近邻)
            dist = torch.cdist(flat, k_centers)  # (512, 16)
            idx = dist.argmin(dim=1)  # (512,)
            # 重排为 (32 cols, 16 vec) → spec 3.1 竖条打包
            # flat 按 (col 外层, vec 内层) 排列,reshape 直接恢复
            idx2 = idx.reshape(TILE, TILE // V)  # (32, 16):列 × 行对
            # 字节 [half, ki, b]:低 nibble = 行对 2b、高 nibble = 行对
            # 2b+1;列 j = 16*half + ki(一字节覆盖同列连续 4 行)
            lo = idx2[:, 0::2]                     # (32, 8) 行对 0,2,…
            hi = idx2[:, 1::2]                     # (32, 8) 行对 1,3,…
            byte = (lo | (hi << 4)).to(torch.uint8).reshape(
                2, 16, 8)                          # (half, ki, b)
            for half in range(2):
                all_pk[n, k * 2 + half] = byte[half]

    # 3) out_dim_scale 编码(scale13zero:FP32 位型低 13 位截断,
    #    runtime vq2a8_gs32 ABI 硬校验,truncate 不进位;
    #    dtype 必须 U64——repack 契约校验,12-07 实锤 I64 被拒)
    ods = ((row_scale.view(torch.int32).to(torch.int64)
            & 0xFFFFFFFF & ~0x1FFF).to(torch.uint64))

    return all_cb.to(torch.float8_e4m3fn), all_pk, ods


def _weighted_kmeans(data, weights, k=16, iters=5):
    """Hessian 加权 K-means(简化版,用于 p50c 重量化)。"""
    n = data.shape[0]
    if n <= k:
        # 数据点少于 k,直接用数据作为中心
        centers = torch.zeros(k, data.shape[1])
        centers[:n] = data
        return centers

    # 初始化:加权随机采样
    idx = torch.multinomial(weights.clamp(min=1e-10), k, replacement=False)
    centers = data[idx].clone()

    for _ in range(iters):
        # 分配
        dist = torch.cdist(data, centers)  # (n, k)
        assign = dist.argmin(dim=1)  # (n,)
        # 更新(加权均值)
        for j in range(k):
            mask = assign == j
            if mask.any():
                w = weights[mask]
                centers[j] = (data[mask] * w.unsqueeze(1)).sum(0) / \
                    w.sum().clamp(min=1e-10)

    return centers


# =========================================================================
# Hessian 加载
# =========================================================================
_HESS_DIAG_CACHE = {}   # {layer_file: {group_key: diag(n_in,)}}


def load_hessian_diagonal(hessian_dir, layer, expert_key, n_in):
    """从 Hessian 目录加载指定专家 w2 的 Hessian 对角线。

    hessian_dir: Hessian 采集目录(如 calibR9-block32-rot)
    layer: 层号(0-based)
    expert_key: 专家 ID(int)或 "shared"
    n_in: w2 的输入维(2048)
    返回: (n_in,) 对角线向量;找不到则返回均匀权重

    2026-12-09 修:.pt 是 torch.save 的 dict(每键 {hessian, mean,
    n_tokens}),原实现误用 safetensors safe_open 打开 .pt,必然
    "header too large" 失败 → 均匀权重降级。现改 torch.load,并在
    首次加载时抽取该层全部对角缓存(整层 .pt 数十 GB,只留对角)。
    """
    layer_file = os.path.join(hessian_dir, f"layer_{layer:04d}.pt")
    if not os.path.exists(layer_file):
        logger.warning("Hessian 层文件不存在:%s,使用均匀权重", layer_file)
        return torch.ones(n_in)

    group_key = (f"ffn.experts.{expert_key}.w2"
                 if expert_key != "shared"
                 else "ffn.shared_experts.w2")

    if layer_file not in _HESS_DIAG_CACHE:
        try:
            d = torch.load(layer_file, map_location="cpu",
                           weights_only=False)
            diag_map = {}
            for k, v in d.items():
                H = v.get("hessian") if isinstance(v, dict) else None
                if H is not None and H.dim() == 2 and H.shape[0] > 1:
                    diag_map[k] = torch.diagonal(H).float().clone()
            _HESS_DIAG_CACHE[layer_file] = diag_map
            logger.info("Hessian 层缓存:%s(%d 键对角)", layer_file,
                        len(diag_map))
            del d
        except Exception as err:
            logger.warning("Hessian 加载失败(%s),使用均匀权重", err)
            _HESS_DIAG_CACHE[layer_file] = {}

    diag = _HESS_DIAG_CACHE[layer_file].get(group_key)
    if diag is None:
        logger.warning("Hessian 无键 %s,使用均匀权重", group_key)
        return torch.ones(n_in)
    return diag


# =========================================================================
# 配对数学
# =========================================================================
def _paired_diff_loose(rows):
    """宽松配对差分(与 quant_measure.paired_diff_loose 同源):
    seq 奇偶对单边缺失时用同侧全局均值替代,每对都能配对。"""
    n_pairs = len(rows) // 2
    valids = [rows[2 * i] for i in range(n_pairs) if rows[2 * i] is not None]
    repeats = [rows[2 * i + 1] for i in range(n_pairs)
               if rows[2 * i + 1] is not None]
    if not valids or not repeats:
        return None
    v_mean = torch.stack(valids).mean(0)
    r_mean = torch.stack(repeats).mean(0)
    diffs = []
    for i in range(n_pairs):
        v = rows[2 * i] if rows[2 * i] is not None else v_mean
        r = rows[2 * i + 1] if rows[2 * i + 1] is not None else r_mean
        diffs.append(r - v)
    return torch.stack(diffs).mean(0)


def paired_diff(x, pm=None):
    d = x[1::2] - x[0::2]
    if pm is not None:
        d = d[pm]
        if d.shape[0] == 0:
            return None
    return d.mean(0)


def gather(rows):
    if all(r is not None for r in rows):
        return torch.stack(rows), None
    valid = torch.tensor([r is not None for r in rows])
    if len(rows) % 2:
        rows = rows[:-1]
        valid = valid[: len(rows)]
    pm = valid[0::2] & valid[1::2]
    if not pm.any():
        return None, None
    ref = next(r for r in rows if r is not None)
    x = torch.full((len(rows), ref.numel()), float("nan"))
    for i, r in enumerate(rows):
        if r is not None:
            x[i] = r
    return x, pm


# =========================================================================
# 稠密源读取
# =========================================================================
_SRC_IDX_CACHE = {}


def src_weight_map(src_dir):
    if src_dir not in _SRC_IDX_CACHE:
        _SRC_IDX_CACHE[src_dir] = json.load(open(os.path.join(
            src_dir, "model.safetensors.index.json")))["weight_map"]
    return _SRC_IDX_CACHE[src_dir]


def load_dense_weight(src_dir, name):
    with safe_open(os.path.join(src_dir, src_weight_map(src_dir)[name]),
                   framework="pt") as f:
        return f.get_tensor(name).float()


# =========================================================================
# measure(与之前相同)
# =========================================================================
class ProbeCollector:
    """单序列前向:残差边界(尾窗,u 方向用)+ 每专家 w2 输入的段内均值。

    w2 统计粒度(2026-12-09 用户指示,A2 方案):专家维度——不按 token
    位置尾窗,该专家在「有效段」(pos ≥ n_prefix)命中的全部 token 取平均,
    每序列每专家存一个向量 rec["seg"]。
    """

    def __init__(self, model, tu, ts, n_i, n_prefix=0):
        self.tu, self.ts, self.n_i = tu, ts, n_i
        self.n_prefix = n_prefix
        self.handles = []
        self.gate_idx = {}
        self.ffn_in, self.ffn_out, self.w2 = {}, {}, {}
        self.final_out = None
        self._attach(model)

    def _attach(self, model):
        # final norm 输入流(= Block[n-1] 输出,hc_post 合并后;2026-12-10 修:
        # build_empty_model 空骨架的 norm 从未被调用(head 被 streamed_forward
        # 跳过),挂 norm hook 拿不到输出 → final_out=None × 8。
        # 改挂最后一个 Block 的输出 hook,与 final norm 输入同位置。
        n_layers = len(model.layers)
        self.handles.append(model.layers[n_layers - 1]
                            .register_forward_hook(self._mk_final()))
        for li, layer in enumerate(model.layers):
            ffn = layer.ffn
            self.handles.append(ffn.register_forward_pre_hook(
                self._mk_in(li)))
            self.handles.append(ffn.register_forward_hook(
                self._mk_out(li)))
            self.handles.append(ffn.gate.register_forward_hook(
                self._mk_gate(li)))
            self.handles.append(ffn.shared_experts.w2
                                .register_forward_pre_hook(
                                    self._mk_w2(li, "shared")))
            for ei, ex in enumerate(ffn.experts):
                if ex is not None:
                    self.handles.append(ex.w2.register_forward_pre_hook(
                        self._mk_w2(li, ei)))

    def _tail(self, x, win):
        w = min(win, self.n_i)
        return x[self.n_i - w:].float().mean(0).cpu()

    def _mk_in(self, li):
        def hook(_m, args):
            self.ffn_in[li] = self._tail(args[0][0], self.tu)
        return hook

    def _mk_final(self):
        def hook(_m, _a, out):
            # Block 输出 [b,s,hc_mult,d](残差流);压缩 hc 通道成主流:
            # 取 channel 0(等价 hc_head 的 pre 混合效果与 norm 输入;
            # 与 _mk_in/_mk_out 的 [b,s,d] 同口径需先 squeeze)
            o = out[0] if isinstance(out, tuple) else out
            if o.dim() == 4:
                o = o[:, :, 0, :]     # [b,s,hc,d] → [b,s,d](主流通道)
            self.final_out = self._tail(o[0], self.tu)
        return hook

    def _mk_out(self, li):
        def hook(_m, _a, out):
            self.ffn_out[li] = self._tail(out[0], self.tu)
        return hook

    def _mk_gate(self, li):
        def hook(_m, _a, output):
            _w, idx = output
            self.gate_idx[li] = idx.detach()
        return hook

    def _mk_w2(self, li, key):
        def hook(_m, args):
            x = args[0]
            if key == "shared":
                pos = torch.arange(x.shape[0], device=x.device)
            else:
                idx = self.gate_idx.get(li)
                if idx is None:
                    return
                # (idx == key) 是 (tokens, topk) 二维;nonzero 的
                # 第 0 列才是 token 位置(与 MoE.forward 的
                # torch.where(indices == i) 第 0 列一致)。
                # 12-07 修:原 flatten() 把 (token,slot) 展平,
                # 维度与 x(该专家收到的 token 数)不匹配,记录全跳过。
                pos = (idx == key).nonzero()[:, 0]
                if pos.numel() == 0 or x.shape[0] != pos.numel():
                    return
            rec = self.w2.setdefault(li, {}).setdefault(key, {})
            # A2 专家维度:有效段(pos ≥ n_prefix)命中 token 全段平均。
            # 分块累加(2026-12-09):长序列(shared 全程命中)一次性
            # x[m].float() 产生 GB 级临时,叠加碎片把临界的前向峰值
            # 推爆(NPU OOM 18.74GiB @ model.py indexer);分块后单次
            # 临时仅 ~32MB,均值结果与一次性 mean 逐位一致。
            m = pos >= self.n_prefix
            xs = x[m]
            n = xs.shape[0]
            if n:
                acc = torch.zeros(xs.shape[1], dtype=torch.float32,
                                  device=xs.device)
                for i in range(0, n, 4096):
                    acc += xs[i:i + 4096].float().sum(0)
                rec["seg"] = (acc / n).cpu()
        return hook


def phase_measure(args):
    sys.path.insert(0, VPTQ_REPO)
    from vptq.tools.deepseek_v4.loader import build_model, streamed_forward, \
        prefetch_weights

    pairs = json.load(open(args.probes, encoding="utf-8"))["pairs"]
    seqs = []
    for p in pairs:
        seqs.append(p["prefix"] + p["valid"])
        seqs.append(p["prefix"] + p["repeat"])
    os.makedirs(args.work, exist_ok=True)
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    try:
        tok = AutoTokenizer.from_pretrained(args.src)
    except Exception:
        tok = PreTrainedTokenizerFast(
            tokenizer_file=os.path.join(args.src, "tokenizer.json"))

    prefetch_weights(args.src)
    model = build_model(args.src, max_seq_len=args.max_seq_len,
                        device="cpu", skip_mtp=True)
    stats = {"n_i": [], "ffn_in": [], "ffn_out": [], "w2": []}
    for i, text in enumerate(seqs):
        ids = tok(text, return_tensors=None).input_ids
        n_i = len(ids)
        if n_i < max(args.tu, args.ts):
            raise SystemExit(f"探针 {i} 长度 {n_i} < 窗口")
        col = ProbeCollector(model, args.tu, args.ts, n_i)
        streamed_forward(
            model, torch.tensor([ids], dtype=torch.long),
            torch.device(args.device), residency="stream", batch_size=1,
        )
        for h in col.handles:
            h.remove()
        stats["n_i"].append(n_i)
        stats["ffn_in"].append(dict(col.ffn_in))
        stats["ffn_out"].append(dict(col.ffn_out))
        stats["w2"].append(col.w2)
        del col
        logger.info("探针 %d/%d 完成(n_i=%d)", i + 1, len(seqs), n_i)
    torch.save(stats, f"{args.work}/probe_stats.pt")

    n_layers = len(stats["ffn_in"][0])
    ffn_in = torch.stack([torch.stack(
        [s[li] for li in range(n_layers)]) for s in stats["ffn_in"]])
    delta_in = paired_diff(ffn_in)
    ffn_out = torch.stack([torch.stack(
        [s[li] for li in range(n_layers)]) for s in stats["ffn_out"]])
    delta_out = paired_diff(ffn_out)
    wm = src_weight_map(args.src)

    scored = []
    for li in range(n_layers):
        vec = delta_out[li] if li + 1 >= n_layers else delta_in[li + 1]
        u = vec / vec.norm()
        layer_w2 = [s["w2"].get(li, {}) for s in stats["w2"]]
        keys = sorted({k for d in layer_w2 for k in d},
                      key=lambda k: (isinstance(k, int), k))
        for key in keys:
            rows_tu = [d.get(key, {}).get("tu") for d in layer_w2]
            x, pm = gather(rows_tu)
            if x is None:
                continue
            da = paired_diff(x, pm)
            if da is None:
                continue
            wname = (f"layers.{li}.ffn.experts.{key}.w2.weight"
                     if key != "shared" else
                     f"layers.{li}.ffn.shared_experts.w2.weight")
            if wname not in wm:
                continue
            W2 = load_dense_weight(args.src, wname)
            q = float((u @ W2) @ da)
            scored.append({"layer": li, "key": key, "name": wname,
                           "q": q, "m": W2.shape[1]})
            del W2
    scored.sort(key=lambda t: t["q"], reverse=True)
    sel = scored[: args.top]
    json.dump({"tu": args.tu, "ts": args.ts, "n_seq": len(seqs),
               "selection": sel, "targets": scored[:64]},
              open(f"{args.work}/score.json", "w"),
              ensure_ascii=False, indent=1)
    logger.info("打分:%d 个目标,保留 %d", len(scored), len(sel))
    for t in scored[:10]:
        logger.info("  q=%9.4f  L%-3d %s", t["q"], t["layer"], t["name"])


# =========================================================================
# edit:保持原格式写回(VQ2→VQ2 或 MXFP4→MXFP4)
# =========================================================================
def phase_edit(args):
    score = json.load(open(f"{args.work}/score.json", encoding="utf-8"))
    stats = torch.load(f"{args.work}/probe_stats.pt",
                       weights_only=False, mmap=True)
    sel = score["selection"]
    # --top N(12-09):直接从全量 targets 降序截取,覆盖文件内 selection
    if getattr(args, "top", None):
        sel = score["targets"][: args.top]
    if not sel:
        raise SystemExit("score.json 无选中目标")
    # knee-json(12-09 用户指示):每目标"高于拐点"的神经元列,
    # 由 plot_neuron_knee.py 产出;提供时覆盖 --cols 的固定 topk
    knee_map = None
    if getattr(args, "knee_json", None):
        knee_list = json.load(open(args.knee_json, encoding="utf-8"))
        knee_map = {(r["layer"], r["key"]): r["cols"] for r in knee_list}
    n_layers = len(stats["ffn_in"][0])
    ffn_in = torch.stack([torch.stack(
        [s[li] for li in range(n_layers)]) for s in stats["ffn_in"]])
    delta_in = paired_diff(ffn_in)
    ffn_out = torch.stack([torch.stack(
        [s[li] for li in range(n_layers)]) for s in stats["ffn_out"]])
    delta_out = paired_diff(ffn_out)
    # 末层 u 口径统一(2026-12-09):L42 用 final norm 输出差分
    # (与 quant_measure 打分同源;旧 probe_stats.pt 需重采)
    delta_final = paired_diff(torch.stack(stats["final_out"]))

    # 输出自动命名(2026-12-09 用户指示):
    # <ckpt 目录名>-edited-a<α>-<时间>(α 入名,多版本并存可区分)
    if not args.output:
        import datetime
        ck = os.path.normpath(args.ckpt)
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        args.output = os.path.join(
            os.path.dirname(ck),
            f"{os.path.basename(ck)}-edited-a{args.alpha:g}-{ts}")
        logger.info("输出目录(自动命名):%s", args.output)
    if os.path.exists(args.output):
        raise SystemExit(f"{args.output} 已存在;请用全新目录")
    os.makedirs(args.output)
    manifest_records = []

    edit_layers = {}
    for t in sel:
        edit_layers.setdefault(t["layer"], []).append(t)
    layer_files = sorted(f for f in os.listdir(args.ckpt)
                         if f.startswith("layer_") and f.endswith(
                             ".safetensors"))
    idx_out = {}
    counts = {"w13_vq": 0, "w13_mxfp4": 0, "w2_vq": 0, "w2_mxfp4": 0}
    experts_json = {}

    for f_ in layer_files:
        li = int(f_[len("layer_"):].split(".")[0])
        rel = f_   # 1103 平铺布局:顶层 layer_NN.safetensors
        tensors = load_file(os.path.join(args.ckpt, f_))
        ej = {"w13_mxfp4": [], "w2_mxfp4": []}
        for k in list(tensors):
            base, field = k.rsplit(".", 1)
            parts = base.split(".")
            proj = parts[-1]
            if proj not in ("w13", "w2"):   # 仅路由专家投影进计数/清单
                continue
            is_mx = field in ("weight", "scale")
            counts[f"{proj}_{'mxfp4' if is_mx else 'vq'}"] += 1
            # 键形 layers.{li}.ffn.experts.{eid}.{proj}.{field}
            # → parts: [layers, li, ffn, experts, eid, proj]
            # 2026-12-15 修:原 parts[2]/parts[3] 错位(ffn/experts),
            # 导致 ej 清单自始为空(experts.json 由 sidecar 原样复制掩盖)
            if is_mx and len(parts) > 5 and parts[3] == "experts":
                ej[f"{proj}_mxfp4"].append(int(parts[4]))

        if li in edit_layers:
            for t in edit_layers[li]:
                key = t["key"]
                vec = (delta_final if li + 1 >= n_layers
                       else delta_in[li + 1])
                u = (vec / vec.norm()).float()
                base = (f"layers.{li}.ffn.experts.{key}.w2"
                        if key != "shared" else
                        f"layers.{li}.ffn.shared_experts.w2")

                # 判断当前格式(VQ2 / MXFP4 / BF16 原精度)
                is_vq2 = f"{base}.codebooks" in tensors
                is_bf16 = f"{base}.scale" not in tensors
                fmt = "VQ2" if is_vq2 else ("BF16" if is_bf16 else "MXFP4")

                # ---------- 第 1 步:反量化到 W16(BF16) ----------
                if is_vq2:
                    cb = tensors[f"{base}.codebooks"]
                    pk = tensors[f"{base}.packed_indices"]
                    ods = tensors[f"{base}.out_dim_scale"]
                    n_out = ods.shape[0]  # 4096
                    n_in = pk.shape[1] * 16  # K/16 * 16 = K
                    W_dense = decode_vq2(cb, pk, ods, n_out, n_in)
                    logger.info("  %s: VQ2 → W16 (%dx%d)",
                                base.split(".")[-2], n_out, n_in)
                elif is_bf16:
                    # 源 v3 的 shared expert / non-routed 是 BF16 原精度
                    # (FP8 转换在 repack 阶段)——直接取,无解码。
                    W_dense = tensors[f"{base}.weight"].float()
                    n_out, n_in = W_dense.shape
                    logger.info("  %s: BF16 原精度 (%dx%d)",
                                base.split(".")[-2], n_out, n_in)
                else:
                    codes = tensors[f"{base}.weight"]
                    sbytes = tensors[f"{base}.scale"]
                    n_out = codes.shape[0]
                    n_in = codes.shape[1] * 2
                    W_dense = decode_mxfp4(codes, sbytes, n_out, n_in)
                    logger.info("  %s: MXFP4 → W16 (%dx%d)",
                                base.split(".")[-2], n_out, n_in)

                # ---------- 第 2 步:计算编辑 ----------
                # A2(12-09):w2 统计读 "seg"(专家维度段内平均;
                # 旧 "ts" 尾窗键已废弃,新 probe_stats.pt 不再产出)
                rows_seg = [(s.get(li, {}).get(key) or {}).get("seg")
                            for s in stats["w2"]]
                # 与 quant_measure 一致的宽松配对(12-07):单边缺失
                # 用同侧全局均值替代,不要求对级 AND(路由专家命中率
                # 2.3%,严配对凑不齐 → da 为 None 崩)。
                da = _paired_diff_loose(rows_seg)
                if da is None or da.numel() != W_dense.shape[1]:
                    da = torch.zeros(W_dense.shape[1])
                proj_vec = u @ W_dense
                s_j = da * proj_vec
                # 列来源优先级(12-09 用户指示):knee-json 的拐点列
                # (每目标各自的高于拐点神经元) > 固定 --cols topk
                knee_cols = (knee_map.get((li, key))
                             if knee_map is not None else None)
                if knee_cols is not None:
                    cols = torch.tensor(knee_cols, dtype=torch.long)
                else:
                    cols = torch.topk(s_j, min(args.cols,
                                               s_j.numel())).indices
                c_vec = torch.zeros_like(proj_vec)
                c_vec[cols] = proj_vec[cols]
                W_edit = W_dense - args.alpha * torch.outer(u, c_vec)
                logger.info("  edit L%d %s:q=%.4f,%d 列,α=%.0f(%s)",
                            li, key, t["q"], len(cols), args.alpha, fmt)
                # 回溯档案:每个目标的编辑决策(12-09 用户指示;
                # 12-15 起 fmt_out 恒为 MXFP4)
                manifest_records.append({
                    "layer": li, "key": key, "q": t["q"], "fmt": fmt,
                    "fmt_out": "MXFP4",
                    "alpha": args.alpha, "n_cols": int(len(cols)),
                    "cols": cols.sort().values.tolist(),
                    "col_source": ("knee" if knee_cols is not None
                                   else f"topk{args.cols}"),
                })

                # ---------- 第 3 步:统一 MXFP4 写回 ----------
                # 2026-12-15 用户指示:编辑后一律 MXFP4 重新编码,
                # 取消 VQ2 重量化路径(原 VQ2 目标删除 VQ2 三件套、
                # 改写 MXFP4 两件套;BF16 原精度目标同样转 MXFP4)。
                # 运行时按张量名识别格式(experts.json 自述 summary),
                # 混合格式与现网"热点回退 MXFP4"同构,兼容。
                new_codes, new_sbytes = mxfp4_encode(W_edit)
                if is_vq2:
                    for suffix in ("codebooks", "packed_indices",
                                   "out_dim_scale"):
                        tensors.pop(f"{base}.{suffix}", None)
                    fmt_out = "VQ2→MXFP4"
                elif is_bf16:
                    fmt_out = "BF16→MXFP4"
                else:
                    fmt_out = "MXFP4"
                # 2026-12-16 修:scale 须按 F8_E8M0 存储(source-v3 spec,
                # 与 DEPLOY 原生 MXFP4 一致);E8M0 是 1 字节位型,直接 view。
                tensors[f"{base}.weight"] = new_codes
                tensors[f"{base}.scale"] = new_sbytes.view(
                    torch.float8_e8m0fnu)
                logger.info("  %s: W16 → MXFP4(%s)",
                            base.split(".")[-2], fmt_out)
                # experts 清单同步(原 VQ2/BF16 目标转为 mxfp4 成员)
                if key != "shared" and key not in ej["w2_mxfp4"]:
                    ej["w2_mxfp4"].append(key)

                del W_dense, W_edit

        save_file(tensors, os.path.join(args.output, rel),
                  metadata={"format_version": "3", "layer": str(li),
                            "format": "vq2_mixed_gs32_source",
                            "quant_method": "vq2a8",
                            "row_order": "natural_gate_then_up"})
        for k in tensors:
            idx_out[k] = rel
        experts_json[str(li)] = ej
        del tensors

    # sidecars(1103 布局:全局张量在 non_routed.safetensors,
    # 不写 quant.json;编辑不涉及全局张量,整文件复制。
    # experts.json 除外——VQ2/BF16→MXFP4 转换后清单过期,须重写:
    # 2026-12-15 之前 experts_json 只收集不写盘(清单与权重脱节)。
    for f_ in ("non_routed.safetensors", "config.json",
               "generation_config.json", "tokenizer.json",
               "tokenizer_config.json"):
        p = os.path.join(args.ckpt, f_)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(args.output, f_))
    # experts.json 重写:以原文件为底,逐层替换为编辑后实际清单
    # (w13_mxfp4/w2_mxfp4 去重排序;未编辑层照抄原层)
    ej_src = os.path.join(args.ckpt, "experts.json")
    if os.path.exists(ej_src):
        experts_doc = json.load(open(ej_src, encoding="utf-8"))
        layers_doc = experts_doc.setdefault("layers", {})
        for li_str, ej in experts_json.items():
            layers_doc[li_str] = {
                "w13_mxfp4": sorted(set(ej["w13_mxfp4"])),
                "w2_mxfp4": sorted(set(ej["w2_mxfp4"])),
            }
        json.dump(experts_doc,
                  open(os.path.join(args.output, "experts.json"), "w"),
                  ensure_ascii=False)
    idx_old = json.load(open(os.path.join(
        args.ckpt, "model.safetensors.index.json")))["weight_map"]
    # 2026-12-16 修:旧条目仅当所属 shard 未被重写时才补回。
    # layer_*.safetensors 全部由实际 tensors 重写,VQ2→MXFP4 编辑后
    # 旧 VQ2 键(codebooks/packed_indices/out_dim_scale)已不存在,
    # 原逻辑无差别补回导致 index/header inventory mismatch。
    layer_file_set = set(layer_files)
    for k, v in idx_old.items():
        if k not in idx_out and v not in layer_file_set:
            idx_out[k] = v
    json.dump({"metadata": {"total_size": 0}, "weight_map": idx_out},
              open(os.path.join(args.output,
                                "model.safetensors.index.json"), "w"))
    # 回溯档案(12-09 用户指示):随输出权重走,可查"动了哪些权重"
    import datetime
    json.dump({
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "ckpt": args.ckpt, "output": args.output,
        "work": args.work, "knee_json": args.knee_json,
        "alpha": args.alpha, "top": args.top,
        "n_targets": len(manifest_records),
        "edits": manifest_records,
    }, open(os.path.join(args.output, "edit_manifest.json"), "w"),
        ensure_ascii=False, indent=1)
    # 显式 α 标注(2026-12-09 用户指示):目录内可直读的编辑强度标记
    with open(os.path.join(args.output, "EDIT_ALPHA.txt"), "w") as fa:
        fa.write(f"alpha = {args.alpha}\n")
    logger.info("完成 → %s(1103 平铺布局,编辑目标统一 MXFP4 写回;"
                "编辑档案 edit_manifest.json,%d 目标,EDIT_ALPHA.txt α=%g)。",
                args.output, len(manifest_records), args.alpha)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("phase", choices=["measure", "edit", "all"])
    p.add_argument("--src",
                   help="吸收版 BF16 源目录(measure 用;量化域 measure"
                        " 已由 quant_measure.py 取代,edit 不需要)")
    p.add_argument("--ckpt", help="vq2a8 source-v3 checkpoint(编辑用)")
    p.add_argument("--probes", help="4 对探针 JSON(测量用)")
    p.add_argument("--hessian-dir",
                   help="Hessian 目录(VQ2 重量化用,如 calibR9-raw)")
    p.add_argument("--work", default="./ot_work")
    p.add_argument("--output", help="编辑后新 v3 目录")
    p.add_argument("--device", default="npu")
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--tu", type=int, default=36)
    p.add_argument("--ts", type=int, default=24)
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--knee-json",
                   help="plot_neuron_knee.py 产出的 neurons_knee.json;"
                        "提供时每目标用各自拐点列,覆盖 --cols")
    p.add_argument("--alpha", type=float, default=6.0)
    a = p.parse_args()
    if a.phase in ("measure", "all"):
        if not a.probes:
            p.error("measure 需要 --probes")
        phase_measure(a)
    if a.phase in ("edit", "all"):
        # --output 可缺省:phase_edit 内自动命名 <ckpt名>-edited-<时间>
        if not a.ckpt:
            p.error("edit 需要 --ckpt")
        # 2026-12-15:统一 MXFP4 写回后 Hessian 不再需要(VQ2 重量化已取消),
        # --hessian-dir 保留参数兼容但不再校验、不再使用
        phase_edit(a)


if __name__ == "__main__":
    main()
