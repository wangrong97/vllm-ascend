#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p50c 探针采集(量化权重域):激活/残差统计来自 DEPLOY 量化权重。

与 p50c_apply.py phase_measure 的区别:measure 不再用稠密 BF16 吸收版
前向,而是把 DEPLOY(S4 量化评测所用的同一份权重)逐层反量化后填进
vendored 模型再 teacher-forced prefill——探针的 valid/repair 配对在
量化模型的真实内部状态上采集,与 S4/S8 评测口径一致(S8 用 S7 编辑
后的 OT_V3,是另一份权重)。

流程:
  1) DEPLOY layer_NN.safetensors → 逐层反量化(attn/shared FP8 ×E8M0
     block128;专家 VQ2 spec 3.1 竖条;专家 MXFP4)→ BF16 填入模型层;
  2) streamed_forward 逐序列 prefill(残差流 ffn_in/ffn_out + 每专家
     w2 输入的尾窗统计,ProbeCollector 与 p50c_apply 同源);
  3) 打分:u @ W2 的 W2 也取自 DEPLOY 反量化(量化域投影)→ score.json;
  4) 产物 work/probe_stats.pt + work/score.json,p50c_apply.py edit
     直接衔接(--work 同目录)。

内存模型:DEPLOY 量化态驻页缓存(~90GB);每层反量化结果在
on_layer_start 填入、on_layer_done 释放,CPU RAM 峰值 ≈ 单层(~13GB)。
"""

import argparse
import json
import logging
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

VPTQ_REPO = "/mnt/share/w00608002/work/VPTQ/VPTQ"

from p50c_apply import (  # noqa: E402
    ProbeCollector,
    decode_mxfp4,
    decode_vq2,
    gather,
    paired_diff,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("quant_measure")

FP8_MAX = 448.0


# =========================================================================
# 向量化 VQ2 解码(spec 3.1;与 p50c_apply.decode_vq2 逐位一致,提速用)
# =========================================================================
def paired_diff_loose(rows):
    """宽松配对差分:seq 奇偶对(valid/repeat)单边缺失时用同侧
    全局均值替代,每对都能配对(用户指示 12-07;严配对要求对级
    AND,路由专家命中率 2.3% 下 0 目标)。

    rows: [r0_valid, r0_repeat, r1_valid, r1_repeat, ...](None=缺失)
    返回:Δa (K,) 或 None(某侧完全无统计)。"""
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


def decode_vq2_fast(cb, pk, ods, n_out, n_in):
    """cb (N/32,K/32,16,2) pk (N/32,K/16,16,8) ods (N,) → (N,K) fp32。"""
    lut = cb.float()                                    # (N32,K32,16,2)
    b = pk.long()                                       # (N32,K16,ki,b)
    lo = b & 0xF
    hi = b >> 4
    n32s, k16s = b.shape[0], b.shape[1]
    n_idx = torch.arange(n32s)[:, None, None, None]
    k32 = (torch.arange(k16s) // 2)[None, :, None, None]
    v_lo = lut[n_idx, k32, lo]                          # (N32,K16,ki,b,2)
    v_hi = lut[n_idx, k32, hi]
    # 行 = 32*n32 + 4*b + d:d=0,1←lo;d=2,3←hi
    rows = torch.stack(
        [v_lo[..., 0], v_lo[..., 1], v_hi[..., 0], v_hi[..., 1]],
        dim=-1)                                         # (N32,K16,ki,b,4)
    W = rows.permute(0, 3, 4, 1, 2).reshape(n_out, n_in)
    scale = (ods & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
    return W * scale[:, None]


# =========================================================================
# DEPLOY 逐层反量化
# =========================================================================
ATTN_PROJS = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
SHARED_PROJS = ("w1", "w2", "w3")


def dequant_fp8_block128(w8, scale_e8m0):
    """F8_E4M3 × F8_E8M0(128×128 块)→ fp32。"""
    N, K = w8.shape
    sc = scale_e8m0.float()
    sc_full = (sc[:, None, :, None]
               .expand(N // 128, 128, K // 128, 128)
               .reshape(N, K))
    return w8.float() * sc_full


class DeployDequant:
    """DEPLOY layer_NN.safetensors → 该层全部模型参数(BF16 语义)。"""

    def __init__(self, deploy_dir):
        from safetensors.torch import safe_open
        self.deploy = deploy_dir
        self._nr = safe_open(
            os.path.join(deploy_dir, "non_routed.safetensors"),
            framework="pt")

    def global_tensor(self, name):
        return self._nr.get_tensor(name)

    def layer_tensors(self, li):
        """返回 {相对参数名: fp32/BF16 张量},键与层内 named_parameters
        对齐(attn.wq_a.weight / ffn.experts.0.w1.weight / …)。

        通用规则(ckpt 键驱动,12-07 NPU 调试:白名单漏 indexer/compressor
        导致层 2+ 崩溃):*.weight 且伴随同名 *.scale → FP8 block128 反量化;
        *.scale 跳过;其余(norms/gate/hc/ape/indexer.weights_proj/
        tid2eid)原样;路由专家 w13/w2 走 VQ2/MXFP4 解码。
        """
        from safetensors.torch import safe_open
        out = {}
        with safe_open(os.path.join(
                self.deploy, f"layer_{li:02d}.safetensors"),
                framework="pt") as f:
            keys = set(f.keys())

            def get(k):
                return f.get_tensor(k)

            # --- 路由专家:VQ2 或 MXFP4 → w1/w3(w13 拆)/ w2 ---
            def deq_expert(e):
                base = f"layers.{li}.ffn.experts.{e}"
                res = {}
                for proj in ("w13", "w2"):
                    if f"{base}.{proj}.codebooks" in keys:
                        cb = get(f"{base}.{proj}.codebooks")
                        pk = get(f"{base}.{proj}.packed_indices")
                        ods = get(f"{base}.{proj}.out_dim_scale")
                        W = decode_vq2_fast(cb, pk, ods,
                                            ods.shape[0],
                                            pk.shape[1] * 16)
                    elif f"{base}.{proj}.weight" in keys:   # MXFP4
                        codes = get(f"{base}.{proj}.weight")
                        sb = get(f"{base}.{proj}.scale")
                        W = decode_mxfp4(codes, sb, codes.shape[0],
                                         codes.shape[1] * 2)
                    else:
                        raise KeyError(f"{base}.{proj} 缺失")
                    if proj == "w13":
                        # natural_gate_then_up:前半 gate(w1)后半 up(w3)
                        half = W.shape[0] // 2
                        res[f"ffn.experts.{e}.w1.weight"] = W[:half]
                        res[f"ffn.experts.{e}.w3.weight"] = W[half:]
                    else:
                        res[f"ffn.experts.{e}.w2.weight"] = W
                return res

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=16) as pool:
                for res in pool.map(deq_expert, range(256)):
                    out.update(res)

            # --- 其余非专家键:通用规则 ---
            for k in keys:
                if not k.startswith(f"layers.{li}."):
                    continue
                if ".ffn.experts." in k:
                    continue
                tail = k[len(f"layers.{li}."):]
                if tail.endswith(".scale"):
                    continue
                base, _, field = k.rpartition(".")
                if field == "weight" and f"{base}.scale" in keys:
                    out[tail] = dequant_fp8_block128(
                        get(k), get(f"{base}.scale"))
                else:
                    out[tail] = get(k)
        return out

    def layer_w2_only(self, li):
        """打分用:只反量化该层全部专家 w2(含 shared)。"""
        from safetensors.torch import safe_open
        out = {}
        with safe_open(os.path.join(
                self.deploy, f"layer_{li:02d}.safetensors"),
                framework="pt") as f:
            keys = set(f.keys())

            def get(k):
                return f.get_tensor(k)

            for e in range(256):
                base = f"layers.{li}.ffn.experts.{e}.w2"
                if f"{base}.codebooks" in keys:
                    W = decode_vq2_fast(
                        get(f"{base}.codebooks"),
                        get(f"{base}.packed_indices"),
                        get(f"{base}.out_dim_scale"),
                        get(f"{base}.out_dim_scale").shape[0],
                        get(f"{base}.packed_indices").shape[1] * 16)
                else:
                    codes = get(f"{base}.weight")
                    W = decode_mxfp4(codes, get(f"{base}.scale"),
                                     codes.shape[0], codes.shape[1] * 2)
                out[e] = W
            sb_base = f"layers.{li}.ffn.shared_experts.w2"
            out["shared"] = dequant_fp8_block128(
                get(f"{sb_base}.weight"), get(f"{sb_base}.scale"))
        return out


# =========================================================================
# 量化域前向采集 + 打分
# =========================================================================
def build_empty_model(config_dir, max_seq_len, layer_limit=None):
    from vptq.tools.deepseek_v4.loader import model_args_from_config
    from vptq.tools.deepseek_v4.model import Transformer
    args = model_args_from_config(
        os.path.join(config_dir, "inference", "config.json"),
        max_batch_size=1, max_seq_len=max_seq_len,
        n_layer_limit=layer_limit)
    logger.info("ModelArgs: %s", args)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = Transformer(args)
    finally:
        torch.set_default_dtype(prev)
    if len(getattr(model, "mtp", [])) > 0:
        model.mtp = torch.nn.ModuleList()
    model.eval()
    return model


def fill_layer(model, li, tensors):
    params = dict(model.layers[li].named_parameters())
    for name, t in tensors.items():
        if name not in params:
            raise KeyError(f"层 {li} 参数不匹配: {name}")
        p = params[name]
        # 空壳(上一序列 release 过)直接填;实参数严格校验 shape
        if p.numel() > 0 and tuple(t.shape) != tuple(p.shape):
            raise ValueError(
                f"shape mismatch {name}: {tuple(t.shape)} vs {tuple(p.shape)}")
        p.data = t.to(p.dtype)


def release_layer(model, li):
    for p in model.layers[li].parameters():
        p.data = torch.empty(0, dtype=p.dtype)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0])
    ap.add_argument("--deploy", required=True,
                    help="DEPLOY 量化权重目录(S4 评测同款)")
    ap.add_argument("--config-dir", default=(
        "/mnt/share/w00608002/weights/"
        "DeepSeek-V4-Flash-0731-bf16-absorbed-block32"),
        help="vendored 结构 config 目录(取 inference/config.json)")
    ap.add_argument("--probes", required=True, help="S3 产出的 probes.json")
    ap.add_argument("--work", required=True,
                    help="输出目录(probe_stats.pt + score.json)")
    ap.add_argument("--device", default="npu")
    ap.add_argument("--max-seq-len", type=int, default=135000,
                    help="与 S3 采样 128k 对齐(12-07:探针 prefix+repeat "
                         "可超 100k token,默认 8192 会截断/触发长度检查)")
    ap.add_argument("--tu", type=int, default=36)
    ap.add_argument("--ts", type=int, default=24)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--layer-limit", type=int, default=None,
                    help="冒烟用:只跑前 N 层")
    ap.add_argument("--score-only", action="store_true",
                    help="跳过采集,直接读 work/probe_stats.pt 重打分"
                         "(改打分策略时复用已有采集,省时)")
    a = ap.parse_args()

    sys.path.insert(0, VPTQ_REPO)

    os.makedirs(a.work, exist_ok=True)

    if a.score_only:
        stats = torch.load(os.path.join(a.work, "probe_stats.pt"),
                           weights_only=False)
        dq = DeployDequant(a.deploy)
        logger.info("score-only: 读已有 probe_stats.pt 重打分")
    else:
        from vptq.tools.deepseek_v4.loader import streamed_forward
        from transformers import AutoTokenizer, PreTrainedTokenizerFast
        try:
            tok = AutoTokenizer.from_pretrained(a.config_dir)
        except Exception:
            tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(
                a.config_dir, "tokenizer.json"))
        pairs = json.load(open(a.probes, encoding="utf-8"))["pairs"]
        seqs, n_prefixes = [], []
        for p in pairs:
            seqs.append(p["prefix"] + p["valid"])
            seqs.append(p["prefix"] + p["repeat"])
            # A2 段内平均:两序列共享同一 prefix,段起点 = prefix 的 token 长度
            np_len = len(tok(p["prefix"], return_tensors=None).input_ids)
            n_prefixes += [np_len, np_len]

        model = build_empty_model(a.config_dir, a.max_seq_len,
                                  a.layer_limit)
        dq = DeployDequant(a.deploy)

    if not a.score_only:
        # embed(以及 head 之前的全局件)来自 DEPLOY non_routed
        emb = dq.global_tensor("embed.weight")
        model.embed.weight.data = emb.to(model.embed.weight.dtype)

        dev = torch.device(a.device)
        # 逐序列断点(环境 killer ~20min;全量 43 层约 35min,被杀后续跑)
        partial_path = os.path.join(a.work, "probe_stats.partial")
        done = []
        if os.path.exists(partial_path):
            done = torch.load(partial_path, weights_only=False)
            logger.info("断点续采:已完成 %d/%d 序列", len(done), len(seqs))
        for i, text in enumerate(seqs):
            if i < len(done):
                continue
            ids = tok(text, return_tensors=None).input_ids
            n_i = len(ids)
            if n_i < max(a.tu, a.ts):
                raise SystemExit(f"探针 {i} 长度 {n_i} < 窗口")
            col = ProbeCollector(model, a.tu, a.ts, n_i,
                                 n_prefix=n_prefixes[i])
            streamed_forward(
                model, torch.tensor([ids], dtype=torch.long), dev,
                residency="stream", batch_size=1,
                on_layer_start=lambda li: fill_layer(model, li,
                                                     dq.layer_tensors(li)),
                on_layer_done=lambda li: release_layer(model, li),
            )
            for h in col.handles:
                h.remove()
            done.append({"n_i": n_i, "ffn_in": dict(col.ffn_in),
                         "ffn_out": dict(col.ffn_out), "w2": col.w2,
                         "final_out": col.final_out})
            torch.save(done, partial_path)
            del col
            logger.info("量化域探针 %d/%d 完成(n_i=%d)",
                        i + 1, len(seqs), n_i)
        stats = {"n_i": [d["n_i"] for d in done],
                 "ffn_in": [d["ffn_in"] for d in done],
                 "ffn_out": [d["ffn_out"] for d in done],
                 "w2": [d["w2"] for d in done],
                 "final_out": [d["final_out"] for d in done]}
        torch.save(stats, os.path.join(a.work, "probe_stats.pt"))

    # ---- 打分(u @ W2,W2 = DEPLOY 反量化;量化域投影) ----
    n_layers = len(stats["ffn_in"][0])
    ffn_in = torch.stack([torch.stack(
        [s[li] for li in range(n_layers)]) for s in stats["ffn_in"]])
    delta_in = paired_diff(ffn_in)
    ffn_out = torch.stack([torch.stack(
        [s[li] for li in range(n_layers)]) for s in stats["ffn_out"]])
    delta_out = paired_diff(ffn_out)
    # 末层 u 口径统一(2026-12-09 用户指示):L42 用 final norm 输出
    # (lm_head 输入,含残差流)替代 ffn_out(无残差纯增量)。
    # 旧 probe_stats.pt 无 final_out 键 → 报错提示重采,不静默回退。
    try:
        delta_final = paired_diff(torch.stack(stats["final_out"]))
    except KeyError:
        raise SystemExit("probe_stats.pt 为旧口径(无 final_out 键);"
                         "请用新代码重新采集(--score-only 不可用)")
    except (TypeError, RuntimeError):
        raise SystemExit("probe_stats.pt 的 final_out 含 None/坏数据"
                         "(12-10 中午前版本的 hook bug 产物);"
                         "请清空 work 目录后重新采集")

    scored = []
    for li in range(n_layers):
        if a.layer_limit is not None and li >= a.layer_limit:
            break
        vec = (delta_final if li + 1 >= n_layers
               else delta_in[li + 1])
        u = vec / vec.norm()
        layer_w2 = [s.get(li, {}) for s in stats["w2"]]
        keys = sorted({k for d in layer_w2 for k in d},
                      key=lambda k: (isinstance(k, int), k))
        w2s = dq.layer_w2_only(li)
        for key in keys:
            if key == "shared":
                continue   # 用户指示(12-07):只在路由专家中选择;
                           # shared 每 token 都命中,Δa 统计偏稳,
                           # q 系统性偏高,是打分偏差而非真实重复主因
            rows_seg = [(d.get(key) or {}).get("seg") for d in layer_w2]
            # A2 专家维度:每专家"段内全程平均"一个向量,宽松配对差分
            # (单边缺失用同侧全局均值;2026-12-09 起 w2 统计不再有
            # tu/ts 双档,旧 probe_stats.pt 的 "tu" 键不再读取)
            da = paired_diff_loose(rows_seg)
            if da is None:
                continue
            W2 = w2s[key]
            q = float((u @ W2) @ da)
            scored.append({"layer": li, "key": key,
                           "name": (f"layers.{li}.ffn.experts.{key}."
                                    "w2.weight"
                                    if key != "shared" else
                                    f"layers.{li}.ffn.shared_experts."
                                    "w2.weight"),
                           "q": q, "m": W2.shape[1]})
            del w2s[key]
        del w2s
    scored.sort(key=lambda t: t["q"], reverse=True)
    sel = scored[: a.top]
    # targets 存全量(2026-12-09):按分数降序曲线选层-专家需完整分布
    json.dump({"tu": a.tu, "ts": a.ts, "granularity": "expert_seg_mean",
               "n_seq": len(stats["n_i"]),
               "selection": sel, "targets": scored},
              open(os.path.join(a.work, "score.json"), "w"),
              ensure_ascii=False, indent=1)
    logger.info("量化域打分:%d 个目标,保留 %d", len(scored), len(sel))
    for t in scored[:10]:
        logger.info("  q=%9.4f  L%-3d %s", t["q"], t["layer"], t["name"])
    logger.info("完成 → %s(p50c_apply.py edit 用同 --work 衔接)", a.work)


if __name__ == "__main__":
    main()
