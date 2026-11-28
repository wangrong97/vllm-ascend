#!/usr/bin/env python3
"""Build a reduced-layer model dir from a per-layer-sharded GS32 export.

动机(2026-11-28): 验证 Level-1(ring 累计)/Level-2(融合记账算子)优化只需 2 卡,
而全 43 层模型在 EP2 下每卡权重逼近 HBM 上限,且 NFS 整模型加载一次 15-30min,
3 组 A/B 迭代太慢。减层到 K 层后每卡权重 ~1/K × 2/43,加载/图捕获都快一个量级。

原理: vq2a8 export(identity/repack 系)分片形态为 layer_NN.safetensors +
non_routed.safetensors + model.safetensors.index.json(weight_map)。vLLM 的
safetensors 加载器只打开 index 引用到的分片(weight_utils: allow_patterns=
set(weight_map.values())),因此减层 = 过滤 index + 改 config + **硬链**分片,
不做任何数据拷贝(92GB 模型减层产物只有几 KB 链接; 须硬链而非软链 —
vq2a8_config.bind_checkpoint 会 resolve() 分片并要求仍在模型目录内,
软链指向源目录会被逃逸防护拒绝)。

config.json 同步修改:
  - num_hidden_layers: 43 -> K
  - compress_ratios: 逐层数组(43 元素),截断到前 K(模式 0,0,4,128,4,128,...
    截断后仍自洽: 保留的是前缀层)

用法:
  python3 make_reduced_model.py --src <模型目录> --dst <输出目录> \
      [--layers 12] [--force]

注意: 输出必须与源同文件系统(硬链);减层模型输出为乱码(截断网络),
仅用于性能 profiling,不可用于正确性评测。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.")
# 逐层 shard 文件名(与 index 中 weight_map 的值一致)
LAYER_SHARD_RE = re.compile(r"^layer_(\d+)\.safetensors$")
# 直接软链的旁路文件(不解析内容)
LINK_AS_IS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "repack_report.json",
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="源模型目录(per-layer 分片)")
    ap.add_argument("--dst", required=True, help="输出目录(与源同文件系统)")
    ap.add_argument("--layers", type=int, default=12, help="保留前 K 层(默认 12)")
    ap.add_argument("--force", action="store_true", help="目标已存在时覆盖重建")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    src, dst, keep = args.src, args.dst, args.layers

    # ---- 源校验 ----
    cfg_path = os.path.join(src, "config.json")
    idx_path = os.path.join(src, "model.safetensors.index.json")
    for p in (cfg_path, idx_path):
        if not os.path.isfile(p):
            print(f"[reduce] 缺文件: {p}", file=sys.stderr)
            return 1
    cfg = json.load(open(cfg_path))
    total = cfg.get("num_hidden_layers")
    if not isinstance(total, int) or total < 1:
        print(f"[reduce] 非法 num_hidden_layers: {total!r}", file=sys.stderr)
        return 1
    if not (1 <= keep < total):
        print(f"[reduce] --layers 须在 [1, {total - 1}], got {keep}", file=sys.stderr)
        return 1
    ratios = cfg.get("compress_ratios")
    if isinstance(ratios, list) and len(ratios) != total:
        print(f"[reduce] compress_ratios 长度 {len(ratios)} != num_hidden_layers "
              f"{total}, 逐层语义存疑, 拒绝处理", file=sys.stderr)
        return 1

    idx = json.load(open(idx_path))
    wm = idx.get("weight_map")
    if not isinstance(wm, dict) or not wm:
        print("[reduce] index 缺 weight_map", file=sys.stderr)
        return 1

    # ---- 过滤 weight_map: 保留非层键 + 层号 < keep ----
    kept, dropped_layers = {}, set()
    for key, shard in wm.items():
        m = LAYER_KEY_RE.match(key)
        if m is None:
            kept[key] = shard
            continue
        n = int(m.group(1))
        if n < keep:
            kept[key] = shard
        else:
            dropped_layers.add(n)
    kept_shards = sorted(set(kept.values()))

    # ---- 目标目录 ----
    if os.path.lexists(dst):
        if not args.force:
            print(f"[reduce] 目标已存在: {dst} (--force 覆盖重建)", file=sys.stderr)
            return 1
        import shutil
        shutil.rmtree(dst)
    os.makedirs(dst)

    # ---- 硬链保留分片(软链会被 vq2a8_config.bind_checkpoint 的
    #      resolve()+is_relative_to(root) 逃逸防护拒绝; 同文件系统硬链零拷贝) ----
    linked_bytes = 0
    for shard in kept_shards:
        s = os.path.join(src, shard)
        if not os.path.isfile(s):
            print(f"[reduce] 源缺分片: {s}", file=sys.stderr)
            return 1
        try:
            os.link(os.path.abspath(s), os.path.join(dst, shard))
        except OSError as e:
            print(f"[reduce] 硬链失败({e}; 源/目标须同一文件系统): {shard}", file=sys.stderr)
            return 1
        linked_bytes += os.path.getsize(s)

    # ---- config.json: num_hidden_layers + compress_ratios ----
    cfg["num_hidden_layers"] = keep
    if isinstance(ratios, list):
        cfg["compress_ratios"] = ratios[:keep]
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    # ---- index.json: 过滤 + total_size 重算 ----
    total_size = sum(
        os.path.getsize(os.path.join(src, shard)) for shard in kept_shards
    )
    meta = dict(idx.get("metadata") or {})
    meta["total_size"] = total_size
    meta["reduced_from"] = os.path.basename(src.rstrip("/"))
    meta["reduced_layers"] = f"{keep}/{total}"
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": meta, "weight_map": kept}, f, indent=2)

    # ---- experts.json(仅摘要, 按层过滤保持一致) ----
    experts_path = os.path.join(src, "experts.json")
    if os.path.isfile(experts_path):
        try:
            experts = json.load(open(experts_path))
            layers_summary = experts.get("layers")
            if isinstance(layers_summary, dict):
                experts["layers"] = {
                    k: v for k, v in layers_summary.items() if int(k) < keep
                }
            with open(os.path.join(dst, "experts.json"), "w") as f:
                json.dump(experts, f, indent=1)
        except (ValueError, OSError, TypeError) as e:
            print(f"[reduce] experts.json 处理失败(仅摘要, 忽略): {e}")
            os.symlink(os.path.abspath(experts_path),
                       os.path.join(dst, "experts.json"))

    # ---- 旁路文件软链(tokenizer 等不走 bind_checkpoint 校验, 软链即可) ----
    for name in LINK_AS_IS:
        s = os.path.join(src, name)
        if os.path.isfile(s):
            os.symlink(os.path.abspath(s), os.path.join(dst, name))

    # ---- 自检: kept 键引用的文件都在目标目录中 ----
    missing = [s for s in kept_shards if not os.path.lexists(os.path.join(dst, s))]
    if missing:
        print(f"[reduce] 自检失败, 缺分片: {missing}", file=sys.stderr)
        return 1

    print(f"[reduce] {total} -> {keep} 层")
    print(f"[reduce] keys: {len(wm)} -> {len(kept)} (丢弃层 {keep}..{total - 1})")
    print(f"[reduce] shards 硬链: {len(kept_shards)} 个, 引用体积 {linked_bytes / 1e9:.1f} GB")
    print(f"[reduce] 输出: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
