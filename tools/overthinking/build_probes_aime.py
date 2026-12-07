#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从离线 aime25 数据包取题构造 p50c 探针(不自建评测数据集)。

prompt 源:vq2a8-eval-data 离线包的 aime25 arrow(HF datasets 缓存格式,
与评测同一数据);配对由量化服务采样产生(p50c 算法固有输入):
  * 同一 prefix 采样 4 条续写(temperature 1.0);
  * 最短且正常收尾 → valid;
  * 最长 → repeat;**判据 = 长度差分:最长 ≥ 最短 × 1.3 才记为有效
    探针对**(量化 overthinking 的直接表现就是输出变长;不满足则换备选题
    重采,耗尽仍记录并标注弱对)。
"""

import argparse
import json
import urllib.request


def load_questions(arrow_dir, n):
    import pyarrow.parquet  # noqa: F401 兼容占位
    table = None
    try:
        import pyarrow.feather as feather
        table = feather.read_table(arrow_dir)
    except Exception:
        from datasets import load_from_disk
        table = load_from_disk(arrow_dir).data
    cols = table.column_names
    qcol = "question" if "question" in cols else cols[0]
    return [str(x).strip() for x in table.column(qcol).to_pylist()[:n]]


def chat(port, prompt, max_tokens=131072, temperature=1.0, n=1):
    # max_tokens=128k(用户指示 12-07):路由专家 top6/256 命中率仅
    # ~2.3%,短采样下 S7 的 paired_diff 凑不齐任何一对 valid/repeat
    # 同命中 → 0 目标;128k 长输出让每专家命中次数足够配对。
    body = json.dumps({
        "model": "dsv",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": temperature, "n": n,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    # thinking 模型:overthinking 差异主要在思考过程(reasoning),
    # 最终答案(content)普遍正常收敛 —— 配对必须含 reasoning(12-07 教训:
    # 只取 content 时 probe 1 为空对、其余信号弱,S7 长度检查会挂)
    outs = []
    for c in d["choices"]:
        m = c["message"]
        text = (m.get("reasoning") or "") + "\n" + (m.get("content") or "")
        outs.append(text)
    return outs


LENGTH_RATIO_THRESHOLD = 1.3   # 最长 ≥ 最短×1.3 → 有效探针对(用户指示 12-07)


def length_ratio_ok(valid: str, repeat: str) -> bool:
    """探针对判据:最长输出 token(长度代理)超出最短 30% 即记录。

    替代原循环签名判据——量化 overthinking 的直接表现就是输出变长,
    循环签名常不出现(循环率低),而长度差分在每题采样里稳定可见。
    """
    if len(valid) == 0:
        return False
    return len(repeat) >= len(valid) * LENGTH_RATIO_THRESHOLD


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aime-arrow", required=True,
                   help="离线包 aime25 arrow 目录(评测同源)")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--out", required=True)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--samples", type=int, default=4)
    a = p.parse_args()

    probs = load_questions(a.aime_arrow, a.pairs)
    while len(probs) < a.pairs:
        probs.append(probs[-1] if probs else "Prove: sum 1..n = n(n+1)/2.")

    pairs, weak = [], 0
    extra = load_questions(a.aime_arrow, a.pairs + 4)[a.pairs:]
    # 逐题落盘断点(环境 killer ~20min 周期;12-07 重采被杀后从头来的教训)
    import os
    done_path = a.out + ".partial"
    done = {}
    if os.path.exists(done_path):
        done = json.load(open(done_path, encoding="utf-8"))
    for i, q in enumerate(probs):
        if str(i) in done:
            pairs.append(done[str(i)])
            print(f"[probe {i}] 已有断点,跳过")
            continue
        outs = sorted(chat(a.port, q, n=a.samples), key=len)
        valid, repeat = outs[0], outs[-1]
        # 防御:valid 过短(全部截断在 reasoning 起步段)或长度差 <30%
        # → 换下一备选题重采(用户指示:差 30% 才记为有效探针对)
        tries = 0
        while (len(valid) < 200 or not length_ratio_ok(valid, repeat)) \
                and tries < len(extra):
            q2 = extra[tries]
            tries += 1
            outs = sorted(chat(a.port, q2, n=a.samples), key=len)
            valid, repeat = outs[0], outs[-1]
            q = q2
        ratio = len(repeat) / max(len(valid), 1)
        if len(valid) < 200:
            print(f"[probe {i}] 警告: 备选题耗尽仍过短 valid={len(valid)}")
        if not length_ratio_ok(valid, repeat):
            weak += 1
            print(f"[probe {i}] 警告: 长度差 {ratio:.2f} < 1.30,仍记录"
                  f"(备选题耗尽)")
        pairs.append({"prefix": q, "valid": valid, "repeat": repeat})
        done[str(i)] = pairs[-1]
        json.dump(done, open(done_path, "w", encoding="utf-8"),
                  ensure_ascii=False)
        print(f"[probe {i}] valid {len(valid)} / repeat {len(repeat)} chars "
              f"ratio={ratio:.2f}", flush=True)

    json.dump({"pairs": pairs},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"probes → {a.out}(长度差 <1.30 的弱对 {weak}/{len(pairs)})")


if __name__ == "__main__":
    main()
