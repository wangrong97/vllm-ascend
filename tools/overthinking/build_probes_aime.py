#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从离线 aime25 数据包取题构造 p50c 探针(不自建评测数据集)。

prompt 源:vq2a8-eval-data 离线包的 aime25 arrow(HF datasets 缓存格式,
与评测同一数据);配对由量化服务采样产生(p50c 算法固有输入):
  * 同一 prefix 采样 4 条续写(temperature 1.0);
  * 最短且正常收尾 → valid;
  * 最长且带循环签名(尾部 ngram 重复)→ repeat;无循环签名时仍取最长
    (退化长度对比,报告标注)。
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


def chat(port, prompt, max_tokens=4096, temperature=1.0, n=1):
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


def loop_signature(t: str) -> bool:
    tail = t[-200:]
    for k in range(8, 40):
        frag = tail[-k:]
        if len(frag) >= 8 and tail.count(frag) >= 3:
            return True
    return False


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
        # 空对防御(全部截断在 reasoning 起步段):换下一备选题重采
        tries = 0
        while len(valid) < 200 and tries < len(extra):
            q2 = extra[tries]
            tries += 1
            outs = sorted(chat(a.port, q2, n=a.samples), key=len)
            valid, repeat = outs[0], outs[-1]
            q = q2
        if len(valid) < 200:
            print(f"[probe {i}] 警告: 备选题耗尽仍过短 valid={len(valid)}")
        if not loop_signature(repeat):
            weak += 1
        pairs.append({"prefix": q, "valid": valid, "repeat": repeat})
        done[str(i)] = pairs[-1]
        json.dump(done, open(done_path, "w", encoding="utf-8"),
                  ensure_ascii=False)
        print(f"[probe {i}] valid {len(valid)} / repeat {len(repeat)} chars "
              f"loop={loop_signature(repeat)}", flush=True)

    json.dump({"pairs": pairs},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"probes → {a.out}(循环签名缺失 {weak}/{len(pairs)} 对)")


if __name__ == "__main__":
    main()
