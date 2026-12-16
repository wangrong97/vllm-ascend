#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从离线 aime25 数据包取题构造 p50c 探针(不自建评测数据集)。

prompt 源:vq2a8-eval-data 离线包的 aime25 arrow(HF datasets 缓存格式,
与评测同一数据);配对由量化服务采样产生(p50c 算法固有输入):
  * 同一 prefix 采样 4 条续写(temperature 1.0);
  * 最短且正常收尾 → valid;
  * repeat 改为「最长且过 overrun 门槛」(2026-12-14):首个 \boxed 答案
    之后仍延续 ≥ --overrun-min 字符才合格("该停不停"才是真
    overthinking,纯长度差会把正常波动对采进来);
  * 长度差分判据保留:repeat ≥ valid × 1.3;任一条件不满足则换备选题
    重采,耗尽仍记录并标注 weak=True(落盘可见)。
"""

import argparse
import json
import re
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


def first_boxed_pos(text: str) -> int:
    """首个 \\boxed{ 的字符位置;无答案标记返回 -1。"""
    m = re.search(r"\\boxed\{", text)
    return m.start() if m else -1


def boxed_end(text: str, start: int) -> int:
    """\\boxed{...} 组的右括号之后位置(处理嵌套花括号);异常时退回 start。"""
    i = start + len("\\boxed")
    if i >= len(text) or text[i] != "{":
        return start
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    return start


def overrun_chars(repeat: str) -> int:
    """首个答案(\\boxed{...})结束之后仍延续的字符数;无答案返回 -1。"""
    pos = first_boxed_pos(repeat)
    if pos < 0:
        return -1
    return len(repeat) - boxed_end(repeat, pos)


# 答后尾巴里的验算/重推语义标记(2026-12-14 用户指示的语义判据)
TAIL_MARKERS = ["wait", "hmm", "actually", "reconsider", "double-check",
                "verify", "check", "alternatively", "another", "again",
                "let me", "let's think", "sanity", "redo", "recompute",
                "subtlety", "but let's"]


def tail_semantic_ok(tail: str) -> bool:
    """答后尾巴的语义判据:必须含"重新开题/反复验算/重推"的证据——
    ① 验算类标记 ≥1 个;或 ② 尾巴里再次出现 \\boxed(重申/重推答案)。
    单纯措辞更长、普通解释性扩写(无标记、无重申)不通过。"""
    if not tail:
        return False
    low = tail.lower()
    if sum(low.count(m) for m in TAIL_MARKERS) >= 1:
        return True
    return len(re.findall(r"\\boxed\{", tail)) >= 1


def overrun_ok(repeat: str, min_chars: int) -> bool:
    """overrun 门槛(2026-12-14 用户指示):repeat 侧必须「答出后仍继续」——
    首个 \\boxed{...} 答案组结束之后还有 ≥min_chars 字符,且尾巴通过
    语义判据(tail_semantic_ok),才算"该停不停"的真 overthinking。
    无 \\boxed 的样本视为不满足(无法界定答出点)。"""
    pos = first_boxed_pos(repeat)
    if pos < 0:
        return False
    tail = repeat[boxed_end(repeat, pos):]
    return len(tail) >= min_chars and tail_semantic_ok(tail)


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
    p.add_argument("--overrun-min", type=int, default=2000,
                   help="repeat 侧首个 \\boxed 之后至少还要延续的字符数"
                        "(overrun 门槛,2026-12-14;0=关闭,退回纯长度判据)")
    p.add_argument("--exclude", default=None,
                   help="已有 probes JSON;其中出现过的题目(prefix 前80字符)"
                        "全部跳过,用于补采新对子(2026-12-14)")
    a = p.parse_args()

    probs = load_questions(a.aime_arrow, a.pairs)
    while len(probs) < a.pairs:
        probs.append(probs[-1] if probs else "Prove: sum 1..n = n(n+1)/2.")
    extra = load_questions(a.aime_arrow, a.pairs + 4)[a.pairs:]

    # 排除已用题(2026-12-14:补采场景,避免与既有探针同题)
    if a.exclude:
        used = {pr["prefix"][:80] for pr in
                json.load(open(a.exclude, encoding="utf-8"))["pairs"]}
        probs = [q for q in probs if q[:80] not in used]
        extra = [q for q in extra if q[:80] not in used]
        # 题目池不足时继续向后取
        if len(probs) < a.pairs or len(extra) < 4:
            more = [q for q in load_questions(a.aime_arrow, 30)
                    if q[:80] not in used
                    and q[:80] not in {x[:80] for x in probs + extra}]
            need = (a.pairs - len(probs)) + max(0, 4 - len(extra))
            probs += more[:a.pairs - len(probs)]
            extra += more[a.pairs - len(probs):][:max(0, 4 - len(extra))]
            if not extra:
                extra = more[-4:] if len(more) >= 4 else more
        print(f"[exclude] 跳过 {len(used)} 道已用题,候选 {len(probs)} + 备选 {len(extra)}")

    pairs, weak = [], 0
    # 逐题落盘断点(环境 killer ~20min 周期;12-07 重采被杀后从头来的教训)
    import os
    done_path = a.out + ".partial"
    done = {}
    if os.path.exists(done_path):
        done = json.load(open(done_path, encoding="utf-8"))
    # 断点恢复(12-14 修):不再按槽位下标对齐(tried 过滤会移动下标),
    # 改为按题目内容对齐——已在断点里的题直接回收,其余照常采样。
    done_pairs = [v for k, v in done.items() if k != "_tried"]
    done_q = {pr["prefix"][:80] for pr in done_pairs}
    pairs.extend(done_pairs)
    weak += sum(1 for pr in done_pairs if pr.get("weak"))
    probs = [q for q in probs if q[:80] not in done_q]
    extra = [q for q in extra if q[:80] not in done_q]
    if done_pairs:
        print(f"[resume] 回收断点 {len(done_pairs)} 对,剩余候选 {len(probs)}")
    tried = set(done.get("_tried", []))   # 已试过(含未中)的题,跨轮去重(12-14)
    if a.exclude:
        tried |= used
    # 主/备选池再按 tried 过滤一轮(防止上几轮的备选炮灰被重复试)
    probs = [q for q in probs if q[:80] not in tried]
    extra = [q for q in extra if q[:80] not in tried]
    for i, q in enumerate(probs):
        tried.add(q[:80])
        outs = sorted(chat(a.port, q, n=a.samples), key=len)
        valid = outs[0]
        # repeat 选取(2026-12-14 overrun 门槛):在满足"答出后仍延续
        # ≥overrun_min 字符"的样本里取最长;全不满足则视为本题为弱对,
        # 走备选题重采(与长度差判据同一重试路径)。
        def pick_repeat(cands):
            elig = [o for o in cands if overrun_ok(o, a.overrun_min)]
            return (elig[-1] if elig else None)

        repeat = pick_repeat(outs)
        tries = 0
        while (len(valid) < 200 or repeat is None
               or not length_ratio_ok(valid, repeat)) \
                and tries < len(extra):
            q2 = extra[tries]
            tries += 1
            tried.add(q2[:80])
            outs = sorted(chat(a.port, q2, n=a.samples), key=len)
            valid = outs[0]
            repeat = pick_repeat(outs)
            q = q2
        if repeat is None:   # 备选题耗尽仍无 overrun 合格样本:退回最长者并标注弱对
            repeat = outs[-1]
        ratio = len(repeat) / max(len(valid), 1)
        ov = overrun_chars(repeat)
        weak_pair = False
        if len(valid) < 200:
            weak_pair = True
            print(f"[probe {i}] 警告: 备选题耗尽仍过短 valid={len(valid)}")
        if not overrun_ok(repeat, a.overrun_min):
            weak_pair = True
            print(f"[probe {i}] 警告: overrun {ov} < {a.overrun_min},仍记录"
                  f"(备选题耗尽)")
        if not length_ratio_ok(valid, repeat):
            weak_pair = True
            print(f"[probe {i}] 警告: 长度差 {ratio:.2f} < 1.30,仍记录"
                  f"(备选题耗尽)")
        weak += weak_pair
        pairs.append({"prefix": q, "valid": valid, "repeat": repeat,
                      "overrun_chars": ov, "length_ratio": round(ratio, 3),
                      "weak": weak_pair})
        done[f"p{len(pairs) - 1}"] = pairs[-1]   # 键按内容序追加,不与断点旧键碰撞
        done["_tried"] = sorted(tried)
        json.dump(done, open(done_path, "w", encoding="utf-8"),
                  ensure_ascii=False)
        print(f"[probe {i}] valid {len(valid)} / repeat {len(repeat)} chars "
              f"ratio={ratio:.2f} overrun={ov}{' [WEAK]' if weak_pair else ''}",
              flush=True)

    json.dump({"pairs": pairs},
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"probes → {a.out}(弱对 {weak}/{len(pairs)},"
          f"overrun_min={a.overrun_min})")


if __name__ == "__main__":
    main()
