#!/usr/bin/env python3
"""Empirically build a rank-skewed virtual dataset for the night mod sweeps.

Why empirical: rank imbalance cannot be constructed analytically on this
model — hash layers (3/43, deterministic token routing) cap token-steering
at ~1.07x, and the GSM8K population aggregates to ~1.03x. What CAN be done:
measure each question CHUNK's rank-load skew from the running EPLB's own
cycle logs (planned lines carry rank_loads), then greedily compose a
multiset (repetition allowed) from the most skewed chunks toward the
requested ratio, and VERIFY the achieved ratio with a real pass.

Phases (all against a running PD serve with EPLB dynamic, proxy 8000):
  A measure: send chunks sequentially (short decode), attribute cycle
      rank_loads to chunks by wall time, chunk ratio = max/min mean
  B compose: pick target ranks (max skew direction), greedily add the
      chunk maximizing movement toward the target ratio, reps allowed
  C verify: full-length pass over the composed set, parse the achieved
      ratio, write virtual_dataset.jsonl + achieved_ratio.txt

Output dataset rows reuse the GSM8K jsonl schema ({"question": ...}).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time

CLIENT = "/mnt/share/w00608002/work/eplb/vllm-ascend/tools/eplb/eval/fixedlen_gsm8k_client.py"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pd-log", required=True, help="running serve's pd.log (cycle lines)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--dataset", default="/mnt/share/w00608002/work/benchmark/ais_bench/datasets/gsm8k/test.jsonl")
    ap.add_argument("--pool", type=int, default=1319, help="questions to consider")
    ap.add_argument("--chunk", type=int, default=110, help="questions per measurement chunk")
    ap.add_argument("--probe-out-tokens", type=int, default=128, help="decode len during measurement")
    ap.add_argument("--verify-out-tokens", type=int, default=256)
    ap.add_argument("--in-tokens", type=int, default=128)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--target-ratio", type=float, default=1.9)
    ap.add_argument("--max-repeat", type=int, default=4)
    ap.add_argument("--final-count", type=int, default=1319)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


_RANK_RE = re.compile(r"rank_loads=\[([0-9,\s']+)\]")


def cycles_after(path, t0):
    """(ts, [loads]) for planned lines with timestamp >= t0."""
    out = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = re.search(r"INFO (\d{2}-\d{2} (\d{2}:\d{2}:\d{2})).*planned.*rank_loads", line)
                if not m:
                    continue
                hh, mm, ss = map(int, m.group(2).split(":"))
                ts = hh * 3600 + mm * 60 + ss
                if ts < t0:
                    continue
                rm = _RANK_RE.search(line)
                if rm:
                    out.append((ts, [int(x.strip("' ")) for x in rm.group(1).split(",")]))
    except OSError:
        pass
    return out


def run_client(questions_file, tag, out_tokens, conc, out_dir):
    t0 = time.time()
    cmd = [
        sys.executable, CLIENT,
        "--endpoint", "http://127.0.0.1:8000", "--model", "dsv",
        "--tokenizer", args.tokenizer,
        "--dataset", questions_file,
        "--num-prompts", "999999",
        "--input-tokens", str(args.in_tokens), "--max-tokens", str(out_tokens),
        "--concurrency", str(conc), "--out", out_dir, "--tag", tag,
    ]
    subprocess.run(cmd, check=False, capture_output=True, timeout=3600)
    return int(t0) % 86400


def main():
    global args
    args = parse_args()
    questions = []
    with open(args.dataset) as f:
        for line in f:
            questions.append(json.loads(line)["question"])
            if len(questions) >= args.pool:
                break
    chunks = [questions[i : i + args.chunk] for i in range(0, len(questions), args.chunk)]

    # ---- Phase A: measure chunk skews ----
    ratios = []
    for ci, chunk in enumerate(chunks):
        path = f"{args.out}/chunk{ci}.jsonl"
        with open(path, "w") as f:
            for q in chunk:
                f.write(json.dumps({"question": q}) + "\n")
        t0 = run_client(path, f"chunk{ci}", args.probe_out_tokens, min(args.concurrency, len(chunk)), args.out)
        time.sleep(4)  # let the last window ship
        cyc = cycles_after(args.pd_log, t0 - 1)
        if not cyc:
            ratios.append((ci, 1.0, None))
            continue
        mean = [sum(c[1][r] for c in cyc) / len(cyc) for r in range(4)]
        ratios.append((ci, max(mean) / max(1, min(mean)), mean))
        print(f"chunk{ci}: ratio={ratios[-1][1]:.3f} loads={mean}", flush=True)

    measured = [(ci, r, m) for ci, r, m in ratios if m]
    if not measured:
        print("no cycles parsed; aborting builder", file=sys.stderr)
        sys.exit(1)
    measured.sort(key=lambda x: -x[1])
    top = measured[0]
    hot_rank = top[2].index(max(top[2]))
    print(f"max chunk skew {top[1]:.3f}, hot rank = {hot_rank}")

    # ---- Phase B: greedy compose toward target ratio ----
    # compose in chunk units: adding a chunk weighted toward hot_rank raises
    # max/min only if its own hot-rank share exceeds the current composition
    comp = [0.0] * 4
    picks: list[int] = []
    while len(picks) * args.chunk < args.final_count:
        best, best_ratio = None, 0.0
        for ci, r, m in measured:
            if picks.count(ci) >= args.max_repeat:
                continue
            trial = [comp[k] + m[k] for k in range(4)]
            tr = max(trial) / max(1e-9, min(trial))
            if tr > best_ratio:
                best, best_ratio = ci, tr
        if best is None:
            break
        _, _, m = next(x for x in measured if x[0] == best)
        comp = [comp[k] + m[k] for k in range(4)]
        picks.append(best)
        cur = max(comp) / max(1e-9, min(comp))
        if cur >= args.target_ratio:
            break
    composed_ratio = max(comp) / max(1e-9, min(comp))
    print(f"composed {len(picks)} chunks, predicted ratio {composed_ratio:.3f}")

    # ---- Phase C: verify with a full-length pass ----
    vpath = f"{args.out}/virtual_dataset.jsonl"
    total = 0
    with open(vpath, "w") as f:
        for ci in picks:
            for q in chunks[ci]:
                f.write(json.dumps({"question": q}) + "\n")
                total += 1
                if total >= args.final_count:
                    break
            if total >= args.final_count:
                break
    t0 = run_client(vpath, "verify", args.verify_out_tokens, args.concurrency, args.out)
    time.sleep(4)
    cyc = cycles_after(args.pd_log, t0 - 1)
    achieved = None
    if cyc:
        mean = [sum(c[1][r] for c in cyc) / len(cyc) for r in range(4)]
        achieved = max(mean) / max(1e-9, min(mean))
    with open(f"{args.out}/achieved_ratio.txt", "w") as f:
        f.write(f"target={args.target_ratio} predicted={composed_ratio:.3f} achieved={achieved}\n")
    print(f"virtual dataset: {vpath} ({total} questions) achieved_ratio={achieved}")


if __name__ == "__main__":
    main()
