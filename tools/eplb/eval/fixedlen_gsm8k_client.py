#!/usr/bin/env python3
"""Fixed-length GSM8K client for the night mod 1128 batch/period sweeps.

Why not ais_bench: the experiment requires EXACT input and output lengths
(stability across groups/reps), i.e. token-id prompts + ignore_eos — the
upstream client supports neither. This tool:

- reads GSM8K questions (test.jsonl, full content diversity for routing),
- offline-tokenizes each and pads (cyclic repeat) / truncates to
  --input-tokens EXACTLY (token-id arrays sent as the completions prompt,
  zero re-tokenization drift),
- streams /v1/completions with max_tokens + ignore_eos=true so every
  request decodes EXACTLY --max-tokens,
- drives --concurrency in-flight requests (server-side running seqs) and
  records per-request TTFT/TPOT/E2E from SSE chunk timestamps; TPOT uses
  usage.completion_tokens (never chunk counts — transport may merge).

Output: <out>/<tag>_reqs.jsonl + <tag>_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="dsv")
    ap.add_argument("--tokenizer", required=True, help="model dir with tokenizer.json")
    ap.add_argument("--dataset", default="/mnt/share/w00608002/work/benchmark/ais_bench/datasets/gsm8k/test.jsonl")
    ap.add_argument("--num-prompts", type=int, default=1319)
    ap.add_argument("--input-tokens", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def build_prompts(args):
    """--input-tokens > 0: fixed-length token-id prompts (padded/truncated).
    --input-tokens 0: NATURAL mode — raw question text, no padding; output
    runs to natural EOS (--max-tokens acts only as a cap, ignore_eos off).
    """
    questions = []
    with open(args.dataset) as f:
        for line in f:
            row = json.loads(line)
            questions.append(row["question"])
            if len(questions) >= args.num_prompts:
                break
    if len(questions) < args.num_prompts:
        raise SystemExit(f"dataset only has {len(questions)} questions < {args.num_prompts}")
    if args.input_tokens <= 0:
        return questions  # natural text prompts
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    prompts = []
    for q in questions:
        ids = tok(q, add_special_tokens=True).input_ids
        if len(ids) >= args.input_tokens:
            ids = ids[: args.input_tokens]
        else:
            reps = -(-args.input_tokens // max(1, len(ids)))
            ids = (ids * reps)[: args.input_tokens]
        prompts.append([int(i) for i in ids])
    return prompts


def one_request(url, payload, timeout, started):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    first = None
    last = None
    usage_tokens = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        buf = b""
        while True:
            chunk = resp.read(8192)
            if not chunk:
                break
            buf += chunk
            now = time.perf_counter()
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line or not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    continue
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                if ev.get("usage") and ev["usage"].get("completion_tokens") is not None:
                    usage_tokens = ev["usage"]["completion_tokens"]
                choices = ev.get("choices") or []
                if choices and (choices[0].get("text") or choices[0].get("logprobes")):
                    if first is None:
                        first = now
                    last = now
    end = time.perf_counter()
    if first is None:
        raise RuntimeError("no content chunks received")
    return {
        "ttft_s": first - started,
        "e2e_s": end - started,
        "last_content_s": last - started,
        "completion_tokens": usage_tokens,
    }


def main():
    args = parse_args()
    prompts = build_prompts(args)
    url = args.endpoint.rstrip("/") + "/v1/completions"
    results = [None] * len(prompts)
    errors = []
    idx_lock = threading.Lock()
    next_idx = [0]

    def worker():
        while True:
            with idx_lock:
                i = next_idx[0]
                next_idx[0] += 1
            if i >= len(prompts):
                return
            payload = {
                "model": args.model,
                "prompt": prompts[i],
                "max_tokens": args.max_tokens,
                "ignore_eos": args.input_tokens > 0,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            started = time.perf_counter()
            try:
                results[i] = {"i": i, **one_request(url, payload, args.timeout, started)}
            except Exception as e:  # noqa: BLE001
                errors.append({"i": i, "error": f"{type(e).__name__}: {e}"})

    t0 = time.perf_counter()
    done_cnt = [0]
    _orig_one = one_request

    def counted_one(*a, **kw):
        r = _orig_one(*a, **kw)
        done_cnt[0] += 1
        return r

    globals()["one_request"] = counted_one
    threads = [threading.Thread(target=worker) for _ in range(max(1, args.concurrency))]

    def progress_heartbeat():
        # Watchdog visibility: one line every 30s (stdout → press.log).
        # A wedged run goes quiet here and the night supervisor kills it.
        while any(t.is_alive() for t in threads):
            time.sleep(30)
            print(
                f"[fixedlen] progress {done_cnt[0]}/{len(prompts)} "
                f"elapsed={time.perf_counter() - t0:.0f}s errors={len(errors)}",
                flush=True,
            )

    hb = threading.Thread(target=progress_heartbeat, daemon=True)
    hb.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    good = [r for r in results if r]
    if not good:
        print(json.dumps({"error": "no successful requests", "detail": errors[:3]}, ensure_ascii=False))
        sys.exit(1)

    def stats(vals):
        vals = sorted(vals)
        n = len(vals)

        def pct(p):
            return vals[min(n - 1, int(p * n))]

        return {"avg": sum(vals) / n, "p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99), "n": n}

    tpots, ttfts, e2es, toks = [], [], [], []
    for r in good:
        n_out = r["completion_tokens"] or args.max_tokens
        tpot = (r["last_content_s"] - r["ttft_s"]) / max(1, n_out - 1)
        tpots.append(tpot * 1000)
        ttfts.append(r["ttft_s"] * 1000)
        e2es.append(r["e2e_s"] * 1000)
        toks.append(n_out)
    summary = {
        "tag": args.tag,
        "endpoint": args.endpoint,
        "concurrency": args.concurrency,
        "input_tokens": args.input_tokens,
        "max_tokens": args.max_tokens,
        "num_prompts": len(prompts),
        "ok": len(good),
        "failed": len(errors),
        "wall_s": wall,
        "TTFT_ms": stats(ttfts),
        "TPOT_ms": stats(tpots),
        "E2E_ms": stats(e2es),
        "output_tokens_per_req": stats(toks),
        "output_tok_per_s": sum(toks) / wall,
    }
    with open(f"{args.out}/{args.tag}_reqs.jsonl", "w") as f:
        for r in results:
            if r:
                f.write(json.dumps(r) + "\n")
    with open(f"{args.out}/{args.tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("TTFT_ms",)}))
    if errors:
        print(f"[fixedlen] {len(errors)} failed: {errors[:2]}", file=sys.stderr)


if __name__ == "__main__":
    main()
