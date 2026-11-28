#!/usr/bin/env python3
"""Plot the night_mod_1128 sweeps: TPOT / throughput vs batch (exp1) and vs
heat_steps (exp2), off vs dyn, two reps averaged with min-max band."""
from __future__ import annotations

import argparse
import glob
import json
import os


def collect(root, exp, points, mode):
    data = {}
    for p in points:
        d = os.path.join(root, exp, f"{p}_{mode}")
        tpots, thrus, gates = [], [], None
        for rep in (1, 2):
            f = os.path.join(d, f"rep{rep}_summary.json")
            if os.path.exists(f):
                s = json.load(open(f))
                tpots.append(s["TPOT_ms"]["avg"])
                thrus.append(s["output_tok_per_s"])
        g = os.path.join(d, "migration_gate.txt")
        if os.path.exists(g):
            gates = open(g).read().strip()
        if tpots:
            data[p] = {"tpot": tpots, "thru": thrus, "gate": gates}
    return data


def xnum(p):
    return int(p[1:]) if p[0] in "bh" else int(p)


def band(ax, xs, vals, label, color):
    avg = [sum(v) / len(v) for v in vals]
    lo = [min(v) for v in vals]
    hi = [max(v) for v in vals]
    ax.plot(xs, avg, "o-", label=label, color=color)
    ax.fill_between(xs, lo, hi, alpha=0.15, color=color)


def plot_exp(root, exp, points, xlabel, prefix):
    """TPOT 和吞吐分成两张独立图: {prefix}_tpot.png / {prefix}_thru.png"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for metric, ylab, fname in (
        ("tpot", "TPOT avg (ms)", f"{prefix}_tpot.png"),
        ("thru", "Output Throughput (tok/s)", f"{prefix}_thru.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for mode, color in (("off", "#4C72B0"), ("dyn", "#DD8452"), ("rep", "#55A868")):
            data = collect(root, exp, points, mode)
            if not data:
                continue
            xs = sorted(xnum(p) for p in data)
            by_x = {xnum(p): v for p, v in data.items()}
            band(ax, xs, [by_x[x][metric] for x in xs], f"eplb={mode}", color)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title(f"{exp} {ylab}  (natural-length GSM8K full 1319, PD8, 2-rep avg +/- range)")
        fig.tight_layout()
        fig.savefig(os.path.join(root, fname), dpi=140)
        print(f"saved {fname}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    b_points = sorted(
        {os.path.basename(d).rsplit("_", 1)[0] for d in glob.glob(os.path.join(args.out, "exp1", "*_off"))}
    )
    h_points = sorted(
        {os.path.basename(d).rsplit("_", 1)[0] for d in glob.glob(os.path.join(args.out, "exp2", "*_off"))}
    )
    if b_points:
        plot_exp(args.out, "exp1", b_points, "vLLM server-side concurrency (batch)", "exp1_batch")
    if h_points:
        plot_exp(args.out, "exp2", h_points, "Planning period heat_steps (batch=32)", "exp2_heat")

    lines = ["# night_mod_1128 结果汇总", ""]
    for exp, points in (("exp1", b_points), ("exp2", h_points)):
        if not points:
            continue
        lines += [f"## {exp}", "", "| 点 | 组 | TPOT rep1/rep2 | 吞吐 rep1/rep2 | 搬运确认 |", "|---|---|---|---|---|"]
        for p in points:
            for mode in ("off", "dyn", "rep"):
                d = os.path.join(args.out, exp, f"{p}_{mode}")
                t = th = "-/-"
                for rep in (1, 2):
                    f = os.path.join(d, f"rep{rep}_summary.json")
                    if os.path.exists(f):
                        s = json.load(open(f))
                        v = f"{s['TPOT_ms']['avg']:.1f}"
                        t = v if t == "-/-" else t.split("/")[0] + "/" + v
                        w = f"{s['output_tok_per_s']:.0f}"
                        th = w if th == "-/-" else th.split("/")[0] + "/" + w
                gate = "-"
                gf = os.path.join(d, "migration_gate.txt")
                if os.path.exists(gf):
                    gate = open(gf).read().replace("planned_lines=", "P").replace(" applied_lines=", "/A")
                elif os.path.exists(os.path.join(d, ".failed")):
                    gate = "**FAILED**"
                lines.append(f"| {p} | {mode} | {t} | {th} | {gate} |")
        lines.append("")
    with open(os.path.join(args.out, "SUMMARY.md"), "w") as f:
        f.write("\n".join(lines))
    print("SUMMARY.md written")


if __name__ == "__main__":
    main()
