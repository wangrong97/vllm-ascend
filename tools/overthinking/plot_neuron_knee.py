"""Top-N 目标的神经元(w2 输入维)贡献排序 + 拐点(knee)分析(2026-12-09)。

s_j = Δa_seg ⊙ (u @ W2) —— 与 p50c_apply edit 的列选择分同口径。
knee:正贡献区内,点到首末连线的最大垂距(经典 max-distance 法)。

用法:
  python3 plot_neuron_knee.py [--work ot_work] [--top 10]

产出:
  <work>/neurons_knee.json  每目标拐点列数/阈值/列索引(确认后 edit 用)
  <work>/neurons_knee.png   2x5 小倍数降序曲线 + 拐点标注
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from p50c_apply import paired_diff                      # noqa: E402
from quant_measure import DeployDequant, paired_diff_loose  # noqa: E402


def knee_max_distance(y):
    """y: 降序一维张量(仅正区)。返回 knee 下标(0 基)。"""
    n = y.numel()
    if n <= 2:
        return max(n - 1, 0)
    pts = torch.stack([torch.arange(n, dtype=torch.float32), y], dim=1)
    p1, p2 = pts[0], pts[-1]
    d = p2 - p1
    L = d.norm()
    perp = ((pts - p1) - ((pts - p1) @ d / L)[:, None]
            * d[None, :] / L).norm(dim=1)
    return int(torch.argmax(perp).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--deploy", required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--targets-json",
                    help="目标清单(plot_target_knee.py 的 targets_knee"
                         ".json);提供时忽略 --top,按其 selection")
    ap.add_argument("--layers",
                    help="层白名单(逗号分隔,如 33,34,39,42);"
                         "在目标来源上再过滤")
    a = ap.parse_args()

    stats = torch.load(os.path.join(a.work, "probe_stats.pt"),
                       weights_only=False, mmap=True)
    score = json.load(open(os.path.join(a.work, "score.json")))
    if a.targets_json:
        tj = json.load(open(a.targets_json, encoding="utf-8"))
        by = {(t["layer"], t["key"]): t for t in score["targets"]}
        targets = [by[(t["layer"], t["key"])]
                   for t in tj["selection"]]
    else:
        targets = score["targets"][: a.top]
    if a.layers:
        allow = {int(x) for x in a.layers.split(",")}
        targets = [t for t in targets if t["layer"] in allow]
    if not targets:
        raise SystemExit("目标为空(检查 --targets-json / --layers)")

    # u 方向(与 quant_measure 打分同源)
    n_layers = len(stats["ffn_in"][0])
    ffn_in = torch.stack([torch.stack(
        [s[li] for li in range(n_layers)]) for s in stats["ffn_in"]])
    delta_in = paired_diff(ffn_in)
    del ffn_in
    ffn_out = torch.stack([torch.stack(
        [s[li] for li in range(n_layers)]) for s in stats["ffn_out"]])
    delta_out = paired_diff(ffn_out)
    del ffn_out

    dq = DeployDequant(a.deploy)
    results, curves = [], {}
    for li in sorted({t["layer"] for t in targets}):
        vec = delta_out[li] if li + 1 >= n_layers else delta_in[li + 1]
        u = (vec / vec.norm()).float()
        layer_w2 = [s.get(li, {}) for s in stats["w2"]]
        w2s = dq.layer_w2_only(li)
        for t in [t for t in targets if t["layer"] == li]:
            rows_seg = [(d.get(t["key"]) or {}).get("seg") for d in layer_w2]
            da = paired_diff_loose(rows_seg)
            if da is None:
                print("no da:", t["name"])
                continue
            W2 = w2s[t["key"]].float()
            s_j = da * (u @ W2)
            del W2, w2s[t["key"]]
            ss, idx = torch.sort(s_j, descending=True)
            curves[(li, t["key"])] = ss.cpu()
            pos = int((ss > 0).sum().item())
            y = ss[:pos] if pos >= 3 else ss[:3]
            k = knee_max_distance(y)
            results.append({
                "layer": li, "key": t["key"], "q": t["q"],
                "m": int(s_j.numel()), "n_pos": pos,
                "knee_rank": k + 1, "knee_s": float(ss[k].item()),
                "s_max": float(ss[0].item()),
                "cols": idx[:k + 1].sort().values.tolist(),
            })
            print(f"L{li} k{t['key']}: pos={pos} knee={k + 1} "
                  f"s_max={ss[0]:.4f} s_knee={ss[k]:.4f}")
        del w2s

    json.dump(results, open(os.path.join(a.work, "neurons_knee.json"), "w"))
    print("saved neurons_knee.json,", len(results), "targets")

    # ---- 小倍数图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
    GRID, AXIS = "#e7e7e7", "#c2c2c2"

    ncol = 5
    nrow = (len(results) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.1 * nrow), dpi=150,
                             gridspec_kw={"hspace": 0.5, "wspace": 0.32},
                             squeeze=False)
    fig.suptitle("Neuron (w2 input dim) contribution descent — "
                 f"top-{len(results)} targets, knee = max-distance elbow",
                 color=INK, fontsize=12, x=0.06, ha="left")

    for i, (ax, r) in enumerate(zip(axes.flat, results)):
        ss = curves[(r["layer"], r["key"])]
        pos = r["n_pos"]
        x = torch.arange(1, pos + 1)
        ax.plot(x, ss[:pos], color=BLUE, lw=2, solid_capstyle="round")
        k = r["knee_rank"]
        ax.scatter([k], [r["knee_s"]], s=64, color=ORANGE, zorder=3)
        ax.annotate(f"knee={k}", xy=(k, r["knee_s"]),
                    xytext=(0.55, 0.88), textcoords="axes fraction",
                    color=INK, fontsize=9)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_title(f"L{r['layer']} k{r['key']}  q={r['q']:.3f}",
                     color=INK, fontsize=9)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=7)
        ax.set_xlabel("neuron rank", color=INK2, fontsize=8)
        ax.set_ylabel("s_j", color=INK2, fontsize=8)
    for j in range(len(results), nrow * ncol):
        axes.flat[j].set_visible(False)

    out = os.path.join(a.work, "neurons_knee.png")
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    print("saved:", out)


if __name__ == "__main__":
    main()
