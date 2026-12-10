"""打分目标(层-专家)的 q 降序拐点选择 + 曲线图存档(2026-12-09)。

与 plot_neuron_knee.py 同一套 max-distance 拐点法:
  - 目标层:q 降序曲线(正分区)的拐点,拐点以上目标入选
  - 神经元层:见 plot_neuron_knee.py(每目标 w2 输入维)

标准链路(2026-12-09 用户指示):
  quant_measure → plot_target_knee(选目标)→ plot_neuron_knee
  (选神经元)→ p50c_apply edit --knee-json(编辑,自动写 manifest)

用法:
  python3 plot_target_knee.py --work ot_work [--override-top N]

产出:
  <work>/targets_knee.json  拐点以上的目标清单(降序)
  <work>/targets_knee.png   降序曲线 + 拐点标注(存档可回溯)
"""
import argparse
import json
import os
import sys

import torch


def knee_max_distance(y):
    """y: 降序一维张量。返回 knee 下标(0 基)。与 neuron 版同一实现。"""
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


def knee_curvature(y, smooth=1):
    """曲率法(2026-12-09 用户指示,目标层用):二阶差分绝对值最大点。

    目标层 q 长尾缓,max-distance 会落很深(实测 212);曲率法落在
    头部陡降结束处(smooth=1/3→rank2,5→3,9→5)。smooth 为移动
    平均窗口(1=不平滑)。返回 1 基 rank。
    """
    ys = y.clone()
    if smooth > 1:
        k = torch.ones(smooth) / smooth
        pad = smooth // 2
        ys = torch.nn.functional.conv1d(
            y[None, None, :].float(), k[None, None, :],
            padding=pad)[0, 0][: y.numel()]
    d2 = ys[2:] - 2 * ys[1:-1] + ys[:-2]
    return int(torch.argmax(d2.abs()).item()) + 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--method", choices=["distance", "curvature"],
                    default="distance",
                    help="拐点法:distance=最大垂距(与 plot_neuron_knee 一致,"
                         "2026-12-10 用户指示统一);curvature=二阶差分(目标层"
                         "长尾过缓时 distance 会落深,如需保守可切回)")
    ap.add_argument("--smooth", type=int, default=1,
                    help="curvature 的移动平均窗口(1=不平滑)")
    ap.add_argument("--override-top", type=int, default=None,
                    help="人工覆盖拐点(选前 N 个);记录进 json 供回溯")
    a = ap.parse_args()

    score = json.load(open(os.path.join(a.work, "score.json")))
    targets = score["targets"]
    qs = torch.tensor([t["q"] for t in targets], dtype=torch.float32)

    pos = int((qs > 0).sum().item())
    y = qs[:pos]
    if a.method == "curvature":
        k = knee_curvature(y, a.smooth) - 1     # 统一为 0 基
        mname = f"q_descent_curvature_s{a.smooth}"
    else:
        k = knee_max_distance(y)
        mname = "q_descent_max_distance_knee"
    n_sel = a.override_top if a.override_top else k + 1
    n_sel = min(n_sel, pos)
    sel = targets[:n_sel]

    meta = {
        "method": mname if not a.override_top
        else f"manual_top_{a.override_top}",
        "knee_rank": k + 1,
        "n_selected": n_sel,
        "n_positive": pos,
        "q_knee": float(qs[min(k, pos - 1)].item()),
        "granularity": score.get("granularity"),
        "selection": [
            {"layer": t["layer"], "key": t["key"], "q": t["q"],
             "rank": i + 1}
            for i, t in enumerate(sel)
        ],
    }
    json.dump(meta, open(os.path.join(a.work, "targets_knee.json"), "w"),
              ensure_ascii=False, indent=1)
    print(f"positive={pos} knee={k + 1} selected={n_sel} "
          f"q_knee={meta['q_knee']:.4f}")
    for i, t in enumerate(sel):
        print(f"  #{i + 1} L{t['layer']} k{t['key']} q={t['q']:.4f}")

    # ---- 曲线图(存档) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
    GRID, AXIS = "#e7e7e7", "#c2c2c2"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 4.4), dpi=150,
        gridspec_kw={"wspace": 0.25})
    fig.suptitle("Target (layer-expert) q descent — knee selection "
                 f"(selected {n_sel} of {len(targets):,})",
                 color=INK, fontsize=11, x=0.06, ha="left")

    x = torch.arange(1, pos + 1)
    for ax, xlim, tag in ((ax1, pos, "full (positive region)"),
                          (ax2, min(pos, max(n_sel * 2, 20)), "head zoom")):
        ax.plot(x, y, color=BLUE, lw=2, solid_capstyle="round")
        ax.scatter([k + 1], [qs[k]], s=64, color=ORANGE, zorder=3)
        ax.annotate(f"knee={k + 1}", xy=(k + 1, float(qs[k])),
                    xytext=(0.55, 0.88), textcoords="axes fraction",
                    color=INK, fontsize=9)
        if n_sel > 1:
            ax.axvspan(0.5, n_sel + 0.5, color=BLUE, alpha=0.08, lw=0)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xlim(0, xlim)
        ax.set_title(tag, color=INK2, fontsize=9)
        ax.set_xlabel("target rank", color=INK2, fontsize=8)
        ax.set_ylabel("q", color=INK2, fontsize=8)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=7)

    out = os.path.join(a.work, "targets_knee.png")
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    print("saved:", out)


if __name__ == "__main__":
    main()
