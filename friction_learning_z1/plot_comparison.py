"""Comparison figure: every model against the others and the error floor.

    python plot_comparison.py               # main_* runs, else the calibration runs
    python plot_comparison.py --set ood_fast
    python plot_comparison.py --prefix cal2_

Writes figs/comparison_<set>.png and .pdf:
  (a) q RMSE (mean over joints) against the prediction horizon, divided by
      that of the true friction law in the same 10 ms step (the oracle, the
      floor of any friction model: the dashed line at 1); mean and min-max
      over seeds.
  (b) q RMSE at 1 s against the number of parameters of the friction model.
  (c) RMSE of the friction torque against the simulator's, |dq| > 0.1 rad/s.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
DT = 0.01

# model: (label, color). Categorical slots in fixed order (validated palette,
# dataviz reference): the colour follows the model in every panel and figure.
MODELS = {
    "msnn_load": ("MSNN, angle + load", "#2a78d6"),
    "msnn_joint": ("MSNN, own angle", "#1baf7a"),
    "msnn_cartesian": ("MSNN, all angles", "#4a3aa7"),
    "pbm_ls": ("PBM, least squares", "#eb6834"),
    "pbm_g": ("PBM, gradient", "#eda100"),
    "greybox_mlp": ("Grey-box MLP", "#e87ba4"),
    "delan": ("DeLaN + friction MLP", "#e34948"),
    "lstm": ("LSTM (black box)", "#008300"),
    "node": ("Neural ODE (black box)", "#8a5a2b"),
}
# Label offsets (points) in panel (b), where neighbouring models would overlap.
LABEL_OFFSET = {"msnn_cartesian": (-6, 6, "right"), "delan": (6, 4, "left"), "greybox_mlp": (0, 9, "center"),
                "lstm": (6, 4, "left"), "msnn_joint": (-7, -3, "right")}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def runs(tag):
    out = []
    for f in sorted((ROOT / "runs" / tag).glob("seed*/metrics.json")):
        out.append(json.loads(f.read_text()))
    return out


def find(model, prefix):
    for tag in ([f"{prefix}{model}"] if prefix else [f"main_{model}", f"cal2_{model}", model]):
        r = runs(tag)
        if r:
            return tag, r
    return None, []


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=3, color=AXIS)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test")
    ap.add_argument("--prefix", default="", help="run tag prefix, e.g. main_ or cal2_")
    args = ap.parse_args()

    data = {}
    for model in MODELS:
        tag, r = find(model, args.prefix)
        if r and args.set in r[0]:
            data[model] = (tag, r)
    oracle = runs("oracle")
    oracle = oracle[0][args.set] if oracle and args.set in oracle[0] else None
    seeds = sorted({len(r) for _, r in data.values()})

    plt.rcParams.update({"font.size": 9, "axes.labelcolor": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.0), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    fig.patch.set_facecolor("white")
    for ax in axes:
        style(ax)

    # (a) error against the horizon, relative to the floor (the true law)
    ax = axes[0]
    floor = None
    if oracle:
        floor = {int(h): np.mean(oracle["rollout"][h]["q_rmse_final"]) for h in oracle["rollout"]}
    for model, (tag, r) in data.items():
        label, color = MODELS[model]
        hs = sorted(int(h) for h in r[0][args.set]["rollout"])
        vals = np.array([[np.mean(m[args.set]["rollout"][str(h)]["q_rmse_final"]) for h in hs] for m in r])
        if floor:
            vals = vals / np.array([floor[h] for h in hs])
        x = np.array(hs) * DT
        mean = np.nanmean(vals, 0)
        if len(r) > 1:
            ax.fill_between(x, np.nanmin(vals, 0), np.nanmax(vals, 0), color=color, alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2, marker="o", markersize=5, label=label,
                markeredgecolor="white", markeredgewidth=1, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.5, 1, 2, 5], ["0.1", "0.5", "1", "2", "5"])
    ax.set_xlabel("prediction horizon (s)")
    if floor:
        ax.axhline(1.0, color=MUTED, linewidth=1.5, linestyle="--", zorder=2,
                   label="True friction law in the same step (the floor)")
        ax.set_ylabel("q RMSE at the horizon / floor")
        ax.set_ylim(bottom=0.6)
    else:
        ax.set_yscale("log")
        ax.set_ylabel("q RMSE at the horizon (rad)")
    ax.set_title("(a) Open-loop prediction error, relative to the floor", loc="left", fontsize=10, color=INK)

    # (b) error at 1 s against the number of parameters
    ax = axes[1]
    for model, (tag, r) in data.items():
        label, color = MODELS[model]
        e = [np.mean(m[args.set]["rollout"]["100"]["q_rmse_final"]) for m in r]
        p = max(r[0].get("parameters", 0), 1)
        e = [x for x in e if np.isfinite(x)]  # seeds whose rollout diverged are counted in the table, not here
        if not e:
            continue
        ax.errorbar(p, np.mean(e), yerr=[[max(np.mean(e) - min(e), 0)], [max(max(e) - np.mean(e), 0)]] if len(e) > 1 else None,
                    fmt="o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1,
                    elinewidth=1.2, capsize=0, zorder=3)
        dx, dy, ha = LABEL_OFFSET.get(model, (6, 4, "left"))
        ax.annotate(label, (p, np.mean(e)), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK2,
                    ha=ha)
    if oracle:
        ax.axhline(np.mean(oracle["rollout"]["100"]["q_rmse_final"]), color=MUTED, linestyle="--", linewidth=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("parameters of the friction model / network")
    ax.set_ylabel("q RMSE at 1 s (rad)")
    ax.set_title("(b) Accuracy against model size", loc="left", fontsize=10, color=INK)

    # (c) friction torque
    ax = axes[2]
    fric = [(model, [np.mean(m[args.set]["friction_rmse_moving"]) for m in r])
            for model, (tag, r) in data.items() if "friction_rmse_moving" in r[0][args.set]]
    fric.sort(key=lambda t: np.mean(t[1]), reverse=True)
    y = np.arange(len(fric))
    for i, (model, v) in enumerate(fric):
        label, color = MODELS[model]
        ax.barh(i, np.mean(v), height=0.6, color=color, zorder=3)
        if len(v) > 1:
            ax.plot([min(v), max(v)], [i, i], color=INK2, linewidth=1, zorder=4)
        ax.annotate(f"{np.mean(v):.3f}", (max(v), i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [MODELS[m][0] for m, _ in fric], fontsize=8, color=INK2)
    ax.grid(False, axis="y")
    ax.set_xlabel("friction torque RMSE (Nm)\nwhere |dq| > 0.1 rad/s")
    ax.set_title("(c) Friction recovery", loc="left", fontsize=10, color=INK)
    ax.margins(x=0.18)

    seed_note = f"{seeds[0]} seed" + ("s" if seeds[0] > 1 else "") if len(seeds) == 1 else f"{min(seeds)}-{max(seeds)} seeds"
    fig.suptitle(f"Z1 friction models on the {args.set} set ({seed_note}; errors averaged over the six joints)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    out = ROOT / "figs"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"comparison_{args.set}.{ext}", dpi=200)
    print("tags:", {m: t for m, (t, _) in data.items()})
    print(out / f"comparison_{args.set}.png")


if __name__ == "__main__":
    main()
