"""Figures of the supporting studies (test set, q RMSE after a 1 s open-loop prediction).

    python plot_studies.py

Writes figs/studies_<name>.png and .pdf:
  data        q @ 1 s against the fraction of training data
  ablation    friction terms x scheduling, q @ 1 s and friction RMSE
  sensitivity MSNN (angle + load) against its design choices
  robustness  sensor noise and a wrong rigid-body model
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_comparison import INK, INK2, MODELS, MUTED, style  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figs"


def seeds(tag, key="q1"):
    v = []
    for f in sorted((ROOT / "runs" / tag).glob("seed*/metrics.json")):
        m = json.loads(f.read_text())["test"]
        v.append(np.mean(m["rollout"]["100"]["q_rmse_final"]) if key == "q1" else np.mean(m["friction_rmse_moving"]))
    return np.array(v)


def oracle():
    m = json.loads((ROOT / "runs" / "oracle" / "seed0" / "metrics.json").read_text())["test"]
    return np.mean(m["rollout"]["100"]["q_rmse_final"])


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"studies_{name}.{ext}", dpi=200)
    plt.close(fig)
    print(OUT / f"studies_{name}.png")


def setup(ncols, w, h):
    plt.rcParams.update({"font.size": 9, "axes.labelcolor": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), squeeze=False)
    fig.patch.set_facecolor("white")
    for ax in axes[0]:
        style(ax)
    return fig, axes[0]


def data_fraction():
    fig, (ax,) = setup(1, 7, 4.2)
    fracs = [0.10, 0.25, 0.50, 0.75, 1.0]
    for model in ["msnn_load", "pbm_ls", "greybox_mlp", "lstm", "node", "delan"]:
        label, color = MODELS[model]
        vals = [seeds(f"frac{int(100 * f):03d}_{model}") if f < 1 else seeds(f"main_{model}") for f in fracs]
        if any(len(v) == 0 for v in vals):
            continue
        mean = np.array([np.mean(v) for v in vals])
        ax.fill_between(fracs, [v.min() for v in vals], [v.max() for v in vals], color=color, alpha=0.15, linewidth=0)
        ax.plot(fracs, mean, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white",
                markeredgewidth=1, label=label, zorder=3)
    ax.axhline(oracle(), color=MUTED, linestyle="--", linewidth=1.5, label="True friction law (floor)")
    ax.set_yscale("log")
    ax.set_xticks(fracs, ["10%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("training data used (100% = 40 episodes, 80 000 samples)")
    ax.set_ylabel("q RMSE at 1 s (rad)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Data efficiency (test set, 5 seeds, band = min to max)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "data")


def ablation():
    fig, axes = setup(2, 11, 4.2)
    terms = ["viscous", "coulomb", "stribeck"]
    scheds = [("global", "one constant per joint", "#eb6834"), ("joint", "own angle", "#1baf7a"),
              ("load", "angle + load", "#2a78d6"), ("cartesian", "all angles", "#4a3aa7")]
    w = 0.2
    for ax, key, ylabel in ((axes[0], "q1", "q RMSE at 1 s (rad)"), (axes[1], "fric", "friction torque RMSE (Nm)")):
        for i, (s, label, color) in enumerate(scheds):
            vals = [seeds(f"abl_{t}_{s}", key) for t in terms]
            x = np.arange(len(terms)) + (i - 1.5) * w
            ax.bar(x, [v.mean() for v in vals], width=w * 0.92, color=color, label=label, zorder=3)
            for xi, v in zip(x, vals):
                ax.plot([xi, xi], [v.min(), v.max()], color=INK2, linewidth=1, zorder=4)
        ax.set_xticks(np.arange(len(terms)), ["viscous", "viscous + Coulomb", "viscous + Coulomb\n+ Stribeck"])
        ax.set_ylabel(ylabel)
        ax.grid(False, axis="x")
    axes[0].axhline(oracle(), color=MUTED, linestyle="--", linewidth=1.5)
    axes[0].set_title("(a) Prediction error (dashed: true law)", loc="left", fontsize=10, color=INK)
    axes[1].set_title("(b) Friction recovery", loc="left", fontsize=10, color=INK)
    axes[1].legend(title="coefficients scheduled on", frameon=False, fontsize=8, title_fontsize=8)
    fig.suptitle("Ablation of the friction model (test set, 3 seeds). Without friction the rigid model diverges.",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "ablation")


def sensitivity():
    groups = [
        ("Centers per joint angle", [("2", "sens_centers2"), ("3", "sens_centers3"), ("4", "sens_centers4"),
                                     ("5", "sens_centers5"), ("6", "sens_centers6")]),
        ("Membership sharpness α", [("10", "sens_alpha10"), ("20", "sens_alpha20"), ("50", "sens_alpha50"),
                                     ("100", "sens_alpha100"), ("200", "sens_alpha200")]),
        ("Rollout horizon in training", [("0", "sens_horizon000"), ("10", "sens_horizon010"), ("20", "sens_horizon020"),
                                         ("50", "sens_horizon050"), ("100", "sens_horizon100")]),
        ("Initial coefficients", [("×0.1", "sens_init0.1"), ("×1", "main_msnn_load"), ("×10", "sens_init10")]),
        ("Integration", [("implicit", "main_msnn_load"), ("Euler", "sens_method_euler"), ("RK4", "sens_method_rk4")]),
        ("Angle-center placement", [("data range", "main_msnn_load"), ("quantiles", "sens_place_quantile"),
                                    ("joint limits", "sens_place_limits")]),
        ("Load centers", [("2", "sens_load2"), ("3", "sens_load3"), ("4", "sens_load4")]),
        ("Residual network width", [("none", "main_msnn_load"), ("8", "sens_residual08"), ("16", "sens_residual16"),
                                    ("32", "sens_residual32")]),
    ]
    plt.rcParams.update({"font.size": 9, "axes.labelcolor": INK2, "text.color": INK})
    fig, grid = plt.subplots(2, 4, figsize=(15, 7.0))
    fig.patch.set_facecolor("white")
    axes = grid.ravel()
    for ax in axes:
        style(ax)
    floor = oracle()
    for ax, (title, items) in zip(axes, groups):
        for i, (label, tag) in enumerate(items):
            v = seeds(tag)
            if len(v) == 0:
                ax.annotate("not run", (i, floor * 1.05), ha="center", fontsize=8, color=MUTED, rotation=90,
                            va="bottom")
                continue
            if not np.all(np.isfinite(v)):
                ax.annotate("diverged", (i, floor * 1.05), ha="center", fontsize=8, color="#e34948", rotation=90,
                            va="bottom")
                continue
            ax.bar(i, v.mean(), width=0.65, color="#2a78d6", zorder=3)
            if len(v) > 1:
                ax.plot([i, i], [v.min(), v.max()], color=INK2, linewidth=1, zorder=4)
        ax.axhline(floor, color=MUTED, linestyle="--", linewidth=1.2)
        ax.set_xticks(range(len(items)), [lab for lab, _ in items])
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.set_ylim(0, 0.16)
        ax.grid(False, axis="x")
    axes[0].set_ylabel("q RMSE at 1 s (rad)")
    axes[4].set_ylabel("q RMSE at 1 s (rad)")
    fig.suptitle("Sensitivity of the MSNN (angle + load) to its design choices (test set, 3 seeds; dashed: true law)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "sensitivity")


def robustness():
    fig, axes = setup(2, 11, 4.0)
    models = ["msnn_load", "greybox_mlp", "pbm_ls", "lstm", "node", "delan"]
    models = [m for m in models if all(len(seeds(t.format(m))) for t in ("main_{}", "noise1_{}", "noise3_{}"))]
    w = 0.8 / len(models)
    ax = axes[0]
    conds = [("clean", "main_{}"), ("noise ×1", "noise1_{}"), ("noise ×3", "noise3_{}")]
    for i, m in enumerate(models):
        vals = [seeds(t.format(m)) for _, t in conds]
        x = np.arange(len(conds)) + (i - (len(models) - 1) / 2) * w
        ax.bar(x, [v.mean() for v in vals], width=w * 0.92, color=MODELS[m][1], label=MODELS[m][0], zorder=3)
    ax.set_xticks(range(len(conds)), [c for c, _ in conds])
    ax.set_ylabel("q RMSE at 1 s (rad)")
    ax.set_title("(a) Sensor noise on q, dq and τ", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    conds = [("exact", "main_{}"), ("±10%", "urdf10_{}"), ("±20%", "urdf20_{}")]
    for i, m in enumerate(["msnn_load", "greybox_mlp", "pbm_ls"]):
        vals = [seeds(t.format(m)) for _, t in conds]
        x = np.arange(len(conds)) + (i - 1) * w
        ax.bar(x, [v.mean() for v in vals], width=w * 0.92, color=MODELS[m][1], zorder=3)
    ax.set_xticks(range(len(conds)), [c for c, _ in conds])
    ax.set_title("(b) Wrong rigid-body model (mass, inertia, CoM)", loc="left", fontsize=10, color=INK)
    for a in axes:
        a.axhline(oracle(), color=MUTED, linestyle="--", linewidth=1.2)
        a.grid(False, axis="x")
    fig.suptitle("Robustness (test set; noise 3 seeds, wrong model 3 seeds; dashed: true law)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "robustness")


if __name__ == "__main__":
    data_fraction()
    ablation()
    sensitivity()
    robustness()
