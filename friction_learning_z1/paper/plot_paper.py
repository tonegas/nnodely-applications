"""Figures of the Z1 section of the paper (Section 5.4), from the finished runs.

    python paper/plot_paper.py            # all figures
    python paper/plot_paper.py results    # one of them

Writes paper/figs/z1_<name>.pdf (and .png previews), sized for a full-width
figure* (7 in) with 8 pt text, no titles (the captions are in z1_section.tex):
  trajectories  joint angles, test episode 0: 1 s open-loop predictions
  results       (a) error against the horizon, (b) data efficiency, (c) friction error
  recovery      learned Kv(q) and Kc against the true law
  sensitivity   MSNN (angle + load) against its design choices
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V2))
sys.path.insert(0, str(V2 / "datagen"))

import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_comparison import MODELS  # noqa: E402

OUT = Path(__file__).resolve().parent / "figs"
DT = 0.01
INK, INK2, MUTED, GRID = "#111111", "#444444", "#8a8a8a", "#e4e4e4"
W = 7.0  # in, full text width
LABEL = {**{k: v[0] for k, v in MODELS.items()},
         "lstm": "LSTM", "node": "Neural ODE", "delan": "DeLaN", "pbm_ls": "PBM (least squares)",
         "pbm_g": "PBM (gradient)"}
COLOR = {k: v[1] for k, v in MODELS.items()}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"z1_{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(OUT / f"z1_{name}.pdf")


def metrics(tag):
    return [json.loads(f.read_text()) for f in sorted((V2 / "runs" / tag).glob("seed*/metrics.json"))]


def q_at(tag, H=100, data="test"):
    """q RMSE (mean over joints) after H steps, one value per seed."""
    return np.array([np.mean(m[data]["rollout"][str(H)]["q_rmse_final"]) for m in metrics(tag)])


# ------------------------------------------------------------ trajectories
def trajectories(models=("msnn_load", "pbm_ls", "greybox_mlp", "delan", "lstm", "node"), length=6.0):
    from plot_trajectory import predict_lstm, predict_nnodely, run_dir
    from z1_model import load_sims, sim_files

    sim = {k: v[:round(length / DT) + 1] for k, v in load_sims(sim_files("test"))[0].items()}
    n, H = len(sim["q"]) - 1, 100
    t = np.arange(n + 1) * DT
    preds = {}
    for m in models:
        d = run_dir(m)
        preds[m] = predict_lstm(d, sim, H) if m == "lstm" else predict_nnodely(d, sim, H)
    fig, axes = plt.subplots(3, 2, figsize=(W, 5.0), sharex=True)
    for j, ax in enumerate(axes.T.ravel()):
        ax.plot(t, sim["q"][:, j], color=INK, linewidth=1.8, label="Simulator (measured)", zorder=2)
        for m, q in preds.items():
            for w in range(q.shape[0]):
                tw = t[w * H + 1:w * H + H + 1]
                y = q[w, :len(tw), j]
                ax.plot(tw, np.where(np.abs(y - sim["q"][w * H + 1:w * H + H + 1, j]) < 1.5, y, np.nan),
                        color=COLOR[m], linewidth=1.0, zorder=3, label=LABEL[m] if w == 0 else None)
        starts = np.arange(0, n, H)
        ax.plot(t[starts], sim["q"][starts, j], "o", color=INK, markersize=3, zorder=4,
                markeredgecolor="white", markeredgewidth=0.5, label="Restart from the measured state")
        ax.set_ylabel(f"$q_{j + 1}$ (rad)")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(h_pad=0.6, w_pad=1.5)
    save(fig, "trajectories")


# ------------------------------------------------------------------ results
def results():
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.55), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    show = ["msnn_load", "msnn_joint", "pbm_ls", "greybox_mlp", "delan", "lstm", "node"]
    # (a) error against the horizon
    ax = axes[0]
    hs = [10, 50, 100, 200]
    for m in show:
        v = [q_at(f"main_{m}", H) for H in hs]
        mean = [np.mean(x) if np.all(np.isfinite(x)) else np.nan for x in v]
        ax.plot(np.array(hs) * DT, mean, color=COLOR[m], marker="o", markersize=3, linewidth=1.2, label=LABEL[m])
    floor = [q_at("oracle", H)[0] for H in hs]
    ax.plot(np.array(hs) * DT, floor, color=MUTED, linestyle="--", linewidth=1.1, label="True law in the model's step")
    ax.set(xscale="log", yscale="log", xlabel="prediction horizon (s)", ylabel="$q$ RMSE (rad)")
    ax.set_xticks([0.1, 0.5, 1, 2], ["0.1", "0.5", "1", "2"])
    ax.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.set_title("(a) Open-loop error", loc="left")
    # (b) data efficiency
    ax = axes[1]
    fr = [0.10, 0.25, 0.50, 0.75, 1.0]
    for m in ["msnn_load", "pbm_ls", "greybox_mlp", "delan", "lstm", "node"]:
        v = [q_at(f"frac{int(100 * f):03d}_{m}") if f < 1 else q_at(f"main_{m}") for f in fr]
        ax.fill_between(fr, [x.min() for x in v], [x.max() for x in v], color=COLOR[m], alpha=0.15, linewidth=0)
        ax.plot(fr, [x.mean() for x in v], color=COLOR[m], marker="o", markersize=3, linewidth=1.2)
    ax.axhline(q_at("oracle")[0], color=MUTED, linestyle="--", linewidth=1.1)
    ax.set(yscale="log", xlabel="training data used (%)", ylabel="$q$ RMSE at 1 s (rad)")
    ax.set_xticks(fr, ["10", "25", "50", "75", "100"])
    ax.set_yticks([0.05, 0.1, 0.2, 0.5], ["0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.set_title("(b) Data efficiency", loc="left")
    # (c) friction error
    ax = axes[2]
    fm = ["msnn_load", "msnn_joint", "greybox_mlp", "pbm_ls", "delan"]
    vals = [np.array([np.mean(x["test"]["friction_rmse_moving"]) for x in metrics(f"main_{m}")]) for m in fm]
    y = np.arange(len(fm))[::-1]
    ax.barh(y, [v.mean() for v in vals], color=[COLOR[m] for m in fm], height=0.6, zorder=3)
    for yi, v in zip(y, vals):
        ax.plot([v.min(), v.max()], [yi, yi], color=INK2, linewidth=0.8, zorder=4)
        ax.text(v.max() * 1.15, yi, f"{v.mean():.3f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, [LABEL[m] for m in fm])
    ax.set(xscale="log", xlabel="friction torque RMSE (Nm)", xlim=(0.01, 6))
    ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.grid(False, axis="y")
    ax.set_title("(c) Friction error", loc="left")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.17), columnspacing=1.0,
               handlelength=1.6)
    fig.tight_layout(w_pad=1.2)
    save(fig, "results")


# ----------------------------------------------------------------- recovery
def recovery(models=("msnn_load", "pbm_ls")):
    from recovery import learned
    from z1_model import load_sims, sim_files
    from z1_sim import EpisodeConfig, Friction, build_model

    law = Friction(EpisodeConfig().friction, build_model())
    sims = load_sims(sim_files("test"))
    q = np.concatenate([s["q"] for s in sims]).astype(float)
    g = np.concatenate([s["grav"] for s in sims]).astype(float)
    kv, kc, _ = law.coefficients(q, g)
    curves = {m: learned(V2 / "runs" / f"main_{m}" / "seed0", q, g) for m in models}
    fig, axes = plt.subplots(2, 6, figsize=(W, 2.9))
    order = np.argsort(q, axis=0)
    for j in range(6):
        ax = axes[0, j]
        o = order[:, j]
        ax.plot(q[o, j], kv[o, j], color=INK, linewidth=1.4, label="True law", zorder=4)
        for m, k in curves.items():
            ax.scatter(q[::15, j], k["Kv"][::15, j], s=1.5, color=COLOR[m], alpha=0.7, linewidths=0,
                       label=LABEL[m], rasterized=True)
        ax.set_title(f"joint {j + 1}")
        ax.set_xlabel(f"$q_{j + 1}$ (rad)", labelpad=1)
        ax = axes[1, j]
        lo, hi = kc[:, j].min(), kc[:, j].max()
        ax.plot([lo, hi], [lo, hi], color=INK, linewidth=1.0, linestyle="--", zorder=4)
        for m, k in curves.items():
            ax.scatter(kc[::30, j], k["Kc"][::30, j], s=1.5, color=COLOR[m], alpha=0.6, linewidths=0,
                       rasterized=True)
        ax.set_xlabel("true $K_c$ (Nm)", labelpad=1)
    axes[0, 0].set_ylabel("$K_v$ (Nm s/rad)")
    axes[1, 0].set_ylabel("learned $K_c$ (Nm)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, markerscale=5, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    save(fig, "recovery")


# -------------------------------------------------------------- sensitivity
def sensitivity():
    groups = [
        ("Angle centers", [("2", "sens_centers2"), ("3", "sens_centers3"), ("4", "main_msnn_load"),
                           ("5", "sens_centers5"), ("6", "sens_centers6")]),
        ("Center placement", [("range", "main_msnn_load"), ("quant.", "sens_place_quantile"),
                              ("limits", "sens_place_limits")]),
        ("Load centers", [("2", "sens_load2"), ("3", "main_msnn_load"), ("4", "sens_load4")]),
        (r"Sharpness $\alpha$", [("10", "sens_alpha10"), ("20", "main_msnn_load"), ("50", "sens_alpha50"),
                                 ("100", "sens_alpha100"), ("200", "sens_alpha200")]),
        ("Training horizon", [("0", "sens_horizon000"), ("10", "sens_horizon010"), ("20", "sens_horizon020"),
                              ("50", "main_msnn_load"), ("100", "sens_horizon100")]),
        ("Initial coefficients", [(r"$\times$0.1", "sens_init0.1"), (r"$\times$1", "main_msnn_load"),
                                  (r"$\times$10", "sens_init10")]),
        ("Integration", [("implicit", "main_msnn_load"), ("Euler", "sens_method_euler"),
                         ("RK4", "sens_method_rk4")]),
        ("Residual width", [("none", "main_msnn_load"), ("8", "sens_residual08"), ("16", "sens_residual16"),
                            ("32", "sens_residual32")]),
    ]
    fig, grid = plt.subplots(2, 4, figsize=(W, 3.5), sharey=True)
    floor = q_at("oracle")[0]
    for ax, (title, items) in zip(grid.ravel(), groups):
        for i, (lab, tag) in enumerate(items):
            v = q_at(tag)
            main = tag == "main_msnn_load"
            if len(v) == 0 or not np.all(np.isfinite(v)):
                ax.text(i, 0.004, "diverges", rotation=90, ha="center", va="bottom", fontsize=7, color="#c0392b")
                continue
            ax.bar(i, v.mean(), width=0.65, color=COLOR["msnn_load"] if main else "#9cbfe9", zorder=3)
            ax.plot([i, i], [v.min(), v.max()], color=INK2, linewidth=0.8, zorder=4)
        ax.axhline(floor, color=MUTED, linestyle="--", linewidth=1.0)
        ax.set_xticks(range(len(items)), [lab for lab, _ in items])
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 0.15)
        ax.set_xlim(-0.6, len(items) - 0.4)
        ax.grid(False, axis="x")
    for ax in grid[:, 0]:
        ax.set_ylabel("$q$ RMSE at 1 s (rad)")
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "sensitivity")


# ------------------------------------------------- explainability (compact)
PAPER_FONT = {  # typeset by LaTeX with the fonts of cas-sc (stix); 10 pt, text width 468.33 pt = 6.48 in
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{stix}\usepackage{amsmath,bm}",
    "font.family": "serif", "font.size": 10,
    "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
}


def explain(width=468.33 / 72.27):
    """One row, sized for the cas-sc text width (6.48 in), fonts as the paper body:
    (a) Kv along the angle of joint 2, (b) learned vs true Kv, (c) learned vs true Kc, all joints."""
    from recovery import learned
    from z1_model import load_sims, sim_files
    from z1_sim import EpisodeConfig, Friction, build_model

    law = Friction(EpisodeConfig().friction, build_model())
    sims = load_sims(sim_files("test"))
    q = np.concatenate([s["q"] for s in sims]).astype(float)
    g = np.concatenate([s["grav"] for s in sims]).astype(float)
    kv, kc, _ = law.coefficients(q, g)
    models = ("msnn_load", "pbm_ls")
    cur = {m: learned(V2 / "runs" / f"main_{m}" / "seed0", q, g) for m in models}
    name = {"msnn_load": "MSNN", "pbm_ls": "PBM"}
    with plt.rc_context({**R2_STYLE, "axes.titlesize": 10}):
        _explain_plot(width, q, kv, kc, cur, models, name)


EXPLAIN_COLOR = {"msnn_load": "#5147d6", "pbm_ls": "#f43f5e"}  # palette of r2_friction.pdf
TRUE_INK = "#374151"


def _explain_plot(width, q, kv, kc, cur, models, name):
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.6))
    ax = axes[0]
    j = 1
    o = np.argsort(q[:, j])
    for m in models:
        ax.scatter(q[::12, j], cur[m]["Kv"][::12, j], s=1.5, color=EXPLAIN_COLOR[m], alpha=0.7, linewidths=0,
                   rasterized=True)
    ax.plot(q[o, j], kv[o, j], color=TRUE_INK, linewidth=1.3, zorder=4)
    ax.set(xlabel=r"$q_2$ (rad)", ylabel=r"$K_v$ (Nm\,s/rad)")
    ax.set_title(r"(a) $K_v$ of joint 2", loc="left")
    for ax, key, true, lab in ((axes[1], "Kv", kv, r"$K_v$ (Nm\,s/rad)"), (axes[2], "Kc", kc, r"$K_c$ (Nm)")):
        lo, hi = true.min(), true.max()
        ax.plot([lo, hi], [lo, hi], color=TRUE_INK, linewidth=1.0, linestyle="--", zorder=4)
        for m in models:
            ax.scatter(true[::25].ravel(), cur[m][key][::25].ravel(), s=1.2, color=EXPLAIN_COLOR[m], alpha=0.5,
                       linewidths=0, rasterized=True)
        ax.set(xlabel="true " + lab, ylabel="learned")
        ax.set_title(f"({'b' if key == 'Kv' else 'c'}) {lab.split(' ')[0]}, all joints", loc="left")
    for ax in axes:
        ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=TRUE_INK, linewidth=1.3, label="true law"),
         Line2D([], [], marker="o", markersize=4, linestyle="", color=EXPLAIN_COLOR["msnn_load"], label="MSNN (ours)"),
         Line2D([], [], marker="o", markersize=4, linestyle="", color=EXPLAIN_COLOR["pbm_ls"], label="PBM")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=0.8, rect=(0, 0.08, 1, 1))
    save(fig, "explain")


def r2_at(tag, var, H=100, data="test"):
    """R^2 of the joint positions after H steps (mean over joints), one value per seed:
    1 - MSE_j / Var_j(q), with Var_j over the window end points of the test set."""
    return np.array([np.mean(1 - np.asarray(m[data]["rollout"][str(H)]["q_rmse_final"]) ** 2 / var)
                     for m in metrics(tag)])


R2_STYLE = {  # style of r2_friction.pdf: LaTeX (Computer Modern), light frame and dashed grid
    "text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}",
    "font.family": "serif", "font.size": 10, "axes.labelsize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": "#e5e7eb", "axes.linewidth": 0.8, "axes.labelcolor": "#111827",
    "xtick.color": "#4b5563", "ytick.color": "#4b5563", "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": True, "axes.spines.right": True,
    "axes.grid": True, "grid.color": "#eceef0", "grid.linestyle": "--", "grid.linewidth": 0.6,
    "legend.frameon": True, "legend.edgecolor": "#e5e7eb", "legend.framealpha": 1.0, "legend.fancybox": True,
}
NN_CYCLE_DEEP = ["#5147D6", "#45D38A", "#D2BE49", "#D25449", "#CB47D6", "#46B5D8"]  # nnodely palette order


def _sharp_star(inner=0.38):
    """Five-pointed star with a small inner radius (sharper than matplotlib's '*')."""
    from matplotlib.path import Path as MPath
    a = np.pi / 2 + np.arange(10) * np.pi / 5
    r = np.where(np.arange(10) % 2 == 0, 1.0, inner)
    v = np.c_[r * np.cos(a), r * np.sin(a)]
    return MPath(np.vstack([v, v[:1]]), [MPath.MOVETO] + [MPath.LINETO] * 9 + [MPath.CLOSEPOLY])


R2_MODELS = {  # tag: (label, colour, marker, marker size)
    "msnn_load": ("Z1 MSNN (ours)", NN_CYCLE_DEEP[0], _sharp_star(), 8),
    "greybox_mlp": ("Z1 GB-MLP (grey-box)", NN_CYCLE_DEEP[1], "o", 4),
    "delan": ("Z1 DeLaN", NN_CYCLE_DEEP[2], "s", 3.8),
}


def efficiency(H=100, models=("msnn_load", "greybox_mlp", "delan")):
    """Data efficiency, styled as r2_friction.pdf: R^2 of q after H steps (mean over joints)
    against the fraction of training episodes; line = mean over 5 seeds, band = seed range."""
    from z1_model import load_sims, sim_files
    sims = load_sims(sim_files("test"))
    var = np.concatenate([s["q"][H::H] for s in sims]).astype(float).var(0)
    fr = [0.10, 0.25, 0.50, 0.75, 1.0]
    x = [100 * f for f in fr]
    with plt.rc_context(R2_STYLE):
        fig, ax = plt.subplots(figsize=(326.6 / 72, 201.9 / 72))
        for m in models:
            v = [r2_at(f"frac{int(100 * f):03d}_{m}", var, H) if f < 1 else r2_at(f"main_{m}", var, H) for f in fr]
            label, col, mk, ms = R2_MODELS[m]
            ax.fill_between(x, [a.min() for a in v], [a.max() for a in v], color=col, alpha=0.2, linewidth=0)
            ax.plot(x, [a.mean() for a in v], color=col, marker=mk, markersize=ms, linewidth=1.2, label=label,
                    markeredgewidth=0 if m == "msnn_load" else 1.0)
            print(m, [round(float(a.mean()), 3) for a in v])
        ax.set(xlabel=r"Training dataset (\%)", ylabel=r"R$^2$ Score", xlim=(0, 105))
        ax.set_axisbelow(True)
        ax.legend(loc="lower right")
        fig.tight_layout()
        save(fig, "efficiency")


def compare(models=("msnn_load", "greybox_mlp", "delan"), length=6.0, H=100, width=468.33 / 72.27):
    """Estimated trajectories on a test episode, styled as r2_friction.pdf: each model predicts
    open loop for H steps from the measured state with the recorded torques, then restarts."""
    from plot_trajectory import predict_lstm, predict_nnodely, run_dir
    from z1_model import load_sims, sim_files

    sim = {k: v[:round(length / DT) + 1] for k, v in load_sims(sim_files("test"))[0].items()}
    n = len(sim["q"]) - 1
    t = np.arange(n + 1) * DT
    preds = {m: predict_lstm(run_dir(m), sim, H) if m == "lstm" else predict_nnodely(run_dir(m), sim, H)
             for m in models}
    with plt.rc_context({**R2_STYLE, "axes.titlesize": 10}):
        fig, axes = plt.subplots(3, 2, figsize=(width, 5.2), sharex=True)
        for j, ax in enumerate(axes.T.ravel()):
            ax.plot(t, sim["q"][:, j], color="black", linewidth=0.8, label="Ground truth (simulator)", zorder=2)
            for m in models[::-1]:
                q = preds[m]
                label, col = R2_MODELS[m][:2]
                for w in range(q.shape[0]):
                    tw = t[w * H + 1:w * H + H + 1]
                    y = q[w, :len(tw), j]
                    ok = np.abs(y - sim["q"][w * H + 1:w * H + H + 1, j]) < 1.5
                    ax.plot(tw, np.where(ok, y, np.nan), color=col, linewidth=1.5 if m == "msnn_load" else 1.1, alpha=0.7,
                            zorder=4 if m == "msnn_load" else 3, label=label.replace("Z1 ", "") if w == 0 else None)
            starts = np.arange(0, n, H)
            ax.plot(t[starts], sim["q"][starts, j], "o", color="black", markersize=3.5, zorder=7,
                    markeredgecolor="white", markeredgewidth=0.6, label="Restart")
            ax.set_ylabel(f"$q_{j + 1}$ (rad)")
            ax.set_axisbelow(True)
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        h, lab = axes[0, 0].get_legend_handles_labels()
        order = [0] + list(range(len(models), 0, -1)) + [len(models) + 1]
        fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=5, frameon=False,
                   bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handlelength=1.5, handletextpad=0.5)
        fig.tight_layout(h_pad=0.6, w_pad=1.5, rect=(0, 0.04, 1, 1))
        save(fig, "compare")

if __name__ == "__main__":
    todo = sys.argv[1:] or ["results", "recovery", "explain", "efficiency", "sensitivity", "trajectories"]
    for name in todo:
        globals()[name]()
