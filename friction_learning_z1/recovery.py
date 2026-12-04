"""Parameter recovery: the friction coefficients the MSNN learned against
the simulator's true law.

    python recovery.py                 # runs/msnn_load, every seed
    python recovery.py msnn_joint      # another run folder

The learned coefficients are functions of the state:
K(q) = sum_c mu_c(q) K_c, with the same triangular memberships nnodely uses.
On every state of the test set they are compared with the true Kv(q_j) and
Kc(q, tau_g) (z1_sim.Friction): relative RMS error per joint, printed and
written to runs/<tag>/recovery.json; figs/recovery_<tag>.png shows Kv along
each joint's angle and Kc against the truth.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "datagen"))
from z1_model import load_sims, sim_files  # noqa: E402
from z1_sim import EpisodeConfig, Friction, build_model  # noqa: E402

TERMS = ["Kv", "Kc"]
INK, MUTED, MSNN = "#111827", "#9CA3AF", "#5147D6"


def triangular(x, centers):
    """Memberships (n, len(centers)) of x (n,), as nnodely's Fuzzify with
    Triangular and bounds=True: clamped to the centers, summing to one."""
    c = np.asarray(centers, float)
    if len(c) == 1:
        return np.ones((len(x), 1))
    x = np.clip(x, c[0], c[-1])
    mu = np.zeros((len(x), len(c)))
    for i in range(len(c)):
        if i > 0:
            left = (x - c[i - 1]) / (c[i] - c[i - 1])
            mu[:, i] = np.where((x >= c[i - 1]) & (x <= c[i]), left, mu[:, i])
        if i < len(c) - 1:
            right = (c[i + 1] - x) / (c[i + 1] - c[i])
            mu[:, i] = np.where((x >= c[i]) & (x <= c[i + 1]), right, mu[:, i])
    return mu


def learned(run, q, grav):
    """The learned Kv, Kc on the states q (n, 6), with the load |grav|."""
    d = np.load(run / "coefficients.npz", allow_pickle=True)
    cfg = json.loads((run / "config.json").read_text())
    out = {t: np.zeros_like(q) for t in TERMS}
    for j in range(6):
        if cfg["scheduling"] == "global":
            mu = np.ones((len(q), 1))
        else:
            mu = triangular(q[:, j], d["centers"][j])
            load = d["load_centers"][j] if cfg["scheduling"] == "load" else None
            if load is not None:
                ml = triangular(np.abs(grav[:, j]), load)
                mu = (mu[:, :, None] * ml[:, None, :]).reshape(len(q), -1)  # row-major, as LocalModel
        for t in TERMS:
            out[t][:, j] = mu @ np.asarray(d[t][j], float)
    return out


def main(tag="msnn_load"):
    law = Friction(EpisodeConfig().friction, build_model())
    sims = load_sims(sim_files("test"))
    q = np.concatenate([s["q"] for s in sims]).astype(float)
    grav = np.concatenate([s["grav"] for s in sims]).astype(float)
    true_kv, true_kc, _ = law.coefficients(q, grav)
    true = {"Kv": true_kv, "Kc": true_kc}

    runs = sorted(r.parent for r in (ROOT / "runs" / tag).glob("seed*/coefficients.npz"))
    if not runs:
        sys.exit(f"no runs in runs/{tag}: train them with train.py")
    errs = {t: [] for t in TERMS}
    for run in runs:
        k = learned(run, q, grav)
        for t in TERMS:
            errs[t].append(np.sqrt(np.mean(((k[t] - true[t]) / true[t]) ** 2, axis=0)))
    result = {"tag": tag, "seeds": len(runs),
              **{f"{t}_rel_rmse": np.mean(errs[t], 0).tolist() for t in TERMS},
              **{f"{t}_rel_rmse_std": np.std(errs[t], 0).tolist() for t in TERMS}}
    (ROOT / "runs" / tag / "recovery.json").write_text(json.dumps(result, indent=1))
    lines = ["| coefficient | " + " | ".join(f"joint {j + 1}" for j in range(6)) + " |", "|" + "---|" * 7]
    for t in TERMS:
        lines.append(f"| {t} | " + " | ".join(f"{100 * v:.0f}%" for v in result[f"{t}_rel_rmse"]) + " |")
    print(f"{tag}: relative RMS error of the learned coefficients on the test states "
          f"(mean over {len(runs)} seeds)\n\n" + "\n".join(lines))

    # Figure: Kv along each joint's angle (top), learned against true Kc (bottom), seed 0
    k = learned(runs[0], q, grav)
    fig, axes = plt.subplots(2, 6, figsize=(16, 5.6))
    order = np.argsort(q, axis=0)
    for j in range(6):
        ax = axes[0, j]
        ax.plot(q[order[:, j], j], true_kv[order[:, j], j], color=INK, linewidth=2.2, label="true law")
        # Points, not a line: a coefficient scheduled on the load too varies at a given angle.
        ax.scatter(q[::10, j], k["Kv"][::10, j], s=3, color=MSNN, alpha=0.6, linewidths=0, label="MSNN")
        ax.set_title(f"joint {j + 1}", fontsize=9)
        ax.set_xlabel(f"q{j + 1} (rad)", fontsize=8)
        if j == 0:
            ax.set_ylabel("Kv (Nm s/rad)")
        ax = axes[1, j]
        lo, hi = true_kc[:, j].min(), true_kc[:, j].max()
        ax.plot([lo, hi], [lo, hi], color=MUTED, linestyle="--", linewidth=1.2)
        ax.scatter(true_kc[::20, j], k["Kc"][::20, j], s=4, color=MSNN, alpha=0.5, linewidths=0)
        ax.set_xlabel("true Kc (Nm)", fontsize=8)
        if j == 0:
            ax.set_ylabel("learned Kc (Nm)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, markerscale=4)
    fig.suptitle("Friction coefficients learned by the MSNN against the simulator's law (top: viscous along each "
                 "joint's angle; bottom: Coulomb level over the test states, the dashed line is exact)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = ROOT / "figs"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"recovery_{tag}.{ext}", dpi=200)
    print(out / f"recovery_{tag}.png")


if __name__ == "__main__":
    main(*sys.argv[1:2])
