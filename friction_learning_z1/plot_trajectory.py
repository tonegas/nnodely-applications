"""Joint positions over a test trajectory: the data against the MSNN's
open-loop predictions, restarted from the measured state every second.

    python plot_trajectory.py                      # test episode 0, 0-10 s
    python plot_trajectory.py --set ood_p2p --episode 2 --start 5 --length 10 --window 1
    python plot_trajectory.py --run runs/msnn_load/seed1

Each prediction runs `window` seconds open loop from the measured q, dq and the
recorded torques, then starts again from the data (the dots). Writes
figs/trajectory_<set>_ep<k>.png and .pdf.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import nnodely  # noqa: E402,F401  (before keras)
import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import keras  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from nnodely import DataLoader, Modely  # noqa: E402

import z1_dynamics  # noqa: E402,F401  (registers the Keras layers of the saved models)
from z1_model import load_sims, rollout_data, sim_files  # noqa: E402

ROOT = Path(__file__).resolve().parent
DT = 0.01
INK, MSNN = "#111827", "#5147D6"


def predict_nnodely(d, sim, H):
    model = Modely.load(str(d / "model"))
    model.build()
    data = DataLoader(model, rollout_data([sim]), seq_length=H, step=H).as_dict()
    q = keras.ops.convert_to_numpy(model({k: data[k] for k in ("q", "dq", "tau")})["q_next"])
    return q[:, :, 0, :]  # (windows, H, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--start", type=float, default=0.0, help="s")
    ap.add_argument("--length", type=float, default=10.0, help="s")
    ap.add_argument("--window", type=float, default=1.0, help="open-loop seconds before each restart")
    ap.add_argument("--run", default=str(ROOT / "runs" / "msnn_load" / "seed0"), help="a run folder of train.py")
    args = ap.parse_args()

    full = load_sims(sim_files(args.set))[args.episode]
    k0, n, H = round(args.start / DT), round(args.length / DT), round(args.window / DT)
    sim = {k: v[k0:k0 + n + 1] for k, v in full.items()}
    t = (k0 + np.arange(n + 1)) * DT

    q = predict_nnodely(Path(args.run), sim, H)

    fig, axes = plt.subplots(3, 2, figsize=(13, 8.2), sharex=True)
    for j, ax in enumerate(axes.T.ravel()):
        ax.plot(t, sim["q"][:, j], color=INK, linewidth=2.2, label="Measured (simulator)", zorder=2)
        for w in range(q.shape[0]):
            tw = t[w * H + 1:w * H + H + 1]
            ax.plot(tw, q[w, :len(tw), j], color=MSNN, linewidth=1.6, zorder=3, label="MSNN" if w == 0 else None)
        starts = np.arange(0, n - H + 1, H)
        ax.plot(t[starts], sim["q"][starts, j], "o", color=INK, markersize=4, zorder=4,
                markeredgecolor="white", markeredgewidth=0.8, label="Restart from measured state")
        ax.set_ylabel(f"q{j + 1} (rad)")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(f"Joint positions, {args.set} episode {args.episode}: open-loop predictions of the MSNN over "
                 f"{args.window:g} s, restarted from the measured state", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    out = ROOT / "figs"
    out.mkdir(exist_ok=True)
    name = f"trajectory_{args.set}_ep{args.episode}"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    print(out / f"{name}.png")


if __name__ == "__main__":
    main()
