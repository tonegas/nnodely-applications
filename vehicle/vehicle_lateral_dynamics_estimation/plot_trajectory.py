"""Plot the yaw angle and yaw rate predicted by one trained MSNN over one 25 s test window, against the measured data.

    python plot_trajectory.py                       # seed 0, window 5 -> Fig/trajectory.pdf
    python plot_trajectory.py --seed 3 --window 2   # windows 0-15
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from f250lm_model import DT, P
from train import HORIZON, MODELS, build_model, load_weights, test_data, test_loader

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--window", type=int, default=5)
ap.add_argument("--out", default="Fig/trajectory.pdf")
args = ap.parse_args()

model = load_weights(build_model(), f"{MODELS}/MSNN_{args.seed}")

# Rows of the chosen test window (the P - 1 rows before it fill the input histories)
first = args.window * HORIZON
df = test_data().iloc[first:first + (P - 1) + HORIZON + 1]
res = model.validate(test_loader(model, df))
pred = {k: np.asarray(res.signals[k].source).ravel() for k in ("yaw_rate", "yaw_angle")}
meas = {k: np.asarray(res.signals[k].target).ravel() for k in ("yaw_rate", "yaw_angle")}
yaw0 = df.yawAngle.values[P - 1]          # measured yaw angle at the start of the window
t = np.arange(1, HORIZON + 1) * DT

fig, ax = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True)
ax[0].plot(t, meas["yaw_angle"] - yaw0, "k", lw=0.8, label="Measured")
ax[0].plot(t, pred["yaw_angle"] - yaw0, lw=1.2, label="MSNN")
ax[0].set_ylabel(r"$\psi-\psi_0$ (deg)")
ax[1].plot(t, meas["yaw_rate"], "k", lw=0.8)
ax[1].plot(t, pred["yaw_rate"], lw=1.2)
ax[1].set_ylabel(r"$\Omega$ (deg/s)")
ax[1].set_xlabel("Time (s)")
ax[1].set_xlim(0, HORIZON * DT)
for a in ax:
    a.grid(ls="--", alpha=0.5)
ax[0].legend()
fig.align_ylabels(ax)
fig.tight_layout()
fig.savefig(args.out, bbox_inches="tight")
print(f"seed {args.seed}, window {args.window} -> {args.out}")
