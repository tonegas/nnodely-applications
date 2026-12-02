"""Prepare the dataset of the experiments from the raw measurements.

The raw file, pendulum_data_swingup.csv, is "Quanser IP-02 Inverted Cartpole Measurement Data for Analysis and
Offline RL" (L. Bantel, P. Domanski, DaRUS, 2024, doi:10.18419/DARUS-4085, CC BY 4.0). Download it into this
folder, then run from here:

    python prepare_dataset.py

Each row of the raw file holds the state (x, x_dot, phi, phi_dot), the action (0 to 8, 4 being no force) and the
state one sample later (x_new, x_dot_new, phi_new, phi_dot_new), sampled at DT = 0.02 s. phi is 0 with the pendulum
upright and is wrapped to (-pi, pi].

Processing:
1. Runs. A row whose state differs from the next state of the previous row starts a new run.
2. Encoder glitches. Each run is cut before the first transition whose angular acceleration exceeds MAX_ANGULAR_ACC.
3. Angle. phi is unwrapped along each run; phi_dot_new is recomputed as (phi_new - phi) / DT and phi_dot as the
   phi_dot_new of the previous row.
4. First row. The first row of each run is dropped: its velocities are differences across the reset of the system.
5. Pendulum. The file holds runs of a medium and of a long pendulum. Each run is fitted by least squares with
   phi_dd = a sin(phi) + b cos(phi) x_dd + d phi_dot + c, and only the medium pendulum (b < B_SPLIT) is kept.
   Runs shorter than MIN_ROWS are dropped.
6. Split. All the runs are shuffled (SEED) and split by number: the medium runs of the last TEST_FRACTION go to
   medium/test/, the others to medium/data/, the pool from which the notebooks draw the training and validation
   runs. Each run is a CSV with the columns of the raw file.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SOURCE = HERE / "pendulum_data_swingup.csv"
OUT_DIR = HERE / "medium"
STATE = ["x", "x_dot", "phi", "phi_dot"]
DT = 0.02  # [s]
MAX_ANGULAR_ACC = 500.0  # [rad/s^2]
TEST_FRACTION = 0.15
SEED = 0
B_SPLIT = -3.8  # [1/m]
MIN_ROWS = 20


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def clean(run):
    """Steps 2 to 4 on one run: the cleaned run and the number of rows the glitch cut removed."""
    omega = wrap(run.phi_new - run.phi).to_numpy() / DT
    glitch = np.abs(np.diff(omega)) / DT > MAX_ANGULAR_ACC
    cut = len(run) - (np.argmax(glitch) + 1) if glitch.any() else 0
    run = run.iloc[: len(run) - cut].copy()

    angle = np.unwrap(np.r_[run.phi, run.phi_new.iloc[-1]])
    run["phi"], run["phi_new"] = angle[:-1], angle[1:]
    run["phi_dot_new"] = np.diff(angle) / DT
    run["phi_dot"] = np.r_[np.nan, run.phi_dot_new.iloc[:-1]]
    return run.iloc[1:], cut


def pendulum(run):
    """Step 5 on one cleaned run: "medium", "long", or None if it is too short to fit."""
    if len(run) < MIN_ROWS:
        return None
    x = np.r_[run.x, run.x_new.iloc[-1]]
    phi = np.r_[run.phi, run.phi_new.iloc[-1]]
    x_dd = (x[2:] - 2 * x[1:-1] + x[:-2]) / DT**2
    phi_dd = (phi[2:] - 2 * phi[1:-1] + phi[:-2]) / DT**2
    phi_dot = (phi[2:] - phi[:-2]) / (2 * DT)
    p = phi[1:-1]
    regressors = np.column_stack([np.sin(p), np.cos(p) * x_dd, phi_dot, np.ones_like(p)])
    (a, b, d, c), *_ = np.linalg.lstsq(regressors, phi_dd, rcond=None)
    return "medium" if b < B_SPLIT else "long"


def main():
    # Runs are chained on the text of the values, exactly as the raw file writes them.
    text = pd.read_csv(SOURCE, dtype=str)
    current = text[STATE].to_numpy()
    following = text[[f"{name}_new" for name in STATE]].to_numpy()
    new_run = np.r_[True, (following[:-1] != current[1:]).any(axis=1)]
    data = text.astype(float)

    runs, cut_rows, cut_runs, fixed = {}, 0, 0, 0
    for index, run in data.groupby(np.cumsum(new_run) - 1):
        cleaned, cut = clean(run)
        cut_rows += cut
        cut_runs += cut > 0
        source = run.phi_dot_new.iloc[1 : len(cleaned) + 1].to_numpy()
        fixed += np.sum(np.abs(cleaned.phi_dot_new.to_numpy() - source) > 1e-3)
        if len(cleaned):
            runs[index] = cleaned
    print(f"{new_run.sum()} runs, {len(data)} rows in {SOURCE.name}")
    print(f"glitches: {cut_runs} runs cut, {cut_rows} rows removed")
    print(f"first rows dropped: {new_run.sum()}, runs left empty: {new_run.sum() - len(runs)}")
    print(f"phi_dot_new recomputed differently from the raw file in {fixed} rows")

    kind = {index: pendulum(run) for index, run in runs.items()}
    short = [index for index, k in kind.items() if k is None]
    print(f"runs shorter than {MIN_ROWS} rows, dropped: {len(short)}, {sum(len(runs[i]) for i in short)} rows")
    print(f"long pendulum runs, dropped: {sum(k == 'long' for k in kind.values())}")

    order = np.random.default_rng(SEED).permutation(sorted(runs))
    n_data = round((1 - TEST_FRACTION) * len(order))
    for split, names in [("data", order[:n_data]), ("test", order[n_data:])]:
        folder = OUT_DIR / split
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("run_*.csv"):
            old.unlink()
        chosen = [index for index in names if kind[index] == "medium"]
        for index in chosen:
            runs[index].to_csv(folder / f"run_{index:03d}.csv", index=False, float_format="%.10f")
        print(f"medium/{split}: {len(chosen)} runs, {sum(len(runs[index]) for index in chosen)} rows")


if __name__ == "__main__":
    main()
