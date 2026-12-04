"""Train the MSNN of the Ferrari 250 LM for one seed, evaluate it on the test data and save it.

    python train.py --seed 0          -> trained_models/MSNN_0

The functions below define the training and evaluation protocol; evaluate.py and plot_trajectory.py
import them.
"""
import argparse
import glob

import numpy as np
import pandas as pd

from f250lm_model import P, build_step  # first: sets the nnodely backend
from nnodely import DataLoader, Input, Modely, set_seed

DATA = {"train": "telemetries/training", "val": "telemetries/validation", "test": "telemetries/test",
        "info": "parameters/data_info.csv"}  # info: ranges of delta, vx, ax used to place the centres
MODELS = "trained_models"
HORIZON = 500         # prediction horizon: 500 steps (25 s), in training and test
LOSS_GAINS = {"yaw_rate": 1.0, "yaw_angle": 0.1}
BATCH = 256
LOADER_STEP = 2       # a training window starts every 2 samples
PHASES = [{"epochs": 50, "lr": 0.1}, {"epochs": 10, "lr": 1.0e-3}]
TEST_START = 19       # first test window starts at this row, then every HORIZON rows (16 windows)
# Loss targets: the measured yaw angle and rate at the next step. They are Inputs of their own name that read the same
# csv columns (an alias of the DataLoader, no copy of the data), since a model cannot have two Inputs of one name.
FORMAT = {"yawAngle_next": "yawAngle", "yawRate_next": "yawRate"}


def data_info():
    return pd.read_csv(DATA["info"]).iloc[0]


def rollout(step, horizon=HORIZON):
    """Recurrent rollout of the step model over `horizon` steps, with the loss
    MSE(yaw rate) + 0.1 MSE(yaw angle) against the next measured samples."""
    roll = step.loop(seq=horizon)
    for name, col in (("yaw_rate", "yawRate_next"), ("yaw_angle", "yawAngle_next")):
        roll.minimize(name, name, Input(col, seq=-1, tw=(0, 1)), gain=LOSS_GAINS[name])
    return roll.build()


def build_model():
    """The MSNN rolled out over the 25 s horizon, ready to train or to load a checkpoint into."""
    return rollout(build_step(data_info()))


def loader(model, source, step=LOADER_STEP):
    """Training / validation windows of HORIZON steps, one every `step` samples, within each run."""
    kw = {"csv_glob": "*.csv"} if isinstance(source, str) else {"on_short": "skip"}
    return DataLoader(model, source=source, format=FORMAT, step=step, seq_length=HORIZON, **kw)


def test_data():
    """Rows of the test run from the first window on (the P - 1 rows before it fill the input histories)."""
    return pd.read_csv(f"{DATA['test']}/telemetry_test_0.csv").iloc[TEST_START - (P - 1):]


def test_loader(model, df=None):
    """The non-overlapping 25 s windows of the test run (16 windows; the same rows for every model)."""
    df = test_data() if df is None else df
    return DataLoader(model, source=df, format=FORMAT, step=HORIZON, seq_length=HORIZON)


def train(model, train_dl, val_dl):
    """Adam, two phases; each phase keeps the weights of the epoch with the lowest validation loss."""
    for ph in PHASES:
        model.train(train_dl, val_data=val_dl, epochs=ph["epochs"], batch_size=BATCH, optimizer="adam", lr=ph["lr"],
                    early_stopping={"monitor": "val_loss", "patience": ph["epochs"], "restore_best_weights": True})


def evaluate(model, dl):
    """RMSE of yaw rate and yaw angle pooled over the test windows; Total = RMSE_rate + 0.1 RMSE_angle."""
    res = model.validate(dl)
    m = {f"rmse_{k}": res.signals[k].rmse() for k in ("yaw_rate", "yaw_angle")}
    m["total"] = m["rmse_yaw_rate"] + 0.1 * m["rmse_yaw_angle"]
    return m


def n_params(model):
    return int(sum(np.size(p.value) for p in model.parameters))


def load_weights(model, path):
    """Copy the parameters of a checkpoint saved by this script into `model` (built by build_model())."""
    params = {p.name: p for p in model.parameters}
    saved = {p.name: p.value for p in Modely.load(path).parameters}
    assert set(saved) == set(params), set(saved) ^ set(params)
    for name, value in saved.items():
        params[name].param.assign(np.asarray(value, dtype=np.float32))
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    model = build_model()
    train_runs = [pd.read_csv(f) for f in sorted(glob.glob(f"{DATA['train']}/*.csv"))]
    train(model, loader(model, train_runs), loader(model, DATA["val"]))
    m = evaluate(model, test_loader(model))
    model.save(f"{MODELS}/MSNN_{args.seed}")
    print(f"seed {args.seed}: {n_params(model)} parameters, yaw rate RMSE {m['rmse_yaw_rate']:.3f} deg/s, "
          f"yaw angle RMSE {m['rmse_yaw_angle']:.3f} deg, Total {m['total']:.3f} -> {MODELS}/MSNN_{args.seed}")


if __name__ == "__main__":
    main()
