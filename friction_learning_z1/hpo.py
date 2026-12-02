"""Hyperparameter search with Optuna, the same budget for every model.

    python hpo.py                       # every model in SPACES
    python hpo.py msnn_load lstm --trials 24 --workers 16 --cores 8

Objective: the q RMSE over 1 s rollouts (100 steps, mean over the steps and
the joints) on the validation set; the test sets are not used. Seed 0, the
full training set. Each trial is a protocol.run in its own process, pinned to
its own cores; the studies are in runs/hpo/<model>/study.log (Optuna journal),
the best settings in runs/hpo/<model>/best.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HPO = ROOT / "runs" / "hpo"
PY = sys.executable


def space(trial, model):
    """The settings a trial tries, as RunConfig overrides."""
    if model == "lstm":
        return {"lr2": trial.suggest_float("lr2", 3e-4, 1e-2, log=True),
                "units": trial.suggest_categorical("units", [32, 64, 128]),
                "horizon": trial.suggest_categorical("horizon", [20, 50, 100]),
                "epochs2": 600}
    o = {"lr1": trial.suggest_float("lr1", 1e-3, 1e-1, log=True),
         "lr2": trial.suggest_float("lr2", 1e-4, 3e-3, log=True),
         "horizon": trial.suggest_categorical("horizon", [10, 20, 50])}
    if model == "delan":
        o["lr1"] = trial.suggest_float("lr1_mlp", 3e-4, 1e-2, log=True)
        o["hidden"] = trial.suggest_categorical("hidden", [16, 32, 64])
        o["delan_hidden"] = trial.suggest_categorical("delan_hidden", [32, 64, 128])
        o["epochs1"] = 600
        return o
    if model == "node":
        o["lr1"] = trial.suggest_float("lr1_mlp", 3e-4, 1e-2, log=True)
        o["node_hidden"] = trial.suggest_categorical("node_hidden", [64, 128, 256])
        o["node_depth"] = trial.suggest_categorical("node_depth", [2, 3])
        o["method"] = trial.suggest_categorical("method", ["implicit", "rk4"])
        o["epochs1"] = 600
        return o
    if model == "greybox_mlp":
        o["lr1"] = trial.suggest_float("lr1_mlp", 3e-4, 1e-2, log=True)
        o["hidden"] = trial.suggest_categorical("hidden", [16, 32, 64])
        o["epochs1"] = 600
        return o
    o["alpha"] = trial.suggest_categorical("alpha", [20.0, 50.0, 100.0])
    if model in ("msnn_joint", "msnn_load"):
        o["n_centers"] = trial.suggest_int("n_centers", 2, 6)
    if model == "msnn_load":
        o["n_load"] = trial.suggest_int("n_load", 2, 4)
    # msnn_cartesian keeps 2 centers per joint (2^6 = 64 cells): 3 gives 729
    # cells per joint and over 40 min per trial (see cost.py, scaling)
    return o


SPACES = ["pbm_g", "msnn_joint", "msnn_load", "msnn_cartesian", "greybox_mlp", "delan", "lstm", "node"]


def study(model):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    (HPO / model).mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(HPO / model / "study.log")))
    # No fixed sampler seed: every trial runs in a process of its own, and a
    # shared seed made parallel workers propose the same settings. The liar
    # keeps parallel TPE trials apart; the settings tried are in the study.
    return optuna.create_study(study_name=model, storage=storage, direction="minimize", load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(n_startup_trials=8, constant_liar=True))


def one_trial(model):
    """Run one trial of a model's study (in this process)."""
    import numpy as np

    from protocol import RunConfig, run

    def objective(trial):
        over = space(trial, model)
        cfg = RunConfig.for_model(model, seed=0, eval_sets=["val"], eval_horizons=[100], **over)
        out = HPO / model / f"trial{trial.number:03d}"
        m = run(cfg, out)
        value = float(np.mean(m["val"]["rollout"]["100"]["q_rmse_mean"]))
        trial.set_user_attr("overrides", over)
        trial.set_user_attr("train_seconds", m["train_seconds"])
        return value if np.isfinite(value) else 1e3

    study(model).optimize(objective, n_trials=1)


def write_best(model):
    s = study(model)
    done = [t for t in s.trials if t.value is not None]
    if not done:
        return
    best = min(done, key=lambda t: t.value)
    (HPO / model / "best.json").write_text(json.dumps(
        {"value": best.value, "trial": best.number, "overrides": best.user_attrs["overrides"], "trials": len(done)},
        indent=1))
    print(f"{model}: best val q RMSE @ 1 s {best.value:.4f} (trial {best.number} of {len(done)}): "
          f"{best.user_attrs['overrides']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=SPACES)
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--trial", help=argparse.SUPPRESS)  # internal: run one trial of this model
    args = ap.parse_args()
    if args.trial:
        return one_trial(args.trial)
    for m in args.models:
        (HPO / m).mkdir(parents=True, exist_ok=True)
    jobs = [m for _ in range(args.trials) for m in args.models]  # interleaved: every study advances
    slots, running, t0 = list(range(args.workers)), {}, time.time()
    while jobs or running:
        while jobs and slots:
            model, slot = jobs.pop(0), slots.pop(0)
            cores = f"{slot * args.cores}-{(slot + 1) * args.cores - 1}"
            log = open(HPO / model / f"worker{slot}.log", "a")
            proc = subprocess.Popen(["taskset", "-c", cores, PY, "hpo.py", "--trial", model], cwd=ROOT,
                                    stdout=log, stderr=subprocess.STDOUT)
            running[proc] = (slot, model, log)
        for proc in list(running):
            if proc.poll() is not None:
                slot, model, log = running.pop(proc)
                log.close()
                slots.append(slot)
                if proc.returncode:
                    print(f"[{(time.time() - t0) / 60:6.1f} min] {model}: trial FAILED ({proc.returncode})", flush=True)
        time.sleep(2)
    for m in args.models:
        write_best(m)


if __name__ == "__main__":
    sys.exit(main())
