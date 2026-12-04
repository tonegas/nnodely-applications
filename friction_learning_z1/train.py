"""Train and evaluate the MSNN of the Z1 for one seed.

    python train.py                                   # the tuned MSNN, seed 0
    python train.py --seed 1 --set horizon=20         # a RunConfig field changed
    python train.py --set scheduling=joint --set n_centers=3

A run writes runs/<tag>/seed<k>/: config.json, history.json, metrics.json,
coefficients.npz (the friction coefficients) and model/ (nnodely save of the
rollout model).

Scheduling of the friction coefficients (--set scheduling=...)
    load       the joint's own angle x its load |tau_g(q)| (default, the paper's MSNN)
    joint      the joint's own angle only
    cartesian  the product of all six angles (use n_centers=2)
    global     one cell per joint: the physics-based law with constant coefficients

Training
    1. one step: the implicit-step acceleration against (dq_k+1 - dq_k)/dt
    2. rollouts of `horizon` steps: q and dq against the data
    Losses are normalized per joint (ddq by its std; dq by its std; q by
    std(dq) * dt * horizon). Adam with a cosine decay of the learning rate,
    early stopping on the validation set, best weights restored.
    The defaults are the settings selected by the hyperparameter search of
    the paper (runs/hpo/msnn_load/best.json).

Evaluation (metrics.json), on every set of EVAL_SETS
    one_step   RMSE of dq+ per joint (rad/s)
    rollout    RMSE of q per joint (rad) after H steps, and over the H steps,
               for H in EVAL_HORIZONS, from non-overlapping windows
    friction   RMSE of the friction torque against the simulator's, where
               |dq| > 0.1 rad/s (Nm)
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import nnodely  # noqa: E402  (before keras)
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import keras  # noqa: E402
import numpy as np  # noqa: E402
from nnodely import Constant, DataLoader, Input, set_seed  # noqa: E402

from z1_model import (  # noqa: E402
    N_JOINTS,
    TERMS,
    Z1,
    FrictionConfig,
    centers_from_data,
    load_centers_from_data,
    load_sims,
    one_step_data,
    rollout_data,
    sim_files,
)

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DT = 0.01
EVAL_SETS = ["test", "ood_fast", "ood_p2p", "ood_chirp", "ood_payload", "ood_friction", "stress_delay"]
EVAL_HORIZONS = [10, 50, 100, 200, 500]  # steps: 0.1 to 5 s

@dataclass
class RunConfig:
    seed: int = 0
    terms: str = "stribeck"  # none, viscous, coulomb, stribeck
    scheduling: str = "load"  # global, joint, load, cartesian
    n_centers: int = 4  # angle centers per joint
    n_load: int = 3  # load centers per joint (joints with a significant load)
    alpha: float = 20.0  # slope of the smoothed sign tanh(alpha dq)
    placement: str = "range"  # angle centers: range, quantile or limits (z1_model.centers_from_data)
    method: str = "implicit"  # integration: implicit (friction implicit), or explicit euler / rk4
    fraction: float = 1.0  # of the training episodes, drawn with the seed
    train_set: str = "train"
    val_set: str = "val"
    # stage 1: one step
    epochs1: int = 200
    lr1: float = 1.58e-3
    batch1: int = 1024
    patience1: int = 20
    # stage 2: rollouts
    horizon: int = 50
    window_step: int = 10
    epochs2: int = 100
    lr2: float = 4.46e-4
    batch2: int = 256
    patience2: int = 15
    eval_sets: list = field(default_factory=lambda: list(EVAL_SETS))
    eval_horizons: list = field(default_factory=lambda: list(EVAL_HORIZONS))
    tag: str = ""  # run folder name; default msnn_<scheduling>


# ----------------------------------------------------------------- build
def build(cfg: RunConfig, train) -> Z1:
    friction = FrictionConfig(
        terms=cfg.terms,
        scheduling=cfg.scheduling,
        centers=centers_from_data(train, cfg.n_centers, cfg.placement),
        load_centers=load_centers_from_data(train, cfg.n_load) if cfg.scheduling == "load" else [None] * N_JOINTS,
        alpha=cfg.alpha,
    )
    return Z1(friction, dt=DT, method=cfg.method)


def adam(lr, epochs, samples, batch):
    """Adam with a cosine decay of the learning rate to 1% over the epochs."""
    steps = epochs * int(np.ceil(samples / batch))
    return keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr, steps, alpha=0.01))


def _scale(name, values):
    return Constant(name, value=np.asarray(values, np.float32).tolist(), dim=N_JOINTS)


# --------------------------------------------------------------- training
def train(z: Z1, cfg: RunConfig, train_sims, val_sims):
    history = {}
    sd_acc = np.concatenate([s["ddq"] for s in train_sims]).std(0)
    sd_vel = np.concatenate([s["dq"] for s in train_sims]).std(0)
    es = lambda p: {"monitor": "val_loss", "patience": p, "restore_best_weights": True}  # noqa: E731

    # 1. one step
    acc = z.accel_model("stage1", implicit=z.method == "implicit")
    w = _scale("w_ddq", 1.0 / sd_acc)
    acc.minimize("ddq", acc.outputs["ddq"] * w, Input("ddq", dim=N_JOINTS, tw=1) * w)
    acc.build()
    t0 = time.perf_counter()
    tr = DataLoader(acc, one_step_data(train_sims))
    r = acc.train(tr, DataLoader(acc, one_step_data(val_sims)), epochs=cfg.epochs1, batch_size=cfg.batch1,
                  optimizer=adam(cfg.lr1, cfg.epochs1, len(tr), cfg.batch1), early_stopping=es(cfg.patience1),
                  verbose=False)
    history["stage1"] = {"seconds": time.perf_counter() - t0, "epochs": r.epochs,
                         **{k: np.asarray(v).tolist() for k, v in r.losses.items()}}

    # 2. rollouts
    if cfg.epochs2 > 0:
        sim = z.rollout_model("stage2").loop()
        wv = _scale("w_dq", 1.0 / sd_vel)
        wq = _scale("w_q", 1.0 / (sd_vel * DT * cfg.horizon))
        sim.minimize("dq", sim.outputs["dq_next"] * wv, Input("dq_meas", dim=N_JOINTS, seq=-1, tw=1) * wv)
        sim.minimize("q", sim.outputs["q_next"] * wq, Input("q_meas", dim=N_JOINTS, seq=-1, tw=1) * wq)
        sim.build()
        tr = DataLoader(sim, rollout_data(train_sims), seq_length=cfg.horizon, step=cfg.window_step)
        va = DataLoader(sim, rollout_data(val_sims), seq_length=cfg.horizon, step=cfg.horizon)
        t0 = time.perf_counter()
        r = sim.train(tr, va, epochs=cfg.epochs2, batch_size=cfg.batch2,
                      optimizer=adam(cfg.lr2, cfg.epochs2, len(tr), cfg.batch2),
                      early_stopping=es(cfg.patience2), verbose=False)
        history["stage2"] = {"seconds": time.perf_counter() - t0, "epochs": r.epochs, "windows": len(tr),
                             **{k: np.asarray(v).tolist() for k, v in r.losses.items()}}
    return history


# -------------------------------------------------------------- evaluation
def evaluate(z: Z1, sets, horizons):
    acc = z.accel_model("eval_one_step", implicit=z.method == "implicit")
    acc.minimize("ddq", acc.outputs["ddq"], Input("ddq", dim=N_JOINTS, tw=1))
    acc.build()
    sim = z.rollout_model("eval_rollout").loop()
    sim.minimize("q", "q_next", Input("q_meas", dim=N_JOINTS, seq=-1, tw=1))
    sim.minimize("dq", "dq_next", Input("dq_meas", dim=N_JOINTS, seq=-1, tw=1))
    sim.build()
    fm = z.friction.model("eval_friction").build() if TERMS[z.friction.config.terms] else None

    metrics = {}
    for name in sets:
        sims = load_sims(sim_files(name))
        m = {}
        v = acc.validate(DataLoader(acc, one_step_data(sims)))
        m["one_step_dq_rmse"] = (DT * v.signals["ddq"].rmse(dim=True)).tolist()
        m["rollout"] = {}
        for H in horizons:
            data = DataLoader(sim, rollout_data(sims), seq_length=H, step=H, on_short="skip")
            sig = sim.validate(data).signals["q"]
            per_step = np.asarray(sig.rmse(seq=True, dim=True)).reshape(H, N_JOINTS)
            m["rollout"][str(H)] = {
                "windows": len(data),
                "q_rmse_final": per_step[-1].tolist(),
                "q_rmse_mean": np.sqrt((per_step**2).mean(0)).tolist(),
                "diverged": int(sig.non_finite),
            }
        if fm is not None:
            cat = {k: np.concatenate([s[k] for s in sims]) for k in ("q", "dq", "fric")}
            f = keras.ops.convert_to_numpy(fm({"q": cat["q"][:, None], "dq": cat["dq"][:, None]})["f"])[:, 0]
            moving = np.abs(cat["dq"]) > 0.1
            err = np.where(moving, f - cat["fric"], np.nan)
            m["friction_rmse_moving"] = np.sqrt(np.nanmean(err**2, axis=0)).tolist()
        metrics[name] = m
    return metrics


# ------------------------------------------------------------------- run
def run(cfg: RunConfig, out: Path | None = None) -> dict:
    out = out or RUNS / (cfg.tag or f"msnn_{cfg.scheduling}") / f"seed{cfg.seed}"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    files = sim_files(cfg.train_set)
    if cfg.fraction < 1.0:
        rng = np.random.default_rng(cfg.seed)
        keep = max(1, round(cfg.fraction * len(files)))
        files = [files[i] for i in sorted(rng.choice(len(files), keep, replace=False))]
    train_sims, val_sims = load_sims(files), load_sims(sim_files(cfg.val_set))
    (out / "config.json").write_text(json.dumps({**asdict(cfg), "train_files": [f.name for f in files]}, indent=1))

    t0 = time.perf_counter()
    z = build(cfg, train_sims)
    history = train(z, cfg, train_sims, val_sims) if TERMS[cfg.terms] else {}
    train_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    metrics = evaluate(z, cfg.eval_sets, cfg.eval_horizons)
    metrics["train_seconds"] = train_seconds
    metrics["eval_seconds"] = time.perf_counter() - t0
    metrics["parameters"] = int(sum(np.asarray(p.value).size for p in z.friction.model("count").parameters)) \
        if TERMS[cfg.terms] else 0

    (out / "history.json").write_text(json.dumps(history, indent=1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    if TERMS[cfg.terms]:
        np.savez(out / "coefficients.npz", **{t: np.array(v, dtype=object) for t, v in z.friction.values().items()},
                 centers=np.array(z.friction.config.centers, dtype=object),
                 load_centers=np.array(z.friction.config.load_centers, dtype=object))
    z.rollout_model("z1").loop().save(str(out / "model"))
    return metrics


def _parse_set(items):
    overrides = {}
    for item in items:
        key, value = item.split("=", 1)
        default = getattr(RunConfig(), key)
        overrides[key] = json.loads(value) if not isinstance(default, str) else value
    return overrides


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], help="RunConfig override, key=value (JSON values)")
    args = ap.parse_args()
    cfg = RunConfig(seed=args.seed, **_parse_set(args.set))
    m = run(cfg)
    t = m["test"]
    print(f"MSNN ({cfg.scheduling}) seed {cfg.seed}: train {m['train_seconds']:.0f} s, eval {m['eval_seconds']:.0f} s")
    print("  test one-step dq RMSE  ", np.round(t["one_step_dq_rmse"], 4))
    for H, r in t["rollout"].items():
        print(f"  test rollout {int(H) * DT:4.1f} s q RMSE (final)", np.round(r["q_rmse_final"], 4))
    if "friction_rmse_moving" in t:
        print("  test friction RMSE (Nm)", np.round(t["friction_rmse_moving"], 3))
