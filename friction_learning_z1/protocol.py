"""One protocol for every Z1 model: the same splits, seeds, training budget
and metrics.

    python protocol.py --model msnn_joint --seed 0
    python protocol.py --model msnn_load --seed 1 --set horizon=50 --set fraction=0.5

A run writes runs/<tag>/seed<k>/: config.json, history.json, metrics.json,
coefficients.npz (the friction coefficients) and model/ (nnodely save of the
rollout model).

Models (MODELS)
    rigid           no friction: the rigid-body model alone
    pbm_ls          Coulomb + viscous + Stribeck, one cell per joint, least squares
    pbm_g           the same structure, gradient-trained like the MSNNs
    msnn_joint      Stribeck, cells over the joint's own angle
    msnn_load       Stribeck, cells over the own angle x the joint load |tau_g(q)|
    msnn_cartesian  Stribeck, cells over the product of all six angles
    greybox_mlp     ADAM + a small network per joint, f_j = MLP_j(q, dq_j)
    delan           Deep Lagrangian Network (M(q), V(q) learned) + the same
                    friction networks: no robot description used
    lstm            black box (lstm.py): an LSTM from the state and the torques,
                    trained on the same rollout windows (stage 2 settings)
    node            black box: neural ODE, ddq = MLP(q, dq, tau), integrated by
                    the same step (method implicit: semi-implicit Euler, or rk4)

Training (gradient models)
    1. one step: the implicit-step acceleration against (dq_k+1 - dq_k)/dt
    2. rollouts of `horizon` steps: q and dq against the data
    Losses are normalized per joint (ddq by its std; dq by its std; q by
    std(dq) * dt * horizon). Adam with a cosine decay of the learning rate,
    early stopping on the validation set, best weights restored.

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
from dataclasses import asdict, dataclass, field, replace  # noqa: E402
from pathlib import Path  # noqa: E402

import keras  # noqa: E402
import numpy as np  # noqa: E402
from nnodely import Constant, DataLoader, Input, set_seed  # noqa: E402

from z1_dynamics import ARMATURE, MODEL  # noqa: E402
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
# Sensor noise (std) of noise = 1: encoder, velocity estimate, torque estimate.
NOISE = {"q": 1e-3, "dq": 1e-2, "tau": 5e-2}

MODELS = {
    "rigid": dict(kind="fixed", terms="none", scheduling="global"),
    "pbm_ls": dict(kind="ls", terms="stribeck", scheduling="global"),
    "pbm_g": dict(kind="gradient", terms="stribeck", scheduling="global"),
    "msnn_joint": dict(kind="gradient", terms="stribeck", scheduling="joint", n_centers=3),
    "msnn_load": dict(kind="gradient", terms="stribeck", scheduling="load", n_centers=3, n_load=2),
    "msnn_cartesian": dict(kind="gradient", terms="stribeck", scheduling="cartesian", n_centers=2),
    "greybox_mlp": dict(kind="gradient", terms="mlp", scheduling="global", lr1=3e-3, lr2=3e-4),
    "delan": dict(kind="gradient", terms="mlp", scheduling="global", rigid="delan", lr1=3e-3, lr2=3e-4),
    "lstm": dict(kind="lstm", terms="none", epochs2=1500, lr2=3e-3, patience2=50),
    "node": dict(kind="gradient", terms="none", scheduling="global", rigid="node", lr1=3e-3, lr2=3e-4, epochs1=600),
}


@dataclass
class RunConfig:
    model: str = "msnn_joint"
    seed: int = 0
    kind: str = "gradient"
    terms: str = "stribeck"
    scheduling: str = "joint"
    n_centers: int = 3
    n_load: int = 2
    alpha: float = 50.0
    hidden: int = 32  # greybox_mlp: width of the hidden layers
    units: int = 64  # lstm: LSTM units
    rigid: str = "adam"  # rigid-body dynamics: "adam" (robot description) or "delan" (learned)
    delan_hidden: int = 64
    node_hidden: int = 128  # neural ODE: width and number of the hidden layers
    node_depth: int = 2
    residual: int = 0  # width of a residual network per joint on the structured friction (0: none)
    placement: str = "range"  # angle centers: range, quantile or limits (z1_model.centers_from_data)
    method: str = "implicit"  # integration: implicit (friction implicit), or explicit euler / rk4
    init_scale: float = 1.0  # initial friction coefficients x this (sensitivity to the initialization)
    dyn_model: str = ""  # the rigid-body description the model uses, relative to this folder ("": the simulator's)
    noise: float = 0.0  # sensor noise on the training and validation data, in units of NOISE
    fraction: float = 1.0  # of the training episodes, drawn with the seed
    train_set: str = "train"
    val_set: str = "val"
    # stage 1: one step
    epochs1: int = 200
    lr1: float = 3e-2
    batch1: int = 1024
    patience1: int = 20
    # stage 2: rollouts
    horizon: int = 20
    window_step: int = 10
    epochs2: int = 100
    lr2: float = 1e-3
    batch2: int = 256
    patience2: int = 15
    eval_sets: list = field(default_factory=lambda: list(EVAL_SETS))
    eval_horizons: list = field(default_factory=lambda: list(EVAL_HORIZONS))
    tag: str = ""  # run folder name; default the model name

    @classmethod
    def for_model(cls, model, **overrides):
        return replace(cls(model=model, **MODELS[model]), **overrides)


# ----------------------------------------------------------------- build
def add_noise(sims, level, seed):
    """Gaussian noise on q, dq and tau (NOISE x level); ddq recomputed from the
    noisy dq, as a robot would differentiate it."""
    rng = np.random.default_rng(10_000 + seed)
    out = []
    for s in sims:
        n = {k: v.copy() for k, v in s.items()}
        for key, std in NOISE.items():
            n[key] = (n[key] + rng.normal(0, std * level, n[key].shape)).astype(np.float32)
        n["ddq"] = np.concatenate([np.diff(n["dq"], axis=0) / DT, np.zeros((1, N_JOINTS), np.float32)])
        out.append(n)
    return out


def build(cfg: RunConfig, train) -> Z1:
    model = str(ROOT / cfg.dyn_model) if cfg.dyn_model else MODEL
    centers = centers_from_data(train, cfg.n_centers, cfg.placement, model)
    friction = FrictionConfig(
        terms=cfg.terms,
        scheduling=cfg.scheduling,
        centers=centers,
        load_centers=load_centers_from_data(train, cfg.n_load) if cfg.scheduling == "load" else [None] * N_JOINTS,
        alpha=cfg.alpha,
        hidden=cfg.hidden,
        residual=cfg.residual,
    )
    node_stats = None
    if cfg.rigid == "node":
        x = np.concatenate([np.concatenate([s[k] for s in train]) for k in ("q", "dq", "tau")], axis=1)
        y = np.concatenate([s["ddq"] for s in train])
        node_stats = {"x_mean": x.mean(0).tolist(), "x_std": (x.std(0) + 1e-6).tolist(),
                      "y_mean": y.mean(0).tolist(), "y_std": (y.std(0) + 1e-6).tolist()}
    z = Z1(friction, dt=DT, method=cfg.method, model=model, rigid=cfg.rigid, delan_hidden=cfg.delan_hidden,
           node_hidden=cfg.node_hidden, node_depth=cfg.node_depth, node_stats=node_stats)
    if cfg.init_scale != 1.0 and cfg.terms not in ("none", "mlp"):
        from z1_model import INIT, Friction

        z.friction = Friction(friction, init={k: v * cfg.init_scale for k, v in INIT.items()}, model=z.friction_model)
    return z


def adam(lr, epochs, samples, batch):
    """Adam with a cosine decay of the learning rate to 1% over the epochs."""
    steps = epochs * int(np.ceil(samples / batch))
    return keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr, steps, alpha=0.01))


def _scale(name, values):
    return Constant(name, value=np.asarray(values, np.float32).tolist(), dim=N_JOINTS)


# ---------------------------------------------------------- least squares
def fit_least_squares(z: Z1, train, vs_grid=(0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5), min_speed=0.01,
                      model=MODEL):
    """Viscous + Coulomb + Stribeck per joint, one cell, by least squares on
    the residual torque f = tau - (M + I_a) ddq - h, with the same smoothed
    sign as the model. Linear in (Kv, Kc, Ks - Kc) for a given Stribeck
    velocity, which is chosen on a grid; non-negative least squares.
    Samples slower than min_speed (rad/s) are left out, as usual in friction
    identification: there the joint sticks and the friction is whatever
    holds it, not the sliding law."""
    import jax.numpy as jnp
    from scipy.optimize import nnls

    from z1_dynamics import kindyn

    kd = kindyn(model)
    cat = {k: np.concatenate([s[k] for s in train]) for k in ("q", "dq", "ddq", "tau")}
    f = []
    for i in range(0, len(cat["q"]), 4096):
        q, dq = (jnp.asarray(cat[k][i:i + 4096]) for k in ("q", "dq"))
        b = q.shape[0]
        H = jnp.broadcast_to(jnp.eye(4), (b, 4, 4))
        M = np.asarray(kd.mass_matrix(H, q)).reshape(b, 12, 12)[:, 6:, 6:] + ARMATURE * np.eye(6)
        h = np.asarray(kd.bias_force(H, q, jnp.zeros((b, 6)), dq)).reshape(b, 12)[:, 6:]
        f.append(cat["tau"][i:i + 4096] - np.einsum("bij,bj->bi", M, cat["ddq"][i:i + 4096]) - h)
    f = np.concatenate(f)
    alpha = z.friction.config.alpha
    report = {}
    for j in range(N_JOINTS):
        keep = np.abs(cat["dq"][:, j]) > min_speed
        v = cat["dq"][keep, j].astype(np.float64)
        best = None
        for vs in vs_grid:
            sign = np.tanh(alpha * v)
            A = np.stack([v, sign, sign * np.exp(-((v / vs) ** 2))], 1)
            x, res = nnls(A, f[keep, j])
            if best is None or res < best[1]:
                best = (x, res, vs)
        (kv, kc, dks), res, vs = best
        coeff = {"Kv": max(kv, 1e-4), "Kc": max(kc, 1e-4), "Ks": max(kc + dks, 1e-4), "w": 1.0 / vs}
        for term in TERMS[z.friction.config.terms]:
            z.friction.assign(j, term, coeff[term])
        report[f"joint{j + 1}"] = {**{k: float(v) for k, v in coeff.items()}, "vs": vs,
                                   "rmse_Nm": float(np.sqrt(res**2 / len(v)))}
    return report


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
    fm = z.friction.model("eval_friction").build() if z.friction.config.terms != "none" else None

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
    out = out or RUNS / (cfg.tag or cfg.model) / f"seed{cfg.seed}"
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    files = sim_files(cfg.train_set)
    if cfg.fraction < 1.0:
        rng = np.random.default_rng(cfg.seed)
        keep = max(1, round(cfg.fraction * len(files)))
        files = [files[i] for i in sorted(rng.choice(len(files), keep, replace=False))]
    train_sims, val_sims = load_sims(files), load_sims(sim_files(cfg.val_set))
    if cfg.noise > 0:
        train_sims = add_noise(train_sims, cfg.noise, cfg.seed)
        val_sims = add_noise(val_sims, cfg.noise, cfg.seed + 1)
    (out / "config.json").write_text(json.dumps({**asdict(cfg), "train_files": [f.name for f in files]}, indent=1))

    if cfg.kind == "lstm":
        return _run_lstm(cfg, out, train_sims, val_sims)
    t0 = time.perf_counter()
    z = build(cfg, train_sims)
    history = {}
    if cfg.kind == "ls":
        z.accel_model("init", implicit=True).build()  # creates the Parameters' variables
        history["least_squares"] = fit_least_squares(
            z, train_sims, model=str(ROOT / cfg.dyn_model) if cfg.dyn_model else MODEL)
    elif cfg.kind == "gradient":
        history = train(z, cfg, train_sims, val_sims)
    train_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    metrics = evaluate(z, cfg.eval_sets, cfg.eval_horizons)
    metrics["train_seconds"] = train_seconds
    metrics["eval_seconds"] = time.perf_counter() - t0
    metrics["parameters"] = int(sum(np.asarray(p.value).size for p in z.friction.model("count").parameters)) \
        if cfg.terms != "none" else 0
    if cfg.rigid == "delan":
        metrics["parameters"] += int(sum(np.prod(w.shape) for w in z.delan.trainable_weights))
    if cfg.rigid == "node":
        metrics["parameters"] += int(sum(np.prod(w.shape) for w in z.node.trainable_weights))

    (out / "history.json").write_text(json.dumps(history, indent=1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    if TERMS.get(cfg.terms):
        np.savez(out / "coefficients.npz", **{t: np.array(v, dtype=object) for t, v in z.friction.values().items()},
                 centers=np.array(z.friction.config.centers, dtype=object),
                 load_centers=np.array(z.friction.config.load_centers, dtype=object))
    try:
        sim = z.rollout_model("z1").loop()
        sim.save(str(out / "model"))
    except Exception as e:  # the metrics are the result; a failed save is reported, not fatal
        (out / "save_error.txt").write_text(f"{type(e).__name__}: {e}")
    return metrics


def _run_lstm(cfg, out, train_sims, val_sims):
    from lstm import LSTMModel

    t0 = time.perf_counter()
    lm = LSTMModel(train_sims, units=cfg.units)
    history = {"lstm": lm.fit(train_sims, val_sims, cfg.horizon, cfg.window_step, cfg.epochs2, cfg.lr2,
                              cfg.batch2, cfg.patience2)}
    metrics = {"train_seconds": time.perf_counter() - t0}
    t0 = time.perf_counter()
    for name in cfg.eval_sets:
        metrics[name] = lm.evaluate(load_sims(sim_files(name)), cfg.eval_horizons)
    metrics["eval_seconds"] = time.perf_counter() - t0
    metrics["parameters"] = lm.parameters
    (out / "history.json").write_text(json.dumps(history, indent=1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    lm.net.save(out / "lstm.keras")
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
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], help="RunConfig override, key=value (JSON values)")
    args = ap.parse_args()
    cfg = RunConfig.for_model(args.model, seed=args.seed, **_parse_set(args.set))
    m = run(cfg)
    t = m["test"]
    print(f"{cfg.model} seed {cfg.seed}: train {m['train_seconds']:.0f} s, eval {m['eval_seconds']:.0f} s")
    print("  test one-step dq RMSE  ", np.round(t["one_step_dq_rmse"], 4))
    for H, r in t["rollout"].items():
        print(f"  test rollout {int(H) * DT:4.1f} s q RMSE (final)", np.round(r["q_rmse_final"], 4))
    if "friction_rmse_moving" in t:
        print("  test friction RMSE (Nm)", np.round(t["friction_rmse_moving"], 3))
