"""The error floor: the model's 10 ms implicit-Euler step (z1_model) with the
simulator's true friction law (datagen/z1_sim.py) instead of a learned one,
scored with the protocol's windows and metrics. Writes
runs/oracle/seed0/metrics.json, a row of summarize.py.

    python oracle.py            # metrics on every set
    python oracle.py --ablate   # also: the law without its load or angle term
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "datagen"))
from protocol import DT, EVAL_HORIZONS, EVAL_SETS, RUNS  # noqa: E402
from z1_dynamics import ARMATURE, kindyn  # noqa: E402
from z1_model import load_sims, sim_files  # noqa: E402
from z1_sim import EpisodeConfig, Friction, build_model  # noqa: E402

ALPHA = 50.0  # the model's smoothed sign
kd = kindyn()
law = Friction(EpisodeConfig().friction, build_model())


def dynamics(q, dq):
    B = len(q)
    H = jnp.broadcast_to(jnp.eye(4), (B, 4, 4))
    qj = jnp.asarray(q, jnp.float32)
    M = np.asarray(kd.mass_matrix(H, qj)).reshape(B, 12, 12)[:, 6:, 6:] + ARMATURE * np.eye(6)
    h = np.asarray(kd.bias_force(H, qj, jnp.zeros((B, 6)), jnp.asarray(dq, jnp.float32))).reshape(B, 12)[:, 6:]
    g = np.asarray(kd.gravity_term(H, qj)).reshape(B, 12)[:, 6:]
    return M.astype(np.float64), h.astype(np.float64), g.astype(np.float64)


def smooth_friction(q, dq, grav, alpha=ALPHA):
    """The law with sign -> tanh(alpha dq), and its slope."""
    kv, kc, ks = law.coefficients(q, grav)
    bump = np.exp(-((dq / law.vs) ** 2))
    lvl = kc + (ks - kc) * bump
    t = np.tanh(alpha * dq)
    dlvl = -2 * (ks - kc) * dq / law.vs**2 * bump
    return kv * dq + lvl * t, kv + lvl * alpha * (1 - t**2) + dlvl * t


def step(q, dq, tau, alpha=ALPHA):
    M, h, g = dynamics(q, dq)
    f, D = smooth_friction(q, dq, g, alpha)
    A = M + DT * np.einsum("bi,ij->bij", np.maximum(D, 0), np.eye(6))
    dq1 = dq + DT * np.linalg.solve(A, (tau - h - f)[..., None])[..., 0]
    return q + DT * dq1, dq1


def rms(e, axis=0):
    return np.sqrt(np.nanmean(e**2, axis=axis))


def windows(sims, H):
    """Non-overlapping windows, as DataLoader(seq_length=H, step=H)."""
    starts = [(i, k) for i, s in enumerate(sims) for k in range(0, len(s["q"]) - H, H)]
    pick = lambda key, off: np.array([sims[i][key][k + off] for i, k in starts], np.float64)  # noqa: E731
    return starts, pick


def evaluate(sets=EVAL_SETS, horizons=EVAL_HORIZONS):
    metrics = {}
    for name in sets:
        sims = load_sims(sim_files(name))
        cat = {k: np.concatenate([s[k][:-1] for s in sims]).astype(np.float64) for k in ("q", "dq", "tau", "fric", "grav")}
        nxt = np.concatenate([s["dq"][1:] for s in sims])
        m = {"one_step_dq_rmse": rms(step(cat["q"], cat["dq"], cat["tau"])[1] - nxt).tolist(), "rollout": {}}
        for H in horizons:
            starts, pick = windows(sims, H)
            q, dq = pick("q", 0), pick("dq", 0)
            per_step = []
            for h in range(H):
                q, dq = step(q, dq, pick("tau", h))
                per_step.append(rms(q - pick("q", h + 1)))
            per_step = np.array(per_step)
            m["rollout"][str(H)] = {"windows": len(starts), "q_rmse_final": per_step[-1].tolist(),
                                    "q_rmse_mean": rms(per_step).tolist(), "diverged": int((~np.isfinite(q)).sum())}
        moving = np.abs(cat["dq"]) > 0.1
        f = smooth_friction(cat["q"], cat["dq"], cat["grav"])[0]
        m["friction_rmse_moving"] = rms(np.where(moving, f - cat["fric"], np.nan)).tolist()
        metrics[name] = m
        print(f"{name}: one-step {np.mean(m['one_step_dq_rmse']):.4f}, "
              f"q @ 1 s {np.mean(m['rollout'].get('100', {}).get('q_rmse_final', [np.nan])):.4f}", flush=True)
    return metrics


def ablation():
    """One-step error of dq+ on the test set without parts of the law."""
    sims = load_sims(sim_files("test"))
    cat = {k: np.concatenate([s[k][:-1] for s in sims]).astype(np.float64) for k in ("q", "dq", "tau")}
    nxt = np.concatenate([s["dq"][1:] for s in sims])
    print("one-step error of dq+ (rad/s) on test, per joint")
    print("  full law                ", rms(step(cat["q"], cat["dq"], cat["tau"])[1] - nxt).round(4))
    gamma = law.gamma
    law.gamma = 0 * gamma
    print("  without the load term   ", rms(step(cat["q"], cat["dq"], cat["tau"])[1] - nxt).round(4))
    law.gamma = gamma
    beta = (law.p.beta_v, law.p.beta_c)
    law.p.beta_v = law.p.beta_c = [0.0] * 6
    print("  without own-angle term  ", rms(step(cat["q"], cat["dq"], cat["tau"])[1] - nxt).round(4))
    law.p.beta_v, law.p.beta_c = beta
    for alpha in (20, 200):
        print(f"  sign as tanh({alpha} dq)    ", rms(step(cat["q"], cat["dq"], cat["tau"], alpha)[1] - nxt).round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablate", action="store_true")
    args = ap.parse_args()
    out = RUNS / "oracle" / "seed0"
    out.mkdir(parents=True, exist_ok=True)
    metrics = evaluate()
    metrics.update(train_seconds=0.0, eval_seconds=0.0, parameters=0)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    if args.ablate:
        ablation()
