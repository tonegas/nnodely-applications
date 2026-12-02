"""Data, training and evaluation shared by the JAX baselines: DeLaN, HNN (Dissipative SymODEN) and NODE.

The baselines follow the protocol of the nnodely models (MSNN/), so that only the model differs: the same runs,
splits and windows, the sum of the MSE of the four states along the free run as loss, Adam with the gradient of each
weight clipped to norm 1 and early stopping on the validation loss, the same actuator (a force for each action, then
a FIR over the last 5 actions) and the same semi-implicit Euler step.
"""
import glob
import os
import time
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.02           # sampling time [s]
TW_U = 5            # actions in the action window
STATE = ["x", "x_dot", "phi", "phi_dot"]
METRICS = ["x", "v", "a", "w"]   # position, velocity, angle, angular velocity


# ---------------------------------------------------------------- data
def load_runs(split, pendulum="medium"):
    """The runs of dataset/<pendulum>/<split>, sorted by name as nnodely's DataLoader reads a folder."""
    runs = []
    for f in sorted(glob.glob(os.path.join(HERE, "..", "dataset", pendulum, split, "*.csv"))):
        df = pd.read_csv(f)
        df.attrs["run"] = os.path.splitext(os.path.basename(f))[0]
        runs.append(df)
    return runs


def split_runs(runs, train, val, seed):
    """The training and validation runs of a split: train% and val% of `runs`, as the nnodely notebooks split them.
    One shuffle serves every split, the training runs taken from its start and the validation runs from its end."""
    if train + val > 100:
        raise ValueError(f"The split ({train}, {val}) takes {train + val}% of the runs: take at most 100%.")
    order = np.random.default_rng(seed).permutation(len(runs))
    n_train = round(len(runs) * train / 100)
    n_val = round(len(runs) * val / 100)
    return [runs[i] for i in order[:n_train]], [runs[i] for i in order[len(runs) - n_val:]]


def windows(runs, H, step=1):
    """Every window of H steps, as nnodely's DataLoader cuts them (on_short="skip").
    state[n, h] is the state at step h of window n, target[n, h] the state one sample later,
    action[n, h] the last TW_U actions at step h, oldest first."""
    out = {k: [] for k in ["state", "action", "target", "run", "start"]}
    for df in runs:
        S = df[STATE].to_numpy(np.float32)
        T = df[[s + "_new" for s in STATE]].to_numpy(np.float32)
        a = df["action"].to_numpy(np.float32)
        ks = np.arange(TW_U - 1, len(df) - H + 1, step)
        if len(ks) == 0:
            continue
        rows = ks[:, None] + np.arange(H)
        out["state"].append(S[rows])
        out["target"].append(T[rows])
        out["action"].append(a[rows[..., None] - np.arange(TW_U - 1, -1, -1)])
        out["run"].append(np.full(len(ks), df.attrs["run"]))
        out["start"].append(ks)
    return {k: np.concatenate(v) for k, v in out.items()}


def swinging(w):
    """Drops the windows in which the pendulum is upright (cos(angle) > 0.9) for more than 20% of the steps."""
    keep = (np.cos(w["target"][:, :, 2]) > 0.9).mean(axis=1) <= 0.2
    return {k: v[keep] for k, v in w.items()}


# ---------------------------------------------------------------- model pieces shared by the baselines
class Model(NamedTuple):
    """A model is how it starts from the measured state and one step of it:
    init(params, state) -> carry, step(params, carry, actions) -> (carry, next state [x, x_dot, phi, phi_dot])."""
    init: Callable
    step: Callable


def actuator_params():
    """The acceleration of each action, linear at the start, and the FIR over the last actions, their mean."""
    return {"force": jnp.linspace(-4.0, 4.0, 9), "fir": jnp.ones(TW_U) / TW_U}


def actuator(p, actions):
    """The force on the cart: the force of each action in the window, weighed by the FIR."""
    return jnp.dot(p["fir"], p["force"][actions.astype(jnp.int32)])


def semi_implicit_euler(acceleration):
    """The Model of an acceleration function acceleration(params, q, qd, actions) -> qdd, q = [x, phi]:
    the velocities first, then the positions with the new velocities."""
    def step(params, s, actions):
        q, qd = s[jnp.array([0, 2])], s[jnp.array([1, 3])]
        qd1 = qd + DT * acceleration(params, q, qd, actions)
        q1 = q + DT * qd1
        s1 = jnp.stack([q1[0], qd1[0], q1[1], qd1[1]])
        return s1, s1
    return Model(init=lambda params, s: s, step=step)


def init_mlp(key, sizes, w_init):
    """The weights of a fully connected network of the given layer sizes, the biases at zero."""
    keys = jax.random.split(key, len(sizes) - 1)
    return [(w_init(k, (m, n)), jnp.zeros(n)) for k, m, n in zip(keys, sizes[:-1], sizes[1:])]


def mlp(layers, x, activation):
    """A fully connected network, linear output layer; layers = [(W, b), ...]."""
    for W, b in layers[:-1]:
        x = activation(x @ W + b)
    W, b = layers[-1]
    return x @ W + b


def n_weights(params):
    return sum(np.size(v) for v in jax.tree.leaves(params))


# ---------------------------------------------------------------- rollout, loss and training
def rollout(model, params, state0, action):
    """Free run from state0 [n, 4] with the actions [n, H, TW_U]: the predicted states [n, H, 4]."""
    def one(s0, u):
        _, out = jax.lax.scan(lambda c, uk: model.step(params, c, uk), model.init(params, s0), u)
        return out
    return jax.vmap(one)(state0, action)


def losses(model, params, batch):
    """The four mean squared errors, of position, velocity, angle and angular velocity."""
    pred = rollout(model, params, batch["state0"], batch["action"])
    return jnp.mean((pred - batch["target"]) ** 2, axis=(0, 1))


def clip_per_weight(max_norm):
    """Keras clipnorm: the gradient of each weight is clipped to norm max_norm."""
    def update(updates, state, params=None):
        return jax.tree.map(lambda g: g * jnp.minimum(1.0, max_norm / (jnp.linalg.norm(g) + 1e-12)), updates), state
    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def _arrays(w):
    return {"state0": w["state"][:, 0], "action": w["action"], "target": w["target"]}


def _batches(data, size, order=None):
    n = len(data["state0"])
    order = np.arange(n) if order is None else order
    for i in range(0, n, size):
        idx = order[i:i + size]
        yield {k: jnp.asarray(v[idx]) for k, v in data.items()}


def train(model, params, train_w, val_w, *, epochs, batch_size, optimizer, patience=20, seed=0, log_every=10):
    """Trains as nnodely's Modely.train does: shuffled mini-batches, the gradient clipped to norm 1 per weight,
    early stopping on the validation loss, the best weights restored.
    Returns the best parameters and the history of the losses."""
    opt = optax.chain(clip_per_weight(1.0), optimizer)
    opt_state = opt.init(params)
    tr, va = _arrays(train_w), _arrays(val_w)

    @jax.jit
    def update(params, opt_state, batch):
        loss, grads = jax.value_and_grad(lambda p: losses(model, p, batch).sum())(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    batch_losses = jax.jit(lambda p, b: losses(model, p, b) * len(b["state0"]))

    def validation(params):
        return sum(batch_losses(params, b) for b in _batches(va, 1024)) / len(va["state0"])

    rng = np.random.default_rng(seed)
    best, best_loss, wait, history, t0 = params, np.inf, 0, [], time.time()
    print(f"train windows {len(tr['state0'])}, val windows {len(va['state0'])}, weights {n_weights(params)}")
    for epoch in range(1, epochs + 1):
        total = 0.0
        for b in _batches(tr, batch_size, rng.permutation(len(tr["state0"]))):
            params, opt_state, loss = update(params, opt_state, b)
            total += float(loss) * len(b["state0"])
        val = np.asarray(validation(params))
        history.append({"epoch": epoch, "loss": total / len(tr["state0"]), "val_loss": val.sum(),
                        **{f"val_{m}": e for m, e in zip(METRICS, val)}})
        if not np.isfinite(val.sum()):
            print(f"epoch {epoch}: the loss is not finite, training stopped")
            break
        if val.sum() < best_loss:
            best, best_loss, wait = params, val.sum(), 0
        else:
            wait += 1
        if epoch % log_every == 0 or epoch == 1 or wait > patience:
            print(f"epoch {epoch:4d}  loss {history[-1]['loss']:.4g}  val_loss {val.sum():.4g}  "
                  f"best {best_loss:.4g}  ({time.time() - t0:.0f} s)")
        if wait > patience:
            break
    print(f"stopped after {epoch} epochs, best val_loss {best_loss:.4g}, training time {time.time() - t0:.0f} s")
    return best, pd.DataFrame(history)


def predict(model, params, w, chunk=1024):
    """Free run of every window of w, from its first state: the predicted states [n, H, 4]."""
    run = jax.jit(lambda p, s0, a: rollout(model, p, s0, a))
    return np.concatenate([np.asarray(run(params, jnp.asarray(w["state"][i:i + chunk, 0]),
                                          jnp.asarray(w["action"][i:i + chunk])))
                           for i in range(0, len(w["state"]), chunk)])


LOSSES = ["x_error", "xd_error", "theta_error", "thetad_error"]   # the names of the minimizers of the nnodely models


def validate(model, params, w):
    """The losses of the free run of every window of w, keyed as nnodely's Modely.validate gives them for the nnodely
    models: "loss", the sum of the four MSE, and "loss_<minimizer>", the MSE of each state."""
    mse = ((predict(model, params, w) - w["target"]) ** 2).mean(axis=(0, 1), dtype=np.float64)
    return {"loss": float(mse.sum()), **{f"loss_{name}": float(e) for name, e in zip(LOSSES, mse)}}


# ---------------------------------------------------------------- plots
def plot_physics(phi, M, dV, label):
    """The pendulum equation a model learned, at rest (qd = 0) with the cart at x = 0, against the angle phi.
    M(q) qdd + dV/dq(q) = tau gives omega_dot = -dV/dphi / M22 - M21 / M22 * v_dot, which the PNM writes
    omega_dot = a*sin(phi) - bc*cos(phi)*v_dot: both terms are plotted, and a and bc fitted by least squares."""
    phi, M, dV = np.asarray(phi), np.asarray(M), np.asarray(dV)
    gravity, coupling = -dV[:, 1] / M[:, 1, 1], M[:, 1, 0] / M[:, 1, 1]
    a = gravity @ np.sin(phi) / (np.sin(phi) @ np.sin(phi))
    bc = coupling @ np.cos(phi) / (np.cos(phi) @ np.cos(phi))
    plt.figure(figsize=(12, 4))
    for i, (y, fit, name) in enumerate([(gravity, a * np.sin(phi), f"a sin(phi), a = {a:.1f}"),
                                        (coupling, bc * np.cos(phi), f"bc cos(phi), bc = {bc:.2f}")]):
        plt.subplot(1, 2, i + 1)
        plt.plot(phi, y, label=label)
        plt.plot(phi, fit, linestyle="dashed", label=name)
        plt.title(["Gravity term -dV/dphi / M22 [1/s^2]", "Coupling with the cart M21 / M22 [1/m]"][i])
        plt.xlabel("Angle (rad), 0 upright")
        plt.grid()
        plt.legend()
    plt.tight_layout()
    plt.show()
    print(f"{label}: a = {a:.2f} 1/s^2, bc = {bc:.3f} 1/m (least squares on the data: a = 44.0, bc = 4.8)")


def plot_test(w, preds, n=0):
    """The four states of the n-th window of w against the predictions {label: [windows, H, 4]}."""
    titles = [("Cart Position", "Position (m)"), ("Cart Velocity", "Velocity (m/s)"),
              ("Pendulum Angle", "Angle (rad)"), ("Pendulum Angular Velocity", "Angular Velocity (rad/s)")]
    plt.figure(figsize=(12, 8))
    for i, (title, unit) in enumerate(titles):
        plt.subplot(2, 2, i + 1)
        for label, pred in preds.items():
            plt.plot(pred[n, :, i], label=label)
        plt.plot(w["target"][n, :, i], label="True", linestyle="dashed", color="k")
        lo, hi = w["target"][n, :, i].min(), w["target"][n, :, i].max()
        plt.ylim(lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo))
        plt.title(title)
        plt.xlabel("Time Step")
        plt.ylabel(unit)
        plt.grid()
        plt.legend()
    plt.tight_layout()
    plt.show()
