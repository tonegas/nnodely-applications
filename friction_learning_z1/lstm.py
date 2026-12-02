"""Black-box baseline: an LSTM in plain Keras (JAX backend), under the same
protocol as the nnodely models (protocol.py: kind "lstm").

Given the state x_k = (q_k, dq_k) and the torques tau_k .. tau_k+H-1, it
predicts the states x_k+1 .. x_k+H:
    h0, c0 = Dense(x_k);  y = LSTM(tau sequence, from h0, c0);  x_k+i = Dense(y_i)
Inputs and outputs are normalized with the training mean and std. Trained on
the same rollout windows (horizon, window step) as the MSNNs, with the same
early stopping; evaluated on the same windows and metrics.
"""

from __future__ import annotations

import time

import keras
import numpy as np

N = 6


def windows(sims, H, step):
    """x0 (n, 12), tau (n, H, 6), targets (n, H, 12): the states after each torque."""
    x0, tau, y = [], [], []
    for s in sims:
        x = np.concatenate([s["q"], s["dq"]], 1)
        for k in range(0, len(x) - H, step):
            x0.append(x[k])
            tau.append(s["tau"][k:k + H])
            y.append(x[k + 1:k + H + 1])
    return np.array(x0, np.float32), np.array(tau, np.float32), np.array(y, np.float32)


class LSTMModel:
    def __init__(self, train_sims, units=64):
        x = np.concatenate([np.concatenate([s["q"], s["dq"]], 1) for s in train_sims])
        t = np.concatenate([s["tau"] for s in train_sims])
        self.xm, self.xs = x.mean(0), x.std(0) + 1e-6
        self.tm, self.ts = t.mean(0), t.std(0) + 1e-6
        x0 = keras.Input((2 * N,), name="x0")
        tau = keras.Input((None, N), name="tau")
        h0 = keras.layers.Dense(units, activation="tanh")(x0)
        c0 = keras.layers.Dense(units)(x0)
        seq = keras.layers.LSTM(units, return_sequences=True)(tau, initial_state=[h0, c0])
        out = keras.layers.Dense(2 * N)(seq)
        self.net = keras.Model([x0, tau], out)

    @property
    def parameters(self):
        return int(sum(np.prod(w.shape) for w in self.net.trainable_weights))

    def _inputs(self, x0, tau):
        return [(x0 - self.xm) / self.xs, (tau - self.tm) / self.ts]

    def predict(self, x0, tau, batch=512):
        y = self.net.predict(self._inputs(x0, tau), batch_size=batch, verbose=0)
        return y * self.xs + self.xm

    def fit(self, train_sims, val_sims, H, step, epochs, lr, batch, patience):
        xt, tt, yt = windows(train_sims, H, step)
        xv, tv, yv = windows(val_sims, H, H)
        steps = epochs * int(np.ceil(len(xt) / batch))
        schedule = keras.optimizers.schedules.CosineDecay(lr, steps, alpha=0.01)
        self.net.compile(optimizer=keras.optimizers.Adam(schedule), loss="mse")
        t0 = time.perf_counter()
        hist = self.net.fit(
            self._inputs(xt, tt), (yt - self.xm) / self.xs,
            validation_data=(self._inputs(xv, tv), (yv - self.xm) / self.xs),
            epochs=epochs, batch_size=batch, shuffle=True, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=patience, restore_best_weights=True)],
        )
        return {"seconds": time.perf_counter() - t0, "epochs": len(hist.history["loss"]), "windows": len(xt),
                **{k: list(map(float, v)) for k, v in hist.history.items()}}

    def evaluate(self, sims, horizons):
        """One-step dq RMSE and q RMSE per horizon, as protocol.evaluate."""
        x0, tau, y = windows(sims, 1, 1)
        one = self.predict(x0, tau)
        m = {"one_step_dq_rmse": np.sqrt(((one[:, 0, N:] - y[:, 0, N:]) ** 2).mean(0)).tolist(), "rollout": {}}
        for H in horizons:
            x0, tau, y = windows(sims, H, H)
            if len(x0) == 0:
                continue
            err = self.predict(x0, tau)[:, :, :N] - y[:, :, :N]
            per_step = np.sqrt((err**2).mean(0))
            m["rollout"][str(H)] = {
                "windows": len(x0),
                "q_rmse_final": per_step[-1].tolist(),
                "q_rmse_mean": np.sqrt((per_step**2).mean(0)).tolist(),
                "diverged": int((~np.isfinite(err)).sum()),
            }
        return m
