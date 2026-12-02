"""Time of one training epoch on the full training set, JAX backend.

    python bench_train.py
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import nnodely  # noqa: E402,F401  (before keras)
import time  # noqa: E402

import keras  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from nnodely import DataLoader, Input, set_seed  # noqa: E402

from z1_dynamics import ARMATURE, MODEL  # noqa: E402
from z1_model import FrictionConfig, Z1, load_sims, one_step_data, rollout_data, sim_files  # noqa: E402

set_seed(0)
train = load_sims(sim_files("train"))
print(f"backend {keras.backend.backend()}, {len(train)} episodes, {sum(len(s['q']) for s in train)} samples")

# The layer against MuJoCo itself, on a few samples (rigid body only).
s = train[0]
rigid = Z1(FrictionConfig(terms="none")).accel_model("rigid").build()
x = {k: s[k][:50, None] for k in ("q", "dq", "tau")}
ddq = keras.ops.convert_to_numpy(rigid(x)["ddq"])[:, 0]
m = mujoco.MjModel.from_xml_path(MODEL)
m.dof_armature[:] = ARMATURE
m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT | mujoco.mjtDisableBit.mjDSBL_ACTUATION
m.dof_damping[:] = 0
d = mujoco.MjData(m)
ref = []
for k in range(50):
    d.qpos[:], d.qvel[:], d.qfrc_applied[:] = s["q"][k], s["dq"][k], s["tau"][k]
    mujoco.mj_forward(m, d)
    ref.append(d.qacc.copy())
print(f"ForwardDynamics vs MuJoCo, max |ddq diff| = {np.abs(ddq - np.array(ref)).max():.2e} rad/s^2")

centers = [[-1.0, 0.0, 1.0]] * 6
cases = [
    ("one-step", "stribeck", "joint", None),
    ("rollout", "viscous", "global", 20),
    ("rollout", "stribeck", "joint", 20),
    ("rollout", "stribeck", "cartesian", 20),
]
for kind, terms, sched, horizon in cases:
    cfg = FrictionConfig(terms=terms, scheduling=sched, centers=[[-1.0, 1.0]] * 6 if sched == "cartesian" else centers)
    z = Z1(cfg)
    if kind == "one-step":
        model = z.accel_model(f"b_{terms}_{sched}")
        model.minimize("ddq", model.outputs["ddq"], Input("ddq", dim=6, tw=1))
        model.build()
        data = DataLoader(model, one_step_data(train))
        batch = 1024
    else:
        model = z.rollout_model(f"b_{terms}_{sched}").loop()
        model.minimize("q", "q_next", Input("q_meas", dim=6, seq=-1, tw=1))
        model.minimize("dq", "dq_next", Input("dq_meas", dim=6, seq=-1, tw=1))
        model.build()
        data = DataLoader(model, rollout_data(train), seq_length=horizon, step=10)
        batch = 256
    n_par = sum(p.value.size for p in model.parameters)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        res = model.train(data, epochs=1, batch_size=batch, lr=1e-2, verbose=False)
        times.append(time.perf_counter() - t0)
    print(f"{kind:8s} {terms:8s} {sched:9s} params {n_par:5d}  windows {len(data):6d}  batch {batch}: "
          f"first epoch {times[0]:6.1f} s (compiles), then {np.mean(times[1:]):6.1f} s/epoch, "
          f"loss {float(res.losses['loss'][-1]):.4g}")
