# Friction learning on a Unitree Z1 (simulation)

A Model-Structured Neural Network (MSNN), built with nnodely 2, that learns the
joint friction of a 6-DOF manipulator on top of the rigid-body dynamics computed
by the differentiable library [ADAM](https://github.com/gbionics/adam). The data
come from a MuJoCo simulation with a known friction law, so the learned friction
coefficients can be compared with the true ones.

This folder holds the MSNN alone. The full case study of the paper, with the
physics-based, grey-box, DeLaN, neural ODE and LSTM models it is compared with,
the hyperparameter search and every study, is in
[EAAI-case-studies](https://github.com/tonegas/EAAI-case-studies/tree/main/friction_learning_z1).

Everything runs on the **JAX backend** of Keras 3 (`KERAS_BACKEND=jax`, set by
the scripts), on CPU.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12, nnodely 2.0.0, Keras 3.15.1, JAX 0.12.1,
adam-robotics 0.5.0 and MuJoCo 4.0.1. All commands are run from this folder.

## Quick start

```bash
python datagen/generate.py          # datasets into data/ (about 10 s)
python train.py --seed 0            # train and evaluate the MSNN (about 10 min)
python summarize.py                 # metrics of the runs, mean ± std over seeds
python recovery.py                  # learned friction coefficients against the true law
python plot_trajectory.py           # open-loop predictions on a test episode
```

`train.py` uses the settings selected by the hyperparameter search of the paper
(`runs/hpo/msnn_load/best.json`); any of them can be changed with
`--set key=value`, for example `--set horizon=20` or
`--set scheduling=joint --set n_centers=3`.

## The problem

The dynamics are `(M(q) + I_a) q̈ + h(q, q̇) + f(q, q̇) = τ_a`. `M`, `h` and the
gravity torque `τ_g` are known (ADAM, on the same robot description as the
simulator); only the friction `f` is learned. The true friction of joint `j` is

    f_j = Kv q̇_j + [Kc + (Ks − Kc) exp(−(q̇_j / q̇_st)²)] sign(q̇_j)

where `Kv`, `Kc` and `Ks = 1.5 Kc` vary with the joint angle, and `Kc`, `Ks`
also grow with the joint load `|τ_g,j(q)|` (joints 2–4 carry a significant
load). `q̇_st = 0.1 rad/s`.

## The MSNN

Three neural compositional modules, one prediction step of `Δt = 0.01 s`:

1. **Ψ0**: gravity torque `τ_g(q)` with ADAM (wrapped in a nnodely
   `KerasFunction`); its magnitude is the load of each joint. No parameters.
2. **Ψ1**: one nnodely `LocalModel` per joint. Its local models are the
   viscous + Coulomb + Stribeck law (with `sign` smoothed as `tanh(α q̇_j)`,
   `α = 20`), scheduled by triangular memberships on the joint position
   (4 centers) and, on joints 2–4, on the load (3 centers): 192 parameters in
   total. The same local models also give the analytic slope `D = ∂f̂/∂q̇`.
3. **Ψ2**: semi-implicit forward dynamics with ADAM,
   `q̈ = (M + I_a + Δt D)⁻¹ (τ_a − f̂ − h)`, needed because the wrist friction
   time constant is close to `Δt`.

The state is updated with `q̇⁺ = q̇ + Δt q̈`, `q⁺ = q + Δt q̇⁺`, and fed back over
the prediction horizon (`q.feedback`, `dq.feedback`).

## Training and evaluation

1. **One-step stage**: the accelerations of the semi-implicit step against the
   measured ones (batch 1024, up to 200 epochs).
2. **Rollout stage**: the model is looped over windows of 50 steps (0.5 s) and
   the predicted `q`, `q̇` are compared with the data (batch 256, up to 100
   epochs). The gradient flows through ADAM.

Adam with a cosine decay of the learning rate, early stopping on the validation
set. The evaluation reports the one-step error, the error of the joint angles
after open-loop predictions of 0.1 to 5 s (non-overlapping windows, restarted
from the measured state) and the friction torque error, on the test set and on
the out-of-distribution sets.

## Files

| Path | What |
|---|---|
| `assets/unitree_z1/` | MuJoCo Menagerie Unitree Z1, unmodified (Apache-2.0, see its `LICENSE`) |
| `datagen/z1_sim.py` | simulator: Menagerie Z1 + armature + the friction law + a 1 kHz tracking controller |
| `datagen/generate.py` | writes `data/<set>/ep_<seed>.csv` and `meta.json`; the sets are listed in `data/DATASETS.md` |
| `z1_dynamics.py` | Keras layers (JAX): ADAM forward dynamics with the implicit friction term, gravity torque |
| `z1_model.py` | the friction model (nnodely `LocalModel`s) and the Z1 step and rollout models; data helpers |
| `train.py` | training (one-step stage, then rollout stage) and evaluation of one seed |
| `summarize.py` | tables of the run metrics |
| `recovery.py` | learned friction coefficients against the true law |
| `plot_trajectory.py` | joint positions of a test episode against the MSNN's predictions |

## Data

Generated at 100 Hz by `datagen/generate.py` (not stored in the repository; the
generation is deterministic). Training: 40 episodes of 20 s (2,000 samples)
with random multisine references; validation and test: 8 episodes each, with
disjoint seeds. Out-of-distribution and stress sets (8 episodes each): faster
motions, point-to-point moves, chirps, a 1 kg payload, friction ×1.5 and a 2 ms
actuation delay.

## Results

`runs/msnn_load/seed<k>/` holds the five runs of the paper (seeds 0 to 4):
`config.json`, `metrics.json`, `history.json`, `coefficients.npz` and, for
seed 0, the trained nnodely model (`model/`). On the test set, mean over the
five seeds:

| Metric | MSNN |
|---|---|
| Parameters | 192 |
| Joint-angle RMSE after 1 s open loop | 0.051 rad |
| Friction torque RMSE (moving joints) | 0.029 Nm |
| Relative error of the learned Kv (joints 1–6) | 2, 4, 4, 4, 2, 1 % |
| Relative error of the learned Kc (joints 1–6) | 2 % on every joint |
