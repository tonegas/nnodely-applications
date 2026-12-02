# Friction learning on a Unitree Z1 (simulation)

Code of the Unitree Z1 case study of the MSNN paper: the joint friction of a
6-DOF manipulator is learned with a Model-Structured Neural Network (MSNN) built
with nnodely 2, on top of the rigid-body dynamics computed by the differentiable
library [ADAM](https://github.com/gbionics/adam). The data come from a MuJoCo
simulation with a known friction law, so the learned friction coefficients can
be compared with the true ones.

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
python datagen/generate.py                      # datasets into data/ (about 10 s)
python protocol.py --model msnn_load --seed 0   # train and evaluate one model (default settings)
python sweep.py main                            # the main comparison, tuned settings, 5 seeds
python summarize.py main_msnn_load              # metrics of a run, mean ± std over seeds
python paper/plot_paper.py                      # the paper figures, into paper/figs/
```

`bash run_all.sh` reproduces the whole study: datasets, hyperparameter search,
every sweep, cost, parameter recovery and figures. It takes several hours on a
16-core machine; finished runs are kept if it is restarted.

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

### Baselines

| Tag | Model |
|---|---|
| `pbm_ls` | physics-based model: the same law with constant coefficients, least squares (24 parameters) |
| `pbm_g` | the same structure, trained by gradient like the MSNN |
| `greybox_mlp` | ADAM rigid-body model + a small MLP per joint for the friction |
| `delan` | Deep Lagrangian Network: `M(q)` and the potential learned, same friction MLPs |
| `node` | neural ODE: `q̈ = MLP(q, q̇, τ_a)`, integrated with RK4, no physics |
| `lstm` | black-box LSTM that predicts the state sequence from the torques |
| `msnn_joint`, `msnn_cartesian` | MSNN variants: scheduled on the own angle only, or on all six angles |
| `rigid` | rigid-body model without friction (reference) |

`oracle.py` gives the error floor: the same 10 ms step with the true friction law.

## Files

| Path | What |
|---|---|
| `assets/unitree_z1/` | MuJoCo Menagerie Unitree Z1, unmodified (Apache-2.0, see its `LICENSE`) |
| `assets/perturbed/` | the Z1 with masses and inertias perturbed by ±10% / ±20% (`datagen/perturb.py`) |
| `datagen/z1_sim.py` | simulator: Menagerie Z1 + armature + the friction law + a 1 kHz tracking controller |
| `datagen/generate.py` | writes `data/<set>/ep_<seed>.csv` and `meta.json`; the sets are listed in `data/DATASETS.md` |
| `z1_dynamics.py` | Keras layers (JAX): ADAM forward dynamics with the implicit friction term, gravity torque, DeLaN, neural ODE |
| `z1_model.py` | the friction model (nnodely `LocalModel`s) and the Z1 step and rollout models; data helpers |
| `protocol.py` | training (one-step stage, then rollout stage) and evaluation of one model and seed |
| `lstm.py` | the LSTM baseline |
| `hpo.py` | hyperparameter search (Optuna TPE, 24 trials per model) |
| `sweep.py` | the experiments: `main`, `ablation`, `sensitivity`, `sensitivity2`, `fractions`, `stress`, `node` |
| `oracle.py` | error floor of the true friction law |
| `recovery.py` | learned friction coefficients against the true law |
| `cost.py` | parameters, training time, inference time (JAX and ONNX), memory |
| `summarize.py` | tables of the run metrics |
| `bench_train.py` | time of one training epoch per model variant |
| `plot_comparison.py`, `plot_studies.py`, `plot_trajectory.py`, `render_models.py` | analysis figures and videos |
| `paper/plot_paper.py` | the figures of the paper |
| `run_all.sh` | the whole study, end to end |

## Data

Generated at 100 Hz by `datagen/generate.py` (not stored in the repository; the
generation is deterministic). Training: 40 episodes of 20 s (2,000 samples)
with random multisine references; validation and test: 8 episodes each, with
disjoint seeds. Out-of-distribution and stress sets (8 episodes each): faster
motions, point-to-point moves, chirps, a 1 kg payload, friction ×1.5 and a 2 ms
actuation delay. Sensor noise is added at load time.

## Results in `runs/`

The results of the paper are included:

- `runs/<tag>/seed<k>/`: `config.json`, `metrics.json` (one-step and rollout
  errors at 0.1, 0.5, 1, 2 and 5 s on every set), `history.json` and
  `coefficients.npz` (learned friction coefficients) of every run;
  `model/` (the trained nnodely model) for seed 0 of the `main_*` runs.
- `runs/hpo/<model>/best.json`: the selected hyperparameters.
- `runs/cost.md`, `runs/recovery.md`, `runs/explain_table.json`: computational
  cost and parameter recovery.

Run tags: `main_*` (main comparison, 5 seeds), `frac*_*` (fraction of the
training data), `abl_*` (friction terms × scheduling), `sens_*` (MSNN design
choices), `noise*_*` (sensor noise), `urdf*_*` (perturbed rigid-body model).

Test set, RMSE of the joint angles after a 1 s open-loop prediction (rad, mean
over 5 seeds):

| Model | Parameters | RMSE @ 1 s |
|---|---|---|
| PBM | 24 | 0.166 |
| GB-MLP | 2,502 | 0.072 |
| DeLaN | 13,148 | 0.121 |
| Neural ODE | 19,718 | 0.086 |
| LSTM | 20,620 | 0.072 |
| **MSNN** | **192** | **0.051** |
