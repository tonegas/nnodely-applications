# Inverted pendulum on a cart: code and data

Code and data to reproduce the inverted pendulum on a cart (IPC) experiments of the paper:

**Model-Structured Neural Networks for Dynamics Learning of Physical Systems: A Compositional Modeling Approach with nnodely**

Seven models learn the dynamics of a real Quanser IP-02 cart-pole from measured swing-up runs. Each is trained
on five training splits of the runs, with five seeds per split, and tested on the same held-out runs.

| Notebook | Model |
| --- | --- |
| `MSNN/ipc_pnm/ipc_pnm.ipynb` | Partially Neuralized Model (PNM) |
| `MSNN/ipc_pann/ipc_pann.ipynb` | Physics-Augmented Neural Network (PANN) |
| `MSNN/ipc_lfir/ipc_lfir.ipynb` | Learned FIR Filter Model (LFIR) |
| `MSNN/ipc_mlp/ipc_mlp.ipynb` | Multi-Layer Perceptron (MLP) |
| `base_models/DeLaN/ipc_delan.ipynb` | Deep Lagrangian Network (DeLaN) |
| `base_models/hnn/ipc_hnn.ipynb` | Hamiltonian Neural Network (HNN), in its Dissipative SymODEN form |
| `base_models/node/ipc_node.ipynb` | Neural ODE (NODE) |

The models in `MSNN/` are built with [nnodely](https://github.com/tonegas/nnodely) (Keras 3, JAX backend). The
baselines in `base_models/` are written in JAX and share their data, training and evaluation code in
`base_models/baselines.py`.

## Setup

Python 3.11 to 3.13 (the experiments ran on 3.13):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To train on an NVIDIA GPU, also install `pip install "jax[cuda12]==0.12.0.1"`.

## Dataset

The raw data is *Quanser IP-02 Inverted Cartpole Measurement Data for Analysis and Offline RL*, L. Bantel and
P. Domanski, DaRUS, 2024, [doi:10.18419/DARUS-4085](https://doi.org/10.18419/DARUS-4085), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its single file, `pendulum_data_swingup.csv`, holds the
transitions (state, action, next state) of swing-up runs sampled at 50 Hz.

`dataset/medium/` holds the processed runs that the notebooks read, one CSV per run:

- `data/`: 660 runs, the pool from which each split draws its training and validation runs;
- `test/`: 117 runs, the test data of every model.

`dataset/prepare_dataset.py` creates them from the raw file. It splits the file into runs, cuts the runs at encoder
glitches, unwraps the angle and recomputes the angular velocity, keeps the runs of the medium pendulum, and splits the
runs at random between `data/` and `test/`. To recreate them, download `pendulum_data_swingup.csv` from the DaRUS page
into `dataset/`, then:

```bash
cd dataset
python prepare_dataset.py
```

## Running the experiments

Run each notebook from its own folder, in Jupyter or headless:

```bash
cd MSNN/ipc_pnm
papermill ipc_pnm.ipynb ipc_pnm_run.ipynb --log-output
```

A notebook trains a new model for every split, (80, 20), (64, 16), (32, 8), (16, 4) and (8, 2) % of the runs of
`dataset/medium/data` for training and validation, and every seed, 2, 3, 5, 7 and 11. It saves the 25 models and their
results, `splits.csv`, in `<notebook>_model/`, then plots the predictions and the learned parameters of the best seed
of the largest split.

Training uses the windows of the swing-up, where the pendulum is upright for at most 20% of the steps: first one step
ahead, then on rollouts of 100 steps. The PANN trains its physics and then its residual network in two more stages.

## Results

`results/<notebook>_splits.csv` holds the results of the runs reported in the paper, one row per split and seed:

- `train`, `val`, `seed`: the split, in % of the runs, and the seed; `train_runs`, `val_runs`: the runs of the split;
- `epochs_stage<i>`: the epochs of each training stage, which stops early on the validation loss;
- `val_loss`: the validation loss of the last stage;
- `test_loss`: the loss on rollouts of 300 steps of the test runs;
- `test_swing_loss`: the loss on rollouts of 150 steps of the swing-up in the test runs;
- `*_loss_<state>`: the MSE of each state along the rollouts: `x_error` (cart position), `xd_error` (cart velocity),
  `theta_error` (pendulum angle), `thetad_error` (angular velocity). The loss is their sum. The MLP is trained on the
  sin and cos of the angle, `theta_error_s` and `theta_error_c`, which its loss includes;
- the identified physical parameters, for the models that have them, and `time`, the training time in seconds.

## Third-party code

`base_models/DeLaN/jax_DeLaN_model.py` is the DeLaN implementation of M. Lutter,
[github.com/milutter/deep_lagrangian_networks](https://github.com/milutter/deep_lagrangian_networks), unchanged, under
the MIT license in `base_models/DeLaN/LICENSE`.
