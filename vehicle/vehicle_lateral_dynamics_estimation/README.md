# Yaw Rate and Yaw Estimation (Ferrari 250 LM)

A Model-Structured Neural Network (MSNN), built with nnodely 2, that predicts the yaw rate and the yaw angle of a
Ferrari 250 LM from real telemetry.

This folder holds the MSNN alone. The full case study, with the models the MSNN is compared with, is in
[EAAI-case-studies](https://github.com/tonegas/EAAI-case-studies).
The previous version of this case study (nnodely 1.5.4) is in the branch `nnodely-v1.5.5`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12, nnodely 2.0.0, Keras 3.15.1 and JAX 0.12.1 (JAX backend, CPU).
Run every command from this folder.

## Usage

Evaluate the trained models delivered in `trained_models/` (one per seed) on the test data:

```bash
python evaluate.py                  # seeds 0-9
python evaluate.py --seeds 0 3      # some seeds only
```

Plot the predictions of one model over a 25 s test window against the measured data (saved to `Fig/trajectory.pdf`):

```bash
python plot_trajectory.py                       # seed 0, window 5
python plot_trajectory.py --seed 3 --window 2   # windows 0-15
```

Train a model. It is saved to `trained_models/MSNN_<seed>`, replacing the delivered one:

```bash
python train.py --seed 0
```

Rebuild the datasets from the raw telemetry (optional: `telemetries/` is already populated):

```bash
python build_datasets.py
```

## Files

| File / folder | Content |
|---|---|
| `f250lm_model.py` | The model: `centres()` (operating points of the local models) and `build_step()` (one prediction step). |
| `train.py` | Training and evaluation protocol (rollout and loss, data windows, optimiser, test metrics); trains one seed. |
| `evaluate.py` | Test metrics of the trained models. |
| `plot_trajectory.py` | Prediction plot of one test window. |
| `build_datasets.py` | Downloads the telemetry (Stanford REVS, *2014 Targa Sixty-Six*) and writes `telemetries/` and `parameters/`. |
| `telemetries/` | Datasets: `training/`, `validation/`, `test/`. |
| `parameters/` | Vehicle parameters and data ranges used to build the model. |
| `trained_models/` | One trained model per seed, saved with nnodely. |
| `Fig/` | Output figures. |
