import os

# nnodely 2.0 runs on Keras 3: choose the backend before nnodely is imported ("jax" or "torch").
os.environ.setdefault("KERAS_BACKEND", "jax")

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from nnodely import *

matplotlib.use("Agg")  # the figures are saved as PNG files, without opening windows


# This example shows how to fit a simple linear model.
# The model is a mass spring damper.
# The data was created previously and loaded from file.
# The data are the position of the mass and the force applied.
# The neural model mirrors the structure of the physical model.
# The network estimates the future position of the mass.

# The data and the saved models are next to this script, wherever it is run from
here = Path(__file__).resolve().parent

# The time history for x
T_x = 0.1
dt = 0.01  # The sampling time of the dataset
n = round(T_x / dt)  # nnodely 2.0 counts the windows in samples
set_seed(42)

# Define the neural model
x = Input("x", tw=n)  # MSNN input (Mass position)
F = Input("F", tw=n)  # MSNN input (Force)
# Negative exponential initialization of the free response filter
negexp = 0.1 * np.exp(-3 * (1 - np.arange(n) / (n - 1)))
x_free = Fir(name="x_free", kernel=Parameter("x_free_kernel", value=negexp.reshape(n, 1)), bias=False)(x)
x_force = Fir(name="x_force", bias=False)(F)
# When the model is rolled out, the estimated position x_n is fed back as the input x at the next step
x_n = Output("x_n", x.feedback(x_free + x_force))

# Add the neural models to the nnodely structure
msd = Modely("neural_msd", inputs=[x, F], outputs=[x_n])

# These functions are used to impose the minimization objectives.
# Here it is minimized the error between the future position of x get from the dataset
# and the estimator designed using the neural network.
# The minimization is imposed via MSE error.
x_t = Input("x_t", tw=(0, 1))  # Real position (its next sample)
msd.minimize("x[t]", x_n, x_t)

# Build the model and getting the neural network.
msd.build()

# Data load: reads the CSV files and builds the datasets compliant with the network structure.
data_struct = {"x": 1, "x_t": 1, "F": 3}  # The columns of the files are time; x; v; F
data_folder = here / "msd-data" / "data"
simulations = [pd.read_csv(file, sep=";", header=None) for file in sorted(data_folder.glob("*.txt"))]
if not simulations:
    raise FileNotFoundError(f"No .txt simulation files found in {data_folder}")
# Split the simulations in train, validation and test sets [70, 20, 10]
n_train, n_val = int(0.7 * len(simulations)), int(0.2 * len(simulations))
train_sims = simulations[:n_train]
val_sims = simulations[n_train : n_train + n_val]
test_sims = simulations[n_train + n_val :]
train_data = DataLoader(msd, source=train_sims, format=data_struct)
val_data = DataLoader(msd, source=val_sims, format=data_struct)
test_data = DataLoader(msd, source=test_sims, format=data_struct)

# Neural network train
msd.train(train_data, val_data=val_data, epochs=80, lr=0.0005, batch_size=128)

# Save the neural model
msd.save(here / "saved" / "msd_preliminary")

# Show the network performance on the test dataset (figures in plots/one_step)
figures = msd.validate(test_data, verbose=True).plot(out_dir=here / "plots" / "one_step")
print("Figures saved:", *figures, sep="\n  ")

# Refine weights with recurrent train on rollouts of 15 s, in which x is fed back with x_n at each step.
msd_sim = msd.loop()
msd_sim.minimize("x[t]", "x_n", Input("x_t", seq=-1, tw=(0, 1)))
msd_sim.build()
rec_train_data = DataLoader(msd_sim, source=train_sims, format=data_struct, seq_length=1500, step=5)
rec_val_data = DataLoader(msd_sim, source=val_sims, format=data_struct, seq_length=1500, step=5)
msd_sim.train(rec_train_data, val_data=rec_val_data, epochs=10, lr=0.00001, batch_size=128)

# Show the network performance on the test dataset on recurrent, each simulation rolled out whole (figures in plots/recurrent)
rec_test_data = DataLoader(msd_sim, source=test_sims, format=data_struct, seq_length="full")
figures = msd_sim.validate(rec_test_data, verbose=True).plot(out_dir=here / "plots" / "recurrent")
print("Figures saved:", *figures, sep="\n  ")
# Save the neural model
msd.save(here / "saved" / "msd_final")

# Definition of the PID controller network.
# Only the PID is trained: the neural model of the mass spring damper is frozen.
msd.freeze()
x_m = Input("x_m", tw=1)  # measured position
x0 = Input("x0", tw=n)  # initial positions of the mass
kp = Parameter("P", value=0.5)
ki = Parameter("I", value=0.5)
kd = Parameter("D", value=0.5)
e = x_t - x_m
c = e * kp + Integrate(dt=dt)(e) * ki + Derivative(dt=dt)(e) * kd
controlForce = Output("F_PID", c)
# The neural model is driven by the last n control forces, and the measured position is fed back with its output
x_pid = msd([x0, Buffer(tw=n)(c)])
x_m.feedback(x_pid)
pid = Modely("PID", inputs=[x0, x_t, x_m], outputs=[Output("x_n", x_pid), controlForce])

# Rollout of the whole models
pid_sim = pid.loop()
pid_sim.minimize("x[t]", "x_n", "x_t")
pid_sim.build()

# Train the PID controller on rollouts of 5 s
pid_train_data = DataLoader(pid_sim, source=train_sims, format={"x0": 1, "x_t": 1}, seq_length=500, step=5)
pid_val_data = DataLoader(pid_sim, source=val_sims, format={"x0": 1, "x_t": 1}, seq_length=500, step=5)
pid_sim.train(pid_train_data, val_data=pid_val_data, epochs=20, lr=0.05, batch_size=128)

# Print the parameter of the PID
print(
    f"The PID controller kp = {kp.value} ki = {ki.value} kd = {kd.value}"
)

# Test the controller on step and triangular signal
tt = np.linspace(0, 5, int(5 / 0.01), endpoint=False)
data_target = np.concatenate(
    [
        np.ones(511, dtype=np.float32) * 1.0,  # Step
        -2 * np.ones(500, dtype=np.float32) * 1.0,
        2 * np.abs(2 * (tt * 1 / 5 - np.floor(tt * 1 / 5 + 0.5))) - 1,
        2 * np.abs(2 * (tt * 1 / 2.5 - np.floor(tt * 1 / 2.5 + 0.5))) - 1,
    ]
)
# The mass starts at rest in 0 (figures in plots/pid)
test_control = DataLoader(pid_sim, source={"x_t": data_target, "x0": np.zeros_like(data_target)}, seq_length="full")
figures = pid_sim.validate(test_control, verbose=True).plot(out_dir=here / "plots" / "pid")
print("Figures saved:", *figures, sep="\n  ")
