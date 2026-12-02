import sys
import os
# append a new directory to sys.path
sys.path.append(os.getcwd())

# nnodely 2.0 runs on Keras 3: choose the backend before nnodely is imported ("jax" or "torch").
os.environ.setdefault("KERAS_BACKEND", "jax")

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from nnodely import *
import keras  # imported after nnodely, which keeps the computation on the CPU

matplotlib.use("Agg")  # the figures are saved as PNG files, without opening windows

# This example shows how to fit a simple linear model.
# The model chosen is a mass spring damper.
# The data was created previously and loaded from file.
# The data are the position/velocity of the mass and the force applied.
# The neural model mirrors the structure of the physical model.
# The network build estimate the future position of the mass and the velocity.
set_seed(0)

# Create neural model
# List the input of the model, with the window of samples each one reads.
# The sampling time of the dataset is 0.05 s, so 0.25 s of x are 5 samples.
x = Input('x', tw=5)
F = Input('F', tw=1)

# List the output of the model
x_z_est = Output('x_z_est', Fir(bias=False)(x) + Fir(bias=False)(F))

# Add the neural models to the nnodely structure
mass_spring_damper = Modely('x_z_est', inputs=[x, F], outputs=[x_z_est])

# These functions are used to impose the minimization objectives.
# Here it is minimized the error between the future position of x get from the dataset x_r (its next sample)
# and the estimator designed useing the neural network. The miniminzation is imposed via MSE error.
x_r = Input('x_r', tw=(0, 1))
mass_spring_damper.minimize('next-pos', x_z_est, x_r, 'mse')

# Build the model and getting the neural network. The windows are counted in samples of the dataset.
mass_spring_damper.build()

# Data load: the columns of each file are time; x; dx; F
data_struct = {'x': 1, 'x_r': 1, 'F': 3}
data_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)),'dataset','data')
simulations = [pd.read_csv(file, sep=';', header=None) for file in sorted(Path(data_folder).glob('*.txt'))]
# Split the simulations in train, validation and test sets [70, 20, 10]
n_train, n_val = int(0.7 * len(simulations)), int(0.2 * len(simulations))
train_data = DataLoader(mass_spring_damper, source=simulations[:n_train], format=data_struct)
val_data = DataLoader(mass_spring_damper, source=simulations[n_train:n_train + n_val], format=data_struct)
test_data = DataLoader(mass_spring_damper, source=simulations[n_train + n_val:], format=data_struct)

#Neural network train not reccurent training
train_result = mass_spring_damper.train(train_data, val_data=val_data, epochs=50, batch_size=128, lr=0.001)
# Analyze the model on the test set
mass_spring_damper.validate(test_data, verbose=True)

# Inference: one sample, laid out (samples, window, dim)
sample = {'F': np.array([[[0.5]]]), 'x': np.array([[[0.25], [0.26], [0.27], [0.28], [0.29]]])}
results = mass_spring_damper(sample)
print(results)

# Show the results on the validation set, with the loss curves of the training (figures in plots/)
plots_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'plots')
figures = mass_spring_damper.validate(val_data).plot(out_dir=plots_folder, history=train_result)
print("Figures saved:", *figures, sep="\n  ")
