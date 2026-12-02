import sys
import os
# append a new directory to sys.path
sys.path.append(os.getcwd())

# nnodely 2.0 runs on Keras 3: choose the backend before nnodely is imported ("jax" or "torch").
os.environ.setdefault("KERAS_BACKEND", "jax")

from pathlib import Path

import pandas as pd
from nnodely import *
import keras  # imported after nnodely, which keeps the computation on the CPU

# Create nnodely structure
workspace = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results")

# Create neural model
# Input of the neural model, with the window of samples each one reads.
# The sampling time of the dataset is 0.05 s, so 0.5 s of theta are 10 samples.
theta = Input('theta', tw=10)
T     = Input('torque', tw=1)
omega = Input('omega', tw=(0, 1))  # the next sample of omega

# Relations of the neural model
gravity_force = Fir(bias=False)(Sin(theta))
friction = Fir(bias=False)(theta)
torque = Fir(bias=False)(T)
out = Output('omega_pred', gravity_force+friction+torque)

# Add the neural model to the nnodely structure and build the model
pendolum = Modely('pendulum', inputs=[theta, T], outputs=[out])
pendolum.minimize('omega error', out, omega)
pendolum.build()

# Data load: the columns of each file are time; theta; omega; cos(theta); sin(theta); torque
data_struct = {'theta': 1, 'omega': 2, 'torque': 5}
data_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)),'dataset','data')
simulations = [pd.read_csv(file, sep=';', header=None) for file in sorted(Path(data_folder).glob('*.txt'))]
# Split the simulations in train, validation and test sets [70, 20, 10]
n_train, n_val = int(0.7 * len(simulations)), int(0.2 * len(simulations))
train_data = DataLoader(pendolum, source=simulations[:n_train], format=data_struct)
val_data = DataLoader(pendolum, source=simulations[n_train:n_train + n_val], format=data_struct)
test_data = DataLoader(pendolum, source=simulations[n_train + n_val:], format=data_struct)

# Neural network train
train_result = pendolum.train(train_data, val_data=val_data, lr=0.001, batch_size=32, epochs=50)

## Neural network Predict
sample = train_data.get_samples(1)

pendolum.export_keras(workspace, filename='net')
pendolum.export_onnx(os.path.join(workspace, 'onnx'), filename='net')
# Report: the results on the test set and the loss curves of the training, as figures in the workspace
pendolum.validate(test_data, verbose=True).plot(out_dir=workspace, history=train_result)

newNN = Modely.import_keras(os.path.join(workspace, 'net.keras'))

model_inputs = {'theta': sample['theta'], 'torque': sample['torque']}
result_old = pendolum(model_inputs)
result = newNN(model_inputs)
result_onnx = Modely.run_onnx(os.path.join(workspace, 'onnx', 'net.onnx'), model_inputs, return_dict=True)
print(f"Predicted omega: {keras.ops.convert_to_numpy(result_old['omega_pred']).ravel()}")
print(f"Predicted omega from loaded network: {keras.ops.convert_to_numpy(result['omega_pred']).ravel()}")
print(f"Predicted omega from the ONNX network: {result_onnx['omega_pred'].ravel()}")
print('True omega: ', sample['omega'].ravel())
