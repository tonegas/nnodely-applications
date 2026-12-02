#dont remove this:
# export PYTHONPATH="/Users/zahra/Documents/Mojtaba/Python_libs/nnodely:$PYTHONPATH"


import sys
import os
sys.path.append(os.getcwd())

# nnodely 2.0 runs on Keras 3: choose the backend before nnodely is imported ("jax" or "torch").
os.environ.setdefault("KERAS_BACKEND", "jax")

import pandas as pd
from nnodely import *

set_seed(0)

#  Neural model to estimate l1 and l2

# Inputs from dataset, one sample each
theta1 = Input('theta1', tw=1)
theta2 = Input('theta2', tw=1)
x_tip  = Input('x_tip', tw=1)
y_tip  = Input('y_tip', tw=1)

l1 = Parameter('l1')
l2 = Parameter('l2')


x_out = Output('x_out',(l1 * Cos(theta1)) + (l2 * Cos(theta1 + theta2)))
y_out = Output('y_out',(l1 * Sin(theta1)) + (l2 * Sin(theta1 + theta2)))


#l1 = Parameter('l1', dim=(1, 1))
#l2 = Parameter('l2')
#x_out = Output('x_out',(Fir(kernel=l1, bias=False)(Cos(theta1))) + (l2 * Cos(theta1 + theta2)))
#y_out = Output('y_out',(Fir(kernel=l1, bias=False)(Sin(theta1))) + (l2 * Sin(theta1 + theta2)))


# Model container
model = Modely('reacher_static', inputs=[theta1, theta2], outputs=[x_out, y_out])

# Objectives
model.minimize('x-error', x_out, x_tip, 'mse')
model.minimize('y-error', y_out, y_tip, 'mse')


#  build the model (one sample of each input: no sample time is needed)
model.build()

#  Data loading (CSV in the folder of this script)

#data_struct =  ['step', 'T1','T2','theta1', 'theta2', 'x_tip', 'y_tip']
data_struct =  ['step', 'T1','T2','theta1', 'theta2', 'x_tip', 'y_tip',
                'thetadot1', 'thetadot2', 'thetaddot1', 'thetaddot2']

data_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'dataset', 'data')

# Load the CSV file
reacher_data = pd.read_csv(
    os.path.join(data_folder, 'reacher_data.csv'),
    sep=';',
    header=None,
    names=data_struct)
#skeeplines = 1

# Split the samples in train, validation and test sets [70, 20, 10]
n_train, n_val = int(0.7 * len(reacher_data)), int(0.2 * len(reacher_data))
train_data = DataLoader(model, source=reacher_data[:n_train])
val_data = DataLoader(model, source=reacher_data[n_train:n_train + n_val])

# Training
train_params = {'epochs': 500, 'batch_size': 128, 'lr': 0.001}
model.train(train_data, val_data=val_data, **train_params)

print(f"Estimated l1 = {l1.value} l2 = {l2.value}")
