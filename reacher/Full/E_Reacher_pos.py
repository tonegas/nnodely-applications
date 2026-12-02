""""
Complete one input: torques output: positions under nnodely platform
import sys
nnodely_path = "/Users/zahra/Documents/Mojtaba/Python_libs/nnodely"

if nnodely_path not in sys.path:
    sys.path.insert(0, nnodely_path)

import nnodely  # o qualunque modulo ti serve da lì
"""


# dont remove this:
# export PYTHONPATH="/Users/zahra/Documents/Mojtaba/Python_libs/nnodely:$PYTHONPATH"

import sys
import os
sys.path.append(os.getcwd())
#sys.path.append("/Users/zahra/Documents/Mojtaba/Python_libs/nnodely")

# nnodely 2.0 runs on Keras 3: choose the backend before nnodely is imported ("jax" or "torch").
os.environ.setdefault("KERAS_BACKEND", "jax")

import pandas as pd
from nnodely import *
import keras  # imported after nnodely, which keeps the computation on the CPU

set_seed(0)
dt = 0.02  # sample time consistent with CSV

#  Neural model to estimate l1 and l2

# Inputs from dataset, one sample each
theta1_data = Input('theta1_data', tw=1)
theta2_data = Input('theta2_data', tw=1)
x_tip_data  = Input('x_tip_data', tw=1)
y_tip_data  = Input('y_tip_data', tw=1)
T1_data     = Input('T1_data', tw=1)
T2_data     = Input('T2_data', tw=1)
thetadot1_data  = Input('thetadot1_data', tw=1)
thetadot2_data  = Input('thetadot2_data', tw=1)
#thetaddot1_data = Input('thetaddot1_data', tw=1)
#thetaddot2_data = Input('thetaddot2_data', tw=1)

# the derivative of a signal over a window of samples:
#DerivativeStep(dt=dt)(x)



m  = Parameter('m', value=.03)
#m= 1.6
#l = Parameter('l', value=.01)

#m = 1.555
l = .1
ml2= m * l**2   # m * l^2
l1= l
l2 = .11

theta1_d = theta1_data
theta2_d = theta2_data
#theta2_d =    Fir(kernel=Parameter(value=[[1.0]]), bias=False)(theta2_data)
#-
thetadot1_d = thetadot1_data
#thetadot1_d = Fir(kernel=Parameter(value=[[1.0]]), bias=False)(thetadot1_data)
#-
thetadot2_d = thetadot2_data
#thetadot2_d = Fir(kernel=Parameter(value=[[1.0]]), bias=False)(thetadot2_data)
#-
#thetaddot1_d = thetaddot1_data
#thetaddot2_d = thetaddot2_data

T1_d = T1_data * .055 #/ 200 # *200
#T1_d = Fir(kernel=Parameter(value=[[.055]]), bias=False)(T1_data)
T2_d = T2_data * .064 #/ 200 # *200
#T2_d = Fir(kernel=Parameter(value=[[.055]]), bias=False)(T2_data)


thetaddot1 = (   (
   12 * (-7 * T1_d + 7 * T2_d + 6 * T2_d * Cos(theta2_d))
 + 6 * ml2 * (-3 * Sin(2 * theta2_d) * (thetadot1_d * thetadot1_d)
 + - 7 * Sin(theta2_d) * ((thetadot1_d + thetadot2_d) * (thetadot1_d + thetadot2_d)))
) / (ml2 * (-115 + 18 * Cos(2 * theta2_d))))


thetaddot2 = ( (
   6 * (2 * (7 * T1_d - 26 * T2_d + 6 * (T1_d - 2 * T2_d) * Cos(theta2_d))
 + ml2 * ((26 * Sin(theta2_d) + 6 * Sin(2 * theta2_d)) * (thetadot1_d * thetadot1_d)
 + 2 * (7 * Sin(theta2_d) + 3 * Sin(2 * theta2_d)) * thetadot1_d * thetadot2_d
 + (7 * Sin(theta2_d) + 3 * Sin(2 * theta2_d)) * (thetadot2_d * thetadot2_d)))
) / (ml2 * (-115 + 18 * Cos(2 * theta2_d))))


Cs0  = 0 * theta1_d # Parameter('Cs0', value=0)
Cs1  = 1# Parameter('Cs1', value=1)
Cs2  = 1# Parameter('Cs2', value=1)
Cs3  = 0# Parameter('Cs3', value=0)


# The velocities are integrated from the previous ones, and fed back as the velocities of the next step
thetadot1_bef = thetadot1_data.feedback(Cs0 + ( IntegrateStep(method="euler", dt=dt)(thetadot1_data, thetaddot1))) #trapezoidal
thetadot2_bef = thetadot2_data.feedback(IntegrateStep(method="euler", dt=dt)(thetadot2_data, thetaddot2)) # euler

# The angles are integrated from the previous ones with the new velocities, and fed back as well
theta1_bef = theta1_data.feedback(IntegrateStep(method="euler", dt=dt)(theta1_data, thetadot1_bef)) #trapezoidal
theta2_bef = theta2_data.feedback(IntegrateStep(method="euler", dt=dt)(theta2_data, thetadot2_bef)) # euler


#K1 = Parameter('K1', value=1)
#thetadot2_bef = K1 * thetadot2_bef1

theta1 = Output('theta1', theta1_bef)
theta2 = Output('theta2', theta2_bef)

x_out = Output('x_out',(l1 * Cos(theta1_bef)) + (l2 * Cos(theta1_bef + theta2_bef)))
y_out = Output('y_out',(l1 * Sin(theta1_bef)) + (l2 * Sin(theta1_bef + theta2_bef)))



# Model container: one step of the model, and its rollout
model_step = Modely('reacher_position', inputs=[T1_data, T2_data, theta1_data, theta2_data, thetadot1_data, thetadot2_data],
                    outputs=[theta1, theta2, x_out, y_out])
model = model_step.loop()



# Objectives: the fingertip position at the end of each step against the one measured at the next sample
model.minimize('x-error', 'x_out', Input('x_tip_target', seq=-1, tw=(0, 1)), 'mse')
model.minimize('y-error', 'y_out', Input('y_tip_target', seq=-1, tw=(0, 1)), 'mse')


#  build the model (the time step dt is given to the integrators)
model.build()

#  Data loading (CSV in the folder of this script)


data_struct =  ['step', 'T1_data','T2_data','theta1_data', 'theta2_data',
 'x_tip_data', 'y_tip_data', 'thetadot1_data', 'thetadot2_data',
  'thetaddot1_data', 'thetaddot2_data']
# the targets read the columns of the fingertip position
target_struct = {'x_tip_target': 'x_tip_data', 'y_tip_target': 'y_tip_data'}



data_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'dataset', 'data')

# Load the CSV file
reacher_data = pd.read_csv(
    os.path.join(data_folder, 'reacher_data.csv'),
    sep=';',
    header=None,
    names=data_struct)
#skeeplines = 1

# Training on rollouts of 10 steps, with the splits [70, 20, 10]
train_params = {'epochs': 0, 'batch_size': 128, 'lr': 0.01}
n_train, n_val = int(0.7 * len(reacher_data)), int(0.2 * len(reacher_data))
# rollouts of 20 steps, one every 18 samples: DataLoader(..., seq_length=20, step=18)
train_data = DataLoader(model, source=reacher_data[:n_train], format=target_struct, seq_length=10)
val_data = DataLoader(model, source=reacher_data[n_train:n_train + n_val], format=target_struct, seq_length=10)
# step 18:it restarts 18 steps later so faster

if train_params['epochs'] > 0:  # nnodely 2.0 trains at least one epoch: 0 skips the training
    model.train(train_data, val_data=val_data, **train_params)


##########################
########################################################################

##########################
#   PREDICTION + PLOTS   #
##########################

import numpy as np
import matplotlib.pyplot as plt


# 1) Choose how many time-steps you want to see in the plot
WINDOW = 2000  # or 500, 1000, etc.

# 2) Take a window of samples from dataset, rolled out as one sequence
sample = DataLoader(model, source=reacher_data[:WINDOW], format=target_struct, seq_length="full").get_samples(1)

# 3) Run model to get predictions on that window
result = model(sample)

# 4) Convert to numpy arrays and flatten (each prediction is compared with the sample after its step)

y1_true = np.array(sample['theta1_data']).reshape(-1)[1:]
y1_pred = result['theta1'].reshape(-1)
y2_true = np.array(sample['theta2_data']).reshape(-1)[1:]
y2_pred = result['theta2'].reshape(-1)

x_ft_true = np.array(sample['x_tip_target']).reshape(-1)
x_ft_pred = result['x_out'].reshape(-1)
y_ft_true = np.array(sample['y_tip_target']).reshape(-1)
y_ft_pred = result['y_out'].reshape(-1)

# 5) Make sure all series have the same length
N = min(len(y2_true), len(y2_pred), len(y1_pred), len(y1_true), len(x_ft_pred), len(y_ft_true))
N = N // 4

y1_true = y1_true[:N]
y1_pred = y1_pred[:N]
y2_true = y2_true[:N]
y2_pred = y2_pred[:N]
y_ft_pred = y_ft_pred[:N]
x_ft_pred =  x_ft_pred[:N]
y_ft_true = y_ft_true[:N]
x_ft_true =  x_ft_true[:N]

x = np.arange(N)

'''
# ---- Plot for theta2 ----
plt.figure()
plt.plot(x, y2_true, label='theta2_data (true)')
plt.plot(x, y2_pred, '--', label='theta2 (pred)')
plt.xlabel('sample index')
plt.ylabel('theta2')
plt.legend()
plt.title('theta2: true vs predicted')
plt.grid(True)


# ---- Plot for theta1 ----
plt.figure()
plt.plot(x, y1_true, label='theta1_data (true)')
plt.plot(x, y1_pred, '--', label='theta1 (pred)')
plt.xlabel('sample index')
plt.ylabel('theta1')
plt.legend()
plt.title('theta1: true vs predicted')
plt.grid(True)


# ---- Plot for pos x ----
plt.figure()
plt.plot(x, x_ft_true, label='True fingertip x')
plt.plot(x, x_ft_pred, '--', label='Predicted fingertip x')
plt.xlabel('sample index')
plt.ylabel('x')
plt.legend()
plt.title('x: true vs predicted')
plt.grid(True)


# ---- Plot for pos y ----
plt.figure()
plt.plot(x, y_ft_true, label='True fingertip y')
plt.plot(x, y_ft_pred, '--', label='Predicted fingertip y')
plt.xlabel('sample index')
plt.ylabel('y')
plt.legend()
plt.title('y: true vs predicted')
plt.grid(True)

plt.show()
'''

'''
# ---- Plot for theta2 & theta1 (subplots) ----
plt.figure()
plt.subplot(2, 1, 1)
plt.plot(x, y2_true, color='k', label='theta2_data (true)')
plt.plot(x, y2_pred, '-.', color='r', label='theta2 (pred)')
plt.xlabel('sample index', fontsize=14)
plt.ylabel('theta2', fontsize=14)
plt.legend(fontsize=12)
plt.title('theta2: true vs predicted', fontsize=16)
plt.grid(True)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.subplot(2, 1, 2)
plt.plot(x, y1_true, color='k', label='theta1_data (true)')
plt.plot(x, y1_pred, '-.', color='r', label='theta1 (pred)')
plt.xlabel('sample index', fontsize=14)
plt.ylabel('theta1', fontsize=14)
plt.legend(fontsize=12)
plt.title('theta1: true vs predicted', fontsize=16)
plt.grid(True)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.tight_layout()

# ---- Plot for pos x & pos y (subplots) ----
plt.figure()
plt.subplot(2, 1, 1)
plt.plot(x, x_ft_true, color='k', label='True fingertip x')
plt.plot(x, x_ft_pred, '-.', color='r', label='Predicted fingertip x')
plt.xlabel('sample index', fontsize=14)
plt.ylabel('x', fontsize=14)
plt.legend(fontsize=12)
plt.title('x: true vs predicted', fontsize=16)
plt.grid(True)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.subplot(2, 1, 2)
plt.plot(x, y_ft_true, color='k', label='True fingertip y')
plt.plot(x, y_ft_pred, '-.', color='r', label='Predicted fingertip y')
plt.xlabel('sample index', fontsize=14)
plt.ylabel('y', fontsize=14)
plt.legend(fontsize=12)
plt.title('y: true vs predicted', fontsize=16)
plt.grid(True)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

plt.tight_layout()
plt.show()
'''


# ---- One figure with 4 subplots: theta2, theta1, pos x, pos y ----
fig_all = plt.figure(figsize=(10, 5))

# 1) theta2
plt.subplot(2, 2, 1)
plt.plot(x, y2_true, color='k', linewidth=2, label=r'$\theta_2$ (Reference)')
plt.plot(x, y2_pred, '-.', color='r', label=r'$\theta_2$ (pred)')
plt.xlabel('Time step')
plt.ylabel(r'$\theta_2$')
plt.legend()
plt.title(r'$\theta_2$: Reference vs Predicted')
plt.grid(True)

# 2) theta1
plt.subplot(2, 2, 2)
plt.plot(x, y1_true, color='k', linewidth=2, label=r'$\theta_1$ (Reference)')
plt.plot(x, y1_pred, '-.', color='r', label=r'$\theta_1$ (pred)')
plt.xlabel('Time step')
plt.ylabel(r'$\theta_1$')
plt.legend()
plt.title(r'$\theta_1$: Reference vs Predicted')
plt.grid(True)

# 3) fingertip x
plt.subplot(2, 2, 3)
plt.plot(x, x_ft_true, color='k', linewidth=2, label='Reference fingertip x')
plt.plot(x, x_ft_pred, '-.', color='r', label='Predicted fingertip x')
plt.xlabel('Time step')
plt.ylabel('x')
plt.legend()
plt.title('x: Reference vs Predicted')
plt.grid(True)

# 4) fingertip y
plt.subplot(2, 2, 4)
plt.plot(x, y_ft_true, color='k', linewidth=2, label='Reference fingertip y')
plt.plot(x, y_ft_pred, '-.', color='r', label='Predicted fingertip y')
plt.xlabel('Time step')
plt.ylabel('y')
plt.legend()
plt.title('y: Reference vs Predicted')
plt.grid(True)

plt.tight_layout()

# save the combined figure
fig_all.savefig(os.path.join(os.path.dirname(os.path.realpath(__file__)), 'Reacher_all.pdf'), bbox_inches='tight')
fig_all.savefig(os.path.join(os.path.dirname(os.path.realpath(__file__)), 'reacher_all_true_vs_pred.png'), dpi=300, bbox_inches='tight')

plt.show()










