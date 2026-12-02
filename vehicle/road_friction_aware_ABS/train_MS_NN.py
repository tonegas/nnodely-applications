'''
  __  __ ____        _   _ _   _    _____ ____      _    ___ _   _ ___ _   _  ____
 |  \/  / ___|      | \ | | \ | |  |_   _|  _ \    / \  |_ _| \ | |_ _| \ | |/ ___|
 | |\/| \___ \ _____|  \| |  \| |    | | | |_) |  / _ \  | ||  \| || ||  \| | |  _
 | |  | |___) |_____| |\  | |\  |    | | |  _ <  / ___ \ | || |\  || || |\  | |_| |
 |_|  |_|____/      |_| \_|_| \_|    |_| |_| \_\/_/   \_\___|_| \_|___|_| \_|\____|


This script implements and trains the model-structured neural networks (MS-NNs) proposed in the paper titled:
"A Road Friction-Aware Anti-Lock Braking System Based on Model-Structured Neural Networks"

27/01/2025 -- Mattia Piccinini, Matteo Zumerle, Johannes Betz, Gastone Pietro Rosati Papini
'''

# ----------------------------------------------------------
# initial setup
# ----------------------------------------------------------

# import the necessary libraries
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
plt.rc('text', usetex=True)
plt.rc('font', family='serif', size=18)

# import the nnodely library (nnodely 2.0 runs on Keras 3: the backend is chosen before nnodely is imported)
os.environ.setdefault("KERAS_BACKEND", "jax")
from nnodely import *
import keras  # imported after nnodely, which keeps the computation on the CPU

# set a random seed for reproducibility
random_seed = 10
set_seed(random_seed)

# ----------------------------------------------------------
# training dataset selection
# ----------------------------------------------------------

# define the road condition to be used for training, and the corresponding dataset:
# possible options are: 'dry', 'wet', 'snow', 'ice'
dataset_select = 'ice'

# check if the dataset_select is valid
if dataset_select not in ['dry', 'wet', 'snow', 'ice']:
    print(f"Invalid dataset selection: {dataset_select}")
    sys.exit()

# folder containing the datasets
dataset_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)),'datasets',f'data_{dataset_select}_noise')

# load the training datasets:
# dataset obtained by controlling the vehicle speed with a PID controller
train_data_speed_control = pd.read_csv(os.path.join(dataset_folder,f'{dataset_select}_noise.csv'))
# dataset obtained by controlling the throttle/brake pedals directly
train_data_pedal_control = pd.read_csv(os.path.join(dataset_folder,f'{dataset_select}_pedal_noise.csv'))

# folder to save the model
path_folder_save = os.path.join(os.path.dirname(os.path.realpath(__file__)),'trained_models',f'{dataset_select}_road')

# ----------------------------------------------------------
# build the MS-NN's internal architecture
# ----------------------------------------------------------

# -------------------------------
# hyperparameters
# -------------------------------

# sampling time of the dataset: the input windows are counted in samples
sample_time = 0.05  # [s]

# number of samples in the input windows (for the past engine torque/brake pedal values, up to current time step)
n = 10

# number of neurons in the fully connected layers of the data-driven part of the MS-NN
w = int(n/2)

# define the needed signals, with the window of samples each one reads
speed        = Input('speed', tw=1)           # vehicle speed (input)
brake_pedal  = Input('brake_pedal', tw=n)     # brake pedal (input)
motor_torque = Input('motor_torque', tw=n)    # motor torque (input)
accel        = Input('acc', tw=1)             # longitudinal acceleration (output)

# -------------------------------
# model-based part of the MS-NN
# -------------------------------

# create the function computing the longitudinal acceleration with the model-based part
def acc_model_based(Ty1,Ty2,v, mass,Kd,Cv,Cr):
    # function inputs:
    # Ty1,Ty2,v --> front and rear wheel torques and vehicle speed

    # learnable parameters:
    # ma,,Kd,Cv,Cr --> vehicle mass, aero drag, linear drag and rolling resistance coefficients

    # non-trainable parameters
    r1 = r2   = 0.2286     # [m] front and rear wheel radii
    Iw1 = Iw2 = 0.5225796  # [kg*m^2] front and rear wheel inertias
    g_acc     = 9.81       # [m/s^2] gravity acceleration

    # function output: longitudinal acceleration, computed using the Newton's vehicle dynamics laws
    return ((1.0/mass)*((Ty1/r1) + (Ty2/r2) - Kd * v**2 - Cv * v) - Cr*g_acc)/(1.0 + (2.0/mass)*((Iw1/r1**2.0)+(Iw2/r2**2.0)))

# -------------------------------
# neuro-fuzzy part of the MS-NN
# -------------------------------

# local neuro-fuzzy models to estimate the wheel torques induced by the motor torque
center_vector_torque = [0, 50, 100]        # centers of the activation (or membership) functions, in % of the maximum torque
max_torque = max(np.max(train_data_speed_control['motor_torque']).item(), np.max(train_data_pedal_control['motor_torque']).item())  # maximum torque value
scaling_factor_torque = (max_torque/100)   # scaling factor for the torque values
# fuzzyfication of the motor torque, with triangular activation (or membership) functions. The activation function's input is a window of n past samples of the motor torque
# (bounds=True: the outer functions stay at 1 beyond the outer centers)
fuz_tor = Fuzzify(centers=([x * scaling_factor_torque for x in center_vector_torque]), function='Triangular', bounds=True)(motor_torque)
# FIR filter (i.e., fully-connected layer) used as a local model to estimate the wheel torque induced by the motor torque. The FIR's input is a window of n past samples of the motor torque
loc_tor = LocalModel(output_function=lambda cell: Fir(bias=False))(motor_torque,fuz_tor)

# local neuro-fuzzy models to estimate the wheel torques induced by the brake pedal
center_vector_brake  = [0, 10, 50, 100]  # centers of the activation (or membership) functions, in % of the maximum brake pedal value
max_brake = max(np.max(train_data_speed_control['brake_pedal']).item(), np.max(train_data_pedal_control['brake_pedal']).item())  # maximum brake pedal value
scaling_factor_brake = (max_brake/100)   # scaling factor for the brake pedal values
# fuzzyfication of the brake pedal, with triangular activation (or membership) functions. The activation function's input is a window of n past samples of the brake pedal
fuz_brake = Fuzzify(centers=([x * scaling_factor_brake for x in center_vector_brake]), function='Triangular', bounds=True)(brake_pedal)
# FIR filter (i.e., fully-connected layer) used as a local model to estimate the wheel torque induced by the brake pedal. The FIR's input is a window of n past samples of the brake pedal
loc_brake = LocalModel(output_function=lambda cell: Fir(bias=False))(brake_pedal,fuz_brake) # mettere brake_pedal

# compute the resulting wheel torques
# front wheel torques (braking torque only)
Ty1 = loc_brake
# rear wheel torques (braking torque + motor torque)
Ty2 = loc_brake + loc_tor

# The model-based part, written with the streams and four learnable parameters (initialized uniform in [0, 1))
mass, Kd, Cv, Cr = (Parameter(name, initializer=keras.initializers.RandomUniform(0.0, 1.0)) for name in ('mass', 'Kd', 'Cv', 'Cr'))
model_based_out = acc_model_based(Ty1,Ty2,speed, mass,Kd,Cv,Cr)

# -------------------------------
# data-driven part of the MS-NN
# -------------------------------
# data-driven layers to estimate the effects of the aero drag and linear drag forces
air_drag_data_driven     = Linear(features=1)(speed**2)  # simple linear (aka fully-connected) layer to estimate the aero drag force
linear_speed_data_driven = Linear(features=1)(speed)     # simple linear (aka fully-connected) layer to estimate the linear drag force

# negative exponential initialization of the FIR filters of the data-driven part
negexp = np.exp(-3 * (1 - np.arange(n) / (n - 1))).reshape(n, 1).repeat(w, axis=1)

# data-driven layers to estimate the effects of the braking forces, by processing a past window of brake pedal values
braking_force_data_driven_layer_1 = -ReLU()(Fir(features=w, kernel=Parameter(value=0.01 * negexp), bias=False)(brake_pedal))
braking_force_data_driven_layer_2 = Tanh(braking_force_data_driven_layer_1)
braking_force_data_driven = Linear(features=1)(braking_force_data_driven_layer_2)

# data-driven layers to estimate the effects of the engine force, by processing a past window of motor torque values
engine_force_step_data_driven_layer_1 = Fir(features=w, kernel=Parameter(value=1 * negexp), bias=False)(motor_torque)
engine_force_step_data_driven_layer_2 = Tanh(engine_force_step_data_driven_layer_1)
motor_force_data_driven = Linear(features=1, bias=False)(engine_force_step_data_driven_layer_2)

# the output of the data-driven part is the sum of the outputs of the single layers, to comply with the additivity of forces in the Newton's vehicle dynamics laws
data_driven_out = (air_drag_data_driven + linear_speed_data_driven + braking_force_data_driven + motor_force_data_driven)

# -------------------------------
# overall output of the MS-NN
# -------------------------------

# the overall output combines the model-based and data-driven parts
out = Output('acceleration',  (model_based_out + data_driven_out)/2)

# create a model with the nnodely library
MS_NN = Modely('acc', inputs=[speed, brake_pedal, motor_torque], outputs=[out])

# add a loss function to minimize the error between the output of the MS-NN and the actual recorded longitudinal acceleration
def rmse(target, prediction):
    return keras.ops.sqrt(keras.ops.mean(keras.ops.square(prediction - target)))
MS_NN.minimize('acc_error', out, accel, loss=rmse)

# build the model
MS_NN.build()

# -------------------------------
# load the training dataset
# -------------------------------

# define the structure of the dataset (columns of the csv files to be loaded)
data_struct = {'brake_pedal': 1, 'speed': 3, 'acc': 4, 'motor_torque': 9}

# load the dataset
dataset = DataLoader(MS_NN, source=dataset_folder, format=data_struct)

# -------------------------------
# train the MS-NN
# ------------------------------

train_result = MS_NN.train(dataset, shuffle=True, epochs=800, batch_size=128, lr=0.005)

# save the trained model
MS_NN.save(os.path.join(path_folder_save, 'net'))

# show the results on the training dataset and the loss curve
with plt.rc_context({'text.usetex': False}):
    MS_NN.validate(dataset, verbose=True).plot(show=True, history=train_result)
