import os
import numpy as np

# nnodely 2.0 runs on Keras 3: choose the backend before nnodely is imported ("jax" or "torch").
os.environ.setdefault("KERAS_BACKEND", "jax")

from nnodely import *
import keras  # imported after nnodely, which keeps the computation on the CPU

# Create nnodely structure
workspace = os.path.dirname(os.path.realpath(__file__))  # the folder of this script

# Dimensions of the layers
n  = 25
na = 21

# Negative exponential initialization of the FIR filters, 0.002 at the current sample
negexp = 0.002 * np.exp(-3 * (1 - np.arange(n) / (n - 1))).reshape(n, 1)

#Create neural model inputs, with the window of samples each one reads
velocity = Input('vel', tw=1)
brake = Input('brk', tw=n)
gear = Input('gear', tw=1)
torque = Input('trq', tw=n)
altitude = Input('alt', dim=na, tw=1)
acc = Input('acc', tw=1)

# Create neural network relations
# (the air drag weight and bias start uniform in [0, 1), as in nnodely 1.x: the learning rate is small for larger ones)
uniform_init = keras.initializers.RandomUniform(0.0, 1.0)
air_drag_force = Linear(features=1, kernel=uniform_init, bias=uniform_init)(velocity**2)
breaking_force = -ReLU()(Fir(kernel=Parameter(value=negexp), bias=False)(brake))
gravity = Parameter('gravity', value=np.zeros((na, 1)))
gravity_force = Linear(features=1, kernel=gravity, bias=False)(altitude)
gravity_force = KerasFunction(keras.layers.Dropout(0.1))(gravity_force)  # dropout of the Linear output, during training
# 6 rectangular functions on the gears 2 to 7 (bounds=True: the outer ones stay at 1 beyond the outer centers)
fuzzi_gear = Fuzzify(centers=[2, 3, 4, 5, 6, 7], function='Rectangular', bounds=True)(gear)
local_model = LocalModel(input_function=lambda cell: Fir(kernel=Parameter(value=negexp), bias=False))
engine_force = local_model(torque, fuzzi_gear)

# Create neural network output
out = Output('accelleration', air_drag_force+breaking_force+gravity_force+engine_force)

# Add the neural model to the nnodely structure and build the model
vehicle = Modely('acc', inputs=[velocity, brake, gear, torque, altitude], outputs=[out])
def rmse(target, prediction):
    return keras.ops.sqrt(keras.ops.mean(keras.ops.square(prediction - target)))
vehicle.minimize('acc_error', out, acc, loss=rmse)
# Weight decay of 0.1 on the gravity weights, as an L2 penalty: 0.1/2 * sum(gravity**2)
vehicle.minimize('gravity_decay', gravity, 0.0, loss='mse', gain=0.1 / 2 * na)
vehicle.build()

# Load the training and the validation dataset
data_struct = {'alt': [f'alt{i}' for i in range(1, na + 1)]}  # the other inputs read the column of their name
data_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)),'dataset','trainingset')
trainingset = DataLoader(vehicle, source=data_folder, format=data_struct)
data_folder = os.path.join(os.path.dirname(os.path.realpath(__file__)),'dataset','validationset')
validationset = DataLoader(vehicle, source=data_folder, format=data_struct)

# Filter the data
def filter_function(sample):
   return np.all(sample['vel'] >= 1.).tolist()
training_samples = trainingset.as_dict()
keep = [filter_function({key: value[i] for key, value in training_samples.items()}) for i in range(len(trainingset))]
trainingset = DataLoader(vehicle, source={key: value[keep] for key, value in training_samples.items()}, windowed=True)
print(trainingset)

# Neural network train, keeping the weights of the epoch with the lowest validation error
optimizer_kwargs = {'weight_decay': 0.00001}
training_params = {'epochs':150, 'batch_size':128, 'lr':0.00003}
train_result = vehicle.train(trainingset, val_data=validationset, shuffle=True, optimizer_kwargs=optimizer_kwargs,
                             early_stopping={'monitor': 'val_loss_acc_error', 'patience': training_params['epochs'],
                                             'restore_best_weights': True},
                             **training_params)
for dataset in (trainingset, validationset):
    result = vehicle.validate(dataset, verbose=True)
    print('RMSE of the acceleration:', result.signals['acc_error'].rmse())
result.plot(show=True, history=train_result)
vehicle.save(os.path.join(workspace, 'net'))
vehicle.export_onnx(os.path.join(workspace, 'onnx'), filename='net')

# Check the exported ONNX model against the model on one validation sample
sample = validationset.get_samples(1)
model_inputs = {name: sample[name] for name in ('vel', 'brk', 'gear', 'trq', 'alt')}
onnx_out = Modely.run_onnx(os.path.join(workspace, 'onnx', 'net.onnx'), model_inputs, return_dict=True)
print('Acceleration from the model:', vehicle(model_inputs)['accelleration'].ravel(),
      'from the ONNX model:', onnx_out['accelleration'].ravel()) #type: ignore
