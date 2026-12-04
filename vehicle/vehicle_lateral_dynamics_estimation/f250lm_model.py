"""MSNN for the lateral dynamics of the Ferrari 250 LM, written with nnodely 2.0.

    centres()      operating points of the local models
    build_step()   one prediction step: FIR filters, fuzzy activations, local models, integration of the yaw angle

Inputs: handwheel angle delta [deg], speed vx [m/s], longitudinal acceleration ax [m/s^2].
Output: yaw rate Omega [deg/s], integrated (trapezoidal rule) into the yaw angle psi [deg].
78 learnable parameters: 3 FIR filters of 10 taps + 12 local models x 4 parameters.

Training, evaluation and plots: train.py, evaluate.py, plot_trajectory.py.
"""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")  # computational backend used by nnodely (jax, torch or tensorflow)
import numpy as np
from nnodely import Fir, Fuzzify, Input, Integrate, LocalModel, Modely, Output, Parameter, TimeSelect, Triangular


DT = 0.05                                  # sampling time [s] (20 Hz)
P = 10                                     # memory: the last P samples of each input (0.5 s)
CENTRES = {"delta": 3, "vx": 2, "ax": 2}   # centres per scheduling variable: 3 x 2 x 2 = 12 local models


def centres(info):
    """Operating points of the local models: uniform over the data ranges (symmetric in delta and ax).
    With data_info.csv: delta in {-85, 0, 85} deg, vx in {12.5, 65} m/s, ax in {-5, 5} m/s^2."""
    a = min(-info["ax_min"], info["ax_max"])
    span = {"delta": (-info["delta_max"], info["delta_max"]), "vx": (info["vx_min"], info["vx_max"]), "ax": (-a, a)}
    return {k: np.linspace(lo, hi, CENTRES[k]).tolist() for k, (lo, hi) in span.items()}


def build_step(info):
    """One prediction step k -> k+1: yaw rate from the input histories, yaw angle by integration."""
    # Input histories (the last P samples), read from the csv columns of the same name
    steer = Input("handwheelAngle", tw=P)  # [deg]
    vx = Input("vxCG", tw=P)               # [m/s]
    ax = Input("axCG", tw=P)               # [m/s^2]
    c = centres(info)

    # One FIR filter per input: the dynamic responses delta^d, vx^d, ax^d
    # (initial weights: decaying exponential, newest sample 1, oldest e^-3)
    fir0 = np.exp(-3 * (1 - np.arange(P) / (P - 1)))[:, None].tolist()
    firs = [Fir(kernel=Parameter(f"Fir_{k}", value=fir0), bias=False)(s)
            for k, s in (("steer", steer), ("vx", vx), ("ax", ax))]

    # Activations: triangular memberships of the current samples delta[k], vx[k], ax[k];
    # beyond the outer centres the memberships saturate (bounds=True)
    mu = [Fuzzify(c[k], function=Triangular, bounds=True)(TimeSelect(-1)(s))
          for k, s in (("delta", steer), ("vx", vx), ("ax", ax))]

    # Local model of cell (i, j, l): affine in the dynamic responses, written around the centre of the cell
    def cell(idx):
        i, j, l = idx
        d, v, a = Input("d", tw=1), Input("v", tw=1), Input("a", tw=1)   # placeholders for delta^d, vx^d, ax^d
        k1, k2, k3, k4 = [Parameter(f"k{n}_{i}{j}{l}", value=[1.0e-5]) for n in (1, 2, 3, 4)]
        y = k1 + k2 * (d - c["delta"][i]) + k3 * (v - c["vx"][j]) + k4 * (a - c["ax"][l])
        return Modely(f"cell_{i}{j}{l}", inputs=[d, v, a], outputs=[Output(f"r_{i}{j}{l}", y)])

    # Yaw rate: sum of the local models weighted by the activations of their cells
    rate = LocalModel(input_function=cell, name="understeer")(firs, mu)

    # Yaw angle: trapezoidal integration of the yaw rate. Initial condition: yaw angle and yaw rate measured at the first
    # step of each prediction window (Integrate reads only that first step; then it keeps its own state)
    yaw0, rate0 = Input("yawAngle", tw=1), Input("yawRate", tw=1)
    yaw = Integrate(dt=DT, method="trapezoidal", init=yaw0, init_rate=rate0, name="yaw")(rate)
    return Modely("msnn", inputs=[steer, vx, ax, yaw0, rate0],
                  outputs=[Output("yaw_rate", rate), Output("yaw_angle", yaw)])
