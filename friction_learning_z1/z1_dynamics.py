"""Rigid-body forward dynamics of the Z1 as a Keras layer, for nnodely's KerasFunction.

JAX backend only (the project's backend): ADAM's JAX implementation computes
M(q) and h(q, dq) of the floating-base model, from the MuJoCo Menagerie Z1
(the simulator's model) or a URDF. The base is fixed, so the joint block is
enough:

    (M_jj + I_a + dt D) ddq = tau - h_j

I_a is the armature (reflected rotor inertia), diagonal and known. D is the
positive part of the diagonal of d(friction)/d(dq), and tau already has the
friction subtracted. With D = 0 this is the plain forward dynamics; with D it
is the acceleration of a linearly implicit Euler step, which keeps the stiff
friction of the light wrist joints stable at dt = 0.01 s (MuJoCo integrates
damping the same way).
"""

from pathlib import Path

import keras

JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
# The model the simulator uses (datagen/z1_sim.py): ADAM reads its kinematics
# and inertias; the rest of the file (actuators, friction) is not read.
MODEL = str(Path(__file__).resolve().parent / "assets" / "unitree_z1" / "z1.xml")
GRAVITY = 9.81  # MuJoCo's default, the simulator's
ARMATURE = 0.01  # reflected rotor inertia, kg m^2, as in datagen/z1_sim.py: known, added to M


def spd_solve(a, b):
    """x with a x = b, for a batch of symmetric positive definite matrices
    a (batch, n, n) and b (batch, n).

    An unrolled Cholesky factorization of elementwise operations: XLA fuses
    it, and every ONNX exporter converts it.
    """
    ops = keras.ops
    n = a.shape[-1]
    lower = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[:, i, j]
            for k in range(j):
                s = s - lower[i][k] * lower[j][k]
            lower[i][j] = ops.sqrt(s) if i == j else s / lower[j][j]
    y = []
    for i in range(n):
        s = b[:, i]
        for k in range(i):
            s = s - lower[i][k] * y[k]
        y.append(s / lower[i][i])
    x = [None] * n
    for i in reversed(range(n)):
        s = y[i]
        for k in range(i + 1, n):
            s = s - lower[k][i] * x[k]
        x[i] = s / lower[i][i]
    return ops.stack(x, axis=-1)


def kindyn(model=MODEL, joints=JOINTS, gravity=GRAVITY):
    """ADAM's JAX KinDynComputations of a MuJoCo XML (loaded as an MjModel) or a URDF."""
    import jax.numpy as jnp
    from adam.jax import KinDynComputations

    description = str(model)
    if description.endswith(".xml"):
        import mujoco

        description = mujoco.MjModel.from_xml_path(description)
    return KinDynComputations(
        description,
        list(joints),
        dtype=jnp.float32,
        gravity=jnp.array([0.0, 0.0, -gravity, 0.0, 0.0, 0.0], dtype=jnp.float32),
    )


@keras.saving.register_keras_serializable(package="friction_z1")
class ForwardDynamics(keras.layers.Layer):
    """ddq = (M_jj(q) + I_a + dt D)^-1 (tau - h_j(q, dq)), on tensors (batch, ..., 6).

    Called on (q, dq, tau), or on (q, dq, tau, D) for the implicit step.
    """

    def __init__(self, model=MODEL, joints=None, dt=0.0, gravity=GRAVITY, armature=ARMATURE, **kwargs):
        super().__init__(**kwargs)
        self.model = str(model)
        self.joints = list(joints or JOINTS)
        self.dt = float(dt)
        self.gravity = float(gravity)
        self.armature = float(armature)
        self._kindyn = None

    def get_config(self):
        return {
            **super().get_config(),
            "model": self.model,
            "joints": self.joints,
            "dt": self.dt,
            "gravity": self.gravity,
            "armature": self.armature,
        }

    def _kd(self):
        # Parsed once per layer, not once per call.
        if self._kindyn is None:
            if keras.backend.backend() != "jax":
                raise NotImplementedError(
                    "ForwardDynamics runs ADAM's JAX implementation: set KERAS_BACKEND=jax."
                )
            self._kindyn = kindyn(self.model, self.joints, self.gravity)
        return self._kindyn

    def compute_output_spec(self, q, dq, tau, damping=None):
        return keras.KerasTensor(tau.shape, dtype=tau.dtype)

    def call(self, q, dq, tau, damping=None):
        import jax.numpy as jnp

        if not all(isinstance(size, int) for size in q.shape):
            # Keras infers the output shape with a symbolic batch, which
            # ADAM's squeeze cannot take: the shape is that of tau.
            return jnp.zeros_like(tau)
        kd = self._kd()
        lead = q.shape[:-1]
        n = q.shape[-1]
        # ADAM takes a batch axis directly (its vmap path fails on jax 0.12).
        q, dq, tau = (jnp.reshape(x, (-1, n)) for x in (q, dq, tau))
        batch = q.shape[0]
        base = jnp.broadcast_to(jnp.eye(4, dtype=q.dtype), (batch, 4, 4))
        eye = jnp.eye(n, dtype=q.dtype)
        # ADAM drops a batch axis of one: reshape restores it.
        mass = jnp.reshape(kd.mass_matrix(base, q), (batch, 6 + n, 6 + n))[:, 6:, 6:]
        mass = mass + self.armature * eye
        if damping is not None:
            # Only the dissipative part goes in the implicit step: a falling
            # (Stribeck) slope would make the matrix indefinite.
            slope = jnp.maximum(jnp.reshape(damping, (-1, n)), 0.0)
            mass = mass + self.dt * slope[:, :, None] * eye
        bias = jnp.reshape(kd.bias_force(base, q, jnp.zeros((batch, 6), q.dtype), dq), (batch, 6 + n))[:, 6:]
        return jnp.reshape(spd_solve(mass, tau - bias), (*lead, n))


@keras.saving.register_keras_serializable(package="friction_z1")
class GravityTorque(keras.layers.Layer):
    """tau_g(q), the gravity torque of the joints, on tensors (batch, ..., 6):
    the static load of each joint, a function of the whole configuration."""

    def __init__(self, model=MODEL, joints=None, gravity=GRAVITY, **kwargs):
        super().__init__(**kwargs)
        self.model = str(model)
        self.joints = list(joints or JOINTS)
        self.gravity = float(gravity)
        self._kindyn = None

    def get_config(self):
        return {**super().get_config(), "model": self.model, "joints": self.joints, "gravity": self.gravity}

    def compute_output_spec(self, q):
        return keras.KerasTensor(q.shape, dtype=q.dtype)

    def call(self, q):
        import jax.numpy as jnp

        if not all(isinstance(size, int) for size in q.shape):
            return jnp.zeros_like(q)  # shape inference, as in ForwardDynamics
        if self._kindyn is None:
            self._kindyn = kindyn(self.model, self.joints, self.gravity)
        lead, n = q.shape[:-1], q.shape[-1]
        q = jnp.reshape(q, (-1, n))
        batch = q.shape[0]
        base = jnp.broadcast_to(jnp.eye(4, dtype=q.dtype), (batch, 4, 4))
        g = jnp.reshape(self._kindyn.gravity_term(base, q), (batch, 6 + n))[:, 6:]
        return jnp.reshape(g, (*lead, n))

