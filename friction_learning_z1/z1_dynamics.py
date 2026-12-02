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


def _dense(layer, h):
    """A Dense layer applied with an explicit (1, units) bias and matmuls: the
    jax2onnx tracer (used by nnodely's ONNX export) does not broadcast the
    rank-1 bias inside jax.jvp, and ONNX Runtime rejects the batched einsums."""
    import jax.numpy as jnp

    return layer.activation(jnp.matmul(h, layer.kernel.value) + jnp.reshape(layer.bias.value, (1, -1)))


def _matvec(a, v):
    """(batch, n, n) @ (batch, n) -> (batch, n)."""
    import jax.numpy as jnp

    return jnp.matmul(a, v[:, :, None])[:, :, 0]


@keras.saving.register_keras_serializable(package="friction_z1")
class DeLaNDynamics(keras.layers.Layer):
    """Deep Lagrangian Network (Lutter et al., 2019): the rigid-body dynamics
    learned from data instead of read from the robot's description.

        M(q) = L(q) L(q)^T,  L lower triangular with a positive diagonal
        V(q)  the potential energy
        tau = M ddq + dM/dt dq - 1/2 d(dq^T M dq)/dq + dV/dq

    L and V are small networks of q; the Coriolis and gravity terms are their
    derivatives, by JAX autodiff. Same interface as ForwardDynamics: called on
    (q, dq, tau) or (q, dq, tau, D), D the friction slope of the implicit step.
    """

    def __init__(self, hidden=64, dt=0.0, n=6, **kwargs):
        super().__init__(**kwargs)
        self.hidden, self.dt, self.n = int(hidden), float(dt), int(n)
        h = self.hidden
        self.trunk = [keras.layers.Dense(h, activation="softplus"), keras.layers.Dense(h, activation="softplus")]
        # The diagonal starts near 0.3 (softplus(-1) + ...): the order of the
        # Z1 joint inertias with armature.
        self.diag = keras.layers.Dense(self.n, bias_initializer=keras.initializers.Constant(-1.0))
        self.off = keras.layers.Dense(self.n * (self.n - 1) // 2, kernel_initializer="zeros")
        self.potential = [keras.layers.Dense(h, activation="softplus"), keras.layers.Dense(h, activation="softplus"),
                          keras.layers.Dense(1)]

    def get_config(self):
        return {**super().get_config(), "hidden": self.hidden, "dt": self.dt, "n": self.n}

    def build(self, *shapes):
        x = (None, self.n)
        for layer in self.trunk:
            layer.build(x)
            x = (None, self.hidden)
        self.diag.build(x)
        self.off.build(x)
        x = (None, self.n)
        for layer in self.potential:
            layer.build(x)
            x = (None, layer.units)
        self.built = True

    def compute_output_spec(self, q, dq, tau, damping=None):
        return keras.KerasTensor(tau.shape, dtype=tau.dtype)

    def _mass(self, q):
        import jax.numpy as jnp

        h = q
        for layer in self.trunk:
            h = _dense(layer, h)
        n = self.n
        rows, cols = jnp.tril_indices(n, -1)
        L = jnp.zeros((q.shape[0], n, n), q.dtype)
        L = L.at[:, jnp.arange(n), jnp.arange(n)].set(keras.ops.softplus(_dense(self.diag, h)) + 1e-3)
        L = L.at[:, rows, cols].set(_dense(self.off, h))
        return L @ jnp.swapaxes(L, 1, 2)

    def _energy(self, q):
        h = q
        for layer in self.potential:
            h = _dense(layer, h)
        return h[:, 0]

    def call(self, q, dq, tau, damping=None):
        import jax
        import jax.numpy as jnp

        if not all(isinstance(size, int) for size in q.shape):
            return jnp.zeros_like(tau)  # shape inference, as in ForwardDynamics
        lead, n = q.shape[:-1], q.shape[-1]
        q, dq, tau = (jnp.reshape(x, (-1, n)) for x in (q, dq, tau))
        mass, mass_dot = jax.jvp(self._mass, (q,), (dq,))  # dM/dt = dM/dq . dq
        quad = jax.grad(lambda q_: 0.5 * jnp.sum(dq * _matvec(self._mass(q_), dq)))(q)
        gravity = jax.grad(lambda q_: jnp.sum(self._energy(q_)))(q)
        bias = _matvec(mass_dot, dq) - quad + gravity
        if damping is not None:
            slope = jnp.maximum(jnp.reshape(damping, (-1, n)), 0.0)
            mass = mass + self.dt * slope[:, :, None] * jnp.eye(n, dtype=q.dtype)
        return jnp.reshape(spd_solve(mass, tau - bias), (*lead, n))


@keras.saving.register_keras_serializable(package="friction_z1")
class NeuralODE(keras.layers.Layer):
    """Neural ODE baseline (Chen et al., 2018), in second-order form: the
    acceleration is a network of the state and the torque,

        ddq = MLP(q, dq, tau),   dq/dt = ddq,  dq/dt... integrated by the
        step of Z1 (semi-implicit Euler or RK4).

    No physics: no robot description, no friction structure. Inputs and
    output are standardized with the training statistics (fixed, saved with
    the layer). Same interface as ForwardDynamics; the friction slope of the
    implicit step is ignored (there is no friction term to linearize).
    """

    def __init__(self, hidden=128, depth=2, x_mean=None, x_std=None, y_mean=None, y_std=None, n=6, **kwargs):
        super().__init__(**kwargs)
        self.hidden, self.depth, self.n = int(hidden), int(depth), int(n)
        self.x_mean = list(x_mean) if x_mean is not None else [0.0] * (3 * self.n)
        self.x_std = list(x_std) if x_std is not None else [1.0] * (3 * self.n)
        self.y_mean = list(y_mean) if y_mean is not None else [0.0] * self.n
        self.y_std = list(y_std) if y_std is not None else [1.0] * self.n
        self.net = [keras.layers.Dense(self.hidden, activation="tanh") for _ in range(self.depth)]
        self.out = keras.layers.Dense(self.n)

    def get_config(self):
        return {**super().get_config(), "hidden": self.hidden, "depth": self.depth, "n": self.n,
                "x_mean": self.x_mean, "x_std": self.x_std, "y_mean": self.y_mean, "y_std": self.y_std}

    def build(self, *shapes):
        x = (None, 3 * self.n)
        for layer in self.net:
            layer.build(x)
            x = (None, self.hidden)
        self.out.build(x)
        self.built = True

    def compute_output_spec(self, q, dq, tau, damping=None):
        return keras.KerasTensor(tau.shape, dtype=tau.dtype)

    def call(self, q, dq, tau, damping=None):
        x = keras.ops.concatenate([q, dq, tau], axis=-1)
        h = (x - keras.ops.convert_to_tensor(self.x_mean, x.dtype)) / keras.ops.convert_to_tensor(self.x_std, x.dtype)
        for layer in self.net:
            h = layer(h)
        return self.out(h) * keras.ops.convert_to_tensor(self.y_std, x.dtype) + \
            keras.ops.convert_to_tensor(self.y_mean, x.dtype)
