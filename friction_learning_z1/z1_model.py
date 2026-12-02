"""Z1 dynamics with learned joint friction, on nnodely 2.

tau_eff = tau - f(q, dq),  ddq = FD(q, dq, tau_eff),  FD from ADAM (z1_dynamics).

Friction of joint j, in each scheduling cell c (membership mu_c):

    f_j = sum_c mu_c [ Kv_c dq + tanh(alpha dq) (Kc_c + (Ks_c - Kc_c) exp(-(w_c dq)^2)) ]

with w_c = 1 / v_s, the inverse Stribeck velocity. Every coefficient is the
softplus of a free Parameter, so it stays positive.

Scheduling (the cells):
    global     one cell per joint
    joint      the joint's own angle, centers per joint
    load       the joint's own angle x the joint's load |tau_g,j(q)|, the
               gravity torque from ADAM: a function of the whole configuration
               (joints without load use their angle only)
    cartesian  the product of the angles of all six joints

terms = "mlp" is the grey-box baseline: f_j = MLP_j(q, dq_j), two tanh layers.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from nnodely import (
    Abs,
    Concatenate,
    Exp,
    Fuzzify,
    Gradient,
    Input,
    KerasFunction,
    Linear,
    LocalModel,
    Modely,
    Ode,
    Output,
    Parameter,
    Select,
    Softplus,
    Tanh,
)

from z1_dynamics import ARMATURE, GRAVITY, MODEL, DeLaNDynamics, ForwardDynamics, GravityTorque, NeuralODE

N_JOINTS = 6
TERMS = {
    "none": (),
    "viscous": ("Kv",),
    "coulomb": ("Kv", "Kc"),
    "stribeck": ("Kv", "Kc", "Ks", "w"),
    "mlp": (),  # grey-box: a small network per joint (see Friction.mlp)
}
INIT = {"Kv": 1.0, "Kc": 0.5, "Ks": 0.8, "w": 10.0}


def inverse_softplus(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > 20, x, np.log(np.expm1(np.maximum(x, 1e-6))))


@dataclass
class FrictionConfig:
    terms: str = "stribeck"  # a key of TERMS
    scheduling: str = "joint"  # global, joint, load, cartesian
    centers: list = field(default_factory=lambda: [[-1.0, 1.0]] * N_JOINTS)  # angle centers per joint
    load_centers: list = field(default_factory=lambda: [None] * N_JOINTS)  # |tau_g| centers per joint, or None
    alpha: float = 50.0  # slope of the smoothed sign
    hidden: int = 32  # "mlp": width of the two hidden layers
    residual: int = 0  # width of a residual network per joint added to the structured friction (0: none)


def centers_from_data(sims, n, placement="range", model=MODEL):
    """n angle centers per joint.

    "range" (default): evenly spaced over the 2nd to 98th percentile of the
    training positions. "quantile": at evenly spaced quantiles of the training
    positions (denser where the data is). "limits": evenly spaced over the
    joint limits of the robot description (no data used)."""
    q = np.concatenate([s["q"] for s in sims])
    if placement == "range":
        lo, hi = np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)
        return [np.linspace(lo[j], hi[j], n).round(4).tolist() for j in range(N_JOINTS)]
    if placement == "quantile":
        pct = np.linspace(2, 98, n)
        return [np.percentile(q[:, j], pct).round(4).tolist() for j in range(N_JOINTS)]
    if placement == "limits":
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(model))
        rng = m.jnt_range[:N_JOINTS]
        return [np.linspace(rng[j, 0], rng[j, 1], n).round(4).tolist() for j in range(N_JOINTS)]
    raise ValueError(f"placement is range, quantile or limits, got {placement!r}")


def load_centers_from_data(sims, n, min_load=0.5):
    """n load centers per joint, from 0 to the 98th percentile of |tau_g| in
    training; None for a joint whose load stays under min_load (Nm)."""
    g = np.abs(np.concatenate([s["grav"] for s in sims]))
    top = np.percentile(g, 98, axis=0)
    return [np.linspace(0.0, top[j], n).round(4).tolist() if top[j] >= min_load else None for j in range(N_JOINTS)]


class Friction:
    """Parameters and layers of the friction model, made once and applied
    wherever the dynamics are evaluated."""

    def __init__(self, config: FrictionConfig, init=None, model=MODEL):
        self.config = config
        init = {**INIT, **(init or {})}
        terms = TERMS[config.terms]
        angle = [len(c) for c in config.centers]
        load = [len(c) if c else 1 for c in config.load_centers]
        self.cells = {
            "global": [1] * N_JOINTS,
            "joint": angle,
            "load": [a * b for a, b in zip(angle, load)],
            "cartesian": [int(np.prod(angle))] * N_JOINTS,
        }[config.scheduling]
        # Free Parameters; the coefficients are their softplus.
        self.params = [
            {
                t: Parameter(f"{t}_{j + 1}", value=np.full(s, inverse_softplus(init[t])), dim=s, tw=1)
                for t in terms
            }
            for j, s in enumerate(self.cells)
        ]
        self.fuzzify = [
            Fuzzify(centers=c, function="Triangular", bounds=True, name=f"mu_{j + 1}")
            for j, c in enumerate(config.centers)
        ]
        self.fuzzify_load = [
            Fuzzify(centers=c, function="Triangular", bounds=True, name=f"mu_load_{j + 1}") if c else None
            for j, c in enumerate(config.load_centers)
        ]
        self.gravity = KerasFunction(GravityTorque(model)) if config.scheduling == "load" else None
        if config.terms == "mlp":
            # f_j = MLP_j(q, dq_j): it reads dq_j alone, so the gradient of
            # the sum of the f_j along dq is the diagonal slope.
            h = config.hidden
            self.mlp = [
                (Linear(features=h, name=f"mlp{j + 1}_1"), Linear(features=h, name=f"mlp{j + 1}_2"),
                 Linear(features=1, name=f"mlp{j + 1}_out"))
                for j in range(N_JOINTS)
            ]
        if config.residual:
            # A residual network per joint, r_j(q, dq_j), added to the
            # structured friction; its output layer starts at zero, so the
            # model starts as the structured one.
            h = config.residual
            self.res = [
                (Linear(features=h, name=f"res{j + 1}_1"), Linear(features=h, name=f"res{j + 1}_2"),
                 Linear(features=1, kernel="zeros", name=f"res{j + 1}_out"))
                for j in range(N_JOINTS)
            ]
        self.local = [
            LocalModel(self._cell(j), vectorized=True, name=f"friction_{j + 1}")
            for j in range(N_JOINTS)
        ]
        self.dlocal = [
            LocalModel(self._cell(j, slope=True), vectorized=True, name=f"dfriction_{j + 1}")
            for j in range(N_JOINTS)
        ]

    def coefficient(self, j, term):
        """The stream of a coefficient of joint j (positive)."""
        return Softplus()(self.params[j][term])

    def values(self):
        """The current coefficients, {term: (6 joints, cells)} (a list per joint)."""
        soft = lambda x: np.logaddexp(0.0, x)  # noqa: E731
        return {
            t: [soft(np.asarray(self.params[j][t].value)).ravel() for j in range(N_JOINTS)]
            for t in TERMS[self.config.terms]
        }

    def assign(self, j, term, values):
        """Set a coefficient of joint j (values > 0, one per cell); after build."""
        raw = inverse_softplus(np.broadcast_to(values, (self.cells[j],)))
        self.params[j][term].param.assign(raw.reshape(1, -1).astype(np.float32))

    def _cell(self, j, slope=False):
        """The friction of every cell of joint j, or its slope d f / d dq."""
        alpha = self.config.alpha
        terms = TERMS[self.config.terms]

        def cells(inputs):
            v = inputs[0]
            kv = self.coefficient(j, "Kv")
            if "Kc" not in terms:
                return kv * v if not slope else kv + 0.0 * v
            kc = self.coefficient(j, "Kc")
            sign = Tanh()(alpha * v)
            level = kc
            if "Ks" in terms:
                ks, w = self.coefficient(j, "Ks"), self.coefficient(j, "w")
                w_v = w * v
                bump = Exp()(-(w_v * w_v))
                level = level + (ks - kc) * bump
            if not slope:
                return kv * v + sign * level
            d = kv + alpha * (1.0 - sign * sign) * level
            if "Ks" in terms:
                d = d - 2.0 * sign * (ks - kc) * w * w_v * bump
            return d

        return cells

    def activations(self, q):
        """The memberships of each joint's cells."""
        sched = self.config.scheduling
        if sched == "global":
            return [None] * N_JOINTS
        mu = [self.fuzzify[j](Select(j)(q)) for j in range(N_JOINTS)]
        if sched == "joint":
            return [[m] for m in mu]
        if sched == "cartesian":
            return [mu] * N_JOINTS
        g = self.gravity(q)
        return [
            [mu[j], self.fuzzify_load[j](Abs()(Select(j)(g)))] if self.fuzzify_load[j] else [mu[j]]
            for j in range(N_JOINTS)
        ]

    def _mlp(self, q, dq, layers=None):
        out = []
        for j, (l1, l2, l3) in enumerate(layers or self.mlp):
            x = Concatenate()([q, Select(j)(dq)])
            out.append(l3(Tanh()(l2(Tanh()(l1(x))))))
        return Concatenate()(out)

    def __call__(self, q, dq, slope=False):
        """The friction torques (dim 6), or their slopes d f_j / d dq_j.
        For "mlp", q and dq must be the model's Inputs (the slope is a
        Gradient with respect to dq)."""
        if self.config.terms == "mlp":
            f = self._mlp(q, dq)
            return Gradient(wrt=dq)(f) if slope else f
        if not TERMS[self.config.terms]:
            return None
        acts = self.activations(q)
        local = self.dlocal if slope else self.local
        torques = []
        for j in range(N_JOINTS):
            v = Select(j)(dq)
            if acts[j] is None:
                torques.append(self._cell(j, slope)([v]))
            else:
                torques.append(local[j]([v], acts[j]))
        f = Concatenate()(torques)
        if self.config.residual:
            r = self._mlp(q, dq, self.res)
            f = f + (Gradient(wrt=dq)(r) if slope else r)
        return f

    def model(self, name="friction"):
        """A model of the friction alone: f from q, dq."""
        q, dq = Input("q", dim=N_JOINTS, tw=1), Input("dq", dim=N_JOINTS, tw=1)
        dq_only = self.config.scheduling == "global" and self.config.terms != "mlp" and not self.config.residual
        inputs = [dq] if dq_only else [q, dq]
        return Modely(name, inputs=inputs, outputs=[Output("f", self(q, dq))])


class Z1:
    """The step of the Z1 dynamics: states q, dq (dim 6), input tau.

    rigid "adam": the rigid-body dynamics from the robot's description (ADAM);
    "delan": learned by a Deep Lagrangian Network (z1_dynamics.DeLaNDynamics);
    "node": a neural ODE, ddq = MLP(q, dq, tau), no physics (z1_dynamics.NeuralODE;
    use it with friction terms "none").

    method "implicit" (default): semi-implicit Euler with the friction
    linearized implicitly, as MuJoCo integrates damping,
        (M + dt D) ddq = tau - h - f,  dq+ = dq + dt ddq,  q+ = q + dt dq+.
    "euler", "midpoint", "heun", "rk4": the explicit Ode step.
    """

    def __init__(self, friction: FrictionConfig, dt=0.01, method="implicit", model=MODEL, gravity=GRAVITY,
                 armature=ARMATURE, rigid="adam", delan_hidden=64, node_hidden=128, node_depth=2, node_stats=None):
        self.dt, self.method = dt, method
        self.friction_model = model
        self.friction = Friction(friction, model=model)
        if rigid == "delan":
            # One layer, so the plain and the implicit dynamics share its weights.
            self.delan = DeLaNDynamics(hidden=delan_hidden, dt=dt)
            self.fd = self.fd_implicit = KerasFunction(self.delan)
        elif rigid == "node":
            self.node = NeuralODE(hidden=node_hidden, depth=node_depth, **(node_stats or {}))
            self.fd = self.fd_implicit = KerasFunction(self.node)
        else:
            self.fd = KerasFunction(ForwardDynamics(model, gravity=gravity, armature=armature))
            self.fd_implicit = KerasFunction(ForwardDynamics(model, dt=dt, gravity=gravity, armature=armature))

    def ddq(self, q, dq, tau, implicit=False):
        f = self.friction(q, dq)
        if f is None:
            return self.fd([q, dq, tau])
        if implicit:
            return self.fd_implicit([q, dq, tau - f, self.friction(q, dq, slope=True)])
        return self.fd([q, dq, tau - f])

    def accel_model(self, name="z1_accel", implicit=False):
        """One-step model: ddq from measured q, dq, tau."""
        q, dq, tau = (Input(n, dim=N_JOINTS, tw=1) for n in ("q", "dq", "tau"))
        ddq = self.ddq(q, dq, tau, implicit)
        return Modely(name, inputs=[q, dq, tau], outputs=[Output("ddq", ddq)])

    def rollout_model(self, name="z1"):
        """q, dq advanced one step, rolled out by model.loop()."""
        q, dq, tau = (Input(n, dim=N_JOINTS, tw=1) for n in ("q", "dq", "tau"))
        if self.method == "implicit":
            dq_next = dq + self.dt * self.ddq(q, dq, tau, implicit=True)
            q_next = q + self.dt * dq_next
        else:
            q_next, dq_next = Ode(
                lambda q_, dq_, tau_: (dq_, self.ddq(q_, dq_, tau_)),
                [q, dq],
                dt=self.dt,
                method=self.method,
                args=(tau,),
            )
        return Modely(
            name,
            inputs=[q, dq, tau],
            outputs=[Output("q_next", q.feedback(q_next)), Output("dq_next", dq.feedback(dq_next))],
        )


COLS = {
    "q": [f"q{i}" for i in range(1, 7)],
    "dq": [f"dq{i}" for i in range(1, 7)],
    "ddq": [f"ddq{i}" for i in range(1, 7)],
    "tau": [f"tau{i}" for i in range(1, 7)],
    "fric": [f"fric{i}" for i in range(1, 7)],
    "grav": [f"grav{i}" for i in range(1, 7)],
}


def load_sims(files):
    """One dict of (T, 6) arrays per CSV file."""
    sims = []
    for f in files:
        df = pd.read_csv(f)
        sims.append({k: df[c].to_numpy(np.float32) for k, c in COLS.items() if c[0] in df})
    return sims


DATA = Path(__file__).resolve().parent / "data"


def sim_files(folder, pattern="ep_*.csv"):
    """The episodes of a set (a name in data/, or a folder), in seed order."""
    folder = Path(folder)
    if not folder.is_absolute() and not folder.exists():
        folder = DATA / folder
    return sorted(folder.glob(pattern), key=lambda p: int(p.stem.split("_")[-1]))


def one_step_data(sims):
    return [{k: s[k] for k in ("q", "dq", "tau", "ddq")} for s in sims]


def rollout_data(sims):
    """States and input at step k, the measured states at k + 1 as targets."""
    return [
        {
            "q": s["q"][:-1],
            "dq": s["dq"][:-1],
            "tau": s["tau"][:-1],
            "q_meas": s["q"][1:],
            "dq_meas": s["dq"][1:],
        }
        for s in sims
    ]
