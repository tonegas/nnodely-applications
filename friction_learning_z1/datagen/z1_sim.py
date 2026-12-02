"""Z1 simulator for the friction case study: MuJoCo Menagerie's Unitree Z1 with
a known, position-dependent joint friction, driven by a tracking controller.

Model
    The Menagerie z1.xml (assets/unitree_z1, unmodified) with its position
    actuators and keyframe removed: the joints take torques. Armature 0.01
    kg m^2 on every joint (Menagerie's value for the Unitree Go1 and Go2
    actuators; the Z1 file has none). Contacts and joint
    limits are disabled, so the only forces are rigid-body, friction and the
    applied torque. Integrator implicitfast, physics step 0.5 ms.

Friction (ground truth, per joint j)
    f_j = Kv_j dq_j + [Kc_j + (Ks_j - Kc_j) exp(-(dq_j / vs_j)^2)] sign(dq_j)
    Kv_j = Kv0_j m_v(q_j)
    Kc_j = Kc0_j m_c(q_j) + gamma_j |tau_g,j(q)|,  Ks_j = ks_ratio Kc_j
    m(q_j) = 1 + beta sin(2 pi (q_j - lo) / (hi - lo) + phi) over the joint range
    [lo, hi]: a dependence on the joint's own angle. tau_g(q) is the gravity
    torque, the static load of the joint, a function of the whole
    configuration: dry friction grows with the load the gearbox carries
    (Bittencourt and Gunnarsson 2012).
    Viscous: MuJoCo dof_damping (integrated implicitly). Dry: dof_frictionloss
    (a constraint, so it sticks). Both are set from the state before every
    physics step. K0 defaults to Menagerie's own values (damping 1, 2 on joint
    2; frictionloss 1).

Control (1 kHz, the rate of the joint PD in the Z1 drives)
    tau = M(q) ddq_r + h(q, dq) + Kp (q_r - q) + Kd (dq_r - dq), clipped to
    the URDF effort limits. Rigid-body feedforward only: the friction is not
    compensated, so it shows in the data.

Log (100 Hz: one row per instant k, t_k = k dt)
    q, dq: the state at t_k. tau: the mean torque commanded on [t_k, t_k+1)
    (the applied one, unless EpisodeConfig.delay > 0).
    ddq: the mean acceleration (dq_k+1 - dq_k) / dt. grav: the gravity torque
    at q_k (for the friction law). fric: the friction torque at t_k
    (from MuJoCo's passive and constraint forces, so the ground truth, also
    when sticking). q_ref: the reference.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MENAGERIE_XML = ROOT / "assets" / "unitree_z1" / "z1.xml"
N = 6
# Reflected rotor inertia of the joint actuators, kg m^2. The Menagerie Z1 has
# none (it is derived from the URDF); 0.01 is what Menagerie gives the Unitree
# Go1 and Go2 actuators. Without it the wrist (M_66 = 1.8e-4 kg m^2) has a
# friction time constant of 0.2 ms, far below any sampling period.
ARMATURE = 0.01
EFFORT = np.array([30.0, 60.0, 30.0, 30.0, 30.0, 30.0])  # z1_description.urdf
# Excitation range per joint: inside the limits, with a margin.
RANGE = np.array(
    [[-1.5, 1.5], [0.2, 2.6], [-2.6, -0.3], [-1.3, 1.3], [-1.2, 1.2], [-2.0, 2.0]]
)


# ------------------------------------------------------------------ model
def build_model(timestep: float = 5e-4, payload: float = 0.0) -> mujoco.MjModel:
    """The Menagerie Z1, torque-driven, without contacts and joint limits.

    The dry-friction constraint is made stiff (solref time constant 2
    timesteps, MuJoCo's minimum, instead of 0.02 s): above 0.1 rad/s it then
    gives the full friction level, and 80% of it at 0.02 to 0.1 rad/s.

    payload: a point mass (kg) at the flange, 5 cm along the last axis.
    """
    spec = mujoco.MjSpec.from_file(str(MENAGERIE_XML))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for key in list(spec.keys):
        spec.delete(key)
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT
    for joint in spec.joints:
        joint.damping = [0.0, 0.0, 0.0]  # set every step by Friction
        joint.frictionloss = 0.0
        joint.solref_friction = [2 * timestep, 1.0]
        joint.armature = ARMATURE
    if payload > 0:
        body = spec.body("link06").add_body(name="payload", pos=[0.05, 0, 0])
        body.mass = payload
        body.inertia = [1e-6] * 3
        body.explicitinertial = True
    return spec.compile()


# --------------------------------------------------------------- friction
@dataclass
class FrictionParams:
    Kv: list = field(default_factory=lambda: [1.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    Kc: list = field(default_factory=lambda: [1.0] * N)
    ks_ratio: float = 1.5  # Ks = ks_ratio Kc
    vs: list = field(default_factory=lambda: [0.1] * N)  # Stribeck velocity, rad/s
    beta_v: list = field(default_factory=lambda: [0.3] * N)  # position modulation of Kv
    beta_c: list = field(default_factory=lambda: [0.3] * N)  # position modulation of Kc, Ks
    phi_v: list = field(default_factory=lambda: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    phi_c: list = field(default_factory=lambda: [1.5, 2.5, 3.5, 4.5, 5.5, 0.5])
    gamma: list = field(default_factory=lambda: [0.1] * N)  # load dependence of Kc, Ks: + gamma |tau_g|
    scale: float = 1.0  # all friction scaled, for the OOD set


class Friction:
    """The ground-truth friction law, and its application to a MuJoCo model."""

    def __init__(self, params: FrictionParams, model: mujoco.MjModel):
        self.p = params
        self.lo, self.hi = model.jnt_range[:, 0].copy(), model.jnt_range[:, 1].copy()
        self.Kv0 = np.asarray(params.Kv) * params.scale
        self.Kc0 = np.asarray(params.Kc) * params.scale
        self.vs = np.asarray(params.vs)
        self.gamma = np.asarray(params.gamma) * params.scale
        self._model = model
        self._scratch = mujoco.MjData(model)

    def gravity(self, q):
        """The gravity torque at q (the static load of each joint), (6,)."""
        d = self._scratch
        d.qpos[:], d.qvel[:] = q, 0.0
        mujoco.mj_kinematics(self._model, d)
        mujoco.mj_comPos(self._model, d)
        out = np.zeros(self._model.nv)
        mujoco.mj_rne(self._model, d, 0, out)
        return out

    def _mod(self, q, beta, phi):
        x = 2 * np.pi * (q - self.lo) / (self.hi - self.lo) + np.asarray(phi)
        return 1.0 + np.asarray(beta) * np.sin(x)

    def coefficients(self, q, tau_g):
        """Kv(q), Kc(q), Ks(q), each (..., 6); tau_g is the gravity torque at q."""
        kv = self.Kv0 * self._mod(q, self.p.beta_v, self.p.phi_v)
        kc = self.Kc0 * self._mod(q, self.p.beta_c, self.p.phi_c) + self.gamma * np.abs(tau_g)
        return kv, kc, self.p.ks_ratio * kc

    def level(self, q, dq, tau_g):
        """The dry friction level: Coulomb plus the Stribeck bump."""
        _, kc, ks = self.coefficients(q, tau_g)
        return kc + (ks - kc) * np.exp(-((dq / self.vs) ** 2))

    def torque(self, q, dq, tau_g):
        """The friction torque of the law, sign(0) = 0 (no stiction force)."""
        kv, _, _ = self.coefficients(q, tau_g)
        return kv * dq + self.level(q, dq, tau_g) * np.sign(dq)

    def apply(self, model, data):
        tau_g = self.gravity(data.qpos)
        kv, _, _ = self.coefficients(data.qpos, tau_g)
        model.dof_damping[:] = kv
        model.dof_frictionloss[:] = self.level(data.qpos, data.qvel, tau_g)
        return tau_g


# -------------------------------------------------------------- references
class Reference:
    """q_r(t), dq_r(t), ddq_r(t) of a sum of components, analytic."""

    def __call__(self, t):
        raise NotImplementedError


class MultiSine(Reference):
    """Per joint: a sum of sines with random frequencies in [f_min, f_max] and
    random phases, scaled to cover a random part of the excitation range."""

    def __init__(self, rng, duration, f_min=0.05, f_max=1.0, n_sines=5, cover=(0.6, 1.0), vmax=2.0, ranges=RANGE):
        self.f = rng.uniform(f_min, f_max, (N, n_sines))
        self.phase = rng.uniform(0, 2 * np.pi, (N, n_sines))
        amp = 1.0 / self.f  # smaller at high frequency: bounded acceleration
        t = np.arange(0, duration, 1e-2)
        raw = (amp[:, :, None] * np.sin(2 * np.pi * self.f[:, :, None] * t + self.phase[:, :, None])).sum(1)
        half = (ranges[:, 1] - ranges[:, 0]) / 2
        width = half * rng.uniform(*cover, N)  # half-width actually covered
        center = ranges[:, 0] + half + rng.uniform(-1, 1, N) * (half - width)
        lo, hi = raw.min(1), raw.max(1)
        scale = 2 * width / (hi - lo)
        self.gain = scale[:, None] * amp
        self.offset = center - scale * (hi + lo) / 2
        # Slower where the speed would pass vmax (the Z1 limit is 3.14 rad/s).
        w = 2 * np.pi * self.f
        speed = np.abs((self.gain * w * np.cos(w * t[:, None, None] + self.phase)).sum(-1)).max(0)
        shrink = np.minimum(1.0, vmax / speed)
        self.offset = center - (center - self.offset) * shrink
        self.gain = self.gain * shrink[:, None]

    def __call__(self, t):
        w = 2 * np.pi * self.f
        arg = w * t + self.phase
        q = self.offset + (self.gain * np.sin(arg)).sum(1)
        dq = (self.gain * w * np.cos(arg)).sum(1)
        ddq = -(self.gain * w**2 * np.sin(arg)).sum(1)
        return q, dq, ddq


class PointToPoint(Reference):
    """Minimum-jerk moves between random poses, with holds: the shape of the
    public real-robot run (go, hold, return)."""

    def __init__(self, rng, duration, move=(1.0, 3.0), hold=(0.0, 1.5), vmax=2.0, ranges=RANGE):
        self.knots = []  # (t0, t1, q0, q1)
        t, q = 0.0, rng.uniform(ranges[:, 0], ranges[:, 1])
        while t < duration:
            h = rng.uniform(*hold)
            self.knots.append((t, t + h, q, q))
            t += h
            q1 = rng.uniform(ranges[:, 0], ranges[:, 1])
            # A minimum-jerk move peaks at 1.875 |d| / T.
            m = max(rng.uniform(*move), 1.875 * np.abs(q1 - q).max() / vmax)
            self.knots.append((t, t + m, q, q1))
            t, q = t + m, q1

    def __call__(self, t):
        for t0, t1, q0, q1 in self.knots:
            if t < t1:
                break
        T = t1 - t0
        s = np.clip((t - t0) / T, 0, 1) if T > 0 else 1.0
        d = q1 - q0
        p = 10 * s**3 - 15 * s**4 + 6 * s**5
        v = (30 * s**2 - 60 * s**3 + 30 * s**4) / T if T > 0 else 0.0
        a = (60 * s - 180 * s**2 + 120 * s**3) / T**2 if T > 0 else 0.0
        return q0 + d * p, d * v, d * a


class Chirp(Reference):
    """Per joint a sine of linearly rising frequency f0 -> f1 over the episode."""

    def __init__(self, rng, duration, f0=0.05, f1=0.8, cover=(0.4, 0.8), vmax=2.0, ranges=RANGE):
        half = (ranges[:, 1] - ranges[:, 0]) / 2
        self.amp = np.minimum(half * rng.uniform(*cover, N), vmax / (2 * np.pi * f1))
        self.center = ranges[:, 0] + half
        self.phase = rng.uniform(0, 2 * np.pi, N)
        self.f0, self.k = f0, (f1 - f0) / duration

    def __call__(self, t):
        arg = 2 * np.pi * (self.f0 * t + self.k * t**2 / 2) + self.phase
        w = 2 * np.pi * (self.f0 + self.k * t)
        q = self.center + self.amp * np.sin(arg)
        dq = self.amp * w * np.cos(arg)
        ddq = self.amp * (2 * np.pi * self.k * np.cos(arg) - w**2 * np.sin(arg))
        return q, dq, ddq


REFERENCES = {"multisine": MultiSine, "p2p": PointToPoint, "chirp": Chirp}


# ------------------------------------------------------------- simulation
@dataclass
class EpisodeConfig:
    reference: str = "multisine"
    reference_kwargs: dict = field(default_factory=dict)
    duration: float = 20.0
    dt: float = 0.01  # log period
    ctrl_dt: float = 0.001  # control period: the joint PD of the Z1 drives runs at about 1 kHz
    timestep: float = 5e-4  # physics step
    payload: float = 0.0
    kp: list = field(default_factory=lambda: [100.0, 150.0, 100.0, 30.0, 20.0, 20.0])
    kd: list = field(default_factory=lambda: [5.0, 8.0, 5.0, 0.6, 0.5, 0.5])
    delay: int = 0  # control periods between command and application
    friction: FrictionParams = field(default_factory=FrictionParams)


COLUMNS = (
    ["time"]
    + [f"q{i}" for i in range(1, 7)]
    + [f"dq{i}" for i in range(1, 7)]
    + [f"ddq{i}" for i in range(1, 7)]
    + [f"tau{i}" for i in range(1, 7)]
    + [f"fric{i}" for i in range(1, 7)]
    + [f"qref{i}" for i in range(1, 7)]
    + [f"grav{i}" for i in range(1, 7)]
)


def run_episode(cfg: EpisodeConfig, seed: int) -> pd.DataFrame:
    """One episode, logged every cfg.dt (see the module docstring for the
    columns). tau is the mean of the torque commanded over [t_k, t_k+1)
    (applied too, without delay), ddq
    the mean acceleration (dq_k+1 - dq_k) / dt."""
    rng = np.random.default_rng(seed)
    model = build_model(cfg.timestep, cfg.payload)
    data = mujoco.MjData(model)
    friction = Friction(cfg.friction, model)
    ref = REFERENCES[cfg.reference](rng, cfg.duration, **cfg.reference_kwargs)
    kp, kd = np.asarray(cfg.kp), np.asarray(cfg.kd)
    controls = round(cfg.dt / cfg.ctrl_dt)
    substeps = round(cfg.ctrl_dt / cfg.timestep)
    steps = round(cfg.duration / cfg.dt)

    q0, dq0, _ = ref(0.0)
    data.qpos[:], data.qvel[:] = q0, dq0
    pending = [np.zeros(N)] * cfg.delay
    mass = np.zeros((N, N))
    rows = np.zeros((steps + 1, len(COLUMNS)))
    for k in range(steps + 1):
        t_k = k * cfg.dt
        rows[k, 0] = t_k
        rows[k, 1:13] = np.concatenate([data.qpos, data.qvel])
        rows[k, 31:37] = ref(t_k)[0]
        if k == steps:
            break
        commanded = np.zeros(N)
        for c in range(controls):
            q_r, dq_r, ddq_r = ref(t_k + c * cfg.ctrl_dt)
            tau_g = friction.apply(model, data)
            if c == 0:
                rows[k, 37:43] = tau_g
            mujoco.mj_forward(model, data)
            mujoco.mj_fullM(model, data, mass)
            q, dq = data.qpos, data.qvel
            command = mass @ ddq_r + data.qfrc_bias + kp * (q_r - q) + kd * (dq_r - dq)
            command = np.clip(command, -EFFORT, EFFORT)
            pending.append(command)
            tau = pending.pop(0)
            data.qfrc_applied[:] = tau
            if c == 0:
                # The friction at t_k, under the torque then applied.
                mujoco.mj_forward(model, data)
                rows[k, 25:31] = -(data.qfrc_passive + data.qfrc_constraint)
            for _ in range(substeps):
                friction.apply(model, data)
                mujoco.mj_step(model, data)
            # The command is logged, as a robot logs it: with a delay it is
            # not the torque applied yet.
            commanded += command
        rows[k, 19:25] = commanded / controls
        if not np.all(np.isfinite(data.qpos)):
            raise FloatingPointError(f"episode {seed} diverged at t = {t_k:.2f} s")
    rows[:-1, 13:19] = np.diff(rows[:, 7:13], axis=0) / cfg.dt
    return pd.DataFrame(rows[:-1], columns=COLUMNS)


def config_dict(cfg: EpisodeConfig) -> dict:
    return json.loads(json.dumps(asdict(cfg)))
