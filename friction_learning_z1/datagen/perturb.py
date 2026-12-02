"""Perturbed Z1 descriptions for the model-error stress test: the learned
model's rigid-body part (ADAM) reads a Z1 whose link masses, inertias and
centers of mass are off, while the data comes from the true one.

    python perturb.py        # writes assets/perturbed/z1_p10.xml and z1_p20.xml

Every link: mass, and its inertia as a whole, each scaled by (1 + e), e uniform in
[-level, level], independently; the center of mass moved by up to level x 2 cm
along each axis. Seeded, so the files are reproducible.
"""

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "assets" / "unitree_z1" / "z1.xml"
OUT = ROOT / "assets" / "perturbed"


def perturbed(level: float, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(str(SOURCE))
    spec.meshdir = "../unitree_z1/assets"  # relative to assets/perturbed
    for body in spec.bodies:
        if body.name in ("world", "") or body.mass <= 0:
            continue
        body.mass = body.mass * (1 + rng.uniform(-level, level))
        body.inertia = np.asarray(body.inertia) * (1 + rng.uniform(-level, level))
        body.ipos = np.asarray(body.ipos) + rng.uniform(-1, 1, 3) * level * 0.02
    return spec.to_xml()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for level in (0.1, 0.2):
        path = OUT / f"z1_p{int(level * 100)}.xml"
        path.write_text(perturbed(level))
        m0, m1 = mujoco.MjModel.from_xml_path(str(SOURCE)), mujoco.MjModel.from_xml_path(str(path))
        print(f"{path.name}: masses {np.round(m1.body_mass[1:] / m0.body_mass[1:] - 1, 3)}")
