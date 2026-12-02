"""Run many protocol.py runs in parallel, each pinned to its own block of cores.

    python sweep.py calibration         # a named sweep of SWEEPS
    python sweep.py calibration --cores 16

Each run logs to runs/<tag>/seed<k>/log.txt; finished runs (metrics.json
present) are skipped, so a sweep can be resumed.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
MAIN = ["rigid", "pbm_ls", "pbm_g", "msnn_joint", "msnn_load", "msnn_cartesian", "greybox_mlp", "delan", "lstm",
        "node"]

def tuned(model):
    """The tuned settings of a model (hpo.py), or none."""
    f = ROOT / "runs" / "hpo" / model / "best.json"
    return json.loads(f.read_text())["overrides"] if f.exists() else {}


SEEDS = [0, 1, 2, 3, 4]


def _main():
    return [(m, s, {**tuned(m), "tag": f"main_{m}"}) for m in MAIN for s in SEEDS]


def _ablation():
    """Friction terms x scheduling, on the tuned msnn_load settings."""
    base = {k: v for k, v in tuned("msnn_load").items()}
    jobs = []
    for terms in ("none", "viscous", "coulomb", "stribeck"):
        for sched in ("global", "joint", "load", "cartesian"):
            if terms == "none" and sched != "global":
                continue
            over = {**base, "terms": terms, "scheduling": sched, "tag": f"abl_{terms}_{sched}"}
            if sched == "cartesian":
                over["n_centers"] = 2
            if terms == "none":
                over.update(kind="fixed")
            jobs += [("msnn_load", s, over) for s in SEEDS[:3]]
    return jobs


def _fractions():
    jobs = []
    for m in ("pbm_ls", "msnn_load", "greybox_mlp", "delan", "lstm"):
        for frac in (0.1, 0.25, 0.5, 0.75):
            jobs += [(m, s, {**tuned(m), "fraction": frac, "tag": f"frac{int(frac * 100):03d}_{m}"}) for s in SEEDS]
    return jobs  # 100%: the main runs


def _sensitivity():
    base = tuned("msnn_load")
    jobs = []
    for n in (2, 3, 4, 5, 6):
        jobs += [("msnn_load", s, {**base, "n_centers": n, "tag": f"sens_centers{n}"}) for s in SEEDS[:3]]
    for a in (10.0, 20.0, 50.0, 100.0, 200.0):
        jobs += [("msnn_load", s, {**base, "alpha": a, "tag": f"sens_alpha{int(a)}"}) for s in SEEDS[:3]]
    for method in ("euler", "rk4"):  # explicit schemes; expected to diverge on the stiff wrist
        jobs += [("msnn_load", 0, {**base, "method": method, "tag": f"sens_method_{method}"})]
    for scale in (0.1, 10.0):  # initialization: all coefficients x0.1 or x10
        jobs += [("msnn_load", s, {**base, "init_scale": scale, "tag": f"sens_init{scale:g}"}) for s in SEEDS[:3]]
    for h in (0, 10, 20, 50, 100):  # 0: one-step training only
        over = {**base, "horizon": max(h, 1), "tag": f"sens_horizon{h:03d}"}
        if h == 0:
            over["epochs2"] = 0
        jobs += [("msnn_load", s, over) for s in SEEDS[:3]]
    return jobs


def _stress():
    """Sensor noise in training (evaluated on clean data), and a wrong
    rigid-body model (masses, inertias, CoM off by up to 10% / 20%)."""
    jobs = []
    for m in ("pbm_ls", "msnn_load", "greybox_mlp", "delan", "lstm"):
        for level in (1.0, 3.0):
            jobs += [(m, s, {**tuned(m), "noise": level, "tag": f"noise{int(level)}_{m}"}) for s in SEEDS[:3]]
    for m in ("pbm_ls", "msnn_load", "greybox_mlp"):
        for p in (10, 20):
            jobs += [(m, s, {**tuned(m), "dyn_model": f"assets/perturbed/z1_p{p}.xml", "tag": f"urdf{p}_{m}"})
                     for s in SEEDS[:3]]
    return jobs


def _node():
    """The neural ODE baseline, added after the first round: its main runs and
    its rows of the data-fraction and noise studies."""
    t = tuned("node")
    jobs = [("node", s, {**t, "tag": "main_node"}) for s in SEEDS]
    for frac in (0.1, 0.25, 0.5, 0.75):
        jobs += [("node", s, {**t, "fraction": frac, "tag": f"frac{int(frac * 100):03d}_node"}) for s in SEEDS]
    for level in (1.0, 3.0):
        jobs += [("node", s, {**t, "noise": level, "tag": f"noise{int(level)}_node"}) for s in SEEDS[:3]]
    return jobs


def _sensitivity2():
    """Second round of sensitivity on msnn_load: center placement, number of load
    centers, and a residual network on the structured friction."""
    base = tuned("msnn_load")
    jobs = []
    for placement in ("quantile", "limits"):  # "range" is the main run
        jobs += [("msnn_load", s, {**base, "placement": placement, "tag": f"sens_place_{placement}"})
                 for s in SEEDS[:3]]
    for n in (2, 3, 4):
        jobs += [("msnn_load", s, {**base, "n_load": n, "tag": f"sens_load{n}"}) for s in SEEDS[:3]]
    for width in (8, 16, 32):  # 0 is the main run
        jobs += [("msnn_load", s, {**base, "residual": width, "tag": f"sens_residual{width:02d}"}) for s in SEEDS[:3]]
    return jobs


SWEEPS = {
    # one full run of every main model: epochs and time per model
    "calibration": lambda: [(m, 0, {}) for m in MAIN],
    "calibration2": lambda: [(m, 0, {"tag": f"cal2_{m}"}) for m in MAIN if m not in ("rigid", "pbm_ls")],
    "main": _main,
    "ablation": _ablation,
    "fractions": _fractions,
    "sensitivity": _sensitivity,
    "stress": _stress,
    "node": _node,
    "sensitivity2": _sensitivity2,
}


def run_dir(model, seed, overrides):
    return ROOT / "runs" / overrides.get("tag", model) / f"seed{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep", choices=list(SWEEPS))
    ap.add_argument("--cores", type=int, default=16, help="cores per run")
    args = ap.parse_args()
    jobs = [j for j in SWEEPS[args.sweep]() if not (run_dir(*j) / "metrics.json").exists()]
    slots = list(range(os.cpu_count() // args.cores))
    running, t0 = {}, time.time()
    print(f"{len(jobs)} runs, {len(slots)} at a time, {args.cores} cores each", flush=True)
    while jobs or running:
        while jobs and slots:
            model, seed, over = jobs.pop(0)
            slot = slots.pop(0)
            out = run_dir(model, seed, over)
            out.mkdir(parents=True, exist_ok=True)
            cmd = ["taskset", "-c", f"{slot * args.cores}-{(slot + 1) * args.cores - 1}", PY, "protocol.py",
                   "--model", model, "--seed", str(seed)]
            for k, v in over.items():
                cmd += ["--set", f"{k}={v if isinstance(v, str) else json.dumps(v)}"]
            log = open(out / "log.txt", "w")
            running[subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)] = (slot, out, log)
        for proc in list(running):
            if proc.poll() is not None:
                slot, out, log = running.pop(proc)
                log.close()
                slots.append(slot)
                status = "ok" if proc.returncode == 0 and (out / "metrics.json").exists() else f"FAILED ({proc.returncode})"
                print(f"[{(time.time() - t0) / 60:6.1f} min] {out.relative_to(ROOT)}: {status}", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    sys.exit(main())
