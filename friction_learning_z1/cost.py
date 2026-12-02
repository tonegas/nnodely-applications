"""Computational cost: parameters, training time, inference time
and memory of every model, ONNX Runtime against Keras, and how inference
scales with the number of friction cells and the rollout horizon.

    python cost.py              # main_* runs (else cal2_*); writes runs/cost.json, runs/cost.md

Each measurement runs in a process of its own, pinned to 8 cores, so peak
memory is per model. Every model is timed compiled (jax.jit, as in
deployment); times are the median of 20 calls after 3 warm-up calls, and the
first call (tracing and XLA compilation) is reported apart.
"""

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
MODELS = ["pbm_ls", "pbm_g", "msnn_joint", "msnn_load", "msnn_cartesian", "greybox_mlp", "delan", "lstm", "node"]
CORES = "0-7"


def timed(f, n=20, warm=3):
    for _ in range(warm):
        f()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    return 1e3 * sorted(t)[len(t) // 2]


def compiled(fn, out):
    """fn jit-compiled, called to completion; stores the compile time (s)."""
    import jax

    jf = jax.jit(fn)

    def call(x):
        return jax.block_until_ready(jf(x))

    def first(x):
        t0 = time.perf_counter()
        call(x)
        out.setdefault("compile_s", time.perf_counter() - t0)
        return call
    return first


def measure(run_dir, horizons=(1, 100), batches=(1, 256), onnx=True):
    """Inference times (ms) of a saved run; this runs in its own process."""
    os.environ.setdefault("KERAS_BACKEND", "jax")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import nnodely  # noqa: F401
    import keras
    import numpy as np

    import z1_dynamics  # noqa: F401  (registers the layers)
    from z1_model import load_sims, sim_files

    run_dir = Path(run_dir)
    sim = load_sims(sim_files("test"))[0]
    out = {}
    if (run_dir / "lstm.keras").exists():
        net = keras.saving.load_model(run_dir / "lstm.keras")
        f = compiled(lambda x: net(x), out)
        for H in horizons:
            for B in batches:
                x = [np.zeros((B, 12), np.float32), np.zeros((B, H, 6), np.float32)]
                call = f(x)
                out[f"keras_H{H}_B{B}"] = timed(lambda: call(x))
        return out
    from nnodely import Modely

    model = Modely.load(str(run_dir / "model"))
    model.build()
    f = compiled(lambda x: model(x)["q_next"], out)
    for H in horizons:
        for B in batches:
            idx = np.arange(H)
            x = {k: np.broadcast_to(sim[k][idx][None, :, None, :], (B, H, 1, 6)).astype(np.float32).copy()
                 for k in ("q", "dq", "tau")}
            call = f(x)
            out[f"keras_H{H}_B{B}"] = timed(lambda: call(x))
    if onnx:
        try:
            measure_onnx(model, run_dir, sim, out)
        except Exception as e:  # noqa: BLE001  (reported in the table)
            out["onnx_error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200]}"
    return out


def measure_onnx(model, run_dir, sim, out):
    import numpy as np

    H, B = 100, 1
    tmp = ROOT / "out" / "cost_onnx"
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model.export_onnx(str(tmp), filename=run_dir.parent.name, batch_size=B, seq=H)
    out["onnx_export_s"] = time.perf_counter() - t0
    import onnxruntime as ort

    sess = ort.InferenceSession(str(tmp / f"{run_dir.parent.name}.onnx"))
    x = {i.name: np.broadcast_to(sim[i.name][:H][None, :, None, :], (B, H, 1, 6)).astype(np.float32).copy()
         for i in sess.get_inputs()}
    out[f"onnx_H{H}_B{B}"] = timed(lambda: sess.run(None, x))


def measure_fresh(scheduling, n_centers, horizons):
    """Inference times of an untrained MSNN of a given size (scaling)."""
    os.environ.setdefault("KERAS_BACKEND", "jax")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import nnodely  # noqa: F401
    import keras
    import numpy as np

    from protocol import RunConfig, build
    from z1_model import load_sims, sim_files

    train = load_sims(sim_files("train")[:4])
    cfg = RunConfig.for_model("msnn_load" if scheduling == "load" else "msnn_cartesian", n_centers=n_centers)
    z = build(cfg, train)
    sim = z.rollout_model("scale").loop()
    sim.build()
    s = train[0]
    out = {"cells": sum(z.friction.cells), "parameters": sum(c * 4 for c in z.friction.cells)}
    f = compiled(lambda x: sim(x)["q_next"], out)
    for H in horizons:
        x = {k: s[k][:H][None, :, None, :].astype(np.float32) for k in ("q", "dq", "tau")}
        call = f(x)
        out[f"keras_H{H}_B1"] = timed(lambda: call(x))
    return out


def child(args):
    kind = args[0]
    res = measure(args[1]) if kind == "run" else measure_fresh(args[1], int(args[2]), [10, 100, 500])
    res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print("RESULT " + json.dumps(res))


def call(*args):
    p = subprocess.run(["taskset", "-c", CORES, PY, __file__, "--child", *args], cwd=ROOT,
                       capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": (p.stderr or p.stdout).strip().splitlines()[-1][:300]}


def find(model):
    for tag in (f"main_{model}", f"cal2_{model}", model):
        runs = sorted((ROOT / "runs" / tag).glob("seed*/metrics.json"))
        if runs:
            return tag, [r.parent for r in runs]
    return None, []


def main():
    rows, report = [], {"models": {}, "scaling": {}}
    for model in MODELS:
        tag, runs = find(model)
        if not runs:
            continue
        ms = [json.loads((r / "metrics.json").read_text()) for r in runs]
        res = call("run", str(runs[0]))
        res.update(tag=tag, parameters=ms[0].get("parameters"),
                   train_min=sum(m["train_seconds"] for m in ms) / len(ms) / 60)
        report["models"][model] = res
        print(model, res, flush=True)
    for sched, sizes in (("load", (2, 3, 4, 5, 6)), ("cartesian", (2, 3))):
        for n in sizes:
            res = call("fresh", sched, str(n))
            report["scaling"][f"{sched}_{n}"] = res
            print(sched, n, res, flush=True)
    (ROOT / "runs" / "cost.json").write_text(json.dumps(report, indent=1))
    table(report)


def table(report):
    """runs/cost.md from the measurements (``cost.py --table`` rewrites it from runs/cost.json)."""
    f = lambda v: "-" if v is None else ((f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}") if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| model | params | train (min) | compile (s) | step, B=1 (ms) | 1 s rollout, B=1 (ms) | "
             "1 s rollout, B=256 (ms) | ONNX 1 s rollout, B=1 (ms) | peak memory (MB) |", "|" + "---|" * 9]
    for model, r in report["models"].items():
        lines.append(f"| {model} | {f(r.get('parameters'))} | {f(r.get('train_min'))} | {f(r.get('compile_s'))} | "
                     f"{f(r.get('keras_H1_B1'))} | {f(r.get('keras_H100_B1'))} | {f(r.get('keras_H100_B256'))} | "
                     f"{f(r.get('onnx_H100_B1'))} | {f(r.get('peak_rss_MB'))} |")
    notes = [f"- {m}: {r.get('onnx_error') or r.get('error')}" for m, r in report["models"].items()
             if r.get("onnx_error") or r.get("error")]
    if "lstm" in report["models"]:
        notes.append("- lstm: plain Keras model, not a nnodely model; ONNX export not attempted")
    if notes:
        lines += ["", "Not measured:", ""] + notes
    lines += ["", "Scaling (untrained MSNN, batch 1): rollout time (ms) against cells and horizon", "",
              "| scheduling | centers | cells (all joints) | params | 0.1 s | 1 s | 5 s |", "|" + "---|" * 7]
    for key, r in report["scaling"].items():
        sched, n = key.split("_")
        lines.append(f"| {sched} | {n} | {f(r.get('cells'))} | {f(r.get('parameters'))} | {f(r.get('keras_H10_B1'))} | "
                     f"{f(r.get('keras_H100_B1'))} | {f(r.get('keras_H500_B1'))} |")
    (ROOT / "runs" / "cost.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if "--child" in sys.argv:
        sys.path.insert(0, str(ROOT))
        child(sys.argv[sys.argv.index("--child") + 1:])
    elif "--table" in sys.argv:
        table(json.loads((ROOT / "runs" / "cost.json").read_text()))
    else:
        main()
